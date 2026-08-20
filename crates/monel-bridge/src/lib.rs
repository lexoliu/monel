//! CXX boundary shared by `WebKit` C++ and Monel Rust services.

mod local_file;

use std::{collections::VecDeque, num::NonZeroU64, path::PathBuf};

use async_channel::{Receiver, Sender, TryRecvError};
use bytes::Bytes;
use hyper::{
    HeaderMap, Method, Uri, Version,
    header::{CONTENT_TYPE, HeaderName, HeaderValue},
};
use mime_sniffer::{HttpRequest, MimeTypeSniffable, MimeTypeSniffer};
use monel_gpu_process::{
    runtime::RenderRuntime,
    scene::{
        ExternalImageDraw, FilterImageSource, GradientDefinition, GradientGeometry, GradientStop,
        ImageFilterOperation, NativeImageDescriptor, PageExtent, Rgba8, StrokeCap, StrokeJoin,
        Transform2d, VelloScene,
    },
};
use monel_network::{
    NetworkDataTaskHyper, NetworkPreconnectResult, NetworkPreconnectTask, NetworkResponseFrame,
    NetworkResponseMetadata, NetworkSessionHyper, NetworkTaskCancellation, NetworkTaskIdentifier,
    NetworkTaskProgress, NetworkTaskStart, NetworkUploadElement, NetworkUploadFile,
    hsts::HstsRequestPolicy,
    upload_request_body,
    websocket::{
        self, WebSocketCommands, WebSocketEvent as TransportWebSocketEvent, WebSocketHandshake,
    },
};
use tokio::{runtime::Runtime, sync::mpsc};
use tracing::Instrument;
use url::Url;

#[cxx::bridge(namespace = "monel")]
mod ffi {
    /// Exact source pins compiled into the Monel bridge.
    struct SourcePins {
        webkit: String,
        waterkit: String,
    }

    /// HTTP header preserving raw field bytes.
    #[derive(Debug)]
    struct NetworkHeader {
        name: String,
        value: Vec<u8>,
    }

    /// ABI tag for one ordered upload element.
    #[derive(Debug)]
    #[repr(u8)]
    enum NetworkUploadElementKind {
        Data = 0,
        File = 1,
        Pending = 2,
    }

    /// Current bounded-upload sink state.
    #[derive(Debug)]
    #[repr(u8)]
    enum NetworkUploadSinkState {
        Ready = 0,
        Full = 1,
        Closed = 2,
    }

    /// One ordered byte or file-range segment in an HTTP upload.
    #[derive(Debug)]
    struct NetworkUploadElement {
        kind: NetworkUploadElementKind,
        data: Vec<u8>,
        path: String,
        offset: u64,
        length: u64,
        has_length: bool,
    }

    /// Complete typed input for one HTTP request.
    #[derive(Debug)]
    struct NetworkRequestParameters {
        identifier: u64,
        method: String,
        url: String,
        headers: Vec<NetworkHeader>,
        upload: Vec<NetworkUploadElement>,
        allow_hsts_upgrade: bool,
        allow_hsts_storage: bool,
        allow_content_sniffing: bool,
    }

    /// Response metadata observed when Hyper receives headers.
    #[derive(Debug)]
    struct NetworkResponseHead {
        status: u16,
        version: u8,
        expected_content_length: i64,
        headers: Vec<NetworkHeader>,
    }

    /// Poll result crossing the CXX ABI.
    #[derive(Debug)]
    struct NetworkTaskEvent {
        kind: NetworkEventKind,
        response: NetworkResponseHead,
        data: Vec<u8>,
        trailers: Vec<NetworkHeader>,
        error: String,
        redirect_url: String,
    }

    /// ABI event tag. Rust's internal task remains typestate-driven.
    #[derive(Debug)]
    #[repr(u8)]
    enum NetworkEventKind {
        Pending = 0,
        Response = 1,
        Data = 2,
        Trailers = 3,
        Complete = 4,
        Failed = 5,
        Cancelled = 6,
        HstsUpgrade = 7,
    }

    /// ABI event tag for the WebSocket protocol driver.
    #[derive(Debug)]
    #[repr(u8)]
    enum WebSocketEventKind {
        Pending = 0,
        Open = 1,
        Text = 2,
        Binary = 3,
        Closed = 4,
        Failed = 5,
    }

    /// One complete event from a Rust-owned WebSocket.
    #[derive(Debug)]
    struct WebSocketTaskEvent {
        kind: WebSocketEventKind,
        response: NetworkResponseHead,
        protocol: String,
        extensions: String,
        data: Vec<u8>,
        close_code: u16,
        close_reason: String,
        error: String,
    }

    /// Solid sRGB color crossing the WebCore-to-Vello boundary.
    #[derive(Debug, Clone, Copy)]
    struct VelloColor {
        red: u8,
        green: u8,
        blue: u8,
        alpha: u8,
    }

    /// One point in WebCore logical coordinates.
    #[derive(Debug, Clone, Copy)]
    struct VelloPoint {
        x: f64,
        y: f64,
    }

    /// One rectangle in WebCore logical coordinates.
    #[derive(Debug, Clone, Copy)]
    struct VelloRect {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    }

    /// WebCore affine transform components.
    #[derive(Debug, Clone, Copy)]
    struct VelloTransform {
        a: f64,
        b: f64,
        c: f64,
        d: f64,
        e: f64,
        f: f64,
    }

    /// One adaptively sampled sRGB gradient stop.
    #[derive(Debug, Clone, Copy)]
    struct VelloGradientStop {
        offset: f32,
        red: f32,
        green: f32,
        blue: f32,
        alpha: f32,
    }

    /// Gradient geometry and sampled color ramp crossing from `WebCore`.
    #[derive(Debug)]
    struct VelloGradient {
        kind: u8,
        point0: VelloPoint,
        point1: VelloPoint,
        start_radius: f32,
        end_radius: f32,
        aspect_ratio: f32,
        angle_radians: f32,
        spread_method: u8,
        alpha_premultiplied: bool,
        stops: Vec<VelloGradientStop>,
    }

    /// Complete platform-native image metadata.
    #[derive(Debug, Clone, Copy)]
    struct VelloNativeImage {
        native_handle: usize,
        width: u32,
        height: u32,
        pixel_format: u8,
        dma_buf_modifier: u64,
        dma_buf_stride: u64,
        dma_buf_offset: u64,
    }

    /// One GPU-resident external image draw.
    #[derive(Debug, Clone, Copy)]
    struct VelloExternalImageDraw {
        image: VelloNativeImage,
        destination: VelloRect,
        image_transform: VelloTransform,
        interpolation_quality: u8,
        composite_operator: u8,
        blend_mode: u8,
    }

    /// One GPU-resident external image pattern draw.
    #[derive(Debug, Clone, Copy)]
    struct VelloExternalImagePattern {
        image: VelloNativeImage,
        destination: VelloRect,
        tile: VelloRect,
        pattern_transform: VelloTransform,
        phase: VelloPoint,
        spacing: VelloPoint,
        interpolation_quality: u8,
        composite_operator: u8,
        blend_mode: u8,
    }

    /// One GPU-resident external graphics-state pattern.
    #[derive(Debug, Clone, Copy)]
    struct VelloExternalPatternBrush {
        image: VelloNativeImage,
        pattern_transform: VelloTransform,
        repeat_x: bool,
        repeat_y: bool,
        interpolation_quality: u8,
    }

    /// One typed stage in an ordered GPU image-filter pipeline.
    #[derive(Debug, Clone, Copy)]
    struct VelloImageFilterStage {
        input_offset: u32,
        input_count: u32,
        data_offset: u32,
        data_count: u32,
        bounds: VelloRect,
        kind: u8,
        sigma_x: f32,
        sigma_y: f32,
        edge_mode: u8,
        secondary_mode: u8,
        offset_x: f32,
        offset_y: f32,
        color: VelloColor,
        opacity: f32,
        values: [f32; 20],
        integer_values: [u32; 4],
        component_transfer: [u8; 1024],
        image: VelloNativeImage,
        source_rect: VelloRect,
        destination_rect: VelloRect,
    }

    /// A GPU-resident external image passed through ordered filter stages.
    #[derive(Debug)]
    struct VelloExternalImageFilter {
        image: VelloNativeImage,
        source: VelloRect,
        image_transform: VelloTransform,
        interpolation_quality: u8,
        stages: Vec<VelloImageFilterStage>,
        inputs: Vec<u32>,
        data: Vec<f32>,
        output: u32,
    }

    /// A retained Mach send right and monotonic Metal event value.
    #[cfg(target_os = "macos")]
    struct VelloMetalFrameCompletion {
        event_port: u32,
        value: u64,
    }

    extern "Rust" {
        type NetworkSessionBridge;
        type NetworkTaskBridge;
        type WebSocketTaskBridge;
        type VelloSceneBridge;
        type VelloRendererBridge;

        fn rust_abi_version() -> u32;
        fn source_pins() -> SourcePins;
        fn new_network_session_bridge(hsts_storage_directory: &str) -> Box<NetworkSessionBridge>;
        #[allow(clippy::unnecessary_box_returns)]
        fn start_request(
            self: &NetworkSessionBridge,
            parameters: NetworkRequestParameters,
        ) -> Box<NetworkTaskBridge>;
        #[allow(clippy::unnecessary_box_returns)]
        fn start_preconnect(
            self: &NetworkSessionBridge,
            identifier: u64,
            url: &str,
        ) -> Box<NetworkTaskBridge>;
        fn poll(self: &mut NetworkTaskBridge) -> NetworkTaskEvent;
        fn cancel(self: &mut NetworkTaskBridge);
        fn upload_sink_state(self: &NetworkTaskBridge) -> NetworkUploadSinkState;
        fn push_upload_data(self: &mut NetworkTaskBridge, data: Vec<u8>) -> bool;
        fn finish_upload(self: &mut NetworkTaskBridge);
        #[allow(clippy::unnecessary_box_returns)]
        fn start_websocket(
            self: &NetworkSessionBridge,
            url: &str,
            headers: Vec<NetworkHeader>,
        ) -> Box<WebSocketTaskBridge>;
        fn poll_websocket(self: &mut WebSocketTaskBridge) -> WebSocketTaskEvent;
        fn websocket_send_text(self: &WebSocketTaskBridge, data: Vec<u8>) -> bool;
        fn websocket_send_binary(self: &WebSocketTaskBridge, data: Vec<u8>) -> bool;
        fn websocket_close(self: &WebSocketTaskBridge, code: u16, reason: &str) -> bool;
        fn websocket_cancel(self: &WebSocketTaskBridge);

        fn new_vello_scene_bridge(width: f64, height: f64) -> Box<VelloSceneBridge>;
        fn new_vello_renderer_bridge() -> Box<VelloRendererBridge>;
        fn max_texture_dimension_2d(self: &VelloRendererBridge) -> u32;
        fn take_submission_scene(self: &mut VelloSceneBridge) -> Box<VelloSceneBridge>;
        fn operation_count(self: &VelloSceneBridge) -> usize;
        fn save(self: &mut VelloSceneBridge);
        fn restore(self: &mut VelloSceneBridge);
        fn translate(self: &mut VelloSceneBridge, x: f64, y: f64);
        fn rotate(self: &mut VelloSceneBridge, radians: f64);
        fn scale(self: &mut VelloSceneBridge, x: f64, y: f64);
        fn set_transform(self: &mut VelloSceneBridge, transform: VelloTransform);
        fn concatenate_transform(self: &mut VelloSceneBridge, transform: VelloTransform);
        fn set_fill_color(self: &mut VelloSceneBridge, color: VelloColor);
        fn set_stroke_color(self: &mut VelloSceneBridge, color: VelloColor);
        fn set_fill_gradient(
            self: &mut VelloSceneBridge,
            gradient: VelloGradient,
            gradient_space_transform: VelloTransform,
        );
        fn set_stroke_gradient(
            self: &mut VelloSceneBridge,
            gradient: VelloGradient,
            gradient_space_transform: VelloTransform,
        );
        fn set_composite_mode(self: &mut VelloSceneBridge, composite_operator: u8, blend_mode: u8);
        fn set_alpha(self: &mut VelloSceneBridge, alpha: f32);
        fn set_drop_shadow(
            self: &mut VelloSceneBridge,
            offset_x: f64,
            offset_y: f64,
            radius: f64,
            color: VelloColor,
            opacity: f32,
        );
        fn clear_drop_shadow(self: &mut VelloSceneBridge);
        fn set_shadows_ignore_transforms(self: &mut VelloSceneBridge, ignore: bool);
        fn set_graphics_drop_shadow(
            self: &mut VelloSceneBridge,
            offset_x: f32,
            offset_y: f32,
            radius: f32,
            color: VelloColor,
            opacity: f32,
        );
        fn set_graphics_gaussian_blur(self: &mut VelloSceneBridge, radius_x: f32, radius_y: f32);
        fn set_graphics_color_matrix(self: &mut VelloSceneBridge, values: Vec<f32>);
        fn clear_graphics_style(self: &mut VelloSceneBridge);
        fn set_stroke_width(self: &mut VelloSceneBridge, width: f64);
        fn set_line_cap(self: &mut VelloSceneBridge, cap: u8);
        fn set_line_join(self: &mut VelloSceneBridge, join: u8);
        fn set_miter_limit(self: &mut VelloSceneBridge, limit: f64);
        fn set_line_dash(self: &mut VelloSceneBridge, pattern: Vec<f64>, offset: f64);
        fn clip_rect(self: &mut VelloSceneBridge, rect: VelloRect);
        fn clip_out_path(self: &mut VelloSceneBridge);
        fn clip_to_external_image_mask(
            self: &mut VelloSceneBridge,
            image: VelloNativeImage,
            destination: VelloRect,
        );
        fn reset_clip(self: &mut VelloSceneBridge);
        fn begin_transparency_layer(self: &mut VelloSceneBridge, opacity: f32);
        fn begin_transparency_layer_with_mode(
            self: &mut VelloSceneBridge,
            composite_operator: u8,
            blend_mode: u8,
        );
        fn end_transparency_layer(self: &mut VelloSceneBridge);
        fn fill_rect(self: &mut VelloSceneBridge, rect: VelloRect);
        fn fill_rect_with_color(self: &mut VelloSceneBridge, rect: VelloRect, color: VelloColor);
        fn fill_composited_rect(
            self: &mut VelloSceneBridge,
            rect: VelloRect,
            color: VelloColor,
            composite_operator: u8,
            blend_mode: u8,
        );
        fn fill_gradient(
            self: &mut VelloSceneBridge,
            rect: VelloRect,
            gradient: VelloGradient,
            gradient_space_transform: VelloTransform,
        );
        fn draw_external_image(self: &mut VelloSceneBridge, draw: VelloExternalImageDraw);
        fn draw_external_filter(self: &mut VelloSceneBridge, filter: VelloExternalImageFilter);
        fn draw_external_pattern(self: &mut VelloSceneBridge, draw: VelloExternalImagePattern);
        fn set_fill_external_pattern(
            self: &mut VelloSceneBridge,
            pattern: VelloExternalPatternBrush,
        );
        fn set_stroke_external_pattern(
            self: &mut VelloSceneBridge,
            pattern: VelloExternalPatternBrush,
        );
        fn stroke_rect(self: &mut VelloSceneBridge, rect: VelloRect, line_width: f64);
        fn draw_line(self: &mut VelloSceneBridge, start: VelloPoint, end: VelloPoint);
        fn fill_ellipse(self: &mut VelloSceneBridge, rect: VelloRect);
        fn stroke_ellipse(self: &mut VelloSceneBridge, rect: VelloRect);
        fn clear_rect(self: &mut VelloSceneBridge, rect: VelloRect);
        fn begin_path(self: &mut VelloSceneBridge);
        fn path_move_to(self: &mut VelloSceneBridge, point: VelloPoint);
        fn path_line_to(self: &mut VelloSceneBridge, point: VelloPoint);
        fn path_quad_to(self: &mut VelloSceneBridge, control: VelloPoint, end: VelloPoint);
        fn path_curve_to(
            self: &mut VelloSceneBridge,
            control1: VelloPoint,
            control2: VelloPoint,
            end: VelloPoint,
        );
        fn path_close(self: &mut VelloSceneBridge);
        fn fill_path(self: &mut VelloSceneBridge, even_odd: bool);
        fn fill_glyph_path(self: &mut VelloSceneBridge);
        fn draw_inset_shadow(self: &mut VelloSceneBridge, outer: VelloRect);
        fn stroke_path(self: &mut VelloSceneBridge);
        fn stroke_glyph_path(self: &mut VelloSceneBridge);
        fn clip_path(self: &mut VelloSceneBridge, even_odd: bool);
        fn render_external_image(
            self: &mut VelloRendererBridge,
            scene: Box<VelloSceneBridge>,
            image: VelloNativeImage,
            preserve_contents: bool,
        );
        #[cfg(target_os = "macos")]
        fn signal_metal_frame_completion(
            self: &mut VelloRendererBridge,
        ) -> VelloMetalFrameCompletion;
        fn convert_external_image_to_luminance_mask(
            self: &mut VelloRendererBridge,
            image: VelloNativeImage,
        );
    }
}

const WEBKIT_PIN: &str = include_str!("../../../pins/WebKit.lock");
const WATERKIT_PIN: &str = include_str!("../../../pins/WaterKit.lock");
const EVENT_CHANNEL_CAPACITY: usize = 8;

fn rust_abi_version() -> u32 {
    1
}

fn source_pins() -> ffi::SourcePins {
    ffi::SourcePins {
        webkit: WEBKIT_PIN.to_owned(),
        waterkit: WATERKIT_PIN.to_owned(),
    }
}

/// Rust-owned scene recorder used by one `WebCore` image-buffer submission.
pub struct VelloSceneBridge {
    scene: VelloScene,
}

/// GPUProcess-owned native wgpu device and Vello renderer.
pub struct VelloRendererBridge {
    runtime: RenderRuntime,
}

fn new_vello_scene_bridge(width: f64, height: f64) -> Box<VelloSceneBridge> {
    let extent = PageExtent::new(width, height).expect("WebCore supplied an invalid Vello extent");
    Box::new(VelloSceneBridge {
        scene: VelloScene::new(extent),
    })
}

fn new_vello_renderer_bridge() -> Box<VelloRendererBridge> {
    install_process_tracing();
    Box::new(VelloRendererBridge {
        runtime: RenderRuntime::new().expect("failed to initialize the Monel Vello runtime"),
    })
}

impl VelloSceneBridge {
    fn take_submission_scene(&mut self) -> Box<Self> {
        Box::new(Self {
            scene: self.scene.take_submission_scene(),
        })
    }

    fn operation_count(&self) -> usize {
        self.scene.operation_count()
    }

    fn save(&mut self) {
        self.scene.save();
    }

    fn restore(&mut self) {
        self.scene.restore();
    }

    fn translate(&mut self, x: f64, y: f64) {
        self.scene.translate(x, y);
    }

    fn rotate(&mut self, radians: f64) {
        self.scene.rotate(radians);
    }

    fn scale(&mut self, x: f64, y: f64) {
        self.scene.scale(x, y);
    }

    fn set_transform(&mut self, transform: ffi::VelloTransform) {
        self.scene.set_transform(transform2d(transform));
    }

    fn concatenate_transform(&mut self, transform: ffi::VelloTransform) {
        self.scene.concatenate_transform(transform2d(transform));
    }

    fn set_fill_color(&mut self, color: ffi::VelloColor) {
        self.scene.set_fill_color(rgba8(color));
    }

    fn set_stroke_color(&mut self, color: ffi::VelloColor) {
        self.scene.set_stroke_color(rgba8(color));
    }

    fn set_fill_gradient(
        &mut self,
        gradient: ffi::VelloGradient,
        gradient_space_transform: ffi::VelloTransform,
    ) {
        self.scene
            .set_fill_gradient(gradient.into(), transform2d(gradient_space_transform));
    }

    fn set_stroke_gradient(
        &mut self,
        gradient: ffi::VelloGradient,
        gradient_space_transform: ffi::VelloTransform,
    ) {
        self.scene
            .set_stroke_gradient(gradient.into(), transform2d(gradient_space_transform));
    }

    fn set_composite_mode(&mut self, composite_operator: u8, blend_mode: u8) {
        self.scene
            .set_composite_mode(composite_operator, blend_mode);
    }

    fn set_alpha(&mut self, alpha: f32) {
        self.scene.set_alpha(alpha);
    }

    fn set_drop_shadow(
        &mut self,
        offset_x: f64,
        offset_y: f64,
        radius: f64,
        color: ffi::VelloColor,
        opacity: f32,
    ) {
        self.scene
            .set_drop_shadow(offset_x, offset_y, radius, rgba8(color), opacity);
    }

    fn clear_drop_shadow(&mut self) {
        self.scene.clear_drop_shadow();
    }

    fn set_shadows_ignore_transforms(&mut self, ignore: bool) {
        self.scene.set_shadows_ignore_transforms(ignore);
    }

    fn set_graphics_drop_shadow(
        &mut self,
        offset_x: f32,
        offset_y: f32,
        radius: f32,
        color: ffi::VelloColor,
        opacity: f32,
    ) {
        self.scene
            .set_graphics_drop_shadow(offset_x, offset_y, radius, rgba8(color), opacity);
    }

    fn set_graphics_gaussian_blur(&mut self, radius_x: f32, radius_y: f32) {
        self.scene.set_graphics_gaussian_blur(radius_x, radius_y);
    }

    fn set_graphics_color_matrix(&mut self, values: Vec<f32>) {
        self.scene.set_graphics_color_matrix(
            values
                .try_into()
                .expect("WebCore supplied a Vello color matrix without exactly 20 values"),
        );
    }

    fn clear_graphics_style(&mut self) {
        self.scene.clear_graphics_style();
    }

    fn set_stroke_width(&mut self, width: f64) {
        self.scene.set_stroke_width(width);
    }

    fn set_line_cap(&mut self, cap: u8) {
        let cap = match cap {
            0 => StrokeCap::Butt,
            1 => StrokeCap::Round,
            2 => StrokeCap::Square,
            _ => panic!("WebCore supplied an unknown Vello line cap"),
        };
        self.scene.set_line_cap(cap);
    }

    fn set_line_join(&mut self, join: u8) {
        let join = match join {
            0 => StrokeJoin::Miter,
            1 => StrokeJoin::Round,
            2 => StrokeJoin::Bevel,
            _ => panic!("WebCore supplied an unknown Vello line join"),
        };
        self.scene.set_line_join(join);
    }

    fn set_miter_limit(&mut self, limit: f64) {
        self.scene.set_miter_limit(limit);
    }

    fn set_line_dash(&mut self, pattern: Vec<f64>, offset: f64) {
        self.scene.set_line_dash(pattern, offset);
    }

    fn clip_rect(&mut self, rect: ffi::VelloRect) {
        self.scene.clip_rect(rect.into());
    }

    fn clip_out_path(&mut self) {
        self.scene.clip_out_path();
    }

    fn clip_to_external_image_mask(
        &mut self,
        image: ffi::VelloNativeImage,
        destination: ffi::VelloRect,
    ) {
        self.scene
            .clip_to_external_image(native_image(image), destination.into());
    }

    fn reset_clip(&mut self) {
        self.scene.reset_clip();
    }

    fn begin_transparency_layer(&mut self, opacity: f32) {
        self.scene.begin_transparency_layer(opacity);
    }

    fn begin_transparency_layer_with_mode(&mut self, composite_operator: u8, blend_mode: u8) {
        self.scene
            .begin_transparency_layer_with_mode(composite_operator, blend_mode);
    }

    fn end_transparency_layer(&mut self) {
        self.scene.end_transparency_layer();
    }

    fn fill_rect(&mut self, rect: ffi::VelloRect) {
        self.scene.fill_rect(rect.into());
    }

    fn fill_rect_with_color(&mut self, rect: ffi::VelloRect, color: ffi::VelloColor) {
        self.scene.fill_rect_with_color(rect.into(), rgba8(color));
    }

    fn fill_composited_rect(
        &mut self,
        rect: ffi::VelloRect,
        color: ffi::VelloColor,
        composite_operator: u8,
        blend_mode: u8,
    ) {
        self.scene
            .fill_composited_rect(rect.into(), rgba8(color), composite_operator, blend_mode);
    }

    fn fill_gradient(
        &mut self,
        rect: ffi::VelloRect,
        gradient: ffi::VelloGradient,
        gradient_space_transform: ffi::VelloTransform,
    ) {
        self.scene.fill_gradient(
            rect.into(),
            gradient.into(),
            transform2d(gradient_space_transform),
        );
    }

    fn draw_external_image(&mut self, draw: ffi::VelloExternalImageDraw) {
        self.scene.draw_external_image(
            native_image(draw.image),
            ExternalImageDraw {
                destination: draw.destination.into(),
                image_transform: transform2d(draw.image_transform),
                interpolation_quality: draw.interpolation_quality,
                composite_operator: draw.composite_operator,
                blend_mode: draw.blend_mode,
            },
        );
    }

    fn draw_external_filter(&mut self, filter: ffi::VelloExternalImageFilter) {
        let inputs = filter
            .inputs
            .into_iter()
            .map(|input| usize::try_from(input).expect("Vello filter input exceeds usize"))
            .collect::<Vec<_>>();
        let data = filter.data;
        let nodes = filter
            .stages
            .into_iter()
            .map(|stage| {
                let input_offset = usize::try_from(stage.input_offset)
                    .expect("Vello filter input offset exceeds usize");
                let input_count = usize::try_from(stage.input_count)
                    .expect("Vello filter input count exceeds usize");
                let input_end = input_offset
                    .checked_add(input_count)
                    .expect("Vello filter input range overflowed");
                let node_inputs = inputs
                    .get(input_offset..input_end)
                    .expect("Vello filter input range is out of bounds")
                    .to_vec();
                let operation = decode_image_filter_operation(&stage, &data);
                monel_gpu_process::scene::ImageFilterNode {
                    inputs: node_inputs,
                    operation,
                    bounds: stage.bounds.into(),
                }
            })
            .collect();
        self.scene.draw_external_filter_graph(
            native_image(filter.image),
            filter.source.into(),
            transform2d(filter.image_transform),
            filter.interpolation_quality,
            monel_gpu_process::scene::ImageFilterGraph {
                nodes,
                output: usize::try_from(filter.output).expect("Vello filter output exceeds usize"),
            },
        );
    }

    fn draw_external_pattern(&mut self, draw: ffi::VelloExternalImagePattern) {
        self.scene.draw_external_image_pattern(
            native_image(draw.image),
            draw.destination.into(),
            draw.tile.into(),
            transform2d(draw.pattern_transform),
            draw.phase.into(),
            (draw.spacing.x, draw.spacing.y),
            draw.interpolation_quality,
            draw.composite_operator,
            draw.blend_mode,
        );
    }

    fn set_fill_external_pattern(&mut self, pattern: ffi::VelloExternalPatternBrush) {
        self.scene.set_fill_external_pattern(
            native_image(pattern.image),
            transform2d(pattern.pattern_transform),
            pattern.repeat_x,
            pattern.repeat_y,
            pattern.interpolation_quality,
        );
    }

    fn set_stroke_external_pattern(&mut self, pattern: ffi::VelloExternalPatternBrush) {
        self.scene.set_stroke_external_pattern(
            native_image(pattern.image),
            transform2d(pattern.pattern_transform),
            pattern.repeat_x,
            pattern.repeat_y,
            pattern.interpolation_quality,
        );
    }

    fn stroke_rect(&mut self, rect: ffi::VelloRect, line_width: f64) {
        self.scene.stroke_rect(rect.into(), line_width);
    }

    fn draw_line(&mut self, start: ffi::VelloPoint, end: ffi::VelloPoint) {
        self.scene.draw_line(start.into(), end.into());
    }

    fn fill_ellipse(&mut self, rect: ffi::VelloRect) {
        self.scene.fill_ellipse(rect.into());
    }

    fn stroke_ellipse(&mut self, rect: ffi::VelloRect) {
        self.scene.stroke_ellipse(rect.into());
    }

    fn clear_rect(&mut self, rect: ffi::VelloRect) {
        self.scene.clear_rect(rect.into());
    }

    fn begin_path(&mut self) {
        self.scene.begin_path();
    }

    fn path_move_to(&mut self, point: ffi::VelloPoint) {
        self.scene.path_move_to(point.into());
    }

    fn path_line_to(&mut self, point: ffi::VelloPoint) {
        self.scene.path_line_to(point.into());
    }

    fn path_quad_to(&mut self, control: ffi::VelloPoint, end: ffi::VelloPoint) {
        self.scene.path_quad_to(control.into(), end.into());
    }

    fn path_curve_to(
        &mut self,
        control1: ffi::VelloPoint,
        control2: ffi::VelloPoint,
        end: ffi::VelloPoint,
    ) {
        self.scene
            .path_curve_to(control1.into(), control2.into(), end.into());
    }

    fn path_close(&mut self) {
        self.scene.path_close();
    }

    fn fill_path(&mut self, even_odd: bool) {
        self.scene.fill_path(even_odd);
    }

    fn fill_glyph_path(&mut self) {
        self.scene.fill_glyph_path();
    }

    fn draw_inset_shadow(&mut self, outer: ffi::VelloRect) {
        self.scene.draw_inset_shadow(outer.into());
    }

    fn stroke_path(&mut self) {
        self.scene.stroke_path();
    }

    fn stroke_glyph_path(&mut self) {
        self.scene.stroke_glyph_path();
    }

    fn clip_path(&mut self, even_odd: bool) {
        self.scene.clip_path(even_odd);
    }
}

impl VelloRendererBridge {
    fn max_texture_dimension_2d(&self) -> u32 {
        self.runtime.max_texture_dimension_2d()
    }

    fn render_external_image(
        &mut self,
        scene: Box<VelloSceneBridge>,
        image: ffi::VelloNativeImage,
        preserve_contents: bool,
    ) {
        let target = unsafe {
            self.runtime
                .import_native_render_target(native_image(image))
        };
        let (target, format) = target;
        let VelloSceneBridge { scene } = *scene;
        let scene = scene.finish_submission();
        self.runtime
            .render(&scene, &target, format, preserve_contents)
            .expect("Vello failed to render the WebCore display list");
    }

    #[cfg(target_os = "macos")]
    fn signal_metal_frame_completion(&mut self) -> ffi::VelloMetalFrameCompletion {
        let (event_port, value) = self.runtime.signal_metal_frame_completion().into_bridge();
        ffi::VelloMetalFrameCompletion { event_port, value }
    }

    fn convert_external_image_to_luminance_mask(&mut self, image: ffi::VelloNativeImage) {
        let target = unsafe {
            self.runtime
                .import_native_render_target(native_image(image))
        };
        let (target, format) = target;
        self.runtime
            .convert_to_luminance_mask(&target, format)
            .expect("Vello failed to convert the WebCore luminance mask");
    }
}

impl From<ffi::VelloPoint> for vello::kurbo::Point {
    fn from(point: ffi::VelloPoint) -> Self {
        Self::new(point.x, point.y)
    }
}

impl From<ffi::VelloRect> for vello::kurbo::Rect {
    fn from(rect: ffi::VelloRect) -> Self {
        Self::new(rect.x, rect.y, rect.x + rect.width, rect.y + rect.height)
    }
}

impl From<ffi::VelloGradient> for GradientDefinition {
    fn from(gradient: ffi::VelloGradient) -> Self {
        let ffi::VelloGradient {
            kind,
            point0,
            point1,
            start_radius,
            end_radius,
            aspect_ratio,
            angle_radians,
            spread_method,
            alpha_premultiplied,
            stops,
        } = gradient;
        let geometry = match kind {
            0 => GradientGeometry::Linear {
                start: point0.into(),
                end: point1.into(),
            },
            1 => GradientGeometry::Radial {
                start_center: point0.into(),
                end_center: point1.into(),
                start_radius,
                end_radius,
                aspect_ratio,
            },
            2 => GradientGeometry::Conic {
                center: point0.into(),
                angle_radians,
            },
            _ => panic!("WebCore supplied an unknown Vello gradient kind"),
        };
        Self {
            geometry,
            spread_method,
            alpha_premultiplied,
            stops: stops
                .into_iter()
                .map(|stop| GradientStop {
                    offset: stop.offset,
                    components: [stop.red, stop.green, stop.blue, stop.alpha],
                })
                .collect(),
        }
    }
}

const fn transform2d(transform: ffi::VelloTransform) -> Transform2d {
    Transform2d {
        a: transform.a,
        b: transform.b,
        c: transform.c,
        d: transform.d,
        e: transform.e,
        f: transform.f,
    }
}

const fn rgba8(color: ffi::VelloColor) -> Rgba8 {
    Rgba8 {
        red: color.red,
        green: color.green,
        blue: color.blue,
        alpha: color.alpha,
    }
}

fn native_image(image: ffi::VelloNativeImage) -> NativeImageDescriptor {
    NativeImageDescriptor::from_bridge(
        image.native_handle,
        image.width,
        image.height,
        image.pixel_format,
        image.dma_buf_modifier,
        image.dma_buf_stride,
        image.dma_buf_offset,
    )
}

fn decode_image_filter_operation(
    stage: &ffi::VelloImageFilterStage,
    data: &[f32],
) -> ImageFilterOperation {
    match stage.kind {
        0 => ImageFilterOperation::GaussianBlur {
            sigma_x: stage.sigma_x,
            sigma_y: stage.sigma_y,
            edge_mode: stage.edge_mode,
        },
        1 => ImageFilterOperation::DropShadow {
            sigma_x: stage.sigma_x,
            sigma_y: stage.sigma_y,
            offset_x: stage.offset_x,
            offset_y: stage.offset_y,
            color: rgba8(stage.color),
            opacity: stage.opacity,
        },
        2 => ImageFilterOperation::ColorMatrix {
            values: stage.values,
        },
        3 => ImageFilterOperation::ComponentTransfer {
            values: Box::new(stage.component_transfer),
        },
        4 => ImageFilterOperation::SourceAlpha,
        5 => ImageFilterOperation::Flood {
            color: rgba8(stage.color),
            opacity: stage.opacity,
        },
        6 => ImageFilterOperation::Offset {
            x: stage.offset_x,
            y: stage.offset_y,
        },
        7 => ImageFilterOperation::Blend {
            mode: stage.edge_mode,
        },
        8 => ImageFilterOperation::Composite {
            operator: stage.edge_mode,
            coefficients: stage.values[..4]
                .try_into()
                .expect("Vello composite coefficients"),
        },
        9 => ImageFilterOperation::Morphology {
            operator: stage.edge_mode,
            radius_x: stage.sigma_x,
            radius_y: stage.sigma_y,
        },
        10 => ImageFilterOperation::DisplacementMap {
            x_channel: stage.edge_mode,
            y_channel: stage.secondary_mode,
            scale_x: stage.offset_x,
            scale_y: stage.offset_y,
        },
        _ => decode_extended_image_filter_operation(stage, data),
    }
}

fn decode_extended_image_filter_operation(
    stage: &ffi::VelloImageFilterStage,
    data: &[f32],
) -> ImageFilterOperation {
    match stage.kind {
        11 => {
            let data_offset =
                usize::try_from(stage.data_offset).expect("Vello filter data offset exceeds usize");
            let data_count =
                usize::try_from(stage.data_count).expect("Vello filter data count exceeds usize");
            let data_end = data_offset
                .checked_add(data_count)
                .expect("Vello filter data range overflowed");
            ImageFilterOperation::ConvolveMatrix {
                kernel_size: [stage.integer_values[0], stage.integer_values[1]],
                kernel: data
                    .get(data_offset..data_end)
                    .expect("Vello filter data range is out of bounds")
                    .to_vec(),
                divisor: stage.values[2],
                bias: stage.values[3],
                target: [stage.integer_values[2], stage.integer_values[3]],
                edge_mode: stage.edge_mode,
                unit_length: [stage.sigma_x, stage.sigma_y],
                preserve_alpha: stage.secondary_mode != 0,
            }
        }
        12 => ImageFilterOperation::Tile {
            tile_rect: vello::kurbo::Rect::new(
                f64::from(stage.values[0]),
                f64::from(stage.values[1]),
                f64::from(stage.values[0] + stage.values[2]),
                f64::from(stage.values[1] + stage.values[3]),
            ),
        },
        13 => ImageFilterOperation::Turbulence {
            turbulence_type: stage.edge_mode,
            base_frequency: [stage.sigma_x, stage.sigma_y],
            num_octaves: stage.integer_values[0],
            seed: stage.offset_x,
            stitch_tiles: stage.secondary_mode != 0,
            tile_size: [stage.values[0], stage.values[1]],
            filter_scale: [stage.values[2], stage.values[3]],
        },
        14 => ImageFilterOperation::Lighting {
            specular: stage.edge_mode != 0,
            light_type: stage.secondary_mode,
            lighting_color: rgba8(stage.color),
            surface_scale: stage.opacity,
            constant: stage.sigma_x,
            specular_exponent: stage.sigma_y,
            light_position: [stage.values[0], stage.values[1], stage.values[2]],
            light_direction: [stage.values[3], stage.values[4], stage.values[5]],
            light_specular_exponent: stage.values[6],
            limiting_cone_angle: stage.values[7],
        },
        15 => ImageFilterOperation::Image {
            source: FilterImageSource::from_native_image(native_image(stage.image)),
            source_rect: stage.source_rect.into(),
            destination_rect: stage.destination_rect.into(),
        },
        kind => panic!("WebCore supplied unfinished Vello image-filter kind {kind}"),
    }
}

/// Rust-owned runtime and Hyper session scoped to one `WebKit`
/// `NetworkSession`.
pub struct NetworkSessionBridge {
    runtime: Runtime,
    session: NetworkSessionHyper,
}

/// CXX-owned handle for one asynchronously driven Hyper data task.
pub struct NetworkTaskBridge {
    receiver: Box<Receiver<TaskEvent>>,
    pending_event: Option<TaskEvent>,
    cancellation: Option<TaskCancellation>,
    upload_sender: Option<mpsc::Sender<Bytes>>,
    terminal_delivered: bool,
}

#[derive(Debug)]
enum TaskCancellation {
    Hyper(NetworkTaskCancellation),
    LocalFile(local_file::LocalFileTaskCancellation),
}

impl TaskCancellation {
    fn cancel(self) {
        match self {
            Self::Hyper(cancellation) => cancellation.cancel(),
            Self::LocalFile(cancellation) => cancellation.cancel(),
        }
    }
}

/// CXX-owned handle for one asynchronously driven WebSocket.
pub struct WebSocketTaskBridge {
    receiver: Box<Receiver<TransportWebSocketEvent>>,
    commands: WebSocketCommands,
    terminal_delivered: bool,
}

impl Drop for NetworkTaskBridge {
    fn drop(&mut self) {
        if let Some(cancellation) = self.cancellation.take() {
            cancellation.cancel();
        }
        self.receiver.close();
    }
}

impl Drop for WebSocketTaskBridge {
    fn drop(&mut self) {
        self.commands.cancel();
        self.receiver.close();
    }
}

#[derive(Debug)]
enum TaskEvent {
    Response(ffi::NetworkResponseHead),
    Data(Vec<u8>),
    Trailers(Vec<ffi::NetworkHeader>),
    Complete,
    Failed(String),
    Cancelled,
    HstsUpgrade(String),
}

impl TaskEvent {
    const fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Complete | Self::Failed(_) | Self::Cancelled | Self::HstsUpgrade(_)
        )
    }
}

/// Installs this process's tracing subscriber.
///
/// The bridge is linked into `WebKit`'s auxiliary processes, which have no Rust
/// entry point of their own, so the first bridge a process builds installs the
/// subscriber. Without one every `tracing` event in the Rust services is
/// discarded, which is how a request the loader declines or a draw it skips can
/// leave no record at all. `RUST_LOG` selects what is recorded.
///
/// Installation fails only when a subscriber is already present, which is what
/// the second bridge in the same process finds.
fn install_process_tracing() {
    // Without RUST_LOG an environment filter admits nothing, and RUST_LOG has
    // to cross the XPC boundary as __XPC_RUST_LOG to arrive at all, so an
    // auxiliary process would record nothing by default and give no sign of
    // it. Default to warnings, which is the level that reports a request the
    // loader declined or a draw it skipped.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
    let installed = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init()
        .is_ok();
    if installed {
        tracing::warn!("Monel Rust tracing is installed in this process");
    }
}

fn new_network_session_bridge(hsts_storage_directory: &str) -> Box<NetworkSessionBridge> {
    install_process_tracing();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to create Monel network runtime");
    let storage_directory =
        (!hsts_storage_directory.is_empty()).then(|| PathBuf::from(hsts_storage_directory));
    let session = NetworkSessionHyper::with_hsts_storage(runtime.handle(), storage_directory)
        .expect("failed to create Monel Hyper session");
    Box::new(NetworkSessionBridge { runtime, session })
}

impl NetworkSessionBridge {
    #[allow(
        clippy::unnecessary_box_returns,
        reason = "CXX opaque Rust types must cross the ABI in rust::Box"
    )]
    fn start_request(&self, parameters: ffi::NetworkRequestParameters) -> Box<NetworkTaskBridge> {
        let ffi::NetworkRequestParameters {
            identifier,
            method,
            url,
            headers,
            upload,
            allow_hsts_upgrade,
            allow_hsts_storage,
            allow_content_sniffing,
        } = parameters;
        let response_url = Url::parse(&url).unwrap_or_else(|error| {
            panic!("WebKit supplied an invalid network task URL `{url}`: {error}")
        });
        if response_url.scheme() == "file" {
            // A file URL has no request body. HTML form submission to a scheme
            // that is not HTTP(S) navigates to the action URL and drops the
            // entity body, so record the discard and read the file.
            if !upload.is_empty() {
                tracing::debug!(
                    url = %url,
                    elements = upload.len(),
                    "discarding the entity body of a file URL request"
                );
            }
            let method = Method::from_bytes(method.as_bytes())
                .expect("WebKit supplied an invalid file request method");
            let headers = request_headers(headers);
            let identifier = NetworkTaskIdentifier::new(
                NonZeroU64::new(identifier).expect("network task identifier must be nonzero"),
            );
            let (task, cancellation) = local_file::LocalFileTask::new(
                identifier,
                &method,
                response_url,
                headers,
                allow_content_sniffing,
            );
            let (sender, receiver) = async_channel::bounded(EVENT_CHANNEL_CAPACITY);
            let span = tracing::info_span!("local_file_task", task = %identifier.get());
            let _driver = self.runtime.spawn(task.drive(sender).instrument(span));
            return Box::new(NetworkTaskBridge {
                receiver: Box::new(receiver),
                pending_event: None,
                cancellation: Some(TaskCancellation::LocalFile(cancellation)),
                upload_sender: None,
                terminal_delivered: false,
            });
        }
        if !matches!(response_url.scheme(), "http" | "https") {
            tracing::warn!(
                url = %url,
                scheme = response_url.scheme(),
                "declining a request whose scheme the loader does not serve"
            );
            return Box::new(NetworkTaskBridge::failed(format!(
                "the Monel resource loader does not serve `{}` URLs: `{url}`",
                response_url.scheme()
            )));
        }
        let (identifier, uri) = task_identity_and_uri(identifier, &url);
        let method = Method::from_bytes(method.as_bytes())
            .expect("WebKit supplied an invalid HTTP request method");
        let headers = request_headers(headers);
        let (upload, upload_sender) = upload_elements(upload);
        let body = upload_request_body(upload);
        let (task, cancellation) = self
            .session
            .request_data_task(
                identifier,
                method,
                uri,
                headers,
                body,
                HstsRequestPolicy::new(allow_hsts_upgrade, allow_hsts_storage),
            )
            .expect("WebKit supplied an invalid Hyper request");
        let (sender, receiver) = async_channel::bounded(EVENT_CHANNEL_CAPACITY);
        let span = tracing::info_span!("network_data_task", task = %identifier.get());
        let _driver = self.runtime.spawn(
            drive_network_task(task, sender, response_url, allow_content_sniffing).instrument(span),
        );
        Box::new(NetworkTaskBridge {
            receiver: Box::new(receiver),
            pending_event: None,
            cancellation: Some(TaskCancellation::Hyper(cancellation)),
            upload_sender,
            terminal_delivered: false,
        })
    }

    #[allow(
        clippy::unnecessary_box_returns,
        reason = "CXX opaque Rust types must cross the ABI in rust::Box"
    )]
    fn start_preconnect(&self, identifier: u64, url: &str) -> Box<NetworkTaskBridge> {
        let (identifier, uri) = task_identity_and_uri(identifier, url);
        let (task, cancellation) = self.session.preconnect_task(identifier, uri);
        let (sender, receiver) = async_channel::bounded(EVENT_CHANNEL_CAPACITY);
        let span = tracing::info_span!("network_preconnect", task = %identifier.get());
        let _driver = self
            .runtime
            .spawn(drive_preconnect(task, sender).instrument(span));
        Box::new(NetworkTaskBridge {
            receiver: Box::new(receiver),
            pending_event: None,
            cancellation: Some(TaskCancellation::Hyper(cancellation)),
            upload_sender: None,
            terminal_delivered: false,
        })
    }

    #[allow(
        clippy::unnecessary_box_returns,
        reason = "CXX opaque Rust types must cross the ABI in rust::Box"
    )]
    fn start_websocket(
        &self,
        url: &str,
        headers: Vec<ffi::NetworkHeader>,
    ) -> Box<WebSocketTaskBridge> {
        let headers = request_headers(headers);
        let (created, commands) =
            websocket::create(url, &headers).expect("WebKit supplied an invalid WebSocket request");
        let (sender, receiver) = async_channel::bounded(EVENT_CHANNEL_CAPACITY);
        let span = tracing::info_span!("websocket_task", %url);
        let _driver = self
            .runtime
            .spawn(websocket::drive(created, sender).instrument(span));
        Box::new(WebSocketTaskBridge {
            receiver: Box::new(receiver),
            commands,
            terminal_delivered: false,
        })
    }
}

impl WebSocketTaskBridge {
    fn poll_websocket(&mut self) -> ffi::WebSocketTaskEvent {
        assert!(
            !self.terminal_delivered,
            "WebSocket task was polled after its terminal event"
        );
        match self.receiver.try_recv() {
            Ok(event) => {
                self.terminal_delivered = event.is_terminal();
                websocket_ffi_event(event)
            }
            Err(TryRecvError::Empty) => empty_websocket_ffi_event(ffi::WebSocketEventKind::Pending),
            Err(TryRecvError::Closed) => {
                panic!("WebSocket event channel closed before a terminal event")
            }
        }
    }

    fn websocket_send_text(&self, data: Vec<u8>) -> bool {
        self.commands.send_text(data)
    }

    fn websocket_send_binary(&self, data: Vec<u8>) -> bool {
        self.commands.send_binary(data)
    }

    fn websocket_close(&self, code: u16, reason: &str) -> bool {
        self.commands.close(code, reason.to_owned())
    }

    fn websocket_cancel(&self) {
        self.commands.cancel();
    }
}

impl NetworkTaskBridge {
    /// A task whose only event is one terminal failure.
    ///
    /// A request the transport cannot serve is a property of the content, not
    /// a violated invariant: any page may name a scheme this loader does not
    /// implement, or attach a body to a request that cannot carry one. `WebCore`
    /// already models that as a resource error, so report it as one. Aborting
    /// the `NetworkProcess` instead would tear down every load in every page.
    fn failed(failure: String) -> Self {
        let (_sender, receiver) = async_channel::bounded(1);
        Self {
            receiver: Box::new(receiver),
            pending_event: Some(TaskEvent::Failed(failure)),
            cancellation: None,
            upload_sender: None,
            terminal_delivered: false,
        }
    }

    fn poll(&mut self) -> ffi::NetworkTaskEvent {
        assert!(
            !self.terminal_delivered,
            "network task was polled after its terminal event"
        );
        match self.next_event() {
            Ok(event) => {
                self.terminal_delivered = event.is_terminal();
                if self.terminal_delivered {
                    self.cancellation = None;
                }
                ffi_event(event)
            }
            Err(TryRecvError::Empty) => empty_ffi_event(ffi::NetworkEventKind::Pending),
            Err(TryRecvError::Closed) => {
                panic!("network task event channel closed before a terminal event")
            }
        }
    }

    fn next_event(&mut self) -> Result<TaskEvent, TryRecvError> {
        let event = match self.pending_event.take() {
            Some(event) => event,
            None => self.receiver.try_recv()?,
        };
        let TaskEvent::Data(mut data) = event else {
            return Ok(event);
        };

        for _ in 1..EVENT_CHANNEL_CAPACITY {
            match self.receiver.try_recv() {
                Ok(TaskEvent::Data(next)) => data.extend(next),
                Ok(event) => {
                    self.pending_event = Some(event);
                    break;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Closed) => {
                    panic!("network task event channel closed before a terminal event")
                }
            }
        }
        Ok(TaskEvent::Data(data))
    }

    fn cancel(&mut self) {
        self.upload_sender = None;
        self.cancellation
            .take()
            .expect("network task cancellation decision was already consumed")
            .cancel();
    }

    fn upload_sink_state(&self) -> ffi::NetworkUploadSinkState {
        let Some(sender) = &self.upload_sender else {
            return ffi::NetworkUploadSinkState::Closed;
        };
        if sender.is_closed() {
            ffi::NetworkUploadSinkState::Closed
        } else if sender.capacity() == 0 {
            ffi::NetworkUploadSinkState::Full
        } else {
            ffi::NetworkUploadSinkState::Ready
        }
    }

    fn push_upload_data(&mut self, data: Vec<u8>) -> bool {
        let sender = self
            .upload_sender
            .as_ref()
            .expect("upload data was supplied to a request without a pending stream");
        match sender.try_send(Bytes::from(data)) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Closed(_)) => false,
            Err(mpsc::error::TrySendError::Full(_)) => {
                panic!("upload data was pushed while the bounded sink was full")
            }
        }
    }

    fn finish_upload(&mut self) {
        self.upload_sender
            .take()
            .expect("pending upload stream was already finished");
    }
}

async fn drive_network_task(
    task: NetworkDataTaskHyper<monel_network::Created>,
    sender: Sender<TaskEvent>,
    response_url: Url,
    allow_content_sniffing: bool,
) {
    let task = match task.start().await {
        Ok(NetworkTaskStart::Receiving(task)) => task,
        Ok(NetworkTaskStart::Cancelled(_)) => {
            send_terminal(&sender, TaskEvent::Cancelled).await;
            return;
        }
        Ok(NetworkTaskStart::HstsUpgrade { target, task: _ }) => {
            send_terminal(&sender, TaskEvent::HstsUpgrade(target.to_string())).await;
            return;
        }
        Err(failure) => {
            send_terminal(&sender, TaskEvent::Failed(failure.to_string())).await;
            return;
        }
    };

    let (mut task, buffered_frames, completed) =
        match prepare_network_response(task, &response_url, allow_content_sniffing).await {
            PreparedNetworkResponse::Streaming { head, frames, task } => {
                if sender.send(TaskEvent::Response(head)).await.is_err() {
                    return;
                }
                (Some(task), frames, false)
            }
            PreparedNetworkResponse::Completed { head, frames } => {
                if sender.send(TaskEvent::Response(head)).await.is_err() {
                    return;
                }
                (None, frames, true)
            }
            PreparedNetworkResponse::Terminal(event) => {
                send_terminal(&sender, event).await;
                return;
            }
        };

    for frame in buffered_frames {
        if sender.send(task_event(frame)).await.is_err() {
            return;
        }
    }
    if completed {
        send_terminal(&sender, TaskEvent::Complete).await;
        return;
    }

    loop {
        match task
            .take()
            .expect("streaming response lost its receiving task")
            .next()
            .await
        {
            Ok(NetworkTaskProgress::Frame(frame, receiving)) => {
                if sender.send(task_event(frame)).await.is_err() {
                    return;
                }
                task = Some(receiving);
            }
            Ok(NetworkTaskProgress::Completed(_)) => {
                send_terminal(&sender, TaskEvent::Complete).await;
                return;
            }
            Ok(NetworkTaskProgress::Cancelled(_)) => {
                send_terminal(&sender, TaskEvent::Cancelled).await;
                return;
            }
            Err(failure) => {
                send_terminal(&sender, TaskEvent::Failed(failure.to_string())).await;
                return;
            }
        }
    }
}

const MIME_SNIFF_LIMIT: usize = 512;

enum PreparedNetworkResponse {
    Streaming {
        head: ffi::NetworkResponseHead,
        frames: VecDeque<NetworkResponseFrame>,
        task: NetworkDataTaskHyper<monel_network::Receiving>,
    },
    Completed {
        head: ffi::NetworkResponseHead,
        frames: VecDeque<NetworkResponseFrame>,
    },
    Terminal(TaskEvent),
}

async fn prepare_network_response(
    mut task: NetworkDataTaskHyper<monel_network::Receiving>,
    response_url: &Url,
    allow_content_sniffing: bool,
) -> PreparedNetworkResponse {
    let mut head = response_head(task.metadata());
    let content_type_hint = response_content_type_hint(task.metadata());
    if !should_sniff_response(
        task.metadata(),
        response_url,
        &content_type_hint,
        allow_content_sniffing,
    ) {
        return PreparedNetworkResponse::Streaming {
            head,
            frames: VecDeque::new(),
            task,
        };
    }

    let mut prefix = Vec::with_capacity(MIME_SNIFF_LIMIT);
    let mut frames = VecDeque::new();
    loop {
        match task.next().await {
            Ok(NetworkTaskProgress::Frame(frame, receiving)) => {
                if let NetworkResponseFrame::Data(data) = &frame {
                    let remaining = MIME_SNIFF_LIMIT - prefix.len();
                    prefix.extend_from_slice(&data[..data.len().min(remaining)]);
                }
                frames.push_back(frame);
                task = receiving;
                if let Some(content_type) = sniff_content_type(
                    &prefix,
                    response_url,
                    &content_type_hint,
                    prefix.len() == MIME_SNIFF_LIMIT,
                ) {
                    replace_response_content_type(&mut head, &content_type);
                    return PreparedNetworkResponse::Streaming { head, frames, task };
                }
            }
            Ok(NetworkTaskProgress::Completed(_)) => {
                let content_type =
                    sniff_content_type(&prefix, response_url, &content_type_hint, true)
                        .expect("completed MIME sniff did not resolve a content type");
                replace_response_content_type(&mut head, &content_type);
                return PreparedNetworkResponse::Completed { head, frames };
            }
            Ok(NetworkTaskProgress::Cancelled(_)) => {
                return PreparedNetworkResponse::Terminal(TaskEvent::Cancelled);
            }
            Err(failure) => {
                return PreparedNetworkResponse::Terminal(TaskEvent::Failed(failure.to_string()));
            }
        }
    }
}

fn response_content_type_hint(metadata: &NetworkResponseMetadata) -> String {
    metadata
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .map(str::trim)
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn should_sniff_response(
    metadata: &NetworkResponseMetadata,
    response_url: &Url,
    content_type_hint: &str,
    allow_content_sniffing: bool,
) -> bool {
    if !allow_content_sniffing || metadata.status() == hyper::StatusCode::NOT_MODIFIED {
        return false;
    }
    if metadata
        .headers()
        .get("x-content-type-options")
        .is_some_and(|value| {
            value
                .as_bytes()
                .trim_ascii()
                .eq_ignore_ascii_case(b"nosniff")
        })
    {
        return false;
    }
    HttpRequest {
        content: &[],
        url: response_url,
        type_hint: content_type_hint,
    }
    .should_sniff_mime_type()
}

fn sniff_content_type(
    prefix: &[u8],
    response_url: &Url,
    content_type_hint: &str,
    input_complete: bool,
) -> Option<String> {
    let request = HttpRequest {
        content: &prefix,
        url: response_url,
        type_hint: content_type_hint,
    };
    let sniffed = request.sniff_mime_type();
    match sniffed {
        Some("") => Some("text/plain".to_owned()),
        Some(content_type) => Some(content_type.to_owned()),
        None if input_complete && content_type_hint.is_empty() => Some("text/plain".to_owned()),
        None if input_complete => Some(content_type_hint.to_owned()),
        None => None,
    }
}

fn task_event(frame: NetworkResponseFrame) -> TaskEvent {
    match frame {
        NetworkResponseFrame::Data(data) => TaskEvent::Data(data.to_vec()),
        NetworkResponseFrame::Trailers(headers) => TaskEvent::Trailers(headers_to_ffi(&headers)),
    }
}

async fn drive_preconnect(task: NetworkPreconnectTask, sender: Sender<TaskEvent>) {
    match task.start().await {
        Ok(NetworkPreconnectResult::Completed) => {
            send_terminal(&sender, TaskEvent::Complete).await;
        }
        Ok(NetworkPreconnectResult::Cancelled) => {
            send_terminal(&sender, TaskEvent::Cancelled).await;
        }
        Err(error) => {
            send_terminal(&sender, TaskEvent::Failed(error.to_string())).await;
        }
    }
}

async fn send_terminal(sender: &Sender<TaskEvent>, event: TaskEvent) {
    let _result = sender.send(event).await;
}

fn task_identity_and_uri(identifier: u64, url: &str) -> (NetworkTaskIdentifier, Uri) {
    let identifier = NonZeroU64::new(identifier).expect("network task identifier must be nonzero");
    let identifier = NetworkTaskIdentifier::new(identifier);
    let uri = url.parse().unwrap_or_else(|error| {
        panic!("WebKit supplied an invalid network task URL `{url}`: {error}")
    });
    (identifier, uri)
}

fn request_headers(headers: Vec<ffi::NetworkHeader>) -> HeaderMap {
    let mut result = HeaderMap::with_capacity(headers.len());
    for header in headers {
        let name = HeaderName::from_bytes(header.name.as_bytes())
            .expect("WebKit supplied an invalid HTTP header name");
        let value = HeaderValue::from_bytes(&header.value)
            .expect("WebKit supplied an invalid HTTP header value");
        result.append(name, value);
    }
    result
}

fn upload_elements(
    elements: Vec<ffi::NetworkUploadElement>,
) -> (Vec<NetworkUploadElement>, Option<mpsc::Sender<Bytes>>) {
    let mut upload = Vec::with_capacity(elements.len());
    let mut upload_sender = None;
    for element in elements {
        let element = match element.kind {
            ffi::NetworkUploadElementKind::Data => {
                assert!(
                    element.path.is_empty() && !element.has_length,
                    "data upload element carried file metadata"
                );
                NetworkUploadElement::Data(Bytes::from(element.data))
            }
            ffi::NetworkUploadElementKind::File => {
                assert!(
                    element.data.is_empty(),
                    "file upload element carried inline data"
                );
                let length = element.has_length.then_some(element.length);
                NetworkUploadElement::File(NetworkUploadFile::new(
                    PathBuf::from(element.path),
                    element.offset,
                    length,
                ))
            }
            ffi::NetworkUploadElementKind::Pending => {
                assert!(
                    element.data.is_empty() && element.path.is_empty() && !element.has_length,
                    "pending upload element carried fixed-segment metadata"
                );
                assert!(
                    upload_sender.is_none(),
                    "WebKit supplied more than one pending upload stream"
                );
                let (sender, receiver) = mpsc::channel(8);
                upload_sender = Some(sender);
                NetworkUploadElement::Pending(receiver)
            }
            _ => panic!("WebKit supplied an unknown upload element kind"),
        };
        upload.push(element);
    }
    (upload, upload_sender)
}

fn response_head(metadata: &NetworkResponseMetadata) -> ffi::NetworkResponseHead {
    ffi::NetworkResponseHead {
        status: metadata.status().as_u16(),
        version: version_code(metadata.version()),
        expected_content_length: metadata.expected_content_length().map_or(-1, |length| {
            i64::try_from(length).expect("HTTP response length exceeds WebCore's range")
        }),
        headers: headers_to_ffi(metadata.headers()),
    }
}

fn replace_response_content_type(head: &mut ffi::NetworkResponseHead, content_type: &str) {
    head.headers
        .retain(|header| !header.name.eq_ignore_ascii_case("content-type"));
    head.headers.push(ffi::NetworkHeader {
        name: "content-type".to_owned(),
        value: content_type.as_bytes().to_vec(),
    });
}

fn version_code(version: Version) -> u8 {
    if version == Version::HTTP_09 {
        9
    } else if version == Version::HTTP_10 {
        10
    } else if version == Version::HTTP_11 {
        11
    } else if version == Version::HTTP_2 {
        20
    } else if version == Version::HTTP_3 {
        30
    } else {
        panic!("Hyper returned an unknown HTTP version");
    }
}

fn headers_to_ffi(headers: &HeaderMap) -> Vec<ffi::NetworkHeader> {
    headers
        .iter()
        .map(|(name, value)| ffi::NetworkHeader {
            name: name.as_str().to_owned(),
            value: value.as_bytes().to_vec(),
        })
        .collect()
}

fn ffi_event(event: TaskEvent) -> ffi::NetworkTaskEvent {
    match event {
        TaskEvent::Response(response) => ffi::NetworkTaskEvent {
            kind: ffi::NetworkEventKind::Response,
            response,
            data: Vec::new(),
            trailers: Vec::new(),
            error: String::new(),
            redirect_url: String::new(),
        },
        TaskEvent::Data(data) => ffi::NetworkTaskEvent {
            kind: ffi::NetworkEventKind::Data,
            response: empty_response_head(),
            data,
            trailers: Vec::new(),
            error: String::new(),
            redirect_url: String::new(),
        },
        TaskEvent::Trailers(trailers) => ffi::NetworkTaskEvent {
            kind: ffi::NetworkEventKind::Trailers,
            response: empty_response_head(),
            data: Vec::new(),
            trailers,
            error: String::new(),
            redirect_url: String::new(),
        },
        TaskEvent::Complete => empty_ffi_event(ffi::NetworkEventKind::Complete),
        TaskEvent::Failed(error) => ffi::NetworkTaskEvent {
            kind: ffi::NetworkEventKind::Failed,
            response: empty_response_head(),
            data: Vec::new(),
            trailers: Vec::new(),
            error,
            redirect_url: String::new(),
        },
        TaskEvent::Cancelled => empty_ffi_event(ffi::NetworkEventKind::Cancelled),
        TaskEvent::HstsUpgrade(redirect_url) => ffi::NetworkTaskEvent {
            redirect_url,
            ..empty_ffi_event(ffi::NetworkEventKind::HstsUpgrade)
        },
    }
}

fn empty_ffi_event(kind: ffi::NetworkEventKind) -> ffi::NetworkTaskEvent {
    ffi::NetworkTaskEvent {
        kind,
        response: empty_response_head(),
        data: Vec::new(),
        trailers: Vec::new(),
        error: String::new(),
        redirect_url: String::new(),
    }
}

const fn empty_response_head() -> ffi::NetworkResponseHead {
    ffi::NetworkResponseHead {
        status: 0,
        version: 0,
        expected_content_length: -1,
        headers: Vec::new(),
    }
}

fn websocket_ffi_event(event: TransportWebSocketEvent) -> ffi::WebSocketTaskEvent {
    match event {
        TransportWebSocketEvent::Open(handshake) => websocket_open_ffi_event(&handshake),
        TransportWebSocketEvent::Text(data) => ffi::WebSocketTaskEvent {
            data,
            ..empty_websocket_ffi_event(ffi::WebSocketEventKind::Text)
        },
        TransportWebSocketEvent::Binary(data) => ffi::WebSocketTaskEvent {
            data,
            ..empty_websocket_ffi_event(ffi::WebSocketEventKind::Binary)
        },
        TransportWebSocketEvent::Closed { code, reason } => ffi::WebSocketTaskEvent {
            close_code: code,
            close_reason: reason,
            ..empty_websocket_ffi_event(ffi::WebSocketEventKind::Closed)
        },
        TransportWebSocketEvent::Failed(error) => ffi::WebSocketTaskEvent {
            error,
            ..empty_websocket_ffi_event(ffi::WebSocketEventKind::Failed)
        },
    }
}

fn websocket_open_ffi_event(handshake: &WebSocketHandshake) -> ffi::WebSocketTaskEvent {
    let protocol = handshake
        .headers()
        .get(hyper::header::SEC_WEBSOCKET_PROTOCOL)
        .map_or_else(String::new, |value| {
            value
                .to_str()
                .expect("WebSocket server returned a non-ASCII subprotocol")
                .to_owned()
        });
    let extensions = handshake
        .headers()
        .get(hyper::header::SEC_WEBSOCKET_EXTENSIONS)
        .map_or_else(String::new, |value| {
            value
                .to_str()
                .expect("WebSocket server returned non-ASCII extensions")
                .to_owned()
        });
    ffi::WebSocketTaskEvent {
        kind: ffi::WebSocketEventKind::Open,
        response: ffi::NetworkResponseHead {
            status: handshake.status().as_u16(),
            version: 11,
            expected_content_length: 0,
            headers: headers_to_ffi(handshake.headers()),
        },
        protocol,
        extensions,
        data: Vec::new(),
        close_code: 0,
        close_reason: String::new(),
        error: String::new(),
    }
}

const fn empty_websocket_ffi_event(kind: ffi::WebSocketEventKind) -> ffi::WebSocketTaskEvent {
    ffi::WebSocketTaskEvent {
        kind,
        response: empty_response_head(),
        protocol: String::new(),
        extensions: String::new(),
        data: Vec::new(),
        close_code: 0,
        close_reason: String::new(),
        error: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use async_channel::bounded;
    use url::Url;

    use super::{EVENT_CHANNEL_CAPACITY, NetworkTaskBridge, TaskEvent, ffi, sniff_content_type};

    #[test]
    fn unservable_request_reports_a_terminal_failure_instead_of_aborting() {
        let mut task = NetworkTaskBridge::failed(
            "the Monel resource loader does not serve `about` URLs: `about:blank`".to_owned(),
        );

        let event = task.poll();
        assert_eq!(event.kind, ffi::NetworkEventKind::Failed);
        assert_eq!(
            event.error,
            "the Monel resource loader does not serve `about` URLs: `about:blank`"
        );
        assert!(task.terminal_delivered);
    }

    #[test]
    fn network_poll_coalesces_bounded_data_without_consuming_terminal_state() {
        let (sender, receiver) = bounded(EVENT_CHANNEL_CAPACITY);
        sender
            .try_send(TaskEvent::Data(vec![1, 2]))
            .expect("first data frame");
        sender
            .try_send(TaskEvent::Data(vec![3, 4]))
            .expect("second data frame");
        sender
            .try_send(TaskEvent::Complete)
            .expect("terminal event");
        let mut task = NetworkTaskBridge {
            receiver: Box::new(receiver),
            pending_event: None,
            cancellation: None,
            upload_sender: None,
            terminal_delivered: false,
        };

        let data = task.poll();
        assert_eq!(data.kind, ffi::NetworkEventKind::Data);
        assert_eq!(data.data, [1, 2, 3, 4]);
        assert!(!task.terminal_delivered);

        let complete = task.poll();
        assert_eq!(complete.kind, ffi::NetworkEventKind::Complete);
        assert!(task.terminal_delivered);
    }

    #[test]
    fn content_sniffing_recognizes_headerless_html_before_the_limit() {
        let url = Url::parse("https://developer.mozilla.org/").expect("test URL");
        assert_eq!(
            sniff_content_type(b"<script>document.title='Monel'</script>", &url, "", false),
            Some("text/html".to_owned())
        );
    }

    #[test]
    fn content_sniffing_waits_for_more_plain_text_until_end_of_stream() {
        let url = Url::parse("https://developer.mozilla.org/robots.txt").expect("test URL");
        assert_eq!(sniff_content_type(b"User-agent", &url, "", false), None);
        assert_eq!(
            sniff_content_type(b"User-agent", &url, "", true),
            Some("text/plain".to_owned())
        );
    }
}
