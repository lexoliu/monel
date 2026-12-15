//! Production Process-1 adapters connecting [`crate::Phase2Broker`] to
//! [`monel_gpu_process::webgpu_bridge::Gpu3dBridge`] and
//! [`monel_network::webrtc_broker::WebRtcBroker`].
//!
//! Both adapters run strictly inside memory-safe Rust Process 1
//! (`#![forbid(unsafe_code)]`), translate Process-2 logical `u64` identifiers
//! into opaque Process-1 handles without leaking pointers or OS handles, and
//! revoke all page-owned resources on page teardown or Process-2 crash.

use std::collections::BTreeMap;
use std::sync::Mutex;

use bytes::Bytes;
use monel_gpu_process::webgpu_bridge::{
    BlendModeDesc, BufferCreateDesc, ComputePassDesc, ComputePassOp, ComputePipelineDesc,
    Gpu3dApiKind as BridgeApiKind, Gpu3dBridge, Gpu3dBufferId, Gpu3dBufferUsage,
    Gpu3dCommand as BridgeCommand, Gpu3dComputePipelineId, Gpu3dContextDescriptor, Gpu3dContextId,
    Gpu3dError, Gpu3dLimits, Gpu3dPageId, Gpu3dRenderPipelineId, Gpu3dShaderId,
    PrimitiveTopologyDesc, RenderPassDesc, RenderPassOp, RenderPipelineDesc, ShaderModuleDesc,
};
use monel_ipc::phase2::{
    Gpu3dApiKind, Gpu3dCommand, Gpu3dCreateContext, Gpu3dErrorCode, Gpu3dPresentFrame,
    Gpu3dSubmitCommands, RtcAddIceCandidate, RtcCreatePeer, RtcDataChannelPayload, RtcErrorCode,
    RtcIceTransportPolicy, RtcSdpType, RtcSendDataChannel, RtcSetLocalDescription,
    RtcSetRemoteDescription,
};
use monel_network::webrtc_broker::{
    DataChannelConfig, DataChannelId, DataChannelPayload, IcePolicy, IceServerConfig,
    IceTransportPolicy, PeerConnectionConfig, PeerConnectionId, SdpType, WebRtcBroker, WebRtcError,
};

use crate::phase2_broker::{
    Gpu3dExecutor, Gpu3dExecutorError, Gpu3dPresentedFrame, RtcExecutorError, RtcPeerExecutor,
};

/// Reserved high-bit namespace for Process-1 `WebGL2` / `WebGPU` (`Gpu3d`)
/// frames uploaded directly into Cherenkov's cached image table.
///
/// Bit 62 is disjoint from [`crate::media_broker::VIDEO_IMAGE_ID_BASE`] (bit 63)
/// and from Process-2 raster image identifiers.
pub const GPU3D_IMAGE_ID_BASE: u64 = 0x4000_0000_0000_0000;

/// Mask applied to context IDs placed inside the [`GPU3D_IMAGE_ID_BASE`] namespace.
const GPU3D_IMAGE_ID_MASK: u64 = 0x3FFF_FFFF_FFFF_FFFF;

/// W3C WebGPU `GPUBufferUsage` bit definitions accepted across the IPC boundary.
const WEBGPU_BUFFER_USAGE_COPY_SRC: u32 = 0x0004;
const WEBGPU_BUFFER_USAGE_COPY_DST: u32 = 0x0008;
const WEBGPU_BUFFER_USAGE_INDEX: u32 = 0x0010;
const WEBGPU_BUFFER_USAGE_VERTEX: u32 = 0x0020;
const WEBGPU_BUFFER_USAGE_UNIFORM: u32 = 0x0040;
const WEBGPU_BUFFER_USAGE_STORAGE: u32 = 0x0080;
const WEBGPU_SUPPORTED_USAGE_MASK: u32 = WEBGPU_BUFFER_USAGE_COPY_SRC
    | WEBGPU_BUFFER_USAGE_COPY_DST
    | WEBGPU_BUFFER_USAGE_INDEX
    | WEBGPU_BUFFER_USAGE_VERTEX
    | WEBGPU_BUFFER_USAGE_UNIFORM
    | WEBGPU_BUFFER_USAGE_STORAGE;

/// Returns the deterministic Process-1 Cherenkov image identifier for a `Gpu3d`
/// context.
#[must_use]
pub const fn gpu3d_image_id_for_context(context_id: u64) -> u64 {
    GPU3D_IMAGE_ID_BASE | (context_id & GPU3D_IMAGE_ID_MASK)
}

#[derive(Debug)]
struct MappedGpu3dContext {
    page_id: u64,
    bridge_page_id: Gpu3dPageId,
    bridge_context_id: Gpu3dContextId,
    alpha: bool,
    buffers: BTreeMap<u64, Gpu3dBufferId>,
    shaders: BTreeMap<u64, Gpu3dShaderId>,
    render_pipelines: BTreeMap<u64, Gpu3dRenderPipelineId>,
    compute_pipelines: BTreeMap<u64, Gpu3dComputePipelineId>,
}

#[derive(Debug)]
struct Gpu3dAdapterState {
    bridge: Option<Gpu3dBridge>,
    contexts: BTreeMap<u64, MappedGpu3dContext>,
}

/// Process-1 [`Gpu3dExecutor`] backed by [`Gpu3dBridge`].
///
/// The underlying `wgpu` device and [`Gpu3dBridge`] are initialized lazily on
/// the first [`Gpu3dExecutor::create_context`] request so tabs that never touch
/// `WebGL2` or `WebGPU` incur zero GPU initialization overhead.
#[derive(Debug)]
pub struct Gpu3dBridgeAdapter {
    limits: Gpu3dLimits,
    allow_fallback_adapter: bool,
    state: Mutex<Gpu3dAdapterState>,
}

impl Default for Gpu3dBridgeAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl Gpu3dBridgeAdapter {
    /// Creates a lazy hardware-only [`Gpu3dBridgeAdapter`] with default limits.
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(Gpu3dLimits::default())
    }

    /// Creates a lazy hardware-only [`Gpu3dBridgeAdapter`] with explicit limits.
    #[must_use]
    pub fn with_limits(limits: Gpu3dLimits) -> Self {
        Self {
            limits,
            allow_fallback_adapter: false,
            state: Mutex::new(Gpu3dAdapterState {
                bridge: None,
                contexts: BTreeMap::new(),
            }),
        }
    }

    /// Wraps an already-initialized [`Gpu3dBridge`] (for example one constructed
    /// from Monel's shared Cherenkov `SharedDevice`).
    #[must_use]
    pub fn from_bridge(bridge: Gpu3dBridge) -> Self {
        let limits = *bridge.limits();
        Self {
            limits,
            allow_fallback_adapter: false,
            state: Mutex::new(Gpu3dAdapterState {
                bridge: Some(bridge),
                contexts: BTreeMap::new(),
            }),
        }
    }

    /// Returns `true` if the underlying `wgpu` [`Gpu3dBridge`] has been initialized.
    #[must_use]
    pub fn is_initialized(&self) -> bool {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.bridge.is_some()
    }

    fn ensure_bridge<'a>(
        &self,
        bridge_slot: &'a mut Option<Gpu3dBridge>,
    ) -> Result<&'a mut Gpu3dBridge, Gpu3dExecutorError> {
        if bridge_slot.is_none() {
            let bridge = Gpu3dBridge::new_standalone(self.limits, self.allow_fallback_adapter)
                .map_err(|err| map_gpu3d_error(&err))?;
            *bridge_slot = Some(bridge);
        }
        Ok(bridge_slot
            .as_mut()
            .expect("Gpu3dBridge slot was just initialized"))
    }
}

fn map_gpu3d_error(err: &Gpu3dError) -> Gpu3dExecutorError {
    let code = match err {
        Gpu3dError::ContextLimitExceeded { .. } => Gpu3dErrorCode::ContextLimitExceeded,
        Gpu3dError::UnknownContext(_) => Gpu3dErrorCode::UnknownContext,
        Gpu3dError::CrossPageAccess { .. } => Gpu3dErrorCode::CrossPageDenied,
        Gpu3dError::DeviceInitFailed(_) => Gpu3dErrorCode::BackendUnavailable,
        _ => Gpu3dErrorCode::ExecutionFailed,
    };
    Gpu3dExecutorError::new(code, err.to_string())
}

fn to_bridge_page_id(page_id: u64) -> Result<Gpu3dPageId, Gpu3dExecutorError> {
    Gpu3dPageId::from_u64(page_id).ok_or_else(|| {
        Gpu3dExecutorError::new(
            Gpu3dErrorCode::ExecutionFailed,
            "page_id must be non-zero for Gpu3dBridge",
        )
    })
}

fn decode_wgpu_buffer_usage(usage_bits: u32) -> Result<Gpu3dBufferUsage, Gpu3dExecutorError> {
    let unsupported = usage_bits & !WEBGPU_SUPPORTED_USAGE_MASK;
    if unsupported != 0 {
        return Err(Gpu3dExecutorError::new(
            Gpu3dErrorCode::ExecutionFailed,
            format!("unsupported WebGPU buffer usage bits 0x{unsupported:08x}"),
        ));
    }

    let mut usage: Option<Gpu3dBufferUsage> = None;
    let pairs = [
        (WEBGPU_BUFFER_USAGE_COPY_SRC, Gpu3dBufferUsage::COPY_SRC),
        (WEBGPU_BUFFER_USAGE_COPY_DST, Gpu3dBufferUsage::COPY_DST),
        (WEBGPU_BUFFER_USAGE_INDEX, Gpu3dBufferUsage::INDEX),
        (WEBGPU_BUFFER_USAGE_VERTEX, Gpu3dBufferUsage::VERTEX),
        (WEBGPU_BUFFER_USAGE_UNIFORM, Gpu3dBufferUsage::UNIFORM),
        (WEBGPU_BUFFER_USAGE_STORAGE, Gpu3dBufferUsage::STORAGE),
    ];
    for (bit, flag) in pairs {
        if (usage_bits & bit) != 0 {
            usage = Some(match usage {
                Some(prev) => prev.union(flag),
                None => flag,
            });
        }
    }

    usage.ok_or_else(|| {
        Gpu3dExecutorError::new(
            Gpu3dErrorCode::ExecutionFailed,
            "buffer usage bitmask must set at least one supported WebGPU usage flag",
        )
    })
}

fn non_empty_label(label: &str) -> Option<String> {
    (!label.is_empty()).then(|| label.to_owned())
}

fn execute_gpu3d_command(
    bridge: &mut Gpu3dBridge,
    mapped: &mut MappedGpu3dContext,
    cmd: &Gpu3dCommand,
) -> Result<(), Gpu3dExecutorError> {
    match cmd {
        Gpu3dCommand::CreateBuffer { .. }
        | Gpu3dCommand::WriteBuffer { .. }
        | Gpu3dCommand::DestroyBuffer { .. }
        | Gpu3dCommand::CreateShaderModule { .. }
        | Gpu3dCommand::DestroyShaderModule { .. } => {
            execute_gpu3d_resource_command(bridge, mapped, cmd)
        }
        Gpu3dCommand::CreateRenderPipeline { .. }
        | Gpu3dCommand::CreateComputePipeline { .. }
        | Gpu3dCommand::DestroyPipeline { .. } => {
            execute_gpu3d_pipeline_command(bridge, mapped, cmd)
        }
        Gpu3dCommand::RenderPass { .. }
        | Gpu3dCommand::ComputePass { .. }
        | Gpu3dCommand::ResizeSurface { .. } => execute_gpu3d_pass_command(bridge, mapped, cmd),
    }
}

fn execute_gpu3d_resource_command(
    bridge: &mut Gpu3dBridge,
    mapped: &mut MappedGpu3dContext,
    cmd: &Gpu3dCommand,
) -> Result<(), Gpu3dExecutorError> {
    let page_id = mapped.bridge_page_id;
    let ctx_id = mapped.bridge_context_id;
    match cmd {
        Gpu3dCommand::CreateBuffer {
            buffer_id,
            size,
            usage_bits,
            label,
        } => {
            if mapped.buffers.contains_key(buffer_id) {
                return Err(Gpu3dExecutorError::new(
                    Gpu3dErrorCode::ExecutionFailed,
                    format!("duplicate Gpu3d buffer_id {buffer_id}"),
                ));
            }
            let usage = decode_wgpu_buffer_usage(*usage_bits)?;
            let bridge_buf = bridge
                .create_buffer(
                    page_id,
                    ctx_id,
                    &BufferCreateDesc {
                        size: *size,
                        usage,
                        label: non_empty_label(label),
                    },
                )
                .map_err(|err| map_gpu3d_error(&err))?;
            mapped.buffers.insert(*buffer_id, bridge_buf);
            Ok(())
        }
        Gpu3dCommand::WriteBuffer {
            buffer_id,
            offset,
            data,
        } => {
            let bridge_buf = *mapped.buffers.get(buffer_id).ok_or_else(|| {
                Gpu3dExecutorError::new(
                    Gpu3dErrorCode::ExecutionFailed,
                    format!("unknown Gpu3d buffer_id {buffer_id}"),
                )
            })?;
            bridge
                .write_buffer(page_id, ctx_id, bridge_buf, *offset, data)
                .map_err(|err| map_gpu3d_error(&err))
        }
        Gpu3dCommand::DestroyBuffer { buffer_id } => {
            let bridge_buf = mapped.buffers.remove(buffer_id).ok_or_else(|| {
                Gpu3dExecutorError::new(
                    Gpu3dErrorCode::ExecutionFailed,
                    format!("unknown Gpu3d buffer_id {buffer_id}"),
                )
            })?;
            bridge
                .destroy_buffer(page_id, ctx_id, bridge_buf)
                .map_err(|err| map_gpu3d_error(&err))
        }
        Gpu3dCommand::CreateShaderModule {
            shader_id,
            wgsl_source,
            label,
        } => {
            if mapped.shaders.contains_key(shader_id) {
                return Err(Gpu3dExecutorError::new(
                    Gpu3dErrorCode::ExecutionFailed,
                    format!("duplicate Gpu3d shader_id {shader_id}"),
                ));
            }
            let bridge_shader = bridge
                .create_shader_module(
                    page_id,
                    ctx_id,
                    &ShaderModuleDesc {
                        wgsl_source: wgsl_source.clone(),
                        label: non_empty_label(label),
                    },
                )
                .map_err(|err| map_gpu3d_error(&err))?;
            mapped.shaders.insert(*shader_id, bridge_shader);
            Ok(())
        }
        Gpu3dCommand::DestroyShaderModule { shader_id } => {
            if mapped.shaders.remove(shader_id).is_none() {
                return Err(Gpu3dExecutorError::new(
                    Gpu3dErrorCode::ExecutionFailed,
                    format!("unknown Gpu3d shader_id {shader_id}"),
                ));
            }
            Ok(())
        }
        _ => unreachable!("execute_gpu3d_resource_command only handles buffer/shader commands"),
    }
}

fn check_pipeline_id_unused(
    mapped: &MappedGpu3dContext,
    pipeline_id: u64,
) -> Result<(), Gpu3dExecutorError> {
    if mapped.render_pipelines.contains_key(&pipeline_id)
        || mapped.compute_pipelines.contains_key(&pipeline_id)
    {
        return Err(Gpu3dExecutorError::new(
            Gpu3dErrorCode::ExecutionFailed,
            format!("duplicate Gpu3d pipeline_id {pipeline_id}"),
        ));
    }
    Ok(())
}

fn execute_gpu3d_pipeline_command(
    bridge: &mut Gpu3dBridge,
    mapped: &mut MappedGpu3dContext,
    cmd: &Gpu3dCommand,
) -> Result<(), Gpu3dExecutorError> {
    let page_id = mapped.bridge_page_id;
    let ctx_id = mapped.bridge_context_id;
    match cmd {
        Gpu3dCommand::CreateRenderPipeline {
            pipeline_id,
            vertex_shader_id,
            fragment_shader_id,
            vertex_entry,
            fragment_entry,
        } => {
            check_pipeline_id_unused(mapped, *pipeline_id)?;
            let vertex_shader = *mapped.shaders.get(vertex_shader_id).ok_or_else(|| {
                Gpu3dExecutorError::new(
                    Gpu3dErrorCode::ExecutionFailed,
                    format!("unknown vertex shader_id {vertex_shader_id}"),
                )
            })?;
            let fragment_shader = *mapped.shaders.get(fragment_shader_id).ok_or_else(|| {
                Gpu3dExecutorError::new(
                    Gpu3dErrorCode::ExecutionFailed,
                    format!("unknown fragment shader_id {fragment_shader_id}"),
                )
            })?;
            let blend = if mapped.alpha {
                BlendModeDesc::PremultipliedAlphaBlending
            } else {
                BlendModeDesc::Replace
            };
            let bridge_pipeline = bridge
                .create_render_pipeline(
                    page_id,
                    ctx_id,
                    &RenderPipelineDesc {
                        vertex_shader,
                        vertex_entry_point: vertex_entry.clone(),
                        vertex_buffers: Vec::new(),
                        fragment_shader,
                        fragment_entry_point: fragment_entry.clone(),
                        topology: PrimitiveTopologyDesc::TriangleList,
                        blend,
                        label: None,
                    },
                )
                .map_err(|err| map_gpu3d_error(&err))?;
            mapped
                .render_pipelines
                .insert(*pipeline_id, bridge_pipeline);
            Ok(())
        }
        Gpu3dCommand::CreateComputePipeline {
            pipeline_id,
            compute_shader_id,
            entry_point,
        } => {
            check_pipeline_id_unused(mapped, *pipeline_id)?;
            let shader = *mapped.shaders.get(compute_shader_id).ok_or_else(|| {
                Gpu3dExecutorError::new(
                    Gpu3dErrorCode::ExecutionFailed,
                    format!("unknown compute shader_id {compute_shader_id}"),
                )
            })?;
            let bridge_pipeline = bridge
                .create_compute_pipeline(
                    page_id,
                    ctx_id,
                    &ComputePipelineDesc {
                        shader,
                        entry_point: entry_point.clone(),
                        label: None,
                    },
                )
                .map_err(|err| map_gpu3d_error(&err))?;
            mapped
                .compute_pipelines
                .insert(*pipeline_id, bridge_pipeline);
            Ok(())
        }
        Gpu3dCommand::DestroyPipeline { pipeline_id } => {
            let removed_render = mapped.render_pipelines.remove(pipeline_id).is_some();
            let removed_compute = mapped.compute_pipelines.remove(pipeline_id).is_some();
            if !removed_render && !removed_compute {
                return Err(Gpu3dExecutorError::new(
                    Gpu3dErrorCode::ExecutionFailed,
                    format!("unknown Gpu3d pipeline_id {pipeline_id}"),
                ));
            }
            Ok(())
        }
        _ => unreachable!("execute_gpu3d_pipeline_command only handles pipeline commands"),
    }
}

fn execute_gpu3d_pass_command(
    bridge: &mut Gpu3dBridge,
    mapped: &MappedGpu3dContext,
    cmd: &Gpu3dCommand,
) -> Result<(), Gpu3dExecutorError> {
    let page_id = mapped.bridge_page_id;
    let ctx_id = mapped.bridge_context_id;
    match cmd {
        Gpu3dCommand::RenderPass {
            pipeline_id,
            clear_rgba,
            vertex_buffer_id,
            vertex_count,
            instance_count,
        } => {
            let bridge_pipeline = *mapped.render_pipelines.get(pipeline_id).ok_or_else(|| {
                Gpu3dExecutorError::new(
                    Gpu3dErrorCode::ExecutionFailed,
                    format!("unknown Gpu3d render pipeline_id {pipeline_id}"),
                )
            })?;
            let mut ops = Vec::with_capacity(3);
            ops.push(RenderPassOp::SetPipeline(bridge_pipeline));
            if let Some(vb_id) = vertex_buffer_id {
                let bridge_vb = *mapped.buffers.get(vb_id).ok_or_else(|| {
                    Gpu3dExecutorError::new(
                        Gpu3dErrorCode::ExecutionFailed,
                        format!("unknown Gpu3d vertex buffer_id {vb_id}"),
                    )
                })?;
                ops.push(RenderPassOp::SetVertexBuffer {
                    slot: 0,
                    buffer: bridge_vb,
                    offset: 0,
                    size: None,
                });
            }
            ops.push(RenderPassOp::Draw {
                vertices: 0..*vertex_count,
                instances: 0..*instance_count,
            });
            let clear = [
                f64::from(clear_rgba[0]),
                f64::from(clear_rgba[1]),
                f64::from(clear_rgba[2]),
                f64::from(clear_rgba[3]),
            ];
            bridge
                .submit_commands(
                    page_id,
                    ctx_id,
                    &[BridgeCommand::RenderPass(RenderPassDesc {
                        clear_color: Some(clear),
                        ops,
                    })],
                )
                .map(|_| ())
                .map_err(|err| map_gpu3d_error(&err))
        }
        Gpu3dCommand::ComputePass {
            pipeline_id,
            workgroups,
        } => {
            let bridge_pipeline = *mapped.compute_pipelines.get(pipeline_id).ok_or_else(|| {
                Gpu3dExecutorError::new(
                    Gpu3dErrorCode::ExecutionFailed,
                    format!("unknown Gpu3d compute pipeline_id {pipeline_id}"),
                )
            })?;
            let ops = vec![
                ComputePassOp::SetPipeline(bridge_pipeline),
                ComputePassOp::DispatchWorkgroups {
                    x: workgroups[0],
                    y: workgroups[1],
                    z: workgroups[2],
                },
            ];
            bridge
                .submit_commands(
                    page_id,
                    ctx_id,
                    &[BridgeCommand::ComputePass(ComputePassDesc { ops })],
                )
                .map(|_| ())
                .map_err(|err| map_gpu3d_error(&err))
        }
        Gpu3dCommand::ResizeSurface { width, height } => bridge
            .resize_context(page_id, ctx_id, *width, *height)
            .map_err(|err| map_gpu3d_error(&err)),
        _ => unreachable!("execute_gpu3d_pass_command only handles pass/resize commands"),
    }
}

impl Gpu3dExecutor for Gpu3dBridgeAdapter {
    fn create_context(&self, req: &Gpu3dCreateContext) -> Result<(), Gpu3dExecutorError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.contexts.contains_key(&req.context_id) {
            return Err(Gpu3dExecutorError::new(
                Gpu3dErrorCode::DuplicateContext,
                format!("Gpu3d context {} already exists", req.context_id),
            ));
        }

        let bridge_page_id = to_bridge_page_id(req.page_id)?;
        let desc = match req.api {
            Gpu3dApiKind::WebGl2 => {
                let mut d = Gpu3dContextDescriptor::webgl2_rgba8(req.width, req.height);
                d.api = BridgeApiKind::WebGl2;
                d
            }
            Gpu3dApiKind::WebGpu => {
                let mut d = Gpu3dContextDescriptor::webgpu_rgba8(req.width, req.height);
                d.api = BridgeApiKind::WebGpu;
                d
            }
        };

        let bridge = self.ensure_bridge(&mut state.bridge)?;
        let bridge_context_id = bridge
            .create_context(bridge_page_id, &desc)
            .map_err(|err| map_gpu3d_error(&err))?;

        state.contexts.insert(
            req.context_id,
            MappedGpu3dContext {
                page_id: req.page_id,
                bridge_page_id,
                bridge_context_id,
                alpha: req.alpha,
                buffers: BTreeMap::new(),
                shaders: BTreeMap::new(),
                render_pipelines: BTreeMap::new(),
                compute_pipelines: BTreeMap::new(),
            },
        );
        Ok(())
    }

    fn destroy_context(&self, page_id: u64, context_id: u64) -> Result<(), Gpu3dExecutorError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(existing) = state.contexts.get(&context_id) else {
            return Err(Gpu3dExecutorError::new(
                Gpu3dErrorCode::UnknownContext,
                format!("Gpu3d context {context_id} does not exist"),
            ));
        };
        if existing.page_id != page_id {
            return Err(Gpu3dExecutorError::new(
                Gpu3dErrorCode::CrossPageDenied,
                format!(
                    "page {page_id} cannot destroy Gpu3d context {context_id} owned by page {}",
                    existing.page_id
                ),
            ));
        }

        let removed = state
            .contexts
            .remove(&context_id)
            .expect("context existence verified above");
        if let Some(bridge) = state.bridge.as_mut() {
            bridge
                .destroy_context(removed.bridge_page_id, removed.bridge_context_id)
                .map_err(|err| map_gpu3d_error(&err))?;
        }
        Ok(())
    }

    fn submit_commands(&self, req: &Gpu3dSubmitCommands) -> Result<u32, Gpu3dExecutorError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Gpu3dAdapterState { bridge, contexts } = &mut *state;
        let Some(bridge) = bridge.as_mut() else {
            return Err(Gpu3dExecutorError::new(
                Gpu3dErrorCode::BackendUnavailable,
                "Gpu3dBridge is not initialized",
            ));
        };
        let Some(mapped) = contexts.get_mut(&req.context_id) else {
            return Err(Gpu3dExecutorError::new(
                Gpu3dErrorCode::UnknownContext,
                format!("Gpu3d context {} does not exist", req.context_id),
            ));
        };
        if mapped.page_id != req.page_id {
            return Err(Gpu3dExecutorError::new(
                Gpu3dErrorCode::CrossPageDenied,
                format!(
                    "page {} cannot submit to Gpu3d context {} owned by page {}",
                    req.page_id, req.context_id, mapped.page_id
                ),
            ));
        }

        for cmd in &req.commands {
            execute_gpu3d_command(bridge, mapped, cmd)?;
        }
        Ok(u32::try_from(req.commands.len()).unwrap_or(u32::MAX))
    }

    fn present_frame(
        &self,
        req: &Gpu3dPresentFrame,
    ) -> Result<Gpu3dPresentedFrame, Gpu3dExecutorError> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(bridge) = state.bridge.as_ref() else {
            return Err(Gpu3dExecutorError::new(
                Gpu3dErrorCode::BackendUnavailable,
                "Gpu3dBridge is not initialized",
            ));
        };
        let Some(mapped) = state.contexts.get(&req.context_id) else {
            return Err(Gpu3dExecutorError::new(
                Gpu3dErrorCode::UnknownContext,
                format!("Gpu3d context {} does not exist", req.context_id),
            ));
        };
        if mapped.page_id != req.page_id {
            return Err(Gpu3dExecutorError::new(
                Gpu3dErrorCode::CrossPageDenied,
                format!(
                    "page {} cannot present Gpu3d context {} owned by page {}",
                    req.page_id, req.context_id, mapped.page_id
                ),
            ));
        }

        let frame = bridge
            .readback_rgba8(mapped.bridge_page_id, mapped.bridge_context_id)
            .map_err(|err| map_gpu3d_error(&err))?;
        Ok(Gpu3dPresentedFrame {
            width: frame.width,
            height: frame.height,
            rgba8: frame.pixels,
        })
    }

    fn revoke_page(&self, page_id: u64) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.contexts.retain(|_, ctx| ctx.page_id != page_id);
        if let Some(bridge) = state.bridge.as_mut()
            && let Some(bridge_page_id) = Gpu3dPageId::from_u64(page_id)
        {
            let _ = bridge.revoke_page(bridge_page_id);
        }
    }
}

// ============================================================================
// WebRtcBrokerAdapter (Process-1 RtcPeerExecutor backed by monel-network)
// ============================================================================

#[derive(Debug)]
struct MappedRtcPeer {
    page_id: u64,
    broker_peer_id: PeerConnectionId,
    channels: BTreeMap<u16, DataChannelId>,
}

#[derive(Debug)]
struct WebRtcAdapterState {
    broker: WebRtcBroker,
    peers: BTreeMap<u64, MappedRtcPeer>,
}

/// Process-1 [`RtcPeerExecutor`] backed by [`WebRtcBroker`] from `monel-network`.
#[derive(Debug)]
pub struct WebRtcBrokerAdapter {
    state: Mutex<WebRtcAdapterState>,
}

impl Default for WebRtcBrokerAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl WebRtcBrokerAdapter {
    /// Creates a [`WebRtcBrokerAdapter`] using the default SSRF-hardened [`IcePolicy`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_ice_policy(IcePolicy::default())
    }

    /// Creates a [`WebRtcBrokerAdapter`] enforcing an explicit [`IcePolicy`].
    #[must_use]
    pub fn with_ice_policy(ice_policy: IcePolicy) -> Self {
        Self {
            state: Mutex::new(WebRtcAdapterState {
                broker: WebRtcBroker::with_ice_policy(ice_policy),
                peers: BTreeMap::new(),
            }),
        }
    }

    /// Returns the number of currently active brokered peers.
    #[must_use]
    pub fn active_peer_count(&self) -> usize {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.broker.active_peer_count()
    }
}

const fn map_sdp_type(sdp_type: RtcSdpType) -> SdpType {
    match sdp_type {
        RtcSdpType::Offer => SdpType::Offer,
        RtcSdpType::Pranswer => SdpType::Pranswer,
        RtcSdpType::Answer => SdpType::Answer,
        RtcSdpType::Rollback => SdpType::Rollback,
    }
}

const fn map_ice_transport_policy(policy: RtcIceTransportPolicy) -> IceTransportPolicy {
    match policy {
        RtcIceTransportPolicy::All => IceTransportPolicy::All,
        RtcIceTransportPolicy::RelayOnly => IceTransportPolicy::Relay,
    }
}

fn map_webrtc_error(err: &WebRtcError) -> RtcExecutorError {
    let code = match err {
        WebRtcError::UnknownPeer(_) => RtcErrorCode::UnknownPeer,
        WebRtcError::CrossPageAccessDenied { .. } => RtcErrorCode::CrossPageDenied,
        WebRtcError::PeerCapacityExceeded { .. } => RtcErrorCode::PeerLimitExceeded,
        WebRtcError::InvalidIdentifier { .. }
        | WebRtcError::InvalidConfiguration { .. }
        | WebRtcError::InvalidSdp { .. }
        | WebRtcError::InvalidSignalingTransition { .. }
        | WebRtcError::PeerClosed(_)
        | WebRtcError::InvalidIceCandidate { .. }
        | WebRtcError::IcePolicyRejected { .. }
        | WebRtcError::IceCandidateLimitExceeded { .. } => RtcErrorCode::InvalidSignalingState,
        WebRtcError::InvalidDataChannelConfig { .. }
        | WebRtcError::DataChannelCapacityExceeded { .. }
        | WebRtcError::UnknownDataChannel { .. }
        | WebRtcError::DataChannelNotOpen { .. }
        | WebRtcError::MessageTooLarge { .. } => RtcErrorCode::DataChannelRejected,
        WebRtcError::QueueFull(_) => RtcErrorCode::BackendFailed,
    };
    RtcExecutorError::new(code, err.to_string())
}

fn lookup_peer_id(
    peers: &BTreeMap<u64, MappedRtcPeer>,
    page_id: u64,
    ipc_peer_id: u64,
) -> Result<PeerConnectionId, RtcExecutorError> {
    let Some(mapped) = peers.get(&ipc_peer_id) else {
        return Err(RtcExecutorError::new(
            RtcErrorCode::UnknownPeer,
            format!("WebRTC peer {ipc_peer_id} does not exist"),
        ));
    };
    if mapped.page_id != page_id {
        return Err(RtcExecutorError::new(
            RtcErrorCode::CrossPageDenied,
            format!(
                "page {page_id} cannot access WebRTC peer {ipc_peer_id} owned by page {}",
                mapped.page_id
            ),
        ));
    }
    Ok(mapped.broker_peer_id)
}

impl RtcPeerExecutor for WebRtcBrokerAdapter {
    fn create_peer(&self, req: &RtcCreatePeer) -> Result<(), RtcExecutorError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.peers.contains_key(&req.peer_id) {
            return Err(RtcExecutorError::new(
                RtcErrorCode::DuplicatePeer,
                format!("WebRTC peer {} already exists", req.peer_id),
            ));
        }

        let ice_servers = req
            .ice_servers
            .iter()
            .map(|server| IceServerConfig {
                urls: server.urls.clone(),
                username: server.username.clone(),
                credential: server.credential.clone(),
            })
            .collect();
        let config = PeerConnectionConfig {
            ice_servers,
            ice_transport_policy: map_ice_transport_policy(req.ice_transport_policy),
            ..PeerConnectionConfig::default()
        };

        let broker_peer_id = state
            .broker
            .create_peer_connection(req.page_id, config)
            .map_err(|err| map_webrtc_error(&err))?;
        state.peers.insert(
            req.peer_id,
            MappedRtcPeer {
                page_id: req.page_id,
                broker_peer_id,
                channels: BTreeMap::new(),
            },
        );
        Ok(())
    }

    fn close_peer(&self, page_id: u64, peer_id: u64) -> Result<(), RtcExecutorError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let broker_peer_id = lookup_peer_id(&state.peers, page_id, peer_id)?;
        state
            .broker
            .close_peer_connection(page_id, broker_peer_id)
            .map_err(|err| map_webrtc_error(&err))?;
        state.peers.remove(&peer_id);
        Ok(())
    }

    fn on_local_description(&self, req: &RtcSetLocalDescription) -> Result<(), RtcExecutorError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let broker_peer_id = lookup_peer_id(&state.peers, req.page_id, req.peer_id)?;
        state
            .broker
            .set_local_description(
                req.page_id,
                broker_peer_id,
                map_sdp_type(req.sdp_type),
                &req.sdp,
            )
            .map(|_| ())
            .map_err(|err| map_webrtc_error(&err))
    }

    fn on_remote_description(&self, req: &RtcSetRemoteDescription) -> Result<(), RtcExecutorError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let broker_peer_id = lookup_peer_id(&state.peers, req.page_id, req.peer_id)?;
        state
            .broker
            .set_remote_description(
                req.page_id,
                broker_peer_id,
                map_sdp_type(req.sdp_type),
                &req.sdp,
            )
            .map(|_| ())
            .map_err(|err| map_webrtc_error(&err))
    }

    fn on_ice_candidate(&self, req: &RtcAddIceCandidate) -> Result<(), RtcExecutorError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let broker_peer_id = lookup_peer_id(&state.peers, req.page_id, req.peer_id)?;
        if req.candidate.is_empty() {
            state
                .broker
                .complete_ice_gathering(req.page_id, broker_peer_id)
                .map_err(|err| map_webrtc_error(&err))
        } else {
            state
                .broker
                .add_ice_candidate(
                    req.page_id,
                    broker_peer_id,
                    &req.candidate,
                    req.sdp_mid.as_deref(),
                    req.sdp_mline_index,
                )
                .map(|_| ())
                .map_err(|err| map_webrtc_error(&err))
        }
    }

    fn send_data_channel(&self, req: &RtcSendDataChannel) -> Result<(), RtcExecutorError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let WebRtcAdapterState { broker, peers } = &mut *state;
        let Some(mapped) = peers.get_mut(&req.peer_id) else {
            return Err(RtcExecutorError::new(
                RtcErrorCode::UnknownPeer,
                format!("WebRTC peer {} does not exist", req.peer_id),
            ));
        };
        if mapped.page_id != req.page_id {
            return Err(RtcExecutorError::new(
                RtcErrorCode::CrossPageDenied,
                format!(
                    "page {} cannot send on WebRTC peer {} owned by page {}",
                    req.page_id, req.peer_id, mapped.page_id
                ),
            ));
        }

        let broker_channel_id = if let Some(&id) = mapped.channels.get(&req.channel_id) {
            id
        } else {
            let channel_id = broker
                .create_data_channel(
                    req.page_id,
                    mapped.broker_peer_id,
                    DataChannelConfig {
                        label: req.label.clone(),
                        ordered: req.ordered,
                        id: Some(req.channel_id),
                        ..DataChannelConfig::default()
                    },
                )
                .map_err(|err| map_webrtc_error(&err))?;
            broker
                .open_data_channel(req.page_id, mapped.broker_peer_id, channel_id)
                .map_err(|err| map_webrtc_error(&err))?;
            mapped.channels.insert(req.channel_id, channel_id);
            channel_id
        };

        let payload = match &req.payload {
            RtcDataChannelPayload::Text(text) => DataChannelPayload::Text(text.clone()),
            RtcDataChannelPayload::Binary(bytes) => {
                DataChannelPayload::Binary(Bytes::copy_from_slice(bytes))
            }
        };
        broker
            .send_data_channel_message(
                req.page_id,
                mapped.broker_peer_id,
                broker_channel_id,
                payload,
            )
            .map(|_| ())
            .map_err(|err| map_webrtc_error(&err))
    }

    fn revoke_page(&self, page_id: u64) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.peers.retain(|_, peer| peer.page_id != page_id);
        let _ = state.broker.revoke_page(page_id);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use monel_ipc::phase2::{
        Gpu3dDestroyContext, Gpu3dReply, Phase2EngineToHost, Phase2HostToEngine, RtcClosePeer,
        RtcEvent, RtcSignalingState, StorageOriginKey,
    };
    use tempfile::tempdir;

    use super::*;
    use crate::media_broker::VIDEO_IMAGE_ID_BASE;
    use crate::phase2_broker::{Phase2Broker, Phase2BrokerConfig, ZenwaveFallbackSwInterceptor};

    const TEST_TRIANGLE_WGSL: &str = include_str!("shaders/phase2_gpu3d_test_triangle.wgsl");

    fn sample_sdp() -> String {
        [
            "v=0",
            "o=- 4611731400430051336 2 IN IP4 127.0.0.1",
            "s=-",
            "t=0 0",
            "m=application 9 UDP/DTLS/SCTP webrtc-datachannel",
            "c=IN IP4 0.0.0.0",
            "a=mid:0",
            "a=ice-ufrag:monel1",
            "a=ice-pwd:monelpassword1234567890",
            "a=fingerprint:sha-256 AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99",
            "a=sctp-port:5000",
        ]
        .join("\r\n")
    }

    #[test]
    fn gpu3d_image_id_namespace_is_disjoint_from_video() {
        let gpu_id = gpu3d_image_id_for_context(0x2A);
        assert_eq!(gpu_id & GPU3D_IMAGE_ID_BASE, GPU3D_IMAGE_ID_BASE);
        assert_eq!(gpu_id & VIDEO_IMAGE_ID_BASE, 0);
        assert_eq!(gpu_id, GPU3D_IMAGE_ID_BASE | 0x2A);
    }

    #[test]
    fn buffer_usage_mapping_rejects_unsupported_bits() {
        let usage =
            decode_wgpu_buffer_usage(WEBGPU_BUFFER_USAGE_VERTEX | WEBGPU_BUFFER_USAGE_COPY_DST)
                .expect("supported vertex + copy_dst");
        assert!(usage.contains(Gpu3dBufferUsage::VERTEX));
        assert!(usage.contains(Gpu3dBufferUsage::COPY_DST));

        let err = decode_wgpu_buffer_usage(0x0001).expect_err("MAP_READ rejected across IPC");
        assert_eq!(err.code, Gpu3dErrorCode::ExecutionFailed);
    }

    #[test]
    fn gpu3d_adapter_is_lazy_until_first_context() {
        let adapter = Gpu3dBridgeAdapter::new();
        assert!(!adapter.is_initialized());
        adapter.revoke_page(1);
        assert!(!adapter.is_initialized());
    }

    fn establish_webrtc_peer_for_test(broker: &Phase2Broker, peer_id: u64) {
        let origin = StorageOriginKey::from_url_str("https://meet.example.com").expect("origin");
        broker
            .bind_page_origin(1, origin.clone())
            .expect("bind page origin");

        let created = broker.handle_message(&Phase2EngineToHost::RtcCreatePeer(RtcCreatePeer {
            request_id: 1,
            page_id: 1,
            peer_id,
            origin,
            ice_servers: Vec::new(),
            ice_transport_policy: RtcIceTransportPolicy::All,
        }));
        assert!(matches!(
            created,
            Phase2HostToEngine::RtcEvent(RtcEvent::PeerCreated {
                signaling_state: RtcSignalingState::Stable,
                ..
            })
        ));

        let local_offer = broker.handle_message(&Phase2EngineToHost::RtcSetLocalDescription(
            RtcSetLocalDescription {
                request_id: 2,
                page_id: 1,
                peer_id,
                sdp_type: RtcSdpType::Offer,
                sdp: sample_sdp(),
            },
        ));
        assert!(matches!(
            local_offer,
            Phase2HostToEngine::RtcEvent(RtcEvent::SignalingStateChanged {
                state: RtcSignalingState::HaveLocalOffer,
                ..
            })
        ));

        let remote_answer = broker.handle_message(&Phase2EngineToHost::RtcSetRemoteDescription(
            RtcSetRemoteDescription {
                request_id: 3,
                page_id: 1,
                peer_id,
                sdp_type: RtcSdpType::Answer,
                sdp: sample_sdp(),
            },
        ));
        assert!(matches!(
            remote_answer,
            Phase2HostToEngine::RtcEvent(RtcEvent::SignalingStateChanged {
                state: RtcSignalingState::Stable,
                ..
            })
        ));
    }

    #[test]
    fn webrtc_adapter_end_to_end_signaling_ice_datachannel_and_revoke() {
        let dir = tempdir().expect("tempdir");
        let rtc_adapter = Arc::new(WebRtcBrokerAdapter::new());
        let broker = Phase2Broker::with_executors(
            Phase2BrokerConfig::new(dir.path()),
            Arc::new(Gpu3dBridgeAdapter::new()),
            Arc::new(ZenwaveFallbackSwInterceptor),
            rtc_adapter.clone(),
        )
        .expect("create Phase2Broker");

        establish_webrtc_peer_for_test(&broker, 100);
        assert_eq!(rtc_adapter.active_peer_count(), 1);

        // SSRF policy rejects loopback IP candidate cleanly.
        let blocked_ice = broker.handle_message(&Phase2EngineToHost::RtcAddIceCandidate(
            RtcAddIceCandidate {
                request_id: 4,
                page_id: 1,
                peer_id: 100,
                candidate: "candidate:1 1 udp 2122260223 127.0.0.1 54321 typ host".to_owned(),
                sdp_mid: Some("0".to_owned()),
                sdp_mline_index: Some(0),
            },
        ));
        assert!(matches!(
            blocked_ice,
            Phase2HostToEngine::RtcEvent(RtcEvent::Error {
                code: RtcErrorCode::InvalidSignalingState,
                ..
            })
        ));

        for (req_id, candidate, expect_eoc) in [
            (
                5,
                "candidate:842163049 1 udp 1677729535 198.51.101.42 54321 typ srflx raddr 198.51.101.42 rport 54321",
                false,
            ),
            (6, "", true),
        ] {
            let reply = broker.handle_message(&Phase2EngineToHost::RtcAddIceCandidate(
                RtcAddIceCandidate {
                    request_id: req_id,
                    page_id: 1,
                    peer_id: 100,
                    candidate: candidate.to_owned(),
                    sdp_mid: (!expect_eoc).then(|| "0".to_owned()),
                    sdp_mline_index: (!expect_eoc).then_some(0),
                },
            ));
            assert!(matches!(
                reply,
                Phase2HostToEngine::RtcEvent(RtcEvent::IceCandidateAccepted {
                    end_of_candidates,
                    ..
                }) if end_of_candidates == expect_eoc
            ));
        }

        for (req_id, payload, expected_bytes) in [
            (7, RtcDataChannelPayload::Text("hello".to_owned()), 5),
            (8, RtcDataChannelPayload::Binary(vec![1, 2, 3, 4]), 4),
        ] {
            let sent = broker.handle_message(&Phase2EngineToHost::RtcSendDataChannel(
                RtcSendDataChannel {
                    request_id: req_id,
                    page_id: 1,
                    peer_id: 100,
                    channel_id: 1,
                    label: "chat".to_owned(),
                    ordered: true,
                    payload,
                },
            ));
            assert!(matches!(
                sent,
                Phase2HostToEngine::RtcEvent(RtcEvent::DataChannelSent {
                    channel_id: 1,
                    bytes,
                    ..
                }) if bytes == expected_bytes
            ));
        }

        // Revoking page cleans up all active peers in WebRtcBroker.
        let report = broker.revoke_page(1);
        assert_eq!(report.revoked_rtc_peers, vec![100]);
        assert_eq!(rtc_adapter.active_peer_count(), 0);

        let closed = broker.handle_message(&Phase2EngineToHost::RtcClosePeer(RtcClosePeer {
            request_id: 9,
            page_id: 1,
            peer_id: 100,
        }));
        assert!(matches!(
            closed,
            Phase2HostToEngine::RtcEvent(RtcEvent::Error {
                code: RtcErrorCode::UnknownPeer,
                ..
            })
        ));
    }

    #[test]
    fn gpu3d_adapter_renders_and_presents_on_real_gpu() {
        let dir = tempdir().expect("tempdir");
        let gpu_adapter = Arc::new(Gpu3dBridgeAdapter::new());
        let broker = Phase2Broker::with_executors(
            Phase2BrokerConfig::new(dir.path()),
            gpu_adapter.clone(),
            Arc::new(ZenwaveFallbackSwInterceptor),
            Arc::new(WebRtcBrokerAdapter::new()),
        )
        .expect("create Phase2Broker");
        assert!(!gpu_adapter.is_initialized());

        let created = broker.handle_message(&Phase2EngineToHost::Gpu3dCreateContext(
            Gpu3dCreateContext {
                request_id: 1,
                page_id: 1,
                context_id: 7,
                api: Gpu3dApiKind::WebGpu,
                width: 16,
                height: 16,
                alpha: true,
                depth: false,
                stencil: false,
                antialias: false,
            },
        ));
        assert!(matches!(
            created,
            Phase2HostToEngine::Gpu3dReply(Gpu3dReply::ContextCreated { context_id: 7, .. })
        ));
        assert!(gpu_adapter.is_initialized());

        let submitted = broker.handle_message(&Phase2EngineToHost::Gpu3dSubmitCommands(
            Gpu3dSubmitCommands {
                request_id: 2,
                page_id: 1,
                context_id: 7,
                submission_id: 1,
                commands: vec![
                    Gpu3dCommand::CreateShaderModule {
                        shader_id: 1,
                        wgsl_source: TEST_TRIANGLE_WGSL.to_owned(),
                        label: "green-tri".to_owned(),
                    },
                    Gpu3dCommand::CreateRenderPipeline {
                        pipeline_id: 2,
                        vertex_shader_id: 1,
                        fragment_shader_id: 1,
                        vertex_entry: "vs_main".to_owned(),
                        fragment_entry: "fs_main".to_owned(),
                    },
                    Gpu3dCommand::RenderPass {
                        pipeline_id: 2,
                        clear_rgba: [0.0, 0.0, 0.0, 1.0],
                        vertex_buffer_id: None,
                        vertex_count: 3,
                        instance_count: 1,
                    },
                ],
            },
        ));
        assert!(matches!(
            submitted,
            Phase2HostToEngine::Gpu3dReply(Gpu3dReply::CommandsSubmitted {
                executed_commands: 3,
                ..
            })
        ));

        let presented =
            broker.handle_message(&Phase2EngineToHost::Gpu3dPresentFrame(Gpu3dPresentFrame {
                request_id: 3,
                page_id: 1,
                context_id: 7,
                frame_generation: 1,
                target_image_id: gpu3d_image_id_for_context(7),
            }));
        let Phase2HostToEngine::Gpu3dReply(Gpu3dReply::FramePresented {
            width,
            height,
            rgba8,
            ..
        }) = presented
        else {
            panic!("expected FramePresented, got {presented:?}");
        };
        assert_eq!((width, height, rgba8.len()), (16, 16, 16 * 16 * 4));
        assert_eq!(&rgba8[0..4], &[0, 255, 0, 255]);

        let destroyed = broker.handle_message(&Phase2EngineToHost::Gpu3dDestroyContext(
            Gpu3dDestroyContext {
                request_id: 4,
                page_id: 1,
                context_id: 7,
            },
        ));
        assert!(matches!(
            destroyed,
            Phase2HostToEngine::Gpu3dReply(Gpu3dReply::ContextDestroyed { context_id: 7, .. })
        ));
    }
}
