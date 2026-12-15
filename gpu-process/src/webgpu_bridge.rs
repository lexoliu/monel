//! Bounded, crash-safe `WebGL2` / `WebGPU` execution bridge running in Process 1
//! (`monel-gpu-process`) on Monel's shared `wgpu::Device` + `wgpu::Queue`.
//!
//! All contexts and GPU resources are strictly page-scoped (`Gpu3dPageId`),
//! addressed only by opaque non-zero numeric handles, and validated against
//! explicit dimension, memory, shader, and command-batch bounds before touching
//! `wgpu`. No raw pointers, native handles, or FFI symbols cross this boundary.

use std::collections::HashMap;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};
use std::ops::Range;
use std::sync::mpsc;

use cherenkov_gpu::interop::{FrameColor, RgbAlpha, SharedDevice};
use thiserror::Error;
use tracing::{debug, warn};

use crate::graphics3d::{ColorFormat3D, FrameColor3D};
use crate::renderer::{PageTexture, RenderSize, readback_rgba8};

/// Default maximum offscreen surface dimension (width or height in pixels).
pub const DEFAULT_MAX_DIMENSION: u32 = 4096;
/// Default maximum size of a single GPU buffer allocation (64 MiB).
pub const DEFAULT_MAX_BUFFER_BYTES: u64 = 64 * 1024 * 1024;
/// Default maximum aggregate GPU buffer bytes per context (256 MiB).
pub const DEFAULT_MAX_CONTEXT_BUFFER_BYTES: u64 = 256 * 1024 * 1024;
/// Default maximum WGSL shader source size in bytes (256 KiB).
pub const DEFAULT_MAX_SHADER_SOURCE_BYTES: usize = 256 * 1024;
/// Default maximum number of live 3D contexts across all pages.
pub const DEFAULT_MAX_CONTEXTS_TOTAL: usize = 64;
/// Default maximum number of live 3D contexts owned by a single page.
pub const DEFAULT_MAX_CONTEXTS_PER_PAGE: usize = 16;
/// Default maximum number of buffers per context.
pub const DEFAULT_MAX_BUFFERS_PER_CONTEXT: usize = 256;
/// Default maximum number of shader modules per context.
pub const DEFAULT_MAX_SHADERS_PER_CONTEXT: usize = 128;
/// Default maximum number of render or compute pipelines per context.
pub const DEFAULT_MAX_PIPELINES_PER_CONTEXT: usize = 128;
/// Default maximum number of bind groups per context.
pub const DEFAULT_MAX_BIND_GROUPS_PER_CONTEXT: usize = 128;
/// Default maximum number of commands allowed in a single submission batch.
pub const DEFAULT_MAX_COMMANDS_PER_BATCH: usize = 1024;
/// Default maximum vertex/index count per draw call.
pub const DEFAULT_MAX_DRAW_COUNT: u32 = 16_777_216;
/// Default maximum instance count per draw call.
pub const DEFAULT_MAX_INSTANCE_COUNT: u32 = 65_536;
/// Default maximum workgroups dispatched along any single axis.
pub const DEFAULT_MAX_WORKGROUPS_PER_DIM: u32 = 65_535;
/// Maximum byte length of optional debug labels.
pub const MAX_LABEL_BYTES: usize = 256;

macro_rules! define_nonzero_id {
    ($(#[$meta:meta])* $name:ident, $prefix:literal) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(NonZeroU64);

        impl $name {
            /// Wraps a non-zero raw identifier.
            #[must_use]
            pub const fn new(raw: NonZeroU64) -> Self {
                Self(raw)
            }

            /// Creates an identifier from a raw `u64`, returning `None` for zero.
            #[must_use]
            pub const fn from_u64(raw: u64) -> Option<Self> {
                match NonZeroU64::new(raw) {
                    Some(id) => Some(Self(id)),
                    None => None,
                }
            }

            /// Returns the raw non-zero numeric identifier.
            #[must_use]
            pub const fn get(self) -> u64 {
                self.0.get()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}:{}", $prefix, self.0)
            }
        }
    };
}

define_nonzero_id!(
    /// Page ownership identifier isolating 3D contexts per `WebContent` page.
    Gpu3dPageId,
    "gpu3d-page"
);
define_nonzero_id!(
    /// Opaque handle for an offscreen `WebGL2` or `WebGPU` context.
    Gpu3dContextId,
    "gpu3d-ctx"
);
define_nonzero_id!(
    /// Opaque handle for a context-owned GPU buffer.
    Gpu3dBufferId,
    "gpu3d-buf"
);
define_nonzero_id!(
    /// Opaque handle for a validated WGSL shader module.
    Gpu3dShaderId,
    "gpu3d-shader"
);
define_nonzero_id!(
    /// Opaque handle for a compiled render pipeline.
    Gpu3dRenderPipelineId,
    "gpu3d-rpipe"
);
define_nonzero_id!(
    /// Opaque handle for a compiled compute pipeline.
    Gpu3dComputePipelineId,
    "gpu3d-cpipe"
);
define_nonzero_id!(
    /// Opaque handle for a bound resource group.
    Gpu3dBindGroupId,
    "gpu3d-bg"
);

/// Resource and submission bounds enforced by [`Gpu3dBridge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gpu3dLimits {
    /// Maximum offscreen render target width and height in pixels.
    pub max_dimension: u32,
    /// Maximum single GPU buffer allocation size in bytes.
    pub max_buffer_bytes: u64,
    /// Maximum total GPU buffer memory per context in bytes.
    pub max_context_buffer_bytes: u64,
    /// Maximum WGSL source length in bytes.
    pub max_shader_source_bytes: usize,
    /// Maximum total active contexts across all pages.
    pub max_contexts_total: usize,
    /// Maximum active contexts owned by a single page.
    pub max_contexts_per_page: usize,
    /// Maximum live buffers per context.
    pub max_buffers_per_context: usize,
    /// Maximum live shader modules per context.
    pub max_shaders_per_context: usize,
    /// Maximum live render pipelines and compute pipelines (each) per context.
    pub max_pipelines_per_context: usize,
    /// Maximum live bind groups per context.
    pub max_bind_groups_per_context: usize,
    /// Maximum commands (or pass operations) accepted in a single submission batch.
    pub max_commands_per_batch: usize,
    /// Maximum vertices or indices in a single draw call.
    pub max_draw_count: u32,
    /// Maximum instances in a single draw call.
    pub max_instance_count: u32,
    /// Maximum compute workgroups dispatched per dimension.
    pub max_workgroups_per_dim: u32,
}

impl Default for Gpu3dLimits {
    fn default() -> Self {
        Self {
            max_dimension: DEFAULT_MAX_DIMENSION,
            max_buffer_bytes: DEFAULT_MAX_BUFFER_BYTES,
            max_context_buffer_bytes: DEFAULT_MAX_CONTEXT_BUFFER_BYTES,
            max_shader_source_bytes: DEFAULT_MAX_SHADER_SOURCE_BYTES,
            max_contexts_total: DEFAULT_MAX_CONTEXTS_TOTAL,
            max_contexts_per_page: DEFAULT_MAX_CONTEXTS_PER_PAGE,
            max_buffers_per_context: DEFAULT_MAX_BUFFERS_PER_CONTEXT,
            max_shaders_per_context: DEFAULT_MAX_SHADERS_PER_CONTEXT,
            max_pipelines_per_context: DEFAULT_MAX_PIPELINES_PER_CONTEXT,
            max_bind_groups_per_context: DEFAULT_MAX_BIND_GROUPS_PER_CONTEXT,
            max_commands_per_batch: DEFAULT_MAX_COMMANDS_PER_BATCH,
            max_draw_count: DEFAULT_MAX_DRAW_COUNT,
            max_instance_count: DEFAULT_MAX_INSTANCE_COUNT,
            max_workgroups_per_dim: DEFAULT_MAX_WORKGROUPS_PER_DIM,
        }
    }
}

impl Gpu3dLimits {
    /// Clamps limits so they never exceed the underlying `wgpu::Device` limits.
    #[must_use]
    pub fn clamped_to_device(mut self, device_limits: &wgpu::Limits) -> Self {
        self.max_dimension = self
            .max_dimension
            .min(device_limits.max_texture_dimension_2d);
        self.max_buffer_bytes = self.max_buffer_bytes.min(device_limits.max_buffer_size);
        self.max_workgroups_per_dim = self
            .max_workgroups_per_dim
            .min(device_limits.max_compute_workgroups_per_dimension);
        self
    }
}

/// 3D graphics API flavor requested by a page context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gpu3dApiKind {
    /// `WebGL2` context executed via offscreen `wgpu` rendering.
    WebGl2,
    /// `WebGPU` context supporting both render and compute pipelines.
    WebGpu,
}

/// Configuration descriptor for creating an offscreen 3D context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gpu3dContextDescriptor {
    /// API flavor (`WebGl2` or `WebGpu`).
    pub api: Gpu3dApiKind,
    /// Offscreen color target width in physical pixels.
    pub width: u32,
    /// Offscreen color target height in physical pixels.
    pub height: u32,
    /// Color attachment format compatible with Cherenkov external composition.
    pub format: ColorFormat3D,
    /// Alpha convention reported on Cherenkov handoff.
    pub alpha: RgbAlpha,
    /// Optional debug label (bounded by [`MAX_LABEL_BYTES`]).
    pub label: Option<String>,
}

impl Gpu3dContextDescriptor {
    /// Creates an RGBA8 premultiplied `WebGPU` offscreen context descriptor.
    #[must_use]
    pub fn webgpu_rgba8(width: u32, height: u32) -> Self {
        Self {
            api: Gpu3dApiKind::WebGpu,
            width,
            height,
            format: ColorFormat3D::Rgba8Unorm,
            alpha: RgbAlpha::Premultiplied,
            label: None,
        }
    }

    /// Creates an RGBA8 premultiplied `WebGL2` offscreen context descriptor.
    #[must_use]
    pub fn webgl2_rgba8(width: u32, height: u32) -> Self {
        Self {
            api: Gpu3dApiKind::WebGl2,
            width,
            height,
            format: ColorFormat3D::Rgba8Unorm,
            alpha: RgbAlpha::Premultiplied,
            label: None,
        }
    }
}

/// Typed GPU buffer usage flags allowed across the process boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Gpu3dBufferUsage(u32);

impl Gpu3dBufferUsage {
    /// Buffer can be bound as a vertex buffer.
    pub const VERTEX: Self = Self(1 << 0);
    /// Buffer can be bound as an index buffer.
    pub const INDEX: Self = Self(1 << 1);
    /// Buffer can be bound as a uniform buffer.
    pub const UNIFORM: Self = Self(1 << 2);
    /// Buffer can be bound as a storage buffer.
    pub const STORAGE: Self = Self(1 << 3);
    /// Buffer can be used as a copy source (including readback).
    pub const COPY_SRC: Self = Self(1 << 4);
    /// Buffer can be used as a copy/write destination.
    pub const COPY_DST: Self = Self(1 << 5);

    /// Combines two usage flag sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` when all flags in `other` are set.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when no usage bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Converts validated usage flags into `wgpu::BufferUsages`.
    #[must_use]
    pub const fn to_wgpu(self) -> wgpu::BufferUsages {
        let mut out = wgpu::BufferUsages::empty();
        if self.contains(Self::VERTEX) {
            out = out.union(wgpu::BufferUsages::VERTEX);
        }
        if self.contains(Self::INDEX) {
            out = out.union(wgpu::BufferUsages::INDEX);
        }
        if self.contains(Self::UNIFORM) {
            out = out.union(wgpu::BufferUsages::UNIFORM);
        }
        if self.contains(Self::STORAGE) {
            out = out.union(wgpu::BufferUsages::STORAGE);
        }
        if self.contains(Self::COPY_SRC) {
            out = out.union(wgpu::BufferUsages::COPY_SRC);
        }
        if self.contains(Self::COPY_DST) {
            out = out.union(wgpu::BufferUsages::COPY_DST);
        }
        out
    }
}

/// Descriptor for creating a bounded context-owned GPU buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferCreateDesc {
    /// Buffer size in bytes (must be non-zero, 4-byte aligned, and within limits).
    pub size: u64,
    /// Allowed GPU usage flags.
    pub usage: Gpu3dBufferUsage,
    /// Optional debug label.
    pub label: Option<String>,
}

/// Descriptor for validating and compiling a WGSL shader module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderModuleDesc {
    /// WGSL source code (UTF-8, non-empty, bounded).
    pub wgsl_source: String,
    /// Optional debug label.
    pub label: Option<String>,
}

/// Vertex attribute formats supported by [`Gpu3dBridge`] render pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexFormatDesc {
    /// Two 32-bit floats (`vec2<f32>`).
    Float32x2,
    /// Three 32-bit floats (`vec3<f32>`).
    Float32x3,
    /// Four 32-bit floats (`vec4<f32>`).
    Float32x4,
    /// Four normalized unsigned 8-bit integers (`vec4<f32>`).
    Unorm8x4,
    /// Single 32-bit unsigned integer (`u32`).
    Uint32,
}

impl VertexFormatDesc {
    const fn to_wgpu(self) -> wgpu::VertexFormat {
        match self {
            Self::Float32x2 => wgpu::VertexFormat::Float32x2,
            Self::Float32x3 => wgpu::VertexFormat::Float32x3,
            Self::Float32x4 => wgpu::VertexFormat::Float32x4,
            Self::Unorm8x4 => wgpu::VertexFormat::Unorm8x4,
            Self::Uint32 => wgpu::VertexFormat::Uint32,
        }
    }
}

/// Vertex stepping mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum VertexStepModeDesc {
    /// Advance per vertex.
    #[default]
    Vertex,
    /// Advance per instance.
    Instance,
}

impl VertexStepModeDesc {
    const fn to_wgpu(self) -> wgpu::VertexStepMode {
        match self {
            Self::Vertex => wgpu::VertexStepMode::Vertex,
            Self::Instance => wgpu::VertexStepMode::Instance,
        }
    }
}

/// Single vertex attribute within a [`VertexBufferLayoutDesc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAttributeDesc {
    /// Attribute format.
    pub format: VertexFormatDesc,
    /// Byte offset inside the vertex stride.
    pub offset: u64,
    /// WGSL `@location(N)` index.
    pub shader_location: u32,
}

/// Vertex buffer layout description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VertexBufferLayoutDesc {
    /// Stride between consecutive elements in bytes.
    pub array_stride: u64,
    /// Per-vertex or per-instance stepping.
    pub step_mode: VertexStepModeDesc,
    /// Attribute bindings inside this buffer.
    pub attributes: Vec<VertexAttributeDesc>,
}

/// Primitive assembly topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PrimitiveTopologyDesc {
    /// Individual points.
    PointList,
    /// Independent line segments.
    LineList,
    /// Connected line strip.
    LineStrip,
    /// Independent triangles.
    #[default]
    TriangleList,
    /// Connected triangle strip.
    TriangleStrip,
}

impl PrimitiveTopologyDesc {
    const fn to_wgpu(self) -> wgpu::PrimitiveTopology {
        match self {
            Self::PointList => wgpu::PrimitiveTopology::PointList,
            Self::LineList => wgpu::PrimitiveTopology::LineList,
            Self::LineStrip => wgpu::PrimitiveTopology::LineStrip,
            Self::TriangleList => wgpu::PrimitiveTopology::TriangleList,
            Self::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
        }
    }
}

/// Color blending preset for render pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum BlendModeDesc {
    /// Replace destination pixels directly.
    #[default]
    Replace,
    /// Standard straight-alpha blending (`src.a`, `1 - src.a`).
    AlphaBlending,
    /// Premultiplied-alpha blending (`1`, `1 - src.a`).
    PremultipliedAlphaBlending,
}

impl BlendModeDesc {
    const fn to_wgpu(self) -> wgpu::BlendState {
        match self {
            Self::Replace => wgpu::BlendState::REPLACE,
            Self::AlphaBlending => wgpu::BlendState::ALPHA_BLENDING,
            Self::PremultipliedAlphaBlending => wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        }
    }
}

/// Descriptor for creating a render pipeline on a context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderPipelineDesc {
    /// Vertex shader module handle.
    pub vertex_shader: Gpu3dShaderId,
    /// Vertex stage entry-point function name.
    pub vertex_entry_point: String,
    /// Vertex buffer layouts expected by the vertex shader.
    pub vertex_buffers: Vec<VertexBufferLayoutDesc>,
    /// Fragment shader module handle.
    pub fragment_shader: Gpu3dShaderId,
    /// Fragment stage entry-point function name.
    pub fragment_entry_point: String,
    /// Primitive topology.
    pub topology: PrimitiveTopologyDesc,
    /// Color blend mode.
    pub blend: BlendModeDesc,
    /// Optional debug label.
    pub label: Option<String>,
}

/// Descriptor for creating a compute pipeline on a context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputePipelineDesc {
    /// Compute shader module handle.
    pub shader: Gpu3dShaderId,
    /// Compute stage entry-point function name.
    pub entry_point: String,
    /// Optional debug label.
    pub label: Option<String>,
}

/// Pipeline reference whose auto-generated bind-group layout is queried.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindGroupLayoutTarget {
    /// Use `get_bind_group_layout(group_index)` from a render pipeline.
    RenderPipeline {
        /// Target render pipeline handle.
        pipeline: Gpu3dRenderPipelineId,
        /// `@group(N)` index.
        group_index: u32,
    },
    /// Use `get_bind_group_layout(group_index)` from a compute pipeline.
    ComputePipeline {
        /// Target compute pipeline handle.
        pipeline: Gpu3dComputePipelineId,
        /// `@group(N)` index.
        group_index: u32,
    },
}

/// Single buffer binding entry within a [`BindGroupDesc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferBindEntry {
    /// WGSL `@binding(N)` slot.
    pub binding: u32,
    /// Buffer handle owned by the same context.
    pub buffer: Gpu3dBufferId,
    /// Byte offset inside the buffer.
    pub offset: u64,
    /// Optional byte length (`None` binds through the end of the buffer).
    pub size: Option<u64>,
}

/// Descriptor for creating a context-owned bind group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindGroupDesc {
    /// Target pipeline and bind group index.
    pub layout: BindGroupLayoutTarget,
    /// Buffer bindings for the group.
    pub entries: Vec<BufferBindEntry>,
    /// Optional debug label.
    pub label: Option<String>,
}

/// Index buffer element format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexFormatDesc {
    /// 16-bit unsigned indices.
    Uint16,
    /// 32-bit unsigned indices.
    Uint32,
}

impl IndexFormatDesc {
    const fn to_wgpu(self) -> wgpu::IndexFormat {
        match self {
            Self::Uint16 => wgpu::IndexFormat::Uint16,
            Self::Uint32 => wgpu::IndexFormat::Uint32,
        }
    }
}

/// Single command inside a [`RenderPassDesc`].
#[derive(Clone, Debug, PartialEq)]
pub enum RenderPassOp {
    /// Binds a compiled render pipeline.
    SetPipeline(Gpu3dRenderPipelineId),
    /// Binds a bind group at `slot`.
    SetBindGroup {
        /// Bind group index.
        slot: u32,
        /// Bind group handle.
        bind_group: Gpu3dBindGroupId,
    },
    /// Binds a vertex buffer slice at `slot`.
    SetVertexBuffer {
        /// Vertex buffer slot index.
        slot: u32,
        /// Vertex buffer handle.
        buffer: Gpu3dBufferId,
        /// Byte offset inside `buffer`.
        offset: u64,
        /// Optional byte size (`None` uses the remainder of the buffer).
        size: Option<u64>,
    },
    /// Binds an index buffer slice.
    SetIndexBuffer {
        /// Index buffer handle.
        buffer: Gpu3dBufferId,
        /// Index element format.
        format: IndexFormatDesc,
        /// Byte offset inside `buffer`.
        offset: u64,
        /// Optional byte size (`None` uses the remainder of the buffer).
        size: Option<u64>,
    },
    /// Sets the viewport rectangle.
    SetViewport {
        /// Left coordinate in pixels.
        x: f32,
        /// Top coordinate in pixels.
        y: f32,
        /// Width in pixels.
        width: f32,
        /// Height in pixels.
        height: f32,
        /// Minimum depth in `0.0..=1.0`.
        min_depth: f32,
        /// Maximum depth in `0.0..=1.0`.
        max_depth: f32,
    },
    /// Sets the scissor clipping rectangle.
    SetScissorRect {
        /// Left pixel coordinate.
        x: u32,
        /// Top pixel coordinate.
        y: u32,
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
    /// Issues a non-indexed draw call.
    Draw {
        /// Vertex range.
        vertices: Range<u32>,
        /// Instance range.
        instances: Range<u32>,
    },
    /// Issues an indexed draw call.
    DrawIndexed {
        /// Index range.
        indices: Range<u32>,
        /// Base vertex offset added to each index.
        base_vertex: i32,
        /// Instance range.
        instances: Range<u32>,
    },
}

/// Offscreen render pass targeting the context's color attachment.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderPassDesc {
    /// Optional RGBA clear color (`None` preserves existing attachment contents).
    pub clear_color: Option<[f64; 4]>,
    /// Ordered render pass commands.
    pub ops: Vec<RenderPassOp>,
}

/// Single command inside a [`ComputePassDesc`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComputePassOp {
    /// Binds a compiled compute pipeline.
    SetPipeline(Gpu3dComputePipelineId),
    /// Binds a bind group at `slot`.
    SetBindGroup {
        /// Bind group index.
        slot: u32,
        /// Bind group handle.
        bind_group: Gpu3dBindGroupId,
    },
    /// Dispatches compute workgroups `(x, y, z)`.
    DispatchWorkgroups {
        /// Workgroup count along X.
        x: u32,
        /// Workgroup count along Y.
        y: u32,
        /// Workgroup count along Z.
        z: u32,
    },
}

/// Offscreen compute pass executed on the shared `wgpu::Device`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputePassDesc {
    /// Ordered compute pass commands.
    pub ops: Vec<ComputePassOp>,
}

/// Top-level command accepted by [`Gpu3dBridge::submit_commands`].
#[derive(Clone, Debug, PartialEq)]
pub enum Gpu3dCommand {
    /// Executes an offscreen render pass targeting the context's color surface.
    RenderPass(RenderPassDesc),
    /// Executes an offscreen compute pass.
    ComputePass(ComputePassDesc),
    /// Copies bytes between two buffers owned by the same context.
    CopyBufferToBuffer {
        /// Source buffer (`COPY_SRC` required).
        source: Gpu3dBufferId,
        /// 4-byte-aligned byte offset in `source`.
        source_offset: u64,
        /// Destination buffer (`COPY_DST` required).
        destination: Gpu3dBufferId,
        /// 4-byte-aligned byte offset in `destination`.
        destination_offset: u64,
        /// 4-byte-aligned copy byte length.
        size: u64,
    },
}

/// Tightly packed RGBA8 frame read back from an offscreen 3D context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgba8Frame {
    /// Width in physical pixels.
    pub width: u32,
    /// Height in physical pixels.
    pub height: u32,
    /// Monotonically incremented render generation for this context.
    pub generation: u64,
    /// Tightly packed `width * height * 4` RGBA8 bytes.
    pub pixels: Vec<u8>,
}

/// Zero-copy Cherenkov image handoff backed by the shared `wgpu::Device`.
#[derive(Clone)]
pub struct CherenkovGpu3dHandoff {
    /// Owning page identifier.
    pub page_id: Gpu3dPageId,
    /// Source 3D context identifier.
    pub context_id: Gpu3dContextId,
    /// Monotonic frame generation counter.
    pub generation: u64,
    /// Shared-device GPU texture ready for Cherenkov composition.
    pub texture: PageTexture,
    /// Color attachment format.
    pub color_format: ColorFormat3D,
    /// Alpha convention.
    pub alpha: RgbAlpha,
    /// Color-space metadata for Cherenkov.
    pub color: FrameColor,
}

impl fmt::Debug for CherenkovGpu3dHandoff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CherenkovGpu3dHandoff")
            .field("page_id", &self.page_id)
            .field("context_id", &self.context_id)
            .field("generation", &self.generation)
            .field("size", &self.texture.size())
            .field("color_format", &self.color_format)
            .field("alpha", &self.alpha)
            .finish_non_exhaustive()
    }
}

/// Summary returned when revoking all 3D contexts for a crashed or closed page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RevokePageReport {
    /// Number of contexts destroyed.
    pub contexts_revoked: usize,
    /// Number of GPU buffers released.
    pub buffers_released: usize,
    /// Number of shader modules released.
    pub shaders_released: usize,
    /// Number of render and compute pipelines released.
    pub pipelines_released: usize,
    /// Number of bind groups released.
    pub bind_groups_released: usize,
}

/// Diagnostics returned by [`Gpu3dBridge`] for every invalid or unsupported
/// request.
#[derive(Debug, Error)]
pub enum Gpu3dError {
    /// Requested context dimensions are zero or exceed the configured cap.
    #[error(
        "invalid 3D context dimensions {width}x{height} (must be 1..={max_dimension} on each axis)"
    )]
    InvalidDimensions {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
        /// Maximum permitted dimension.
        max_dimension: u32,
    },
    /// Context quota (global or per-page) reached.
    #[error("3D context limit exceeded (limit: {limit})")]
    ContextLimitExceeded {
        /// Enforced maximum.
        limit: usize,
    },
    /// Context resource quota reached.
    #[error("3D context {kind} resource limit exceeded (limit: {limit})")]
    ResourceLimitExceeded {
        /// Resource category.
        kind: &'static str,
        /// Enforced maximum.
        limit: usize,
    },
    /// Referenced context does not exist or was already destroyed/revoked.
    #[error("unknown 3D context {0}")]
    UnknownContext(Gpu3dContextId),
    /// Page attempted to access a context owned by another page.
    #[error(
        "cross-page access denied for {context_id}: requester {requester_page} does not own context (owner {owner_page})"
    )]
    CrossPageAccess {
        /// Context identifier.
        context_id: Gpu3dContextId,
        /// Requesting page.
        requester_page: Gpu3dPageId,
        /// Actual owner page.
        owner_page: Gpu3dPageId,
    },
    /// Referenced buffer handle does not exist in this context.
    #[error("unknown GPU buffer {0}")]
    UnknownBuffer(Gpu3dBufferId),
    /// Referenced shader module handle does not exist in this context.
    #[error("unknown WGSL shader module {0}")]
    UnknownShader(Gpu3dShaderId),
    /// Referenced render pipeline handle does not exist in this context.
    #[error("unknown render pipeline {0}")]
    UnknownRenderPipeline(Gpu3dRenderPipelineId),
    /// Referenced compute pipeline handle does not exist in this context.
    #[error("unknown compute pipeline {0}")]
    UnknownComputePipeline(Gpu3dComputePipelineId),
    /// Referenced bind group handle does not exist in this context.
    #[error("unknown bind group {0}")]
    UnknownBindGroup(Gpu3dBindGroupId),
    /// Buffer size is zero or exceeds single-buffer / per-context memory caps.
    #[error("invalid GPU buffer size {requested} bytes (max {max_bytes} bytes)")]
    InvalidBufferSize {
        /// Requested byte count.
        requested: u64,
        /// Maximum permitted byte count.
        max_bytes: u64,
    },
    /// Buffer usage bitmask is empty or missing a required usage flag.
    #[error("invalid GPU buffer usage: {0}")]
    InvalidBufferUsage(&'static str),
    /// Buffer read/write/copy offset or length is unaligned for `wgpu`.
    #[error("unaligned GPU buffer access: {0}")]
    UnalignedBufferAccess(&'static str),
    /// Buffer read/write/copy range extends past buffer end.
    #[error("GPU buffer access out of bounds: offset {offset} + len {len} > size {buffer_size}")]
    BufferOutOfBounds {
        /// Byte offset.
        offset: u64,
        /// Byte length.
        len: u64,
        /// Actual buffer size.
        buffer_size: u64,
    },
    /// Debug label exceeded [`MAX_LABEL_BYTES`].
    #[error("debug label length {len} exceeds maximum {max} bytes")]
    LabelTooLong {
        /// Provided label byte length.
        len: usize,
        /// Maximum allowed length.
        max: usize,
    },
    /// WGSL shader source is empty, contains NUL bytes, exceeds limits, or
    /// failed `wgpu` validation.
    #[error("invalid WGSL shader module: {0}")]
    InvalidShader(String),
    /// Pipeline creation failed `wgpu` validation or input checks.
    #[error("invalid pipeline configuration: {0}")]
    InvalidPipeline(String),
    /// Bind group creation failed `wgpu` validation or input checks.
    #[error("invalid bind group configuration: {0}")]
    InvalidBindGroup(String),
    /// Command submission exceeded the maximum command count per batch.
    #[error("command batch count {count} exceeds maximum {max}")]
    CommandBatchTooLarge {
        /// Submitted command/op count.
        count: usize,
        /// Maximum permitted count.
        max: usize,
    },
    /// Command parameters violated bounds (draw count, workgroups, viewport, etc.).
    #[error("invalid GPU command: {0}")]
    InvalidCommand(String),
    /// Compute command submitted to a `WebGL2` context that only supports rendering.
    #[error("compute passes are unsupported on WebGL2 context {0}")]
    ComputeUnsupportedOnWebGl2(Gpu3dContextId),
    /// RGBA8 readback was requested on a non-RGBA8 surface format.
    #[error("RGBA8 readback requires Rgba8Unorm context, found {0:?}")]
    UnsupportedReadbackFormat(ColorFormat3D),
    /// `wgpu` reported a GPU validation error during execution.
    #[error("wgpu validation error: {0}")]
    GpuValidation(String),
    /// GPU readback or device polling failed.
    #[error("GPU readback failed: {0}")]
    ReadbackFailed(String),
    /// Standalone adapter/device initialization failed.
    #[error("failed to initialize wgpu device for Gpu3dBridge: {0}")]
    DeviceInitFailed(String),
}

struct ManagedBuffer {
    buffer: wgpu::Buffer,
    size: u64,
    usage: Gpu3dBufferUsage,
}

struct Gpu3dContext {
    owner_page: Gpu3dPageId,
    api: Gpu3dApiKind,
    format: ColorFormat3D,
    alpha: RgbAlpha,
    color_target: PageTexture,
    generation: u64,
    total_buffer_bytes: u64,
    buffers: HashMap<Gpu3dBufferId, ManagedBuffer>,
    shaders: HashMap<Gpu3dShaderId, wgpu::ShaderModule>,
    render_pipelines: HashMap<Gpu3dRenderPipelineId, wgpu::RenderPipeline>,
    compute_pipelines: HashMap<Gpu3dComputePipelineId, wgpu::ComputePipeline>,
    bind_groups: HashMap<Gpu3dBindGroupId, wgpu::BindGroup>,
}

/// Process-1 bounded, page-isolated `WebGL2` / `WebGPU` execution bridge backed
/// by `wgpu::Device` and `wgpu::Queue`.
pub struct Gpu3dBridge {
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: Gpu3dLimits,
    next_id: u64,
    contexts: HashMap<Gpu3dContextId, Gpu3dContext>,
}

impl fmt::Debug for Gpu3dBridge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gpu3dBridge")
            .field("limits", &self.limits)
            .field("active_contexts", &self.contexts.len())
            .finish_non_exhaustive()
    }
}

impl Gpu3dBridge {
    /// Creates a new [`Gpu3dBridge`] on an existing `wgpu::Device` + `wgpu::Queue`
    /// with explicit [`Gpu3dLimits`] clamped to the device's own limits.
    #[must_use]
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, limits: Gpu3dLimits) -> Self {
        let limits = limits.clamped_to_device(&device.limits());
        Self {
            device,
            queue,
            limits,
            next_id: 1,
            contexts: HashMap::new(),
        }
    }

    /// Creates a new [`Gpu3dBridge`] with [`Gpu3dLimits::default`] on an existing
    /// `wgpu::Device` + `wgpu::Queue`.
    #[must_use]
    pub fn with_default_limits(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self::new(device, queue, Gpu3dLimits::default())
    }

    /// Creates a new [`Gpu3dBridge`] sharing Monel's [`SharedDevice`].
    #[must_use]
    pub fn from_shared_device(shared: &SharedDevice, limits: Gpu3dLimits) -> Self {
        Self::new(shared.device.clone(), shared.queue.clone(), limits)
    }

    /// Initializes a standalone `wgpu::Device` + `wgpu::Queue` (preferring
    /// hardware adapters and allowing software fallback only when explicitly
    /// permitted by `allow_fallback_adapter`).
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError::DeviceInitFailed`] when no suitable `wgpu` adapter
    /// or device can be created.
    pub fn new_standalone(
        limits: Gpu3dLimits,
        allow_fallback_adapter: bool,
    ) -> Result<Self, Gpu3dError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .or_else(|_| {
            if allow_fallback_adapter {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    force_fallback_adapter: true,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                }))
            } else {
                Err(wgpu::RequestAdapterError::NotFound {
                    active_backends: wgpu::Backends::PRIMARY,
                    requested_backends: wgpu::Backends::PRIMARY,
                    supported_backends: wgpu::Backends::empty(),
                    no_fallback_backends: wgpu::Backends::empty(),
                    no_adapter_backends: wgpu::Backends::PRIMARY,
                    incompatible_surface_backends: wgpu::Backends::empty(),
                })
            }
        })
        .map_err(|err| Gpu3dError::DeviceInitFailed(err.to_string()))?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("monel-gpu3d-bridge-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .map_err(|err| Gpu3dError::DeviceInitFailed(err.to_string()))?;

        Ok(Self::new(device, queue, limits))
    }

    /// Returns the effective bounds enforced by this bridge.
    #[must_use]
    pub const fn limits(&self) -> &Gpu3dLimits {
        &self.limits
    }

    /// Returns the number of currently live contexts across all pages.
    #[must_use]
    pub fn active_context_count(&self) -> usize {
        self.contexts.len()
    }

    /// Returns the number of currently live contexts owned by `page_id`.
    #[must_use]
    pub fn page_context_count(&self, page_id: Gpu3dPageId) -> usize {
        self.contexts
            .values()
            .filter(|ctx| ctx.owner_page == page_id)
            .count()
    }

    fn alloc_raw_id(&mut self) -> NonZeroU64 {
        let raw = self.next_id;
        self.next_id = self.next_id.checked_add(1).unwrap_or(1);
        NonZeroU64::new(raw).expect("monel gpu3d id counter must stay non-zero")
    }

    fn validate_label(label: Option<&str>) -> Result<(), Gpu3dError> {
        if let Some(text) = label
            && text.len() > MAX_LABEL_BYTES
        {
            return Err(Gpu3dError::LabelTooLong {
                len: text.len(),
                max: MAX_LABEL_BYTES,
            });
        }
        Ok(())
    }

    fn validate_dimensions(&self, width: u32, height: u32) -> Result<RenderSize, Gpu3dError> {
        if width == 0
            || height == 0
            || width > self.limits.max_dimension
            || height > self.limits.max_dimension
        {
            return Err(Gpu3dError::InvalidDimensions {
                width,
                height,
                max_dimension: self.limits.max_dimension,
            });
        }
        Ok(RenderSize {
            width: NonZeroU32::new(width).expect("validated non-zero width"),
            height: NonZeroU32::new(height).expect("validated non-zero height"),
        })
    }

    fn context_ref(
        &self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
    ) -> Result<&Gpu3dContext, Gpu3dError> {
        let ctx = self
            .contexts
            .get(&context_id)
            .ok_or(Gpu3dError::UnknownContext(context_id))?;
        if ctx.owner_page != page_id {
            return Err(Gpu3dError::CrossPageAccess {
                context_id,
                requester_page: page_id,
                owner_page: ctx.owner_page,
            });
        }
        Ok(ctx)
    }

    fn context_mut(
        &mut self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
    ) -> Result<&mut Gpu3dContext, Gpu3dError> {
        let ctx = self
            .contexts
            .get_mut(&context_id)
            .ok_or(Gpu3dError::UnknownContext(context_id))?;
        if ctx.owner_page != page_id {
            return Err(Gpu3dError::CrossPageAccess {
                context_id,
                requester_page: page_id,
                owner_page: ctx.owner_page,
            });
        }
        Ok(ctx)
    }

    /// Creates a new bounded offscreen `WebGL2` or `WebGPU` context owned by
    /// `page_id`.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError`] if dimensions are invalid, the label is oversized,
    /// or total/per-page context quotas are exhausted.
    pub fn create_context(
        &mut self,
        page_id: Gpu3dPageId,
        desc: &Gpu3dContextDescriptor,
    ) -> Result<Gpu3dContextId, Gpu3dError> {
        Self::validate_label(desc.label.as_deref())?;
        let size = self.validate_dimensions(desc.width, desc.height)?;

        if self.contexts.len() >= self.limits.max_contexts_total {
            return Err(Gpu3dError::ContextLimitExceeded {
                limit: self.limits.max_contexts_total,
            });
        }
        if self.page_context_count(page_id) >= self.limits.max_contexts_per_page {
            return Err(Gpu3dError::ContextLimitExceeded {
                limit: self.limits.max_contexts_per_page,
            });
        }

        let context_id = Gpu3dContextId::new(self.alloc_raw_id());
        let label = desc.label.as_deref().unwrap_or("monel-gpu3d-color-target");
        let color_target = PageTexture::new_with_format(
            &self.device,
            size,
            Some(label),
            desc.format.wgpu_format(),
        );
        self.contexts.insert(
            context_id,
            Gpu3dContext {
                owner_page: page_id,
                api: desc.api,
                format: desc.format,
                alpha: desc.alpha,
                color_target,
                generation: 0,
                total_buffer_bytes: 0,
                buffers: HashMap::new(),
                shaders: HashMap::new(),
                render_pipelines: HashMap::new(),
                compute_pipelines: HashMap::new(),
                bind_groups: HashMap::new(),
            },
        );
        debug!(%page_id, %context_id, api = ?desc.api, width = desc.width, height = desc.height, "created offscreen gpu3d context");
        Ok(context_id)
    }

    /// Resizes an existing offscreen context's color attachment.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError`] if the context does not exist, belongs to another
    /// page, or the new dimensions violate configured bounds.
    pub fn resize_context(
        &mut self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
        width: u32,
        height: u32,
    ) -> Result<(), Gpu3dError> {
        let size = self.validate_dimensions(width, height)?;
        let format = self.context_ref(page_id, context_id)?.format.wgpu_format();
        let replacement = PageTexture::new_with_format(
            &self.device,
            size,
            Some("monel-gpu3d-color-target-resized"),
            format,
        );
        let ctx = self.context_mut(page_id, context_id)?;
        ctx.color_target = replacement;
        ctx.generation = ctx.generation.saturating_add(1);
        Ok(())
    }

    /// Destroys a single context owned by `page_id`, releasing all of its GPU
    /// buffers, shaders, pipelines, bind groups, and offscreen textures.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError::UnknownContext`] or [`Gpu3dError::CrossPageAccess`]
    /// if the context does not exist or is owned by a different page.
    pub fn destroy_context(
        &mut self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
    ) -> Result<(), Gpu3dError> {
        let _ = self.context_ref(page_id, context_id)?;
        let removed = self.contexts.remove(&context_id);
        debug_assert!(removed.is_some());
        debug!(%page_id, %context_id, "destroyed offscreen gpu3d context");
        Ok(())
    }

    /// Revokes every 3D context and GPU resource owned by `page_id` (used on
    /// page navigation teardown or `WebContent` process crash recovery).
    pub fn revoke_page(&mut self, page_id: Gpu3dPageId) -> RevokePageReport {
        let mut report = RevokePageReport::default();
        let doomed: Vec<Gpu3dContextId> = self
            .contexts
            .iter()
            .filter_map(|(id, ctx)| (ctx.owner_page == page_id).then_some(*id))
            .collect();
        for context_id in doomed {
            if let Some(ctx) = self.contexts.remove(&context_id) {
                report.contexts_revoked += 1;
                report.buffers_released += ctx.buffers.len();
                report.shaders_released += ctx.shaders.len();
                report.pipelines_released +=
                    ctx.render_pipelines.len() + ctx.compute_pipelines.len();
                report.bind_groups_released += ctx.bind_groups.len();
            }
        }
        if report.contexts_revoked > 0 {
            debug!(
                %page_id,
                contexts = report.contexts_revoked,
                buffers = report.buffers_released,
                shaders = report.shaders_released,
                pipelines = report.pipelines_released,
                "revoked gpu3d contexts for page"
            );
        }
        report
    }

    /// Creates a bounded GPU buffer owned by `context_id`.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError`] if ownership validation fails, size is zero or
    /// oversized, usage flags are empty, or per-context buffer quotas are
    /// exceeded.
    pub fn create_buffer(
        &mut self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
        desc: &BufferCreateDesc,
    ) -> Result<Gpu3dBufferId, Gpu3dError> {
        Self::validate_label(desc.label.as_deref())?;
        if desc.usage.is_empty() {
            return Err(Gpu3dError::InvalidBufferUsage(
                "buffer usage bitmask cannot be empty",
            ));
        }
        if desc.size == 0 || desc.size > self.limits.max_buffer_bytes {
            return Err(Gpu3dError::InvalidBufferSize {
                requested: desc.size,
                max_bytes: self.limits.max_buffer_bytes,
            });
        }
        if !desc.size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(Gpu3dError::UnalignedBufferAccess(
                "buffer size must be a multiple of 4 bytes",
            ));
        }

        let (current_buffers, current_bytes) = {
            let ctx = self.context_ref(page_id, context_id)?;
            (ctx.buffers.len(), ctx.total_buffer_bytes)
        };
        if current_buffers >= self.limits.max_buffers_per_context {
            return Err(Gpu3dError::ResourceLimitExceeded {
                kind: "buffer",
                limit: self.limits.max_buffers_per_context,
            });
        }
        let next_total =
            current_bytes
                .checked_add(desc.size)
                .ok_or(Gpu3dError::InvalidBufferSize {
                    requested: desc.size,
                    max_bytes: self.limits.max_context_buffer_bytes,
                })?;
        if next_total > self.limits.max_context_buffer_bytes {
            return Err(Gpu3dError::InvalidBufferSize {
                requested: next_total,
                max_bytes: self.limits.max_context_buffer_bytes,
            });
        }

        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: desc.label.as_deref(),
            size: desc.size,
            usage: desc.usage.to_wgpu(),
            mapped_at_creation: false,
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(Gpu3dError::GpuValidation(err.to_string()));
        }

        let buffer_id = Gpu3dBufferId::new(self.alloc_raw_id());
        let ctx = self.context_mut(page_id, context_id)?;
        ctx.total_buffer_bytes = next_total;
        ctx.buffers.insert(
            buffer_id,
            ManagedBuffer {
                buffer,
                size: desc.size,
                usage: desc.usage,
            },
        );
        Ok(buffer_id)
    }

    /// Uploads bytes into an existing buffer (`COPY_DST` usage required).
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError`] if the buffer is unknown, lacks `COPY_DST`, or
    /// the write offset/length is unaligned or out of bounds.
    pub fn write_buffer(
        &self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
        buffer_id: Gpu3dBufferId,
        offset: u64,
        data: &[u8],
    ) -> Result<(), Gpu3dError> {
        let ctx = self.context_ref(page_id, context_id)?;
        let managed = ctx
            .buffers
            .get(&buffer_id)
            .ok_or(Gpu3dError::UnknownBuffer(buffer_id))?;
        if !managed.usage.contains(Gpu3dBufferUsage::COPY_DST) {
            return Err(Gpu3dError::InvalidBufferUsage(
                "write_buffer requires Gpu3dBufferUsage::COPY_DST",
            ));
        }
        let len = u64::try_from(data.len()).map_err(|_| Gpu3dError::InvalidBufferSize {
            requested: u64::MAX,
            max_bytes: managed.size,
        })?;
        if !offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            || !len.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        {
            return Err(Gpu3dError::UnalignedBufferAccess(
                "write_buffer offset and byte length must be multiples of 4",
            ));
        }
        let end = offset
            .checked_add(len)
            .ok_or(Gpu3dError::BufferOutOfBounds {
                offset,
                len,
                buffer_size: managed.size,
            })?;
        if end > managed.size {
            return Err(Gpu3dError::BufferOutOfBounds {
                offset,
                len,
                buffer_size: managed.size,
            });
        }
        if data.is_empty() {
            return Ok(());
        }

        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.queue.write_buffer(&managed.buffer, offset, data);
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(Gpu3dError::GpuValidation(err.to_string()));
        }
        Ok(())
    }

    /// Destroys a single buffer owned by `context_id` and reclaims its memory
    /// quota.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError`] if the context or buffer handle is invalid.
    pub fn destroy_buffer(
        &mut self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
        buffer_id: Gpu3dBufferId,
    ) -> Result<(), Gpu3dError> {
        let ctx = self.context_mut(page_id, context_id)?;
        let removed = ctx
            .buffers
            .remove(&buffer_id)
            .ok_or(Gpu3dError::UnknownBuffer(buffer_id))?;
        ctx.total_buffer_bytes = ctx.total_buffer_bytes.saturating_sub(removed.size);
        removed.buffer.destroy();
        Ok(())
    }

    /// Validates and compiles a WGSL shader module for `context_id`.
    ///
    /// Invalid WGSL is rejected cleanly through `wgpu`'s validation error scope
    /// and compilation info without panicking or tearing down the device.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError::InvalidShader`] when the source is empty, contains
    /// NUL bytes, exceeds `max_shader_source_bytes`, or fails WGSL validation.
    pub fn create_shader_module(
        &mut self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
        desc: &ShaderModuleDesc,
    ) -> Result<Gpu3dShaderId, Gpu3dError> {
        Self::validate_label(desc.label.as_deref())?;
        if desc.wgsl_source.trim().is_empty() {
            return Err(Gpu3dError::InvalidShader(
                "WGSL shader source cannot be empty".to_owned(),
            ));
        }
        if desc.wgsl_source.len() > self.limits.max_shader_source_bytes {
            return Err(Gpu3dError::InvalidShader(format!(
                "WGSL shader source length {} exceeds maximum {} bytes",
                desc.wgsl_source.len(),
                self.limits.max_shader_source_bytes
            )));
        }
        if desc.wgsl_source.as_bytes().contains(&0) {
            return Err(Gpu3dError::InvalidShader(
                "WGSL shader source must not contain NUL bytes".to_owned(),
            ));
        }
        let shader_count = self.context_ref(page_id, context_id)?.shaders.len();
        if shader_count >= self.limits.max_shaders_per_context {
            return Err(Gpu3dError::ResourceLimitExceeded {
                kind: "shader",
                limit: self.limits.max_shaders_per_context,
            });
        }

        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: desc.label.as_deref(),
                source: wgpu::ShaderSource::Wgsl(desc.wgsl_source.as_str().into()),
            });
        let compilation = pollster::block_on(module.get_compilation_info());
        let scope_err = pollster::block_on(scope.pop());

        let compile_errors: Vec<String> = compilation
            .messages
            .iter()
            .filter(|msg| msg.message_type == wgpu::CompilationMessageType::Error)
            .map(|msg| msg.message.clone())
            .collect();
        if !compile_errors.is_empty() {
            warn!(%page_id, %context_id, errors = %compile_errors.join("; "), "rejected invalid WGSL shader");
            return Err(Gpu3dError::InvalidShader(compile_errors.join("; ")));
        }
        if let Some(err) = scope_err {
            warn!(%page_id, %context_id, error = %err, "rejected WGSL shader via validation scope");
            return Err(Gpu3dError::InvalidShader(err.to_string()));
        }

        let shader_id = Gpu3dShaderId::new(self.alloc_raw_id());
        let ctx = self.context_mut(page_id, context_id)?;
        ctx.shaders.insert(shader_id, module);
        Ok(shader_id)
    }

    /// Creates a render pipeline targeting `context_id`'s color attachment format.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError`] if referenced shaders are unknown, entry points
    /// are empty, pipeline quotas are exceeded, or `wgpu` validation fails.
    pub fn create_render_pipeline(
        &mut self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
        desc: &RenderPipelineDesc,
    ) -> Result<Gpu3dRenderPipelineId, Gpu3dError> {
        Self::validate_label(desc.label.as_deref())?;
        if desc.vertex_entry_point.is_empty() || desc.fragment_entry_point.is_empty() {
            return Err(Gpu3dError::InvalidPipeline(
                "vertex and fragment entry points must be non-empty".to_owned(),
            ));
        }

        let (pipeline_count, target_format) = {
            let ctx = self.context_ref(page_id, context_id)?;
            (ctx.render_pipelines.len(), ctx.format.wgpu_format())
        };
        if pipeline_count >= self.limits.max_pipelines_per_context {
            return Err(Gpu3dError::ResourceLimitExceeded {
                kind: "render_pipeline",
                limit: self.limits.max_pipelines_per_context,
            });
        }

        let owned_attrs: Vec<Vec<wgpu::VertexAttribute>> = desc
            .vertex_buffers
            .iter()
            .map(|vb| {
                vb.attributes
                    .iter()
                    .map(|attr| wgpu::VertexAttribute {
                        format: attr.format.to_wgpu(),
                        offset: attr.offset,
                        shader_location: attr.shader_location,
                    })
                    .collect()
            })
            .collect();
        let buffer_layouts: Vec<Option<wgpu::VertexBufferLayout<'_>>> = desc
            .vertex_buffers
            .iter()
            .zip(owned_attrs.iter())
            .map(|(vb, attrs)| {
                Some(wgpu::VertexBufferLayout {
                    array_stride: vb.array_stride,
                    step_mode: vb.step_mode.to_wgpu(),
                    attributes: attrs,
                })
            })
            .collect();

        let pipeline = {
            let ctx = self.context_ref(page_id, context_id)?;
            let vertex_module = ctx
                .shaders
                .get(&desc.vertex_shader)
                .ok_or(Gpu3dError::UnknownShader(desc.vertex_shader))?;
            let fragment_module = ctx
                .shaders
                .get(&desc.fragment_shader)
                .ok_or(Gpu3dError::UnknownShader(desc.fragment_shader))?;

            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let pipeline = self
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: desc.label.as_deref(),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: vertex_module,
                        entry_point: Some(desc.vertex_entry_point.as_str()),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &buffer_layouts,
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: desc.topology.to_wgpu(),
                        ..wgpu::PrimitiveState::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: fragment_module,
                        entry_point: Some(desc.fragment_entry_point.as_str()),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: Some(desc.blend.to_wgpu()),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
            if let Some(err) = pollster::block_on(scope.pop()) {
                return Err(Gpu3dError::InvalidPipeline(err.to_string()));
            }
            pipeline
        };

        let pipeline_id = Gpu3dRenderPipelineId::new(self.alloc_raw_id());
        let ctx = self.context_mut(page_id, context_id)?;
        ctx.render_pipelines.insert(pipeline_id, pipeline);
        Ok(pipeline_id)
    }

    /// Creates a compute pipeline on a `WebGPU` context.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError`] if the context is `WebGL2`, the shader is unknown,
    /// entry point is empty, pipeline quotas are exceeded, or `wgpu` validation
    /// fails.
    pub fn create_compute_pipeline(
        &mut self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
        desc: &ComputePipelineDesc,
    ) -> Result<Gpu3dComputePipelineId, Gpu3dError> {
        Self::validate_label(desc.label.as_deref())?;
        if desc.entry_point.is_empty() {
            return Err(Gpu3dError::InvalidPipeline(
                "compute entry point must be non-empty".to_owned(),
            ));
        }

        let pipeline = {
            let ctx = self.context_ref(page_id, context_id)?;
            if ctx.api != Gpu3dApiKind::WebGpu {
                return Err(Gpu3dError::ComputeUnsupportedOnWebGl2(context_id));
            }
            if ctx.compute_pipelines.len() >= self.limits.max_pipelines_per_context {
                return Err(Gpu3dError::ResourceLimitExceeded {
                    kind: "compute_pipeline",
                    limit: self.limits.max_pipelines_per_context,
                });
            }
            let shader = ctx
                .shaders
                .get(&desc.shader)
                .ok_or(Gpu3dError::UnknownShader(desc.shader))?;

            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: desc.label.as_deref(),
                    layout: None,
                    module: shader,
                    entry_point: Some(desc.entry_point.as_str()),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            if let Some(err) = pollster::block_on(scope.pop()) {
                return Err(Gpu3dError::InvalidPipeline(err.to_string()));
            }
            pipeline
        };

        let pipeline_id = Gpu3dComputePipelineId::new(self.alloc_raw_id());
        let ctx = self.context_mut(page_id, context_id)?;
        ctx.compute_pipelines.insert(pipeline_id, pipeline);
        Ok(pipeline_id)
    }

    /// Creates a bind group for a render or compute pipeline's auto-derived
    /// layout at `group_index`.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError`] if the pipeline or any referenced buffer is
    /// unknown, bounds are invalid, quotas are exceeded, or `wgpu` validation
    /// fails.
    pub fn create_bind_group(
        &mut self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
        desc: &BindGroupDesc,
    ) -> Result<Gpu3dBindGroupId, Gpu3dError> {
        Self::validate_label(desc.label.as_deref())?;

        let bind_group =
            {
                let ctx = self.context_ref(page_id, context_id)?;
                if ctx.bind_groups.len() >= self.limits.max_bind_groups_per_context {
                    return Err(Gpu3dError::ResourceLimitExceeded {
                        kind: "bind_group",
                        limit: self.limits.max_bind_groups_per_context,
                    });
                }

                let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
                let layout = match desc.layout {
                    BindGroupLayoutTarget::RenderPipeline {
                        pipeline,
                        group_index,
                    } => ctx
                        .render_pipelines
                        .get(&pipeline)
                        .ok_or(Gpu3dError::UnknownRenderPipeline(pipeline))?
                        .get_bind_group_layout(group_index),
                    BindGroupLayoutTarget::ComputePipeline {
                        pipeline,
                        group_index,
                    } => ctx
                        .compute_pipelines
                        .get(&pipeline)
                        .ok_or(Gpu3dError::UnknownComputePipeline(pipeline))?
                        .get_bind_group_layout(group_index),
                };

                let mut entries = Vec::with_capacity(desc.entries.len());
                for entry in &desc.entries {
                    let managed = ctx
                        .buffers
                        .get(&entry.buffer)
                        .ok_or(Gpu3dError::UnknownBuffer(entry.buffer))?;
                    let bind_len = entry
                        .size
                        .unwrap_or_else(|| managed.size.saturating_sub(entry.offset));
                    let end = entry.offset.checked_add(bind_len).ok_or(
                        Gpu3dError::BufferOutOfBounds {
                            offset: entry.offset,
                            len: bind_len,
                            buffer_size: managed.size,
                        },
                    )?;
                    if end > managed.size || bind_len == 0 {
                        return Err(Gpu3dError::BufferOutOfBounds {
                            offset: entry.offset,
                            len: bind_len,
                            buffer_size: managed.size,
                        });
                    }
                    entries.push(wgpu::BindGroupEntry {
                        binding: entry.binding,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &managed.buffer,
                            offset: entry.offset,
                            size: entry.size.and_then(NonZeroU64::new),
                        }),
                    });
                }

                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: desc.label.as_deref(),
                    layout: &layout,
                    entries: &entries,
                });
                if let Some(err) = pollster::block_on(scope.pop()) {
                    return Err(Gpu3dError::InvalidBindGroup(err.to_string()));
                }
                bind_group
            };

        let bind_group_id = Gpu3dBindGroupId::new(self.alloc_raw_id());
        let ctx = self.context_mut(page_id, context_id)?;
        ctx.bind_groups.insert(bind_group_id, bind_group);
        Ok(bind_group_id)
    }

    fn validate_command_batch(
        &self,
        context_id: Gpu3dContextId,
        ctx: &Gpu3dContext,
        commands: &[Gpu3dCommand],
    ) -> Result<(), Gpu3dError> {
        let mut total_ops = commands.len();
        for cmd in commands {
            match cmd {
                Gpu3dCommand::RenderPass(rp) => {
                    total_ops = total_ops.saturating_add(rp.ops.len());
                }
                Gpu3dCommand::ComputePass(cp) => {
                    if ctx.api != Gpu3dApiKind::WebGpu {
                        return Err(Gpu3dError::ComputeUnsupportedOnWebGl2(context_id));
                    }
                    total_ops = total_ops.saturating_add(cp.ops.len());
                }
                Gpu3dCommand::CopyBufferToBuffer { .. } => {}
            }
        }
        if total_ops > self.limits.max_commands_per_batch {
            return Err(Gpu3dError::CommandBatchTooLarge {
                count: total_ops,
                max: self.limits.max_commands_per_batch,
            });
        }

        let target_size = ctx.color_target.size();
        for cmd in commands {
            match cmd {
                Gpu3dCommand::RenderPass(rp) => {
                    self.validate_render_pass(ctx, rp, target_size)?;
                }
                Gpu3dCommand::ComputePass(cp) => {
                    self.validate_compute_pass(ctx, cp)?;
                }
                Gpu3dCommand::CopyBufferToBuffer {
                    source,
                    source_offset,
                    destination,
                    destination_offset,
                    size,
                } => {
                    Self::validate_buffer_copy(
                        ctx,
                        *source,
                        *source_offset,
                        *destination,
                        *destination_offset,
                        *size,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn validate_render_pass(
        &self,
        ctx: &Gpu3dContext,
        rp: &RenderPassDesc,
        target_size: RenderSize,
    ) -> Result<(), Gpu3dError> {
        if let Some(color) = rp.clear_color
            && !color.iter().all(|c| c.is_finite())
        {
            return Err(Gpu3dError::InvalidCommand(
                "render pass clear color channels must be finite".to_owned(),
            ));
        }
        for op in &rp.ops {
            self.validate_render_pass_op(ctx, op, target_size)?;
        }
        Ok(())
    }

    fn validate_render_pass_op(
        &self,
        ctx: &Gpu3dContext,
        op: &RenderPassOp,
        target_size: RenderSize,
    ) -> Result<(), Gpu3dError> {
        match op {
            RenderPassOp::SetPipeline(id) => {
                if !ctx.render_pipelines.contains_key(id) {
                    return Err(Gpu3dError::UnknownRenderPipeline(*id));
                }
            }
            RenderPassOp::SetBindGroup { bind_group, .. } => {
                if !ctx.bind_groups.contains_key(bind_group) {
                    return Err(Gpu3dError::UnknownBindGroup(*bind_group));
                }
            }
            RenderPassOp::SetVertexBuffer {
                buffer,
                offset,
                size,
                ..
            } => {
                Self::validate_pass_buffer(ctx, *buffer, Gpu3dBufferUsage::VERTEX, *offset, *size)?;
            }
            RenderPassOp::SetIndexBuffer {
                buffer,
                offset,
                size,
                ..
            } => {
                Self::validate_pass_buffer(ctx, *buffer, Gpu3dBufferUsage::INDEX, *offset, *size)?;
            }
            RenderPassOp::SetViewport {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
            } => {
                let valid = *x >= 0.0
                    && *y >= 0.0
                    && *width > 0.0
                    && *height > 0.0
                    && *min_depth >= 0.0
                    && *max_depth <= 1.0
                    && *min_depth <= *max_depth
                    && x.is_finite()
                    && y.is_finite()
                    && width.is_finite()
                    && height.is_finite();
                if !valid {
                    return Err(Gpu3dError::InvalidCommand(
                        "viewport dimensions or depth bounds are invalid".to_owned(),
                    ));
                }
            }
            RenderPassOp::SetScissorRect {
                x,
                y,
                width,
                height,
            } => {
                let x_end = x.checked_add(*width).unwrap_or(u32::MAX);
                let y_end = y.checked_add(*height).unwrap_or(u32::MAX);
                if x_end > target_size.width.get() || y_end > target_size.height.get() {
                    return Err(Gpu3dError::InvalidCommand(
                        "scissor rectangle exceeds render target bounds".to_owned(),
                    ));
                }
            }
            RenderPassOp::Draw {
                vertices,
                instances,
            } => {
                self.validate_draw_ranges(vertices, instances)?;
            }
            RenderPassOp::DrawIndexed {
                indices, instances, ..
            } => {
                self.validate_draw_ranges(indices, instances)?;
            }
        }
        Ok(())
    }

    fn validate_pass_buffer(
        ctx: &Gpu3dContext,
        buffer: Gpu3dBufferId,
        required_usage: Gpu3dBufferUsage,
        offset: u64,
        size: Option<u64>,
    ) -> Result<(), Gpu3dError> {
        let managed = ctx
            .buffers
            .get(&buffer)
            .ok_or(Gpu3dError::UnknownBuffer(buffer))?;
        if !managed.usage.contains(required_usage) {
            return Err(Gpu3dError::InvalidBufferUsage(
                "buffer missing required VERTEX or INDEX usage",
            ));
        }
        Self::check_buffer_slice(managed.size, offset, size)
    }

    fn validate_draw_ranges(
        &self,
        elements: &Range<u32>,
        instances: &Range<u32>,
    ) -> Result<(), Gpu3dError> {
        let elem_count = elements.end.saturating_sub(elements.start);
        let inst_count = instances.end.saturating_sub(instances.start);
        if elements.start > elements.end
            || instances.start > instances.end
            || elem_count > self.limits.max_draw_count
            || inst_count > self.limits.max_instance_count
        {
            return Err(Gpu3dError::InvalidCommand(
                "draw element or instance range violates bounds".to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_compute_pass(
        &self,
        ctx: &Gpu3dContext,
        cp: &ComputePassDesc,
    ) -> Result<(), Gpu3dError> {
        for op in &cp.ops {
            match op {
                ComputePassOp::SetPipeline(id) => {
                    if !ctx.compute_pipelines.contains_key(id) {
                        return Err(Gpu3dError::UnknownComputePipeline(*id));
                    }
                }
                ComputePassOp::SetBindGroup { bind_group, .. } => {
                    if !ctx.bind_groups.contains_key(bind_group) {
                        return Err(Gpu3dError::UnknownBindGroup(*bind_group));
                    }
                }
                ComputePassOp::DispatchWorkgroups { x, y, z } => {
                    if *x > self.limits.max_workgroups_per_dim
                        || *y > self.limits.max_workgroups_per_dim
                        || *z > self.limits.max_workgroups_per_dim
                    {
                        return Err(Gpu3dError::InvalidCommand(format!(
                            "dispatch workgroups ({x}, {y}, {z}) exceed max {}",
                            self.limits.max_workgroups_per_dim
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn check_buffer_slice(
        buffer_size: u64,
        offset: u64,
        size: Option<u64>,
    ) -> Result<(), Gpu3dError> {
        let len = size.unwrap_or_else(|| buffer_size.saturating_sub(offset));
        let end = offset
            .checked_add(len)
            .ok_or(Gpu3dError::BufferOutOfBounds {
                offset,
                len,
                buffer_size,
            })?;
        if offset > buffer_size || end > buffer_size {
            return Err(Gpu3dError::BufferOutOfBounds {
                offset,
                len,
                buffer_size,
            });
        }
        Ok(())
    }

    fn validate_buffer_copy(
        ctx: &Gpu3dContext,
        source: Gpu3dBufferId,
        source_offset: u64,
        destination: Gpu3dBufferId,
        destination_offset: u64,
        size: u64,
    ) -> Result<(), Gpu3dError> {
        let src = ctx
            .buffers
            .get(&source)
            .ok_or(Gpu3dError::UnknownBuffer(source))?;
        let dst = ctx
            .buffers
            .get(&destination)
            .ok_or(Gpu3dError::UnknownBuffer(destination))?;
        if !src.usage.contains(Gpu3dBufferUsage::COPY_SRC) {
            return Err(Gpu3dError::InvalidBufferUsage(
                "copy source requires Gpu3dBufferUsage::COPY_SRC",
            ));
        }
        if !dst.usage.contains(Gpu3dBufferUsage::COPY_DST) {
            return Err(Gpu3dError::InvalidBufferUsage(
                "copy destination requires Gpu3dBufferUsage::COPY_DST",
            ));
        }
        if !source_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            || !destination_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            || !size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        {
            return Err(Gpu3dError::UnalignedBufferAccess(
                "CopyBufferToBuffer offsets and size must be multiples of 4",
            ));
        }
        Self::check_buffer_slice(src.size, source_offset, Some(size))?;
        Self::check_buffer_slice(dst.size, destination_offset, Some(size))?;
        Ok(())
    }

    fn encode_render_pass(
        ctx: &Gpu3dContext,
        encoder: &mut wgpu::CommandEncoder,
        rp: &RenderPassDesc,
    ) {
        let load = match rp.clear_color {
            Some([r, g, b, a]) => wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
            None => wgpu::LoadOp::Load,
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("monel-gpu3d-render-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: ctx.color_target.view(),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        for op in &rp.ops {
            match op {
                RenderPassOp::SetPipeline(id) => {
                    if let Some(pipeline) = ctx.render_pipelines.get(id) {
                        pass.set_pipeline(pipeline);
                    }
                }
                RenderPassOp::SetBindGroup { slot, bind_group } => {
                    if let Some(bg) = ctx.bind_groups.get(bind_group) {
                        pass.set_bind_group(*slot, bg, &[]);
                    }
                }
                RenderPassOp::SetVertexBuffer {
                    slot,
                    buffer,
                    offset,
                    size,
                } => {
                    if let Some(managed) = ctx.buffers.get(buffer) {
                        let end = size.map_or(managed.size, |len| offset.saturating_add(len));
                        pass.set_vertex_buffer(*slot, managed.buffer.slice(*offset..end));
                    }
                }
                RenderPassOp::SetIndexBuffer {
                    buffer,
                    format,
                    offset,
                    size,
                } => {
                    if let Some(managed) = ctx.buffers.get(buffer) {
                        let end = size.map_or(managed.size, |len| offset.saturating_add(len));
                        pass.set_index_buffer(managed.buffer.slice(*offset..end), format.to_wgpu());
                    }
                }
                RenderPassOp::SetViewport {
                    x,
                    y,
                    width,
                    height,
                    min_depth,
                    max_depth,
                } => {
                    pass.set_viewport(*x, *y, *width, *height, *min_depth, *max_depth);
                }
                RenderPassOp::SetScissorRect {
                    x,
                    y,
                    width,
                    height,
                } => {
                    pass.set_scissor_rect(*x, *y, *width, *height);
                }
                RenderPassOp::Draw {
                    vertices,
                    instances,
                } => {
                    pass.draw(vertices.clone(), instances.clone());
                }
                RenderPassOp::DrawIndexed {
                    indices,
                    base_vertex,
                    instances,
                } => {
                    pass.draw_indexed(indices.clone(), *base_vertex, instances.clone());
                }
            }
        }
    }

    fn encode_compute_pass(
        ctx: &Gpu3dContext,
        encoder: &mut wgpu::CommandEncoder,
        cp: &ComputePassDesc,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("monel-gpu3d-compute-pass"),
            timestamp_writes: None,
        });
        for op in &cp.ops {
            match op {
                ComputePassOp::SetPipeline(id) => {
                    if let Some(pipeline) = ctx.compute_pipelines.get(id) {
                        pass.set_pipeline(pipeline);
                    }
                }
                ComputePassOp::SetBindGroup { slot, bind_group } => {
                    if let Some(bg) = ctx.bind_groups.get(bind_group) {
                        pass.set_bind_group(*slot, bg, &[]);
                    }
                }
                ComputePassOp::DispatchWorkgroups { x, y, z } => {
                    pass.dispatch_workgroups(*x, *y, *z);
                }
            }
        }
    }

    /// Validates, encodes, and submits a bounded batch of render, compute, and
    /// copy commands for `context_id`.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError`] if ownership validation fails, the batch exceeds
    /// `max_commands_per_batch`, any referenced resource or range is invalid, or
    /// `wgpu` reports a validation error.
    pub fn submit_commands(
        &mut self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
        commands: &[Gpu3dCommand],
    ) -> Result<u64, Gpu3dError> {
        let mut rendered = false;
        {
            let ctx = self.context_ref(page_id, context_id)?;
            self.validate_command_batch(context_id, ctx, commands)?;

            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("monel-gpu3d-command-encoder"),
                });
            for cmd in commands {
                match cmd {
                    Gpu3dCommand::RenderPass(rp) => {
                        Self::encode_render_pass(ctx, &mut encoder, rp);
                        rendered = true;
                    }
                    Gpu3dCommand::ComputePass(cp) => {
                        Self::encode_compute_pass(ctx, &mut encoder, cp);
                    }
                    Gpu3dCommand::CopyBufferToBuffer {
                        source,
                        source_offset,
                        destination,
                        destination_offset,
                        size,
                    } => {
                        let src = &ctx.buffers[source].buffer;
                        let dst = &ctx.buffers[destination].buffer;
                        encoder.copy_buffer_to_buffer(
                            src,
                            *source_offset,
                            dst,
                            *destination_offset,
                            *size,
                        );
                    }
                }
            }
            let command_buffer = encoder.finish();
            self.queue.submit([command_buffer]);

            if let Some(err) = pollster::block_on(scope.pop()) {
                return Err(Gpu3dError::GpuValidation(err.to_string()));
            }
        }

        let ctx = self.context_mut(page_id, context_id)?;
        if rendered {
            ctx.generation = ctx.generation.saturating_add(1);
        }
        Ok(ctx.generation)
    }

    /// Reads back the offscreen RGBA8 color surface of `context_id` into a
    /// tightly packed CPU pixel buffer.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError`] if the context is unknown, belongs to another
    /// page, or uses a non-RGBA8 format.
    pub fn readback_rgba8(
        &self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
    ) -> Result<Rgba8Frame, Gpu3dError> {
        let ctx = self.context_ref(page_id, context_id)?;
        if ctx.format != ColorFormat3D::Rgba8Unorm {
            return Err(Gpu3dError::UnsupportedReadbackFormat(ctx.format));
        }
        let pixels = readback_rgba8(&self.device, &self.queue, &ctx.color_target);
        let size = ctx.color_target.size();
        Ok(Rgba8Frame {
            width: size.width.get(),
            height: size.height.get(),
            generation: ctx.generation,
            pixels,
        })
    }

    /// Reads back a slice of bytes from a context-owned buffer (`COPY_SRC`
    /// required), useful for compute readbacks and `WebGPU` `mapAsync` support.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError`] if ownership, usage, alignment, bounds, or GPU
    /// mapping fails.
    pub fn readback_buffer(
        &self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
        buffer_id: Gpu3dBufferId,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, Gpu3dError> {
        let ctx = self.context_ref(page_id, context_id)?;
        let managed = ctx
            .buffers
            .get(&buffer_id)
            .ok_or(Gpu3dError::UnknownBuffer(buffer_id))?;
        if !managed.usage.contains(Gpu3dBufferUsage::COPY_SRC) {
            return Err(Gpu3dError::InvalidBufferUsage(
                "readback_buffer requires Gpu3dBufferUsage::COPY_SRC",
            ));
        }
        if size == 0 {
            return Ok(Vec::new());
        }
        if !offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            || !size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        {
            return Err(Gpu3dError::UnalignedBufferAccess(
                "readback_buffer offset and size must be multiples of 4",
            ));
        }
        Self::check_buffer_slice(managed.size, offset, Some(size))?;

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("monel-gpu3d-buffer-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("monel-gpu3d-buffer-readback-encoder"),
            });
        encoder.copy_buffer_to_buffer(&managed.buffer, offset, &staging, 0, size);
        self.queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| Gpu3dError::ReadbackFailed(err.to_string()))?;
        rx.recv()
            .map_err(|err| Gpu3dError::ReadbackFailed(err.to_string()))?
            .map_err(|err| Gpu3dError::ReadbackFailed(err.to_string()))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|err| Gpu3dError::ReadbackFailed(err.to_string()))?;
        let out = mapped.to_vec();
        drop(mapped);
        staging.unmap();
        Ok(out)
    }

    /// Produces a zero-copy Cherenkov image handoff referencing `context_id`'s
    /// offscreen `PageTexture` on Monel's shared `wgpu::Device`.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dError::UnknownContext`] or [`Gpu3dError::CrossPageAccess`]
    /// if ownership validation fails.
    pub fn present_cherenkov_frame(
        &self,
        page_id: Gpu3dPageId,
        context_id: Gpu3dContextId,
    ) -> Result<CherenkovGpu3dHandoff, Gpu3dError> {
        let ctx = self.context_ref(page_id, context_id)?;
        let color = match ctx.format {
            ColorFormat3D::Rgba8Unorm | ColorFormat3D::Bgra8Unorm => FrameColor3D::SRGB,
            ColorFormat3D::Rgba16Float => FrameColor3D::LINEAR_DISPLAY_P3,
        };
        Ok(CherenkovGpu3dHandoff {
            page_id,
            context_id,
            generation: ctx.generation,
            texture: ctx.color_target.clone(),
            color_format: ctx.format,
            alpha: ctx.alpha,
            color,
        })
    }
}

#[cfg(test)]
mod tests {
    use bytemuck::{Pod, Zeroable, cast_slice};

    use super::*;

    const TRIANGLE_WGSL: &str = include_str!("shaders/webgpu_bridge_triangle.wgsl");
    const COMPUTE_WGSL: &str = include_str!("shaders/webgpu_bridge_compute.wgsl");

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct ColorVertex {
        pos: [f32; 2],
        color: [f32; 4],
    }

    fn make_bridge(limits: Gpu3dLimits) -> Gpu3dBridge {
        Gpu3dBridge::new_standalone(limits, true)
            .expect("standalone wgpu adapter/device must be available for GPU3D tests")
    }

    fn page(raw: u64) -> Gpu3dPageId {
        Gpu3dPageId::from_u64(raw).expect("non-zero page id")
    }

    fn setup_triangle_pipeline(
        bridge: &mut Gpu3dBridge,
        p: Gpu3dPageId,
        ctx: Gpu3dContextId,
    ) -> (Gpu3dBufferId, Gpu3dRenderPipelineId) {
        let vertices = [
            ColorVertex {
                pos: [0.0, 0.8],
                color: [1.0, 0.0, 0.0, 1.0],
            },
            ColorVertex {
                pos: [-0.8, -0.8],
                color: [0.0, 1.0, 0.0, 1.0],
            },
            ColorVertex {
                pos: [0.8, -0.8],
                color: [0.0, 0.0, 1.0, 1.0],
            },
        ];
        let vertex_bytes = cast_slice(&vertices);
        let vb = bridge
            .create_buffer(
                p,
                ctx,
                &BufferCreateDesc {
                    size: u64::try_from(vertex_bytes.len()).expect("vertex byte length"),
                    usage: Gpu3dBufferUsage::VERTEX.union(Gpu3dBufferUsage::COPY_DST),
                    label: Some("triangle-vertices".to_owned()),
                },
            )
            .expect("create vertex buffer");
        bridge
            .write_buffer(p, ctx, vb, 0, vertex_bytes)
            .expect("upload triangle vertices");

        let shader = bridge
            .create_shader_module(
                p,
                ctx,
                &ShaderModuleDesc {
                    wgsl_source: TRIANGLE_WGSL.to_owned(),
                    label: Some("triangle-wgsl".to_owned()),
                },
            )
            .expect("compile triangle WGSL");

        let pipeline = bridge
            .create_render_pipeline(
                p,
                ctx,
                &RenderPipelineDesc {
                    vertex_shader: shader,
                    vertex_entry_point: "vs_main".to_owned(),
                    vertex_buffers: vec![VertexBufferLayoutDesc {
                        array_stride: u64::try_from(std::mem::size_of::<ColorVertex>())
                            .expect("vertex stride"),
                        step_mode: VertexStepModeDesc::Vertex,
                        attributes: vec![
                            VertexAttributeDesc {
                                format: VertexFormatDesc::Float32x2,
                                offset: 0,
                                shader_location: 0,
                            },
                            VertexAttributeDesc {
                                format: VertexFormatDesc::Float32x4,
                                offset: 8,
                                shader_location: 1,
                            },
                        ],
                    }],
                    fragment_shader: shader,
                    fragment_entry_point: "fs_main".to_owned(),
                    topology: PrimitiveTopologyDesc::TriangleList,
                    blend: BlendModeDesc::Replace,
                    label: Some("triangle-pipeline".to_owned()),
                },
            )
            .expect("create render pipeline");
        (vb, pipeline)
    }

    #[test]
    fn renders_colored_triangle_and_verifies_rgba8_and_cherenkov_handoff() {
        let mut bridge = make_bridge(Gpu3dLimits::default());
        let p = page(1);
        let ctx = bridge
            .create_context(p, &Gpu3dContextDescriptor::webgpu_rgba8(64, 64))
            .expect("create offscreen context");
        let (vb, pipeline) = setup_triangle_pipeline(&mut bridge, p, ctx);

        let generation = bridge
            .submit_commands(
                p,
                ctx,
                &[Gpu3dCommand::RenderPass(RenderPassDesc {
                    clear_color: Some([0.0, 0.0, 0.0, 1.0]),
                    ops: vec![
                        RenderPassOp::SetPipeline(pipeline),
                        RenderPassOp::SetVertexBuffer {
                            slot: 0,
                            buffer: vb,
                            offset: 0,
                            size: None,
                        },
                        RenderPassOp::Draw {
                            vertices: 0..3,
                            instances: 0..1,
                        },
                    ],
                })],
            )
            .expect("submit render pass");
        assert_eq!(generation, 1);

        let frame = bridge
            .readback_rgba8(p, ctx)
            .expect("readback rendered RGBA8 frame");
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 64);
        assert_eq!(frame.generation, 1);
        assert_eq!(frame.pixels.len(), 64 * 64 * 4);

        let center_offset = (32 * 64 + 32) * 4;
        let center_rgba = &frame.pixels[center_offset..center_offset + 4];
        assert!(
            center_rgba[0] > 0 || center_rgba[1] > 0 || center_rgba[2] > 0,
            "expected non-zero colored RGB at triangle center, got {center_rgba:?}"
        );
        assert_eq!(center_rgba[3], 255);
        assert_eq!(&frame.pixels[0..4], &[0, 0, 0, 255]);

        let handoff = bridge
            .present_cherenkov_frame(p, ctx)
            .expect("present Cherenkov GPU3D handoff");
        assert_eq!(handoff.page_id, p);
        assert_eq!(handoff.context_id, ctx);
        assert_eq!(handoff.generation, 1);
        assert_eq!(handoff.texture.size().width.get(), 64);
        assert_eq!(handoff.texture.size().height.get(), 64);
    }

    fn setup_compute_resources(
        bridge: &mut Gpu3dBridge,
        p: Gpu3dPageId,
        ctx: Gpu3dContextId,
        input_values: &[u32],
    ) -> (Gpu3dBufferId, Gpu3dComputePipelineId, Gpu3dBindGroupId, u64) {
        let input_bytes = cast_slice(input_values);
        let byte_len = u64::try_from(input_bytes.len()).expect("byte length");
        let input_buf = bridge
            .create_buffer(
                p,
                ctx,
                &BufferCreateDesc {
                    size: byte_len,
                    usage: Gpu3dBufferUsage::STORAGE.union(Gpu3dBufferUsage::COPY_DST),
                    label: Some("compute-in".to_owned()),
                },
            )
            .expect("create input storage buffer");
        bridge
            .write_buffer(p, ctx, input_buf, 0, input_bytes)
            .expect("write input values");

        let output_buf = bridge
            .create_buffer(
                p,
                ctx,
                &BufferCreateDesc {
                    size: byte_len,
                    usage: Gpu3dBufferUsage::STORAGE.union(Gpu3dBufferUsage::COPY_SRC),
                    label: Some("compute-out".to_owned()),
                },
            )
            .expect("create output storage buffer");

        let shader = bridge
            .create_shader_module(
                p,
                ctx,
                &ShaderModuleDesc {
                    wgsl_source: COMPUTE_WGSL.to_owned(),
                    label: Some("compute-wgsl".to_owned()),
                },
            )
            .expect("compile compute WGSL");

        let pipeline = bridge
            .create_compute_pipeline(
                p,
                ctx,
                &ComputePipelineDesc {
                    shader,
                    entry_point: "cs_main".to_owned(),
                    label: Some("compute-pipeline".to_owned()),
                },
            )
            .expect("create compute pipeline");

        let bind_group = bridge
            .create_bind_group(
                p,
                ctx,
                &BindGroupDesc {
                    layout: BindGroupLayoutTarget::ComputePipeline {
                        pipeline,
                        group_index: 0,
                    },
                    entries: vec![
                        BufferBindEntry {
                            binding: 0,
                            buffer: input_buf,
                            offset: 0,
                            size: None,
                        },
                        BufferBindEntry {
                            binding: 1,
                            buffer: output_buf,
                            offset: 0,
                            size: None,
                        },
                    ],
                    label: Some("compute-bg".to_owned()),
                },
            )
            .expect("create compute bind group");
        (output_buf, pipeline, bind_group, byte_len)
    }

    #[test]
    fn runs_compute_shader_and_verifies_output_buffer_values() {
        let mut bridge = make_bridge(Gpu3dLimits::default());
        let p = page(2);
        let ctx = bridge
            .create_context(p, &Gpu3dContextDescriptor::webgpu_rgba8(16, 16))
            .expect("create compute context");

        let input_values: [u32; 8] = [0, 1, 2, 5, 10, 42, 100, 1024];
        let (output_buf, pipeline, bind_group, byte_len) =
            setup_compute_resources(&mut bridge, p, ctx, &input_values);

        bridge
            .submit_commands(
                p,
                ctx,
                &[Gpu3dCommand::ComputePass(ComputePassDesc {
                    ops: vec![
                        ComputePassOp::SetPipeline(pipeline),
                        ComputePassOp::SetBindGroup {
                            slot: 0,
                            bind_group,
                        },
                        ComputePassOp::DispatchWorkgroups { x: 8, y: 1, z: 1 },
                    ],
                })],
            )
            .expect("submit compute pass");

        let raw_output = bridge
            .readback_buffer(p, ctx, output_buf, 0, byte_len)
            .expect("readback compute output buffer");
        let output_values: &[u32] = cast_slice(&raw_output);
        let expected: Vec<u32> = input_values.iter().map(|v| v * 3 + 7).collect();
        assert_eq!(output_values, expected.as_slice());
    }

    #[test]
    fn rejects_oversized_dimensions_and_buffers() {
        let limits = Gpu3dLimits {
            max_dimension: 256,
            max_buffer_bytes: 1024,
            max_context_buffer_bytes: 1536,
            max_commands_per_batch: 4,
            ..Gpu3dLimits::default()
        };
        let mut bridge = make_bridge(limits);
        let p = page(10);

        let err_zero = bridge
            .create_context(p, &Gpu3dContextDescriptor::webgpu_rgba8(0, 64))
            .expect_err("zero width must fail");
        assert!(matches!(err_zero, Gpu3dError::InvalidDimensions { .. }));

        let err_oversized = bridge
            .create_context(p, &Gpu3dContextDescriptor::webgpu_rgba8(512, 64))
            .expect_err("oversized width must fail");
        assert!(matches!(
            err_oversized,
            Gpu3dError::InvalidDimensions { .. }
        ));

        let ctx = bridge
            .create_context(p, &Gpu3dContextDescriptor::webgpu_rgba8(64, 64))
            .expect("valid context");

        let err_buf_big = bridge
            .create_buffer(
                p,
                ctx,
                &BufferCreateDesc {
                    size: 2048,
                    usage: Gpu3dBufferUsage::COPY_DST,
                    label: None,
                },
            )
            .expect_err("oversized single buffer must fail");
        assert!(matches!(err_buf_big, Gpu3dError::InvalidBufferSize { .. }));

        let _b1 = bridge
            .create_buffer(
                p,
                ctx,
                &BufferCreateDesc {
                    size: 1024,
                    usage: Gpu3dBufferUsage::COPY_DST,
                    label: None,
                },
            )
            .expect("first buffer within cap");

        let err_buf_agg = bridge
            .create_buffer(
                p,
                ctx,
                &BufferCreateDesc {
                    size: 1024,
                    usage: Gpu3dBufferUsage::COPY_DST,
                    label: None,
                },
            )
            .expect_err("aggregate context buffer budget must fail");
        assert!(matches!(err_buf_agg, Gpu3dError::InvalidBufferSize { .. }));

        // Exceed command batch cap (> 4 commands/ops).
        let ops = vec![
            RenderPassOp::Draw {
                vertices: 0..3,
                instances: 0..1,
            };
            5
        ];
        let err_batch = bridge
            .submit_commands(
                p,
                ctx,
                &[Gpu3dCommand::RenderPass(RenderPassDesc {
                    clear_color: None,
                    ops,
                })],
            )
            .expect_err("oversized command batch must fail");
        assert!(matches!(err_batch, Gpu3dError::CommandBatchTooLarge { .. }));
    }

    #[test]
    fn rejects_invalid_wgsl_shaders_without_crashing_device() {
        let mut bridge = make_bridge(Gpu3dLimits::default());
        let p = page(20);
        let ctx = bridge
            .create_context(p, &Gpu3dContextDescriptor::webgpu_rgba8(32, 32))
            .expect("create context");

        let err_empty = bridge
            .create_shader_module(
                p,
                ctx,
                &ShaderModuleDesc {
                    wgsl_source: "   ".to_owned(),
                    label: None,
                },
            )
            .expect_err("empty WGSL must fail");
        assert!(matches!(err_empty, Gpu3dError::InvalidShader(_)));

        let err_syntax = bridge
            .create_shader_module(
                p,
                ctx,
                &ShaderModuleDesc {
                    wgsl_source: "@vertex fn broken( -> vec4<f32> { this is not valid wgsl }"
                        .to_owned(),
                    label: Some("bad-shader".to_owned()),
                },
            )
            .expect_err("invalid WGSL syntax must fail cleanly");
        assert!(matches!(err_syntax, Gpu3dError::InvalidShader(_)));

        // Device remains healthy and accepts a valid shader immediately after.
        let valid = bridge.create_shader_module(
            p,
            ctx,
            &ShaderModuleDesc {
                wgsl_source: TRIANGLE_WGSL.to_owned(),
                label: Some("recovery-shader".to_owned()),
            },
        );
        assert!(valid.is_ok(), "bridge must stay healthy after bad WGSL");
    }

    #[test]
    fn rejects_unknown_context_cross_page_access_and_revokes_on_crash() {
        let mut bridge = make_bridge(Gpu3dLimits::default());
        let page_a = page(100);
        let page_b = page(200);

        let unknown_ctx = Gpu3dContextId::from_u64(999_999).expect("non-zero");
        let err_unknown = bridge
            .readback_rgba8(page_a, unknown_ctx)
            .expect_err("unknown context must fail");
        assert!(matches!(err_unknown, Gpu3dError::UnknownContext(id) if id == unknown_ctx));

        let ctx_a = bridge
            .create_context(page_a, &Gpu3dContextDescriptor::webgl2_rgba8(32, 32))
            .expect("create page A context");
        let ctx_b = bridge
            .create_context(page_b, &Gpu3dContextDescriptor::webgpu_rgba8(32, 32))
            .expect("create page B context");

        let _buf_a = bridge
            .create_buffer(
                page_a,
                ctx_a,
                &BufferCreateDesc {
                    size: 64,
                    usage: Gpu3dBufferUsage::VERTEX,
                    label: None,
                },
            )
            .expect("create buffer on page A");

        // Cross-page readback, write, and destroy must all be denied.
        let err_cross_read = bridge
            .readback_rgba8(page_b, ctx_a)
            .expect_err("page B must not read page A context");
        assert!(matches!(
            err_cross_read,
            Gpu3dError::CrossPageAccess {
                requester_page,
                owner_page,
                ..
            } if requester_page == page_b && owner_page == page_a
        ));

        let err_cross_destroy = bridge
            .destroy_context(page_b, ctx_a)
            .expect_err("page B must not destroy page A context");
        assert!(matches!(
            err_cross_destroy,
            Gpu3dError::CrossPageAccess { .. }
        ));

        // WebGL2 context rejects compute pipelines.
        let shader_a = bridge
            .create_shader_module(
                page_a,
                ctx_a,
                &ShaderModuleDesc {
                    wgsl_source: COMPUTE_WGSL.to_owned(),
                    label: None,
                },
            )
            .expect("compile shader");
        let err_webgl_compute = bridge
            .create_compute_pipeline(
                page_a,
                ctx_a,
                &ComputePipelineDesc {
                    shader: shader_a,
                    entry_point: "cs_main".to_owned(),
                    label: None,
                },
            )
            .expect_err("WebGL2 context must reject compute pipelines");
        assert!(matches!(
            err_webgl_compute,
            Gpu3dError::ComputeUnsupportedOnWebGl2(id) if id == ctx_a
        ));

        // Page A crash revocation removes only page A resources and leaves page B intact.
        let report = bridge.revoke_page(page_a);
        assert_eq!(report.contexts_revoked, 1);
        assert_eq!(report.buffers_released, 1);
        assert_eq!(report.shaders_released, 1);
        assert_eq!(bridge.page_context_count(page_a), 0);
        assert_eq!(bridge.page_context_count(page_b), 1);

        let err_after_revoke = bridge
            .readback_rgba8(page_a, ctx_a)
            .expect_err("revoked context must be unknown");
        assert!(matches!(err_after_revoke, Gpu3dError::UnknownContext(id) if id == ctx_a));

        // Page B context still operates normally.
        assert!(bridge.present_cherenkov_frame(page_b, ctx_b).is_ok());
    }
}
