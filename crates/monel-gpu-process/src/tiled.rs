//! GPU-only tiled rendering for oversized canvases and image buffers.
//!
//! When a canvas or image buffer exceeds the GPU adapter's
//! `max_texture_dimension_2d` (or a smaller caller-configured `tile_limit`),
//! [`TiledCanvas`] partitions the logical surface into a bounded grid of
//! lazily allocated GPU [`PageTexture`] tiles and renders every tile strictly
//! through [`RenderRuntime`] (Cherenkov) with zero CPU rasterization fallback.
//!
//! Callers can record geometry once via [`TiledDrawBatch`] or a
//! [`SceneSubmission`] and rasterize seamlessly across every intersected tile
//! with subpixel-exact continuity across tile seams, retain incremental canvas
//! contents across submissions, clear arbitrary cross-tile rectangles, stitch
//! GPU readbacks on demand, and mount only viewport-visible tiles into
//! [`PageCompositor`] as zero-copy `ExternalFrame::rgb` layers.

use std::{
    collections::{BTreeMap, HashMap},
    num::{NonZeroU32, NonZeroU64},
    sync::mpsc,
};

use cherenkov::kurbo::{Affine, BezPath, Point, Rect, RoundedRectRadii, Shape as _};
use cherenkov_gpu::interop::{FrameColor, Primaries, RgbAlpha, Transfer};
use num_traits::ToPrimitive;
use thiserror::Error;
use tracing::debug;

use crate::{
    compositor::{
        CompositorError, CompositorLayerId, CompositorTransaction, PageCompositor,
        WebContentProcessId,
    },
    renderer::{PageTexture, RenderSize},
    runtime::{RenderRuntime, RenderRuntimeError},
    scene::{
        CherenkovScene, ColorF32, ColorSpace, GradientDefinition, PageExtent, PixelFormat,
        PositionedGlyph, Rgba8, SceneOp, SceneProgram, SceneShape, SceneSubmission, StrokeCap,
        StrokeJoin, Transform2d, VariationSetting,
    },
};

/// Default maximum tile edge length in pixels when tiling activates for a
/// canvas larger than `tile_limit`.
///
/// `4096` evenly divides all standard hardware `max_texture_dimension_2d`
/// values (`4096`, `8192`, `16384`, `32768`, `65536`) while keeping per-tile
/// GPU memory bounded under sparse lazy allocation.
pub const DEFAULT_MAX_TILE_EDGE: u32 = 4096;

/// Default total GPU byte budget across all lazily allocated tiles (256 MiB).
pub const DEFAULT_MAX_TOTAL_BYTES: u64 = 256 * 1024 * 1024;

/// Default maximum number of simultaneously resident GPU tiles.
pub const DEFAULT_MAX_RESIDENT_TILES: usize = 256;

/// Errors returned by [`TiledCanvasGrid`] and [`TiledCanvas`] operations.
#[derive(Debug, Error)]
pub enum TiledCanvasError {
    /// Canvas width or height was zero.
    #[error("tiled canvas dimensions must be non-zero, received {width}x{height}")]
    InvalidDimensions {
        /// Requested width in physical pixels.
        width: u32,
        /// Requested height in physical pixels.
        height: u32,
    },
    /// Configured `tile_limit` was zero or exceeded the device's 2D texture limit.
    #[error("invalid tile limit {tile_limit}: must be within 1..={device_limit}")]
    InvalidTileLimit {
        /// Requested tile limit.
        tile_limit: u32,
        /// Hardware `max_texture_dimension_2d` limit.
        device_limit: u32,
    },
    /// Configured `tile_edge` was zero or exceeded `tile_limit`.
    #[error("invalid tile edge {tile_edge}: must be within 1..={tile_limit}")]
    InvalidTileEdge {
        /// Requested tile edge size.
        tile_edge: u32,
        /// Active tile limit.
        tile_limit: u32,
    },
    /// Pixel format is not supported by GPU-only tiled surfaces or zero-copy
    /// compositor RGB frames.
    #[error("unsupported tiled canvas pixel format {0:?}")]
    UnsupportedFormat(PixelFormat),
    /// Configured HDR headroom was non-finite or outside `1.0..=10000.0`.
    #[error("invalid tiled canvas HDR headroom {0}: must be finite and within 1.0..=10000.0")]
    InvalidHeadroom(f32),
    /// Memory or resident-tile budget was zero or otherwise invalid.
    #[error("invalid tiled canvas budget: {0}")]
    InvalidBudget(&'static str),
    /// Lazy tile allocation would exceed `max_total_bytes`.
    #[error(
        "tiled canvas GPU memory budget exceeded allocating tile ({}, {}): requested {requested_bytes} bytes with {allocated_bytes} already allocated (limit {max_total_bytes})",
        tile.col,
        tile.row
    )]
    MemoryBudgetExceeded {
        /// First tile that exceeded the byte budget.
        tile: TileCoord,
        /// Additional GPU bytes required by this operation.
        requested_bytes: u64,
        /// GPU bytes currently allocated across resident tiles.
        allocated_bytes: u64,
        /// Configured byte budget limit.
        max_total_bytes: u64,
    },
    /// Lazy tile allocation would exceed `max_resident_tiles`.
    #[error(
        "tiled canvas resident tile budget exceeded allocating tile ({}, {}): requested {requested_tiles} tiles with {allocated_tiles} already resident (limit {max_resident_tiles})",
        tile.col,
        tile.row
    )]
    TileBudgetExceeded {
        /// First tile that exceeded the resident tile count budget.
        tile: TileCoord,
        /// Additional tiles required by this operation.
        requested_tiles: usize,
        /// Currently resident tile count.
        allocated_tiles: usize,
        /// Configured maximum resident tile count.
        max_resident_tiles: usize,
    },
    /// A `SceneSubmission` contained a deferred `FilteredImage` exceeding the
    /// hardware 2D texture limit.
    #[error(
        "submission filtered image {width}x{height} exceeds GPU max_texture_dimension_2d ({device_limit})"
    )]
    OversizedFilteredImage {
        /// Deferred filtered image width.
        width: u32,
        /// Deferred filtered image height.
        height: u32,
        /// Hardware `max_texture_dimension_2d` limit.
        device_limit: u32,
    },
    /// A coordinate, origin, or floating-point region was non-finite.
    #[error("invalid non-finite tiled canvas region or origin")]
    InvalidRegion,
    /// Readback subrect had zero width or zero height.
    #[error(
        "readback subrect {}x{} at ({}, {}) must be non-empty",
        rect.width,
        rect.height,
        rect.x,
        rect.y
    )]
    EmptyReadbackRect {
        /// Requested empty subrect.
        rect: TileRect,
    },
    /// Readback subrect extended outside the canvas bounds.
    #[error(
        "readback subrect ({}, {})+{}x{} exceeds canvas bounds {}x{}",
        rect.x,
        rect.y,
        rect.width,
        rect.height,
        canvas_size.0,
        canvas_size.1
    )]
    ReadbackOutOfBounds {
        /// Requested out-of-bounds subrect.
        rect: TileRect,
        /// Canvas dimensions `(width, height)`.
        canvas_size: (u32, u32),
    },
    /// Readback byte buffer calculation overflowed addressing limits.
    #[error("readback buffer size overflowed for subrect {}x{}", rect.width, rect.height)]
    ReadbackOverflow {
        /// Requested subrect.
        rect: TileRect,
    },
    /// GPU staging-buffer readback failed.
    #[error("tiled canvas GPU readback failed: {0}")]
    ReadbackFailed(String),
    /// Computing a tile's [`CompositorLayerId`] overflowed `u64`.
    #[error(
        "compositor layer id overflow for tile ({}, {}) from base id {base_id}",
        tile.col,
        tile.row
    )]
    LayerIdOverflow {
        /// Tile whose derived layer id overflowed.
        tile: TileCoord,
        /// Base layer id supplied by the caller.
        base_id: CompositorLayerId,
    },
    /// Cherenkov GPU rendering failed on a specific tile.
    #[error("Cherenkov GPU render failed on tile ({}, {}): {source}", tile.col, tile.row)]
    Render {
        /// Tile that failed to render.
        tile: TileCoord,
        /// Underlying render runtime error.
        #[source]
        source: RenderRuntimeError,
    },
    /// Mounting or unmounting tile layers in [`PageCompositor`] failed.
    #[error("PageCompositor tile mount failed: {0}")]
    Compositor(#[from] CompositorError),
}

/// Zero-based grid coordinate of a single tile within a [`TiledCanvasGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TileCoord {
    /// Zero-based tile row index along the Y axis.
    pub row: u32,
    /// Zero-based tile column index along the X axis.
    pub col: u32,
}

impl TileCoord {
    /// Creates a tile coordinate from column and row indices.
    pub const fn new(col: u32, row: u32) -> Self {
        Self { row, col }
    }
}

/// Axis-aligned pixel rectangle in full-canvas physical coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileRect {
    /// Left edge in full-canvas pixels (inclusive).
    pub x: u32,
    /// Top edge in full-canvas pixels (inclusive).
    pub y: u32,
    /// Width in physical pixels.
    pub width: u32,
    /// Height in physical pixels.
    pub height: u32,
}

impl TileRect {
    /// Creates a pixel rectangle from origin and extent.
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Returns `true` when width or height is zero.
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Returns the exclusive right edge in `u64` pixels without overflow.
    pub const fn right(self) -> u64 {
        self.x as u64 + self.width as u64
    }

    /// Returns the exclusive bottom edge in `u64` pixels without overflow.
    pub const fn bottom(self) -> u64 {
        self.y as u64 + self.height as u64
    }

    /// Converts this pixel rectangle to a `kurbo::Rect`.
    pub fn to_kurbo_rect(self) -> Rect {
        Rect::new(
            f64::from(self.x),
            f64::from(self.y),
            f64::from(self.x) + f64::from(self.width),
            f64::from(self.y) + f64::from(self.height),
        )
    }

    /// Returns the non-empty intersection of `self` and `other`, or `None`.
    pub fn intersect(self, other: Self) -> Option<Self> {
        if self.is_empty() || other.is_empty() {
            return None;
        }
        let x0 = u64::from(self.x).max(u64::from(other.x));
        let y0 = u64::from(self.y).max(u64::from(other.y));
        let x1 = self.right().min(other.right());
        let y1 = self.bottom().min(other.bottom());
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let x = u32::try_from(x0).ok()?;
        let y = u32::try_from(y0).ok()?;
        let width = u32::try_from(x1 - x0).ok()?;
        let height = u32::try_from(y1 - y0).ok()?;
        Some(Self {
            x,
            y,
            width,
            height,
        })
    }

    /// Converts a non-empty rectangle to a [`RenderSize`].
    pub fn render_size(self) -> Option<RenderSize> {
        Some(RenderSize {
            width: NonZeroU32::new(self.width)?,
            height: NonZeroU32::new(self.height)?,
        })
    }

    /// Converts a non-empty rectangle to a Cherenkov [`PageExtent`].
    pub fn page_extent(self) -> Option<PageExtent> {
        if self.is_empty() {
            return None;
        }
        PageExtent::new(f64::from(self.width), f64::from(self.height)).ok()
    }

    /// Returns the tightly packed GPU byte footprint for `format`.
    pub const fn byte_size(self, format: PixelFormat) -> Option<u64> {
        let pixels = (self.width as u64).checked_mul(self.height as u64);
        match pixels {
            Some(count) => count.checked_mul(format.bytes_per_pixel()),
            None => None,
        }
    }
}

/// Per-tile viewport passed to [`TiledCanvas::render_tiles`] callbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileViewport {
    /// Grid coordinate of this tile.
    pub coord: TileCoord,
    /// Pixel bounds of this tile in full-canvas coordinates.
    pub rect: TileRect,
    /// Full canvas dimensions `(width, height)` in physical pixels.
    pub canvas_size: (u32, u32),
}

impl TileViewport {
    /// Returns the horizontal canvas origin of this tile in logical/physical pixels.
    pub fn origin_x(self) -> f64 {
        f64::from(self.rect.x)
    }

    /// Returns the vertical canvas origin of this tile in logical/physical pixels.
    pub fn origin_y(self) -> f64 {
        f64::from(self.rect.y)
    }

    /// Returns the affine translation mapping full-canvas coordinates into
    /// tile-local coordinates (`(x - tile.x, y - tile.y)`).
    pub fn translation_to_tile_local(self) -> Affine {
        Affine::translate((-self.origin_x(), -self.origin_y()))
    }

    /// Returns the tile bounds as a `kurbo::Rect` in full-canvas coordinates.
    pub fn to_kurbo_rect(self) -> Rect {
        self.rect.to_kurbo_rect()
    }
}

/// Configuration for a GPU-only [`TiledCanvas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TiledCanvasConfig {
    /// Full canvas width in physical pixels.
    pub width: u32,
    /// Full canvas height in physical pixels.
    pub height: u32,
    /// Target pixel format (`Rgba8`, `Rgba8Unpremultiplied`, `Bgra8`, `Bgrx8`,
    /// or `Rgba16F`).
    pub format: PixelFormat,
    /// Output color space for Cherenkov rendering and compositor presentation.
    pub color_space: ColorSpace,
    /// HDR tone-map headroom (`1.0` for SDR, up to `10000.0` for HDR `Rgba16F`).
    pub headroom: f32,
    /// Maximum single-texture dimension before automatic tiling activates.
    pub tile_limit: u32,
    /// Optional explicit tile edge size used when tiling activates.
    ///
    /// When `None`, defaults to `tile_limit.min(DEFAULT_MAX_TILE_EDGE)`.
    pub tile_edge: Option<u32>,
    /// Hard GPU byte budget across all lazily allocated tiles.
    pub max_total_bytes: u64,
    /// Hard cap on simultaneously resident GPU tiles.
    pub max_resident_tiles: usize,
}

impl TiledCanvasConfig {
    /// Creates an SDR premultiplied `Rgba8` sRGB configuration with an explicit
    /// `tile_limit`.
    pub const fn sdr(width: u32, height: u32, tile_limit: u32) -> Self {
        Self {
            width,
            height,
            format: PixelFormat::Rgba8,
            color_space: ColorSpace::Srgb,
            headroom: 1.0,
            tile_limit,
            tile_edge: None,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_resident_tiles: DEFAULT_MAX_RESIDENT_TILES,
        }
    }

    /// Creates an SDR premultiplied `Bgra8` sRGB configuration with an explicit
    /// `tile_limit`.
    pub const fn sdr_bgra(width: u32, height: u32, tile_limit: u32) -> Self {
        Self {
            format: PixelFormat::Bgra8,
            ..Self::sdr(width, height, tile_limit)
        }
    }

    /// Creates an HDR linear-light Display P3 `Rgba16F` configuration with an
    /// explicit `tile_limit`.
    pub const fn hdr_rgba16f(width: u32, height: u32, tile_limit: u32) -> Self {
        Self {
            width,
            height,
            format: PixelFormat::Rgba16F,
            color_space: ColorSpace::LinearDisplayP3,
            headroom: 1024.0,
            tile_limit,
            tile_edge: None,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_resident_tiles: DEFAULT_MAX_RESIDENT_TILES,
        }
    }

    /// Creates a configuration sized for `runtime`, defaulting `tile_limit` to
    /// `runtime.max_texture_dimension_2d()`.
    pub fn for_runtime(
        runtime: &RenderRuntime,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Self {
        let tile_limit = runtime.max_texture_dimension_2d();
        let (color_space, headroom) = match format {
            PixelFormat::Rgba16F => (ColorSpace::LinearDisplayP3, 1024.0),
            PixelFormat::Rgb10 | PixelFormat::Rgb10A8 => (ColorSpace::DisplayP3, 1.0),
            PixelFormat::Rgba8
            | PixelFormat::Rgba8Unpremultiplied
            | PixelFormat::Bgra8
            | PixelFormat::Bgrx8 => (ColorSpace::Srgb, 1.0),
        };
        Self {
            width,
            height,
            format,
            color_space,
            headroom,
            tile_limit,
            tile_edge: None,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_resident_tiles: DEFAULT_MAX_RESIDENT_TILES,
        }
    }

    /// Overrides the pixel format.
    #[must_use]
    pub const fn with_format(mut self, format: PixelFormat) -> Self {
        self.format = format;
        self
    }

    /// Overrides the color space.
    #[must_use]
    pub const fn with_color_space(mut self, color_space: ColorSpace) -> Self {
        self.color_space = color_space;
        self
    }

    /// Overrides the HDR headroom (`1.0..=10000.0`).
    #[must_use]
    pub const fn with_headroom(mut self, headroom: f32) -> Self {
        self.headroom = headroom;
        self
    }

    /// Overrides the single-texture dimension threshold before tiling activates.
    #[must_use]
    pub const fn with_tile_limit(mut self, tile_limit: u32) -> Self {
        self.tile_limit = tile_limit;
        self
    }

    /// Overrides the per-tile edge length used when tiling activates.
    #[must_use]
    pub const fn with_tile_edge(mut self, tile_edge: u32) -> Self {
        self.tile_edge = Some(tile_edge);
        self
    }

    /// Overrides the hard GPU memory budget across all resident tiles.
    #[must_use]
    pub const fn with_max_total_bytes(mut self, max_total_bytes: u64) -> Self {
        self.max_total_bytes = max_total_bytes;
        self
    }

    /// Overrides the hard cap on simultaneously resident GPU tiles.
    #[must_use]
    pub const fn with_max_resident_tiles(mut self, max_resident_tiles: usize) -> Self {
        self.max_resident_tiles = max_resident_tiles;
        self
    }

    fn validate(&self, device_limit: u32) -> Result<TiledCanvasGrid, TiledCanvasError> {
        if !is_supported_tiled_format(self.format) {
            return Err(TiledCanvasError::UnsupportedFormat(self.format));
        }
        if !self.headroom.is_finite() || !(1.0..=10_000.0).contains(&self.headroom) {
            return Err(TiledCanvasError::InvalidHeadroom(self.headroom));
        }
        if self.max_total_bytes == 0 {
            return Err(TiledCanvasError::InvalidBudget(
                "max_total_bytes must be non-zero",
            ));
        }
        if self.max_resident_tiles == 0 {
            return Err(TiledCanvasError::InvalidBudget(
                "max_resident_tiles must be non-zero",
            ));
        }
        if self.tile_limit == 0 || self.tile_limit > device_limit {
            return Err(TiledCanvasError::InvalidTileLimit {
                tile_limit: self.tile_limit,
                device_limit,
            });
        }
        TiledCanvasGrid::new(self.width, self.height, self.tile_limit, self.tile_edge)
    }
}

/// Pure geometric partitioning of a canvas into bounded GPU tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiledCanvasGrid {
    canvas_width: u32,
    canvas_height: u32,
    tile_limit: u32,
    tile_width: u32,
    tile_height: u32,
    cols: u32,
    rows: u32,
}

impl TiledCanvasGrid {
    /// Computes the tile grid for a `canvas_width x canvas_height` canvas.
    ///
    /// When both dimensions fit within `tile_limit`, the grid has a single
    /// `1x1` tile matching the full canvas size. When either dimension exceeds
    /// `tile_limit`, the surface is partitioned into tiles bounded by
    /// `tile_edge.unwrap_or(tile_limit.min(DEFAULT_MAX_TILE_EDGE))`.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError::InvalidDimensions`],
    /// [`TiledCanvasError::InvalidTileLimit`], or
    /// [`TiledCanvasError::InvalidTileEdge`] for zero or out-of-range inputs.
    pub const fn new(
        canvas_width: u32,
        canvas_height: u32,
        tile_limit: u32,
        tile_edge: Option<u32>,
    ) -> Result<Self, TiledCanvasError> {
        if canvas_width == 0 || canvas_height == 0 {
            return Err(TiledCanvasError::InvalidDimensions {
                width: canvas_width,
                height: canvas_height,
            });
        }
        if tile_limit == 0 {
            return Err(TiledCanvasError::InvalidTileLimit {
                tile_limit,
                device_limit: u32::MAX,
            });
        }
        let nominal_edge = match tile_edge {
            Some(edge) => {
                if edge == 0 || edge > tile_limit {
                    return Err(TiledCanvasError::InvalidTileEdge {
                        tile_edge: edge,
                        tile_limit,
                    });
                }
                edge
            }
            None => {
                if tile_limit < DEFAULT_MAX_TILE_EDGE {
                    tile_limit
                } else {
                    DEFAULT_MAX_TILE_EDGE
                }
            }
        };

        if canvas_width <= tile_limit && canvas_height <= tile_limit {
            return Ok(Self {
                canvas_width,
                canvas_height,
                tile_limit,
                tile_width: canvas_width,
                tile_height: canvas_height,
                cols: 1,
                rows: 1,
            });
        }

        let tile_width = if canvas_width < nominal_edge {
            canvas_width
        } else {
            nominal_edge
        };
        let tile_height = if canvas_height < nominal_edge {
            canvas_height
        } else {
            nominal_edge
        };
        let cols = canvas_width.div_ceil(tile_width);
        let rows = canvas_height.div_ceil(tile_height);
        Ok(Self {
            canvas_width,
            canvas_height,
            tile_limit,
            tile_width,
            tile_height,
            cols,
            rows,
        })
    }

    /// Returns the total canvas width in pixels.
    pub const fn canvas_width(self) -> u32 {
        self.canvas_width
    }

    /// Returns the total canvas height in pixels.
    pub const fn canvas_height(self) -> u32 {
        self.canvas_height
    }

    /// Returns the full canvas rectangle `(0, 0, width, height)`.
    pub const fn canvas_rect(self) -> TileRect {
        TileRect::new(0, 0, self.canvas_width, self.canvas_height)
    }

    /// Returns the configured single-texture threshold.
    pub const fn tile_limit(self) -> u32 {
        self.tile_limit
    }

    /// Returns the nominal tile width in pixels (edge tiles may be narrower).
    pub const fn tile_width(self) -> u32 {
        self.tile_width
    }

    /// Returns the nominal tile height in pixels (edge tiles may be shorter).
    pub const fn tile_height(self) -> u32 {
        self.tile_height
    }

    /// Returns the number of tile columns.
    pub const fn cols(self) -> u32 {
        self.cols
    }

    /// Returns the number of tile rows.
    pub const fn rows(self) -> u32 {
        self.rows
    }

    /// Returns the total number of logical tiles in the grid.
    pub const fn tile_count(self) -> u64 {
        self.cols as u64 * self.rows as u64
    }

    /// Returns `true` when the canvas was partitioned into more than one tile.
    pub const fn is_tiled(self) -> bool {
        self.cols > 1 || self.rows > 1
    }

    /// Returns `true` when `coord` falls within this grid.
    pub const fn contains_coord(self, coord: TileCoord) -> bool {
        coord.col < self.cols && coord.row < self.rows
    }

    /// Returns the pixel bounds of `coord` in full-canvas coordinates.
    pub const fn tile_rect(self, coord: TileCoord) -> Option<TileRect> {
        if !self.contains_coord(coord) {
            return None;
        }
        let x = coord.col * self.tile_width;
        let y = coord.row * self.tile_height;
        let remaining_w = self.canvas_width - x;
        let remaining_h = self.canvas_height - y;
        let width = if remaining_w < self.tile_width {
            remaining_w
        } else {
            self.tile_width
        };
        let height = if remaining_h < self.tile_height {
            remaining_h
        } else {
            self.tile_height
        };
        Some(TileRect {
            x,
            y,
            width,
            height,
        })
    }

    /// Returns the [`TileViewport`] for `coord`, or `None` if out of bounds.
    pub const fn tile_viewport(self, coord: TileCoord) -> Option<TileViewport> {
        let Some(rect) = self.tile_rect(coord) else {
            return None;
        };
        Some(TileViewport {
            coord,
            rect,
            canvas_size: (self.canvas_width, self.canvas_height),
        })
    }

    /// Returns the inclusive `(col_start..=col_end, row_start..=row_end)` range
    /// intersecting `rect`, or `None` if the intersection is empty.
    pub fn tile_range_in_rect(
        self,
        rect: TileRect,
    ) -> Option<(std::ops::RangeInclusive<u32>, std::ops::RangeInclusive<u32>)> {
        let clipped = rect.intersect(self.canvas_rect())?;
        let col_start = clipped.x / self.tile_width;
        let col_end = (clipped.x + clipped.width - 1) / self.tile_width;
        let row_start = clipped.y / self.tile_height;
        let row_end = (clipped.y + clipped.height - 1) / self.tile_height;
        Some((col_start..=col_end, row_start..=row_end))
    }

    /// Returns all tile coordinates intersecting `rect` in row-major order.
    pub fn tiles_in_rect(self, rect: TileRect) -> Vec<TileCoord> {
        let Some((cols, rows)) = self.tile_range_in_rect(rect) else {
            return Vec::new();
        };
        let count = usize::try_from(
            (u64::from(*cols.end()) - u64::from(*cols.start()) + 1)
                * (u64::from(*rows.end()) - u64::from(*rows.start()) + 1),
        )
        .unwrap_or(0);
        let mut out = Vec::with_capacity(count);
        for row in rows {
            for col in cols.clone() {
                out.push(TileCoord::new(col, row));
            }
        }
        out
    }

    /// Clamps a finite floating-point rectangle to full-canvas pixel bounds.
    ///
    /// Returns `Ok(None)` when `rect` has zero area or lies completely outside
    /// the canvas.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError::InvalidRegion`] if any coordinate is
    /// non-finite or cannot be represented in `u32` pixel coordinates.
    pub fn clamp_f64_rect(self, rect: Rect) -> Result<Option<TileRect>, TiledCanvasError> {
        if !rect_is_finite(rect) {
            return Err(TiledCanvasError::InvalidRegion);
        }
        let normalized = rect.abs();
        if normalized.width() <= 0.0 || normalized.height() <= 0.0 {
            return Ok(None);
        }
        let x0 = normalized
            .x0
            .floor()
            .clamp(0.0, f64::from(self.canvas_width));
        let y0 = normalized
            .y0
            .floor()
            .clamp(0.0, f64::from(self.canvas_height));
        let x1 = normalized
            .x1
            .ceil()
            .clamp(0.0, f64::from(self.canvas_width));
        let y1 = normalized
            .y1
            .ceil()
            .clamp(0.0, f64::from(self.canvas_height));
        if x1 <= x0 || y1 <= y0 {
            return Ok(None);
        }
        let x = x0.to_u32().ok_or(TiledCanvasError::InvalidRegion)?;
        let y = y0.to_u32().ok_or(TiledCanvasError::InvalidRegion)?;
        let width = (x1 - x0).to_u32().ok_or(TiledCanvasError::InvalidRegion)?;
        let height = (y1 - y0).to_u32().ok_or(TiledCanvasError::InvalidRegion)?;
        if width == 0 || height == 0 {
            return Ok(None);
        }
        Ok(Some(TileRect {
            x,
            y,
            width,
            height,
        }))
    }

    /// Returns all tile coordinates intersecting a floating-point rectangle.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError::InvalidRegion`] if `rect` contains non-finite
    /// coordinates.
    pub fn tiles_in_f64_rect(self, rect: Rect) -> Result<Vec<TileCoord>, TiledCanvasError> {
        let Some(clamped) = self.clamp_f64_rect(rect)? else {
            return Ok(Vec::new());
        };
        Ok(self.tiles_in_rect(clamped))
    }

    /// Iterates over every tile coordinate in row-major order.
    pub fn all_tiles(self) -> impl Iterator<Item = TileCoord> {
        (0..self.rows).flat_map(move |row| (0..self.cols).map(move |col| TileCoord::new(col, row)))
    }
}

/// Summary returned by [`TiledCanvas::mount_viewport_layers`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MountedTileLayers {
    /// Visible tiles currently mounted in [`PageCompositor`], in row-major order.
    pub mounted_tiles: Vec<TileCoord>,
    /// Number of tiles newly created or re-attached with updated textures in this call.
    pub updated_count: usize,
    /// Number of previously mounted tiles removed because they left the viewport
    /// or were cleared.
    pub removed_count: usize,
}

#[derive(Debug, Clone)]
enum DrawCommand {
    Save,
    Restore,
    Translate(f64, f64),
    Rotate(f64),
    Scale(f64, f64),
    SetTransform(Transform2d),
    ConcatenateTransform(Transform2d),
    SetFillColor(Rgba8),
    SetFillColorF32(ColorF32),
    SetFillGradient(GradientDefinition, Transform2d),
    SetStrokeColor(Rgba8),
    SetStrokeColorF32(ColorF32),
    SetStrokeGradient(GradientDefinition, Transform2d),
    SetStrokeWidth(f64),
    SetLineCap(StrokeCap),
    SetLineJoin(StrokeJoin),
    SetMiterLimit(f64),
    SetLineDash(Vec<f64>, f64),
    SetCompositeMode(u8, u8),
    SetAlpha(f32),
    SetDropShadow {
        offset_x: f64,
        offset_y: f64,
        radius: f64,
        color: Rgba8,
        opacity: f32,
    },
    ClearDropShadow,
    SetShadowsIgnoreTransforms(bool),
    ClipRect(Rect),
    ClipRoundedRect(Rect, RoundedRectRadii),
    ClipPath {
        path: BezPath,
        even_odd: bool,
    },
    ResetClip,
    BeginTransparencyLayer(f32),
    BeginTransparencyLayerWithMode(u8, u8),
    EndTransparencyLayer,
    FillRect(Rect),
    FillRectWithColor(Rect, Rgba8),
    FillRectWithColorF32(Rect, ColorF32),
    FillGradient(Rect, GradientDefinition, Transform2d),
    StrokeRect(Rect, f64),
    DrawLine(Point, Point),
    FillEllipse(Rect),
    StrokeEllipse(Rect),
    FillRoundedRect(Rect, RoundedRectRadii),
    StrokeRoundedRect(Rect, RoundedRectRadii, f64),
    DrawBoxShadow {
        rect: Rect,
        radii: RoundedRectRadii,
        offset_x: f64,
        offset_y: f64,
        blur_radius: f64,
        spread: f64,
        color: ColorF32,
        inset: bool,
    },
    FillPath {
        path: BezPath,
        even_odd: bool,
    },
    StrokePath(BezPath),
    DrawGlyphRun {
        font_id: u64,
        font_size: f32,
        glyphs: Vec<PositionedGlyph>,
        variations: Vec<VariationSetting>,
        synthetic_oblique_skew: f32,
        synthetic_bold_px: f32,
    },
    ClearRect(Rect),
}

#[derive(Debug, Clone)]
struct BatchTrackState {
    transform: Affine,
    stroke_width: f64,
    miter_limit: f64,
    drop_shadow: Option<(f64, f64, f64)>,
    shadows_ignore_transforms: bool,
}

impl Default for BatchTrackState {
    fn default() -> Self {
        Self {
            transform: Affine::IDENTITY,
            stroke_width: 1.0,
            miter_limit: 10.0,
            drop_shadow: None,
            shadows_ignore_transforms: false,
        }
    }
}

/// Replayable full-canvas draw batch that records Canvas 2D and vector
/// primitives once and replays them with exact tile-origin transforms across
/// every intersected GPU tile.
#[derive(Debug, Clone, Default)]
pub struct TiledDrawBatch {
    commands: Vec<DrawCommand>,
    state: BatchTrackState,
    saved: Vec<BatchTrackState>,
    dirty_bounds: Option<Rect>,
    explicit_dirty_bounds: Option<Rect>,
}

impl TiledDrawBatch {
    /// Creates an empty replayable draw batch.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when no draw commands have been recorded.
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Returns the number of recorded commands.
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    /// Overrides the dirty bounding box used to cull untouched tiles.
    #[must_use]
    pub const fn with_dirty_bounds(mut self, bounds: Rect) -> Self {
        self.explicit_dirty_bounds = Some(bounds);
        self
    }

    /// Returns the conservative canvas-space bounding box of all recorded draw
    /// operations (or the explicit override if set).
    pub fn dirty_bounds(&self) -> Option<Rect> {
        self.explicit_dirty_bounds.or(self.dirty_bounds)
    }

    /// Saves the current graphics state and clip stack.
    pub fn save(&mut self) -> &mut Self {
        self.saved.push(self.state.clone());
        self.commands.push(DrawCommand::Save);
        self
    }

    /// Restores the most recently saved graphics state and clip stack.
    pub fn restore(&mut self) -> &mut Self {
        if let Some(prev) = self.saved.pop() {
            self.state = prev;
        }
        self.commands.push(DrawCommand::Restore);
        self
    }

    /// Translates the current user-to-canvas transform.
    pub fn translate(&mut self, x: f64, y: f64) -> &mut Self {
        self.state.transform *= Affine::translate((x, y));
        self.commands.push(DrawCommand::Translate(x, y));
        self
    }

    /// Rotates the current user-to-canvas transform by `radians`.
    pub fn rotate(&mut self, radians: f64) -> &mut Self {
        self.state.transform *= Affine::rotate(radians);
        self.commands.push(DrawCommand::Rotate(radians));
        self
    }

    /// Scales the current user-to-canvas transform.
    pub fn scale(&mut self, x: f64, y: f64) -> &mut Self {
        self.state.transform *= Affine::scale_non_uniform(x, y);
        self.commands.push(DrawCommand::Scale(x, y));
        self
    }

    /// Replaces the current user-to-canvas transform (the tile origin offset is
    /// preserved automatically during per-tile replay).
    pub fn set_transform(&mut self, transform: Transform2d) -> &mut Self {
        self.state.transform = transform_to_affine(transform);
        self.commands.push(DrawCommand::SetTransform(transform));
        self
    }

    /// Concatenates `transform` onto the current user-to-canvas transform.
    pub fn concatenate_transform(&mut self, transform: Transform2d) -> &mut Self {
        self.state.transform *= transform_to_affine(transform);
        self.commands
            .push(DrawCommand::ConcatenateTransform(transform));
        self
    }

    /// Sets the solid sRGB fill color.
    pub fn set_fill_color(&mut self, color: Rgba8) -> &mut Self {
        self.commands.push(DrawCommand::SetFillColor(color));
        self
    }

    /// Sets the solid wide-gamut / HDR fill color.
    pub fn set_fill_color_f32(&mut self, color: ColorF32) -> &mut Self {
        self.commands.push(DrawCommand::SetFillColorF32(color));
        self
    }

    /// Sets the fill brush to a gradient in user coordinates.
    pub fn set_fill_gradient(
        &mut self,
        definition: GradientDefinition,
        gradient_space_transform: Transform2d,
    ) -> &mut Self {
        self.commands.push(DrawCommand::SetFillGradient(
            definition,
            gradient_space_transform,
        ));
        self
    }

    /// Sets the solid sRGB stroke color.
    pub fn set_stroke_color(&mut self, color: Rgba8) -> &mut Self {
        self.commands.push(DrawCommand::SetStrokeColor(color));
        self
    }

    /// Sets the solid wide-gamut / HDR stroke color.
    pub fn set_stroke_color_f32(&mut self, color: ColorF32) -> &mut Self {
        self.commands.push(DrawCommand::SetStrokeColorF32(color));
        self
    }

    /// Sets the stroke brush to a gradient in user coordinates.
    pub fn set_stroke_gradient(
        &mut self,
        definition: GradientDefinition,
        gradient_space_transform: Transform2d,
    ) -> &mut Self {
        self.commands.push(DrawCommand::SetStrokeGradient(
            definition,
            gradient_space_transform,
        ));
        self
    }

    /// Sets the stroke width in user units.
    pub fn set_stroke_width(&mut self, width: f64) -> &mut Self {
        self.state.stroke_width = width;
        self.commands.push(DrawCommand::SetStrokeWidth(width));
        self
    }

    /// Sets the stroke line cap style.
    pub fn set_line_cap(&mut self, cap: StrokeCap) -> &mut Self {
        self.commands.push(DrawCommand::SetLineCap(cap));
        self
    }

    /// Sets the stroke line join style.
    pub fn set_line_join(&mut self, join: StrokeJoin) -> &mut Self {
        self.commands.push(DrawCommand::SetLineJoin(join));
        self
    }

    /// Sets the stroke miter limit.
    pub fn set_miter_limit(&mut self, limit: f64) -> &mut Self {
        self.state.miter_limit = limit;
        self.commands.push(DrawCommand::SetMiterLimit(limit));
        self
    }

    /// Sets the stroke dash pattern and dash phase offset.
    pub fn set_line_dash(&mut self, pattern: Vec<f64>, offset: f64) -> &mut Self {
        self.commands
            .push(DrawCommand::SetLineDash(pattern, offset));
        self
    }

    /// Sets the `WebCore` Porter-Duff composite operator and CSS blend mode.
    pub fn set_composite_mode(&mut self, composite_operator: u8, blend_mode: u8) -> &mut Self {
        self.commands.push(DrawCommand::SetCompositeMode(
            composite_operator,
            blend_mode,
        ));
        self
    }

    /// Sets the global graphics-state alpha in `0.0..=1.0`.
    pub fn set_alpha(&mut self, alpha: f32) -> &mut Self {
        self.commands.push(DrawCommand::SetAlpha(alpha));
        self
    }

    /// Sets the active drop shadow for subsequent draws.
    pub fn set_drop_shadow(
        &mut self,
        offset_x: f64,
        offset_y: f64,
        radius: f64,
        color: Rgba8,
        opacity: f32,
    ) -> &mut Self {
        self.state.drop_shadow = Some((offset_x, offset_y, radius));
        self.commands.push(DrawCommand::SetDropShadow {
            offset_x,
            offset_y,
            radius,
            color,
            opacity,
        });
        self
    }

    /// Clears the active drop shadow.
    pub fn clear_drop_shadow(&mut self) -> &mut Self {
        self.state.drop_shadow = None;
        self.commands.push(DrawCommand::ClearDropShadow);
        self
    }

    /// Configures whether drop shadows ignore the current transform.
    pub fn set_shadows_ignore_transforms(&mut self, ignore: bool) -> &mut Self {
        self.state.shadows_ignore_transforms = ignore;
        self.commands
            .push(DrawCommand::SetShadowsIgnoreTransforms(ignore));
        self
    }

    /// Intersects subsequent draws with an axis-aligned rectangle.
    pub fn clip_rect(&mut self, rect: Rect) -> &mut Self {
        self.commands.push(DrawCommand::ClipRect(rect));
        self
    }

    /// Intersects subsequent draws with an analytic rounded rectangle.
    pub fn clip_rounded_rect(&mut self, rect: Rect, radii: RoundedRectRadii) -> &mut Self {
        self.commands
            .push(DrawCommand::ClipRoundedRect(rect, radii));
        self
    }

    /// Intersects subsequent draws with a vector path.
    pub fn clip_path(&mut self, path: BezPath, even_odd: bool) -> &mut Self {
        self.commands.push(DrawCommand::ClipPath { path, even_odd });
        self
    }

    /// Clears all active clip layers.
    pub fn reset_clip(&mut self) -> &mut Self {
        self.commands.push(DrawCommand::ResetClip);
        self
    }

    /// Begins a transparency layer with the given group opacity.
    pub fn begin_transparency_layer(&mut self, opacity: f32) -> &mut Self {
        self.saved.push(self.state.clone());
        self.state.drop_shadow = None;
        self.commands
            .push(DrawCommand::BeginTransparencyLayer(opacity));
        self
    }

    /// Begins a transparency layer with an explicit composite operator and blend mode.
    pub fn begin_transparency_layer_with_mode(
        &mut self,
        composite_operator: u8,
        blend_mode: u8,
    ) -> &mut Self {
        self.saved.push(self.state.clone());
        self.state.drop_shadow = None;
        self.commands
            .push(DrawCommand::BeginTransparencyLayerWithMode(
                composite_operator,
                blend_mode,
            ));
        self
    }

    /// Ends the innermost transparency layer.
    pub fn end_transparency_layer(&mut self) -> &mut Self {
        if let Some(prev) = self.saved.pop() {
            self.state = prev;
        }
        self.commands.push(DrawCommand::EndTransparencyLayer);
        self
    }

    /// Fills a rectangle using the current fill brush.
    pub fn fill_rect(&mut self, rect: Rect) -> &mut Self {
        self.record_fill_bounds(rect);
        self.commands.push(DrawCommand::FillRect(rect));
        self
    }

    /// Fills a rectangle with an explicit sRGB color.
    pub fn fill_rect_with_color(&mut self, rect: Rect, color: Rgba8) -> &mut Self {
        self.record_fill_bounds(rect);
        self.commands
            .push(DrawCommand::FillRectWithColor(rect, color));
        self
    }

    /// Fills a rectangle with an explicit wide-gamut / HDR color.
    pub fn fill_rect_with_color_f32(&mut self, rect: Rect, color: ColorF32) -> &mut Self {
        self.record_fill_bounds(rect);
        self.commands
            .push(DrawCommand::FillRectWithColorF32(rect, color));
        self
    }

    /// Fills a rectangle with an explicit gradient.
    pub fn fill_gradient(
        &mut self,
        rect: Rect,
        definition: GradientDefinition,
        gradient_space_transform: Transform2d,
    ) -> &mut Self {
        self.record_fill_bounds(rect);
        self.commands.push(DrawCommand::FillGradient(
            rect,
            definition,
            gradient_space_transform,
        ));
        self
    }

    /// Strokes a rectangle with explicit line width.
    pub fn stroke_rect(&mut self, rect: Rect, width: f64) -> &mut Self {
        self.record_stroke_bounds(rect, width);
        self.commands.push(DrawCommand::StrokeRect(rect, width));
        self
    }

    /// Strokes a line segment using the current stroke state.
    pub fn draw_line(&mut self, start: Point, end: Point) -> &mut Self {
        let bbox = Rect::from_points(start, end);
        self.record_stroke_bounds(bbox, self.state.stroke_width);
        self.commands.push(DrawCommand::DrawLine(start, end));
        self
    }

    /// Fills an ellipse bounded by `rect`.
    pub fn fill_ellipse(&mut self, rect: Rect) -> &mut Self {
        self.record_fill_bounds(rect);
        self.commands.push(DrawCommand::FillEllipse(rect));
        self
    }

    /// Strokes an ellipse bounded by `rect`.
    pub fn stroke_ellipse(&mut self, rect: Rect) -> &mut Self {
        self.record_stroke_bounds(rect, self.state.stroke_width);
        self.commands.push(DrawCommand::StrokeEllipse(rect));
        self
    }

    /// Fills an analytic rounded rectangle.
    pub fn fill_rounded_rect(&mut self, rect: Rect, radii: RoundedRectRadii) -> &mut Self {
        self.record_fill_bounds(rect);
        self.commands
            .push(DrawCommand::FillRoundedRect(rect, radii));
        self
    }

    /// Strokes an analytic rounded rectangle.
    pub fn stroke_rounded_rect(
        &mut self,
        rect: Rect,
        radii: RoundedRectRadii,
        line_width: f64,
    ) -> &mut Self {
        self.record_stroke_bounds(rect, line_width);
        self.commands
            .push(DrawCommand::StrokeRoundedRect(rect, radii, line_width));
        self
    }

    /// Draws an analytic CSS box shadow (outer or inset).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors CherenkovScene::draw_box_shadow directly"
    )]
    pub fn draw_box_shadow(
        &mut self,
        rect: Rect,
        radii: RoundedRectRadii,
        offset_x: f64,
        offset_y: f64,
        blur_radius: f64,
        spread: f64,
        color: ColorF32,
        inset: bool,
    ) -> &mut Self {
        let base = transform_rect_bounds(rect, self.state.transform);
        let bounds = if inset {
            base.inflate(2.0, 2.0)
        } else {
            let scale = max_transform_scale(self.state.transform);
            let shifted = transform_rect_bounds(
                Rect::new(
                    rect.x0 + offset_x,
                    rect.y0 + offset_y,
                    rect.x1 + offset_x,
                    rect.y1 + offset_y,
                ),
                self.state.transform,
            );
            let margin = (blur_radius * 2.0 + spread.abs()) * scale + 4.0;
            base.union(shifted.inflate(margin, margin))
        };
        self.extend_dirty_bounds(bounds);
        self.commands.push(DrawCommand::DrawBoxShadow {
            rect,
            radii,
            offset_x,
            offset_y,
            blur_radius,
            spread,
            color,
            inset,
        });
        self
    }

    /// Fills a vector path using either non-zero or even-odd winding.
    pub fn fill_path(&mut self, path: BezPath, even_odd: bool) -> &mut Self {
        self.record_fill_bounds(path.bounding_box());
        self.commands.push(DrawCommand::FillPath { path, even_odd });
        self
    }

    /// Strokes a vector path using the current stroke state.
    pub fn stroke_path(&mut self, path: BezPath) -> &mut Self {
        self.record_stroke_bounds(path.bounding_box(), self.state.stroke_width);
        self.commands.push(DrawCommand::StrokePath(path));
        self
    }

    /// Draws a direct Phase B GPU glyph run.
    pub fn draw_glyph_run(
        &mut self,
        font_id: u64,
        font_size: f32,
        glyphs: Vec<PositionedGlyph>,
        variations: Vec<VariationSetting>,
        synthetic_oblique_skew: f32,
        synthetic_bold_px: f32,
    ) -> &mut Self {
        if let Some(glyph_rect) =
            glyph_run_bounds(&glyphs, font_size, synthetic_bold_px, self.state.transform)
        {
            self.extend_dirty_bounds(glyph_rect);
        }
        self.commands.push(DrawCommand::DrawGlyphRun {
            font_id,
            font_size,
            glyphs,
            variations,
            synthetic_oblique_skew,
            synthetic_bold_px,
        });
        self
    }

    /// Clears a rectangle using Porter-Duff clear semantics.
    pub fn clear_rect(&mut self, rect: Rect) -> &mut Self {
        let bounds = transform_rect_bounds(rect, self.state.transform).inflate(1.0, 1.0);
        self.extend_dirty_bounds(bounds);
        self.commands.push(DrawCommand::ClearRect(rect));
        self
    }

    fn record_fill_bounds(&mut self, local_rect: Rect) {
        let base = transform_rect_bounds(local_rect, self.state.transform).inflate(1.0, 1.0);
        let bounds = self.expand_with_drop_shadow(base);
        self.extend_dirty_bounds(bounds);
    }

    fn record_stroke_bounds(&mut self, local_rect: Rect, width: f64) {
        let scale = max_transform_scale(self.state.transform);
        let miter = self.state.miter_limit.max(1.0);
        let pad = (width.abs() * 0.5 * miter) * scale + 2.0;
        let base = transform_rect_bounds(local_rect, self.state.transform).inflate(pad, pad);
        let bounds = self.expand_with_drop_shadow(base);
        self.extend_dirty_bounds(bounds);
    }

    fn expand_with_drop_shadow(&self, base: Rect) -> Rect {
        let Some((ox, oy, radius)) = self.state.drop_shadow else {
            return base;
        };
        let (dx, dy, blur_pad) = if self.state.shadows_ignore_transforms {
            (ox, oy, radius * 2.0 + 4.0)
        } else {
            let coeffs = self.state.transform.as_coeffs();
            let scale = max_transform_scale(self.state.transform);
            (
                coeffs[0] * ox + coeffs[2] * oy,
                coeffs[1] * ox + coeffs[3] * oy,
                radius * 2.0 * scale + 4.0,
            )
        };
        let shifted = Rect::new(base.x0 + dx, base.y0 + dy, base.x1 + dx, base.y1 + dy)
            .inflate(blur_pad, blur_pad);
        base.union(shifted)
    }

    fn extend_dirty_bounds(&mut self, bounds: Rect) {
        if !rect_is_finite(bounds) {
            return;
        }
        self.dirty_bounds = Some(match self.dirty_bounds {
            Some(existing) => existing.union(bounds),
            None => bounds,
        });
    }

    fn replay_into_scene(&self, scene: &mut CherenkovScene, viewport: TileViewport) {
        let tile_offset = Transform2d {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: -viewport.origin_x(),
            f: -viewport.origin_y(),
        };
        scene.set_transform(tile_offset);
        for command in &self.commands {
            replay_command(scene, command, tile_offset);
        }
    }
}

#[allow(clippy::too_many_lines)]
fn replay_command(scene: &mut CherenkovScene, command: &DrawCommand, tile_offset: Transform2d) {
    match command {
        DrawCommand::Save => scene.save(),
        DrawCommand::Restore => scene.restore(),
        DrawCommand::Translate(x, y) => scene.translate(*x, *y),
        DrawCommand::Rotate(radians) => scene.rotate(*radians),
        DrawCommand::Scale(x, y) => scene.scale(*x, *y),
        DrawCommand::SetTransform(transform) => {
            scene.set_transform(tile_offset);
            scene.concatenate_transform(*transform);
        }
        DrawCommand::ConcatenateTransform(transform) => scene.concatenate_transform(*transform),
        DrawCommand::SetFillColor(color) => scene.set_fill_color(*color),
        DrawCommand::SetFillColorF32(color) => scene.set_fill_color_f32(*color),
        DrawCommand::SetFillGradient(def, tf) => scene.set_fill_gradient(def.clone(), *tf),
        DrawCommand::SetStrokeColor(color) => scene.set_stroke_color(*color),
        DrawCommand::SetStrokeColorF32(color) => scene.set_stroke_color_f32(*color),
        DrawCommand::SetStrokeGradient(def, tf) => scene.set_stroke_gradient(def.clone(), *tf),
        DrawCommand::SetStrokeWidth(width) => scene.set_stroke_width(*width),
        DrawCommand::SetLineCap(cap) => scene.set_line_cap(*cap),
        DrawCommand::SetLineJoin(join) => scene.set_line_join(*join),
        DrawCommand::SetMiterLimit(limit) => scene.set_miter_limit(*limit),
        DrawCommand::SetLineDash(pattern, offset) => scene.set_line_dash(pattern.clone(), *offset),
        DrawCommand::SetCompositeMode(op, blend) => scene.set_composite_mode(*op, *blend),
        DrawCommand::SetAlpha(alpha) => scene.set_alpha(*alpha),
        DrawCommand::SetDropShadow {
            offset_x,
            offset_y,
            radius,
            color,
            opacity,
        } => scene.set_drop_shadow(*offset_x, *offset_y, *radius, *color, *opacity),
        DrawCommand::ClearDropShadow => scene.clear_drop_shadow(),
        DrawCommand::SetShadowsIgnoreTransforms(ignore) => {
            scene.set_shadows_ignore_transforms(*ignore);
        }
        DrawCommand::ClipRect(rect) => scene.clip_rect(*rect),
        DrawCommand::ClipRoundedRect(rect, radii) => scene.clip_rounded_rect(*rect, *radii),
        DrawCommand::ClipPath { path, even_odd } => {
            replay_path(scene, path);
            scene.clip_path(*even_odd);
        }
        DrawCommand::ResetClip => scene.reset_clip(),
        DrawCommand::BeginTransparencyLayer(opacity) => scene.begin_transparency_layer(*opacity),
        DrawCommand::BeginTransparencyLayerWithMode(op, blend) => {
            scene.begin_transparency_layer_with_mode(*op, *blend);
        }
        DrawCommand::EndTransparencyLayer => scene.end_transparency_layer(),
        DrawCommand::FillRect(rect) => scene.fill_rect(*rect),
        DrawCommand::FillRectWithColor(rect, color) => scene.fill_rect_with_color(*rect, *color),
        DrawCommand::FillRectWithColorF32(rect, color) => {
            scene.fill_rect_with_color_f32(*rect, *color);
        }
        DrawCommand::FillGradient(rect, def, tf) => scene.fill_gradient(*rect, def.clone(), *tf),
        DrawCommand::StrokeRect(rect, width) => scene.stroke_rect(*rect, *width),
        DrawCommand::DrawLine(start, end) => scene.draw_line(*start, *end),
        DrawCommand::FillEllipse(rect) => scene.fill_ellipse(*rect),
        DrawCommand::StrokeEllipse(rect) => scene.stroke_ellipse(*rect),
        DrawCommand::FillRoundedRect(rect, radii) => scene.fill_rounded_rect(*rect, *radii),
        DrawCommand::StrokeRoundedRect(rect, radii, line_width) => {
            scene.stroke_rounded_rect(*rect, *radii, *line_width);
        }
        DrawCommand::DrawBoxShadow {
            rect,
            radii,
            offset_x,
            offset_y,
            blur_radius,
            spread,
            color,
            inset,
        } => scene.draw_box_shadow(
            *rect,
            *radii,
            *offset_x,
            *offset_y,
            *blur_radius,
            *spread,
            *color,
            *inset,
        ),
        DrawCommand::FillPath { path, even_odd } => {
            replay_path(scene, path);
            scene.fill_path(*even_odd);
        }
        DrawCommand::StrokePath(path) => {
            replay_path(scene, path);
            scene.stroke_path();
        }
        DrawCommand::DrawGlyphRun {
            font_id,
            font_size,
            glyphs,
            variations,
            synthetic_oblique_skew,
            synthetic_bold_px,
        } => scene.draw_glyph_run(
            *font_id,
            *font_size,
            glyphs,
            variations,
            *synthetic_oblique_skew,
            *synthetic_bold_px,
        ),
        DrawCommand::ClearRect(rect) => scene.clear_rect(*rect),
    }
}

fn replay_path(scene: &mut CherenkovScene, path: &BezPath) {
    scene.begin_path();
    for el in path.elements() {
        match *el {
            cherenkov::kurbo::PathEl::MoveTo(p) => scene.path_move_to(p),
            cherenkov::kurbo::PathEl::LineTo(p) => scene.path_line_to(p),
            cherenkov::kurbo::PathEl::QuadTo(c, p) => scene.path_quad_to(c, p),
            cherenkov::kurbo::PathEl::CurveTo(c1, c2, p) => scene.path_curve_to(c1, c2, p),
            cherenkov::kurbo::PathEl::ClosePath => scene.path_close(),
        }
    }
}

struct TileSlot {
    rect: TileRect,
    texture: PageTexture,
    byte_size: u64,
    generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MountedTileEntry {
    layer_id: CompositorLayerId,
    owner_process: WebContentProcessId,
    parent_layer: Option<CompositorLayerId>,
    generation: u64,
}

/// GPU-only tiled canvas backed by lazily allocated [`PageTexture`] tiles.
///
/// Every tile renders exclusively on the GPU through [`RenderRuntime`]
/// (Cherenkov), with zero CPU rasterization fallback. Unallocated tiles
/// represent transparent black pixels and consume zero GPU memory until a
/// draw operation intersects them.
pub struct TiledCanvas {
    config: TiledCanvasConfig,
    grid: TiledCanvasGrid,
    device_limit: u32,
    tiles: BTreeMap<TileCoord, TileSlot>,
    allocated_bytes: u64,
    mounted: HashMap<TileCoord, MountedTileEntry>,
}

impl TiledCanvas {
    /// Creates a new lazily allocated GPU tiled canvas validated against
    /// `runtime.max_texture_dimension_2d()`.
    ///
    /// No GPU tile textures are allocated until a render operation touches them.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError`] if dimensions, tile limits, pixel format,
    /// headroom, or budgets are invalid.
    pub fn new(
        runtime: &RenderRuntime,
        config: TiledCanvasConfig,
    ) -> Result<Self, TiledCanvasError> {
        let device_limit = runtime.max_texture_dimension_2d();
        let grid = config.validate(device_limit)?;
        debug!(
            width = config.width,
            height = config.height,
            tile_limit = config.tile_limit,
            tile_width = grid.tile_width(),
            tile_height = grid.tile_height(),
            cols = grid.cols(),
            rows = grid.rows(),
            format = ?config.format,
            "created GPU-only TiledCanvas"
        );
        Ok(Self {
            config,
            grid,
            device_limit,
            tiles: BTreeMap::new(),
            allocated_bytes: 0,
            mounted: HashMap::new(),
        })
    }

    /// Returns the validated configuration of this tiled canvas.
    pub const fn config(&self) -> TiledCanvasConfig {
        self.config
    }

    /// Returns the tile grid geometry.
    pub const fn grid(&self) -> TiledCanvasGrid {
        self.grid
    }

    /// Returns the hardware `max_texture_dimension_2d` recorded at creation.
    pub const fn device_max_texture_dimension(&self) -> u32 {
        self.device_limit
    }

    /// Returns the number of currently allocated GPU tiles.
    pub fn allocated_tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Returns the total GPU bytes currently allocated across resident tiles.
    pub const fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    /// Returns `true` if `coord` currently has a resident GPU [`PageTexture`].
    pub fn is_tile_allocated(&self, coord: TileCoord) -> bool {
        self.tiles.contains_key(&coord)
    }

    /// Returns a reference to the resident GPU [`PageTexture`] for `coord`, if
    /// allocated.
    pub fn tile_texture(&self, coord: TileCoord) -> Option<&PageTexture> {
        self.tiles.get(&coord).map(|slot| &slot.texture)
    }

    /// Returns the coordinates of all currently allocated tiles in row-major order.
    pub fn allocated_coords(&self) -> Vec<TileCoord> {
        self.tiles.keys().copied().collect()
    }

    /// Returns the number of tiles currently mounted into [`PageCompositor`].
    pub fn mounted_tile_count(&self) -> usize {
        self.mounted.len()
    }

    /// Releases all resident GPU tiles, resetting the canvas to transparent
    /// black and reclaiming 100% of tile GPU memory.
    pub fn clear_all(&mut self) {
        self.tiles.clear();
        self.allocated_bytes = 0;
    }

    /// Renders tiles intersecting `dirty_region` (or all tiles when `None`) by
    /// invoking `build_tile_scene` once per intersected tile.
    ///
    /// Each callback receives a fresh [`CherenkovScene`] sized to the tile's
    /// exact pixel extent along with its [`TileViewport`]. Use
    /// `viewport.origin_x()` / `viewport.origin_y()` (or
    /// `scene.translate(-viewport.origin_x(), -viewport.origin_y())`) to map
    /// full-canvas coordinates into tile-local space.
    ///
    /// When `preserve_contents` is `false`, any previously allocated tiles
    /// outside `dirty_region` are released (becoming transparent black) so
    /// stale pixels never remain.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError::MemoryBudgetExceeded`] or
    /// [`TiledCanvasError::TileBudgetExceeded`] before allocating any new GPU
    /// textures if the operation would exceed configured limits, or
    /// [`TiledCanvasError::Render`] if Cherenkov fails to render a tile.
    pub fn render_tiles<F>(
        &mut self,
        runtime: &mut RenderRuntime,
        dirty_region: Option<TileRect>,
        preserve_contents: bool,
        mut build_tile_scene: F,
    ) -> Result<Vec<TileCoord>, TiledCanvasError>
    where
        F: FnMut(&mut CherenkovScene, TileViewport),
    {
        let target_region = dirty_region.unwrap_or_else(|| self.grid.canvas_rect());
        let coords = self.plan_tiles_for_region(target_region, preserve_contents)?;
        if !preserve_contents {
            self.release_tiles_not_in(&coords);
        }
        if coords.is_empty() {
            return Ok(Vec::new());
        }

        let mut rendered = Vec::with_capacity(coords.len());
        for coord in coords {
            let Some(viewport) = self.grid.tile_viewport(coord) else {
                continue;
            };
            let Some(extent) = viewport.rect.page_extent() else {
                continue;
            };
            let mut scene = CherenkovScene::new(extent);
            build_tile_scene(&mut scene, viewport);
            let submission = scene.finish_submission();
            self.validate_submission_filtered_images(&submission)?;
            self.render_tile_submission(runtime, coord, &submission, preserve_contents)?;
            rendered.push(coord);
        }
        Ok(rendered)
    }

    /// Renders a pre-recorded [`TiledDrawBatch`] across every tile intersected
    /// by its dirty bounding box.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError`] on invalid region, budget overflow, or GPU
    /// render failure.
    pub fn render_batch(
        &mut self,
        runtime: &mut RenderRuntime,
        batch: &TiledDrawBatch,
        preserve_contents: bool,
    ) -> Result<Vec<TileCoord>, TiledCanvasError> {
        let dirty_region = match batch.dirty_bounds() {
            Some(bounds) => self.grid.clamp_f64_rect(bounds)?,
            None => None,
        };
        let Some(region) = dirty_region else {
            if !preserve_contents {
                self.clear_all();
            }
            return Ok(Vec::new());
        };
        self.render_batch_in_region(runtime, batch, Some(region), preserve_contents)
    }

    /// Renders a pre-recorded [`TiledDrawBatch`] restricted to an explicit
    /// `dirty_region` (or the entire canvas when `None`).
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError`] on budget overflow or GPU render failure.
    pub fn render_batch_in_region(
        &mut self,
        runtime: &mut RenderRuntime,
        batch: &TiledDrawBatch,
        dirty_region: Option<TileRect>,
        preserve_contents: bool,
    ) -> Result<Vec<TileCoord>, TiledCanvasError> {
        if batch.is_empty() {
            if !preserve_contents {
                self.clear_all();
            }
            return Ok(Vec::new());
        }
        self.render_tiles(
            runtime,
            dirty_region,
            preserve_contents,
            |scene, viewport| {
                batch.replay_into_scene(scene, viewport);
            },
        )
    }

    /// Translates and renders a full-canvas [`SceneSubmission`] across every
    /// intersected GPU tile.
    ///
    /// Equivalent to [`Self::render_submission_with_origin`] with origin
    /// `(0.0, 0.0)`.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError`] if a deferred filtered image exceeds the
    /// GPU texture limit, budgets are exceeded, or tile rendering fails.
    pub fn render_submission(
        &mut self,
        runtime: &mut RenderRuntime,
        submission: &SceneSubmission,
        dirty_region: Option<TileRect>,
        preserve_contents: bool,
    ) -> Result<Vec<TileCoord>, TiledCanvasError> {
        self.render_submission_with_origin(
            runtime,
            submission,
            (0.0, 0.0),
            dirty_region,
            preserve_contents,
        )
    }

    /// Translates and renders a [`SceneSubmission`] placed at full-canvas
    /// `origin = (origin_x, origin_y)` across every intersected GPU tile.
    ///
    /// When `dirty_region` is `None`, conservative bounds are inferred directly
    /// from the lowered `SceneProgram` so untouched tiles on oversized canvases
    /// remain unallocated.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError`] for non-finite origin, oversized deferred
    /// filtered images, budget overflow, or GPU render failure.
    pub fn render_submission_with_origin(
        &mut self,
        runtime: &mut RenderRuntime,
        submission: &SceneSubmission,
        origin: (f64, f64),
        dirty_region: Option<TileRect>,
        preserve_contents: bool,
    ) -> Result<Vec<TileCoord>, TiledCanvasError> {
        if !origin.0.is_finite() || !origin.1.is_finite() {
            return Err(TiledCanvasError::InvalidRegion);
        }
        self.validate_submission_filtered_images(submission)?;

        if submission.program.ops.is_empty() {
            if !preserve_contents {
                self.clear_all();
            }
            return Ok(Vec::new());
        }

        let target_region = match dirty_region {
            Some(region) => Some(region),
            None => match estimate_program_bounds(&submission.program.ops) {
                ProgramBounds::Empty => None,
                ProgramBounds::Unbounded => Some(self.grid.canvas_rect()),
                ProgramBounds::Rect(bounds) => {
                    let shifted = Rect::new(
                        bounds.x0 + origin.0,
                        bounds.y0 + origin.1,
                        bounds.x1 + origin.0,
                        bounds.y1 + origin.1,
                    );
                    self.grid.clamp_f64_rect(shifted)?
                }
            },
        };

        let Some(region) = target_region else {
            if !preserve_contents {
                self.clear_all();
            }
            return Ok(Vec::new());
        };

        let coords = self.plan_tiles_for_region(region, preserve_contents)?;
        if !preserve_contents {
            self.release_tiles_not_in(&coords);
        }
        if coords.is_empty() {
            return Ok(Vec::new());
        }

        let mut rendered = Vec::with_capacity(coords.len());
        for coord in coords {
            let Some(tile_rect) = self.grid.tile_rect(coord) else {
                continue;
            };
            let Some(tile_extent) = tile_rect.page_extent() else {
                continue;
            };
            let delta = Affine::translate((
                origin.0 - f64::from(tile_rect.x),
                origin.1 - f64::from(tile_rect.y),
            ));
            let tile_submission = SceneSubmission {
                extent: tile_extent,
                program: translate_scene_program(&submission.program, delta),
                filtered_images: submission.filtered_images.clone(),
            };
            self.render_tile_submission(runtime, coord, &tile_submission, preserve_contents)?;
            rendered.push(coord);
        }
        Ok(rendered)
    }

    /// Clears a full-canvas rectangle across all intersected tiles.
    ///
    /// Unallocated tiles are already transparent and remain unallocated.
    /// Allocated tiles completely covered by `rect` are released immediately
    /// without a GPU render pass; partially covered resident tiles execute a
    /// GPU `clear_rect` pass with `preserve_contents = true`.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError::InvalidRegion`] for non-finite coordinates
    /// or [`TiledCanvasError::Render`] if a tile clear pass fails.
    pub fn clear_rect(
        &mut self,
        runtime: &mut RenderRuntime,
        rect: Rect,
    ) -> Result<Vec<TileCoord>, TiledCanvasError> {
        let Some(clamped) = self.grid.clamp_f64_rect(rect)? else {
            return Ok(Vec::new());
        };
        let normalized = rect.abs();
        let mut affected = Vec::new();
        let candidates = self.grid.tiles_in_rect(clamped);

        for coord in candidates {
            if !self.tiles.contains_key(&coord) {
                continue;
            }
            let Some(tile_rect) = self.grid.tile_rect(coord) else {
                continue;
            };
            let tile_bounds = tile_rect.to_kurbo_rect();
            let fully_covered = normalized.x0 <= tile_bounds.x0
                && normalized.y0 <= tile_bounds.y0
                && normalized.x1 >= tile_bounds.x1
                && normalized.y1 >= tile_bounds.y1;
            if fully_covered {
                self.release_tile(coord);
                affected.push(coord);
                continue;
            }
            let local_rect = Rect::new(
                normalized.x0 - tile_bounds.x0,
                normalized.y0 - tile_bounds.y0,
                normalized.x1 - tile_bounds.x0,
                normalized.y1 - tile_bounds.y0,
            );
            let Some(extent) = tile_rect.page_extent() else {
                continue;
            };
            let mut scene = CherenkovScene::new(extent);
            scene.clear_rect(local_rect);
            let submission = scene.finish_submission();
            self.render_tile_submission(runtime, coord, &submission, true)?;
            affected.push(coord);
        }

        Ok(affected)
    }

    /// Reads back an arbitrary cross-tile pixel subrectangle on demand into a
    /// tightly packed byte buffer (`rect.width * rect.height * bytes_per_pixel`).
    ///
    /// Unallocated tiles intersecting `rect` contribute zeroed transparent bytes
    /// without triggering GPU allocation. All intersecting resident tiles are
    /// copied in a single batched command submission.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError::EmptyReadbackRect`],
    /// [`TiledCanvasError::ReadbackOutOfBounds`],
    /// [`TiledCanvasError::ReadbackOverflow`], or
    /// [`TiledCanvasError::ReadbackFailed`].
    pub fn readback_subrect(
        &self,
        runtime: &RenderRuntime,
        rect: TileRect,
    ) -> Result<Vec<u8>, TiledCanvasError> {
        let canvas_size = (self.grid.canvas_width(), self.grid.canvas_height());
        if rect.is_empty() {
            return Err(TiledCanvasError::EmptyReadbackRect { rect });
        }
        if rect.right() > u64::from(canvas_size.0) || rect.bottom() > u64::from(canvas_size.1) {
            return Err(TiledCanvasError::ReadbackOutOfBounds { rect, canvas_size });
        }

        let bpp = bytes_per_pixel_u32(self.config.format);
        let dst_row_bytes = usize::try_from(u64::from(rect.width) * u64::from(bpp))
            .map_err(|_| TiledCanvasError::ReadbackOverflow { rect })?;
        let total_bytes = dst_row_bytes
            .checked_mul(
                usize::try_from(rect.height)
                    .map_err(|_| TiledCanvasError::ReadbackOverflow { rect })?,
            )
            .ok_or(TiledCanvasError::ReadbackOverflow { rect })?;

        let mut output = vec![0_u8; total_bytes];
        let coords = self.grid.tiles_in_rect(rect);

        let mut pending = Vec::new();
        let mut encoder =
            runtime
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Monel TiledCanvas readback encoder"),
                });

        for coord in coords {
            let Some(slot) = self.tiles.get(&coord) else {
                continue;
            };
            if let Some(copy) =
                enqueue_tile_readback(runtime.device(), &mut encoder, slot, rect, bpp)?
            {
                pending.push(copy);
            }
        }

        if pending.is_empty() {
            return Ok(output);
        }

        runtime.queue().submit([encoder.finish()]);
        complete_tile_readbacks(
            runtime.device(),
            pending,
            rect,
            bpp,
            dst_row_bytes,
            &mut output,
        )?;
        Ok(output)
    }

    /// Reads back an arbitrary cross-tile subrectangle of an `Rgba16F` tiled
    /// canvas into unpacked `[f32; 4]` linear HDR pixels.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError::UnsupportedFormat`] if this canvas is not
    /// `PixelFormat::Rgba16F`, or any readback error from [`Self::readback_subrect`].
    pub fn readback_subrect_rgba16f(
        &self,
        runtime: &RenderRuntime,
        rect: TileRect,
    ) -> Result<Vec<[f32; 4]>, TiledCanvasError> {
        if self.config.format != PixelFormat::Rgba16F {
            return Err(TiledCanvasError::UnsupportedFormat(self.config.format));
        }
        let raw = self.readback_subrect(runtime, rect)?;
        Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| {
                [
                    f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
                    f16_bits_to_f32(u16::from_le_bytes([chunk[2], chunk[3]])),
                    f16_bits_to_f32(u16::from_le_bytes([chunk[4], chunk[5]])),
                    f16_bits_to_f32(u16::from_le_bytes([chunk[6], chunk[7]])),
                ]
            })
            .collect())
    }

    /// Mounts ONLY the resident tiles intersecting `viewport_rect` into
    /// [`PageCompositor`] as zero-copy `ExternalFrame::rgb` child layers.
    ///
    /// Each mounted tile layer is positioned at
    /// `Affine::translate((tile.x - viewport.x, tile.y - viewport.y))` under
    /// `parent_layer` (`None` for the compositor root). Previously mounted
    /// tiles that scrolled outside `viewport_rect` or were cleared are removed
    /// atomically in the same [`CompositorTransaction`].
    ///
    /// Both `compositor` and the [`RenderRuntime`] used to render this canvas
    /// must share the same `SharedDevice`.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError::LayerIdOverflow`] if a tile's derived layer
    /// identifier overflows `u64`, or [`TiledCanvasError::Compositor`] if the
    /// compositor rejects the transaction.
    pub fn mount_viewport_layers(
        &mut self,
        compositor: &PageCompositor,
        viewport_rect: TileRect,
        parent_layer: Option<CompositorLayerId>,
        owner_process: WebContentProcessId,
        base_layer_id: CompositorLayerId,
    ) -> Result<MountedTileLayers, TiledCanvasError> {
        let visible_coords: Vec<TileCoord> = self
            .grid
            .tiles_in_rect(viewport_rect)
            .into_iter()
            .filter(|coord| self.tiles.contains_key(coord))
            .collect();

        let mut tx = CompositorTransaction::new();
        let mut next_mounted = HashMap::with_capacity(visible_coords.len());
        let mut removed_count = 0_usize;
        let mut updated_count = 0_usize;

        let rgb_alpha = rgb_alpha_for(self.config.format);
        let frame_color = frame_color_for(self.config.format, self.config.color_space);

        // Identify tiles that left the viewport or need recreation because
        // their layer id / parent / owner changed.
        let mut desired_entries = Vec::with_capacity(visible_coords.len());
        for &coord in &visible_coords {
            let Some(slot) = self.tiles.get(&coord) else {
                continue;
            };
            let layer_id = self.derive_layer_id(base_layer_id, coord)?;
            desired_entries.push((
                coord,
                MountedTileEntry {
                    layer_id,
                    owner_process,
                    parent_layer,
                    generation: slot.generation,
                },
            ));
        }

        let desired_map: HashMap<TileCoord, MountedTileEntry> =
            desired_entries.iter().copied().collect();

        let mut old_coords: Vec<TileCoord> = self.mounted.keys().copied().collect();
        old_coords.sort_unstable();
        for old_coord in old_coords {
            let old = self.mounted[&old_coord];
            let keep_existing = desired_map.get(&old_coord).is_some_and(|desired| {
                desired.layer_id == old.layer_id
                    && desired.owner_process == old.owner_process
                    && desired.parent_layer == old.parent_layer
            });
            if !keep_existing {
                tx.remove_layer(old.layer_id);
                removed_count += 1;
            }
        }

        for (coord, desired) in desired_entries {
            let Some(slot) = self.tiles.get(&coord) else {
                continue;
            };
            let transform = Affine::translate((
                f64::from(slot.rect.x) - f64::from(viewport_rect.x),
                f64::from(slot.rect.y) - f64::from(viewport_rect.y),
            ));
            let existing = self.mounted.get(&coord).copied().filter(|old| {
                old.layer_id == desired.layer_id
                    && old.owner_process == desired.owner_process
                    && old.parent_layer == desired.parent_layer
            });
            if let Some(old) = existing {
                tx.set_transform(desired.layer_id, transform);
                if old.generation != desired.generation {
                    tx.attach_external_rgb_frame(
                        desired.layer_id,
                        slot.texture.texture().clone(),
                        rgb_alpha,
                        frame_color,
                    );
                    updated_count += 1;
                }
            } else {
                tx.create_layer(desired.layer_id, owner_process, parent_layer)
                    .set_transform(desired.layer_id, transform)
                    .attach_external_rgb_frame(
                        desired.layer_id,
                        slot.texture.texture().clone(),
                        rgb_alpha,
                        frame_color,
                    );
                updated_count += 1;
            }
            next_mounted.insert(coord, desired);
        }

        if !tx.is_empty() {
            compositor.commit(tx)?;
        }
        self.mounted = next_mounted;

        Ok(MountedTileLayers {
            mounted_tiles: visible_coords,
            updated_count,
            removed_count,
        })
    }

    /// Removes all tile layers previously mounted by [`Self::mount_viewport_layers`]
    /// from `compositor` in a single atomic transaction.
    ///
    /// # Errors
    ///
    /// Returns [`TiledCanvasError::Compositor`] if the transaction fails.
    pub fn unmount_layers(
        &mut self,
        compositor: &PageCompositor,
    ) -> Result<usize, TiledCanvasError> {
        if self.mounted.is_empty() {
            return Ok(0);
        }
        let mut tx = CompositorTransaction::new();
        let mut coords: Vec<TileCoord> = self.mounted.keys().copied().collect();
        coords.sort_unstable();
        for coord in &coords {
            tx.remove_layer(self.mounted[coord].layer_id);
        }
        compositor.commit(tx)?;
        let removed = self.mounted.len();
        self.mounted.clear();
        Ok(removed)
    }

    fn derive_layer_id(
        &self,
        base: CompositorLayerId,
        coord: TileCoord,
    ) -> Result<CompositorLayerId, TiledCanvasError> {
        let index = u64::from(coord.row)
            .checked_mul(u64::from(self.grid.cols()))
            .and_then(|v| v.checked_add(u64::from(coord.col)))
            .ok_or(TiledCanvasError::LayerIdOverflow {
                tile: coord,
                base_id: base,
            })?;
        let raw = base
            .get()
            .checked_add(index)
            .ok_or(TiledCanvasError::LayerIdOverflow {
                tile: coord,
                base_id: base,
            })?;
        let nz = NonZeroU64::new(raw).ok_or(TiledCanvasError::LayerIdOverflow {
            tile: coord,
            base_id: base,
        })?;
        Ok(CompositorLayerId::new(nz))
    }

    fn validate_submission_filtered_images(
        &self,
        submission: &SceneSubmission,
    ) -> Result<(), TiledCanvasError> {
        for image in &submission.filtered_images {
            let width = image.width.get();
            let height = image.height.get();
            if width > self.device_limit || height > self.device_limit {
                return Err(TiledCanvasError::OversizedFilteredImage {
                    width,
                    height,
                    device_limit: self.device_limit,
                });
            }
        }
        Ok(())
    }

    /// Validates tile count and GPU byte budgets atomically before allocating
    /// any new tiles for `region`.
    fn plan_tiles_for_region(
        &self,
        region: TileRect,
        preserve_contents: bool,
    ) -> Result<Vec<TileCoord>, TiledCanvasError> {
        let Some((cols, rows)) = self.grid.tile_range_in_rect(region) else {
            return Ok(Vec::new());
        };
        let col_count = u64::from(*cols.end()) - u64::from(*cols.start()) + 1;
        let row_count = u64::from(*rows.end()) - u64::from(*rows.start()) + 1;
        let total_in_region = col_count.saturating_mul(row_count);
        let first_coord = TileCoord::new(*cols.start(), *rows.start());

        // Fast O(1) guard before allocating a coordinate list for gigantic regions.
        let max_tiles_u64 = u64::try_from(self.config.max_resident_tiles).unwrap_or(u64::MAX);
        if total_in_region > max_tiles_u64 {
            let requested_tiles = usize::try_from(total_in_region).unwrap_or(usize::MAX);
            return Err(TiledCanvasError::TileBudgetExceeded {
                tile: first_coord,
                requested_tiles,
                allocated_tiles: self.tiles.len(),
                max_resident_tiles: self.config.max_resident_tiles,
            });
        }

        let coords = self.grid.tiles_in_rect(region);

        // Compute base usage after releasing tiles outside `coords` when
        // `preserve_contents == false`.
        let (base_tiles, base_bytes) = if preserve_contents {
            (self.tiles.len(), self.allocated_bytes)
        } else {
            let mut kept_tiles = 0_usize;
            let mut kept_bytes = 0_u64;
            for &coord in &coords {
                if let Some(slot) = self.tiles.get(&coord) {
                    kept_tiles += 1;
                    kept_bytes = kept_bytes.saturating_add(slot.byte_size);
                }
            }
            (kept_tiles, kept_bytes)
        };

        let mut new_tiles = 0_usize;
        let mut new_bytes = 0_u64;
        for &coord in &coords {
            if self.tiles.contains_key(&coord) {
                continue;
            }
            let rect = self
                .grid
                .tile_rect(coord)
                .expect("planned tile coordinate must exist in grid");
            let tile_bytes = rect.byte_size(self.config.format).ok_or(
                TiledCanvasError::MemoryBudgetExceeded {
                    tile: coord,
                    requested_bytes: u64::MAX,
                    allocated_bytes: base_bytes,
                    max_total_bytes: self.config.max_total_bytes,
                },
            )?;
            new_tiles += 1;
            new_bytes = new_bytes.saturating_add(tile_bytes);
            if base_tiles + new_tiles > self.config.max_resident_tiles {
                return Err(TiledCanvasError::TileBudgetExceeded {
                    tile: coord,
                    requested_tiles: new_tiles,
                    allocated_tiles: base_tiles,
                    max_resident_tiles: self.config.max_resident_tiles,
                });
            }
            if base_bytes.saturating_add(new_bytes) > self.config.max_total_bytes {
                return Err(TiledCanvasError::MemoryBudgetExceeded {
                    tile: coord,
                    requested_bytes: new_bytes,
                    allocated_bytes: base_bytes,
                    max_total_bytes: self.config.max_total_bytes,
                });
            }
        }

        Ok(coords)
    }

    fn release_tile(&mut self, coord: TileCoord) {
        if let Some(slot) = self.tiles.remove(&coord) {
            self.allocated_bytes = self.allocated_bytes.saturating_sub(slot.byte_size);
        }
    }

    fn release_tiles_not_in(&mut self, keep: &[TileCoord]) {
        if self.tiles.is_empty() {
            return;
        }
        let keep_set: std::collections::HashSet<TileCoord> = keep.iter().copied().collect();
        let mut removed_bytes = 0_u64;
        self.tiles.retain(|coord, slot| {
            let keep_it = keep_set.contains(coord);
            if !keep_it {
                removed_bytes = removed_bytes.saturating_add(slot.byte_size);
            }
            keep_it
        });
        self.allocated_bytes = self.allocated_bytes.saturating_sub(removed_bytes);
    }

    fn render_tile_submission(
        &mut self,
        runtime: &mut RenderRuntime,
        coord: TileCoord,
        submission: &SceneSubmission,
        preserve_contents: bool,
    ) -> Result<(), TiledCanvasError> {
        if let Some(slot) = self.tiles.get_mut(&coord) {
            runtime
                .render_with_color_space(
                    submission,
                    &slot.texture,
                    self.config.format,
                    self.config.color_space,
                    self.config.headroom,
                    preserve_contents,
                )
                .map_err(|source| TiledCanvasError::Render {
                    tile: coord,
                    source,
                })?;
            slot.generation = slot.generation.wrapping_add(1);
            return Ok(());
        }

        let rect = self
            .grid
            .tile_rect(coord)
            .expect("render tile coordinate must exist in grid");
        let size = rect
            .render_size()
            .expect("grid tile rectangle must have non-zero size");
        let byte_size = rect
            .byte_size(self.config.format)
            .expect("validated tile byte size fits u64");
        let label = format!("Monel TiledCanvas tile ({}, {})", coord.col, coord.row);
        let texture = PageTexture::new_with_format(
            runtime.device(),
            size,
            Some(&label),
            self.config.format.wgpu_format(),
        );

        // Render into the freshly created tile BEFORE inserting it into
        // `self.tiles` / `self.allocated_bytes` so a render error never leaks
        // an uninitialized texture or misleads subsequent `preserve_contents`
        // passes into snapshotting garbage.
        runtime
            .render_with_color_space(
                submission,
                &texture,
                self.config.format,
                self.config.color_space,
                self.config.headroom,
                false,
            )
            .map_err(|source| TiledCanvasError::Render {
                tile: coord,
                source,
            })?;

        self.allocated_bytes = self.allocated_bytes.saturating_add(byte_size);
        self.tiles.insert(
            coord,
            TileSlot {
                rect,
                texture,
                byte_size,
                generation: 1,
            },
        );
        Ok(())
    }
}

struct PendingTileCopy {
    overlap: TileRect,
    buffer: wgpu::Buffer,
    unpadded_bytes_per_row: usize,
    padded_bytes_per_row: usize,
}

fn enqueue_tile_readback(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    slot: &TileSlot,
    rect: TileRect,
    bpp: u32,
) -> Result<Option<PendingTileCopy>, TiledCanvasError> {
    let Some(overlap) = slot.rect.intersect(rect) else {
        return Ok(None);
    };
    let unpadded = u32::try_from(u64::from(overlap.width) * u64::from(bpp))
        .map_err(|_| TiledCanvasError::ReadbackOverflow { rect })?;
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded
        .div_ceil(alignment)
        .checked_mul(alignment)
        .ok_or(TiledCanvasError::ReadbackOverflow { rect })?;
    let staging_size = u64::from(padded)
        .checked_mul(u64::from(overlap.height))
        .ok_or(TiledCanvasError::ReadbackOverflow { rect })?;

    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Monel TiledCanvas readback staging"),
        size: staging_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: slot.texture.texture(),
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: overlap.x - slot.rect.x,
                y: overlap.y - slot.rect.y,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(overlap.height),
            },
        },
        wgpu::Extent3d {
            width: overlap.width,
            height: overlap.height,
            depth_or_array_layers: 1,
        },
    );
    Ok(Some(PendingTileCopy {
        overlap,
        buffer,
        unpadded_bytes_per_row: usize::try_from(unpadded)
            .map_err(|_| TiledCanvasError::ReadbackOverflow { rect })?,
        padded_bytes_per_row: usize::try_from(padded)
            .map_err(|_| TiledCanvasError::ReadbackOverflow { rect })?,
    }))
}

fn complete_tile_readbacks(
    device: &wgpu::Device,
    pending: Vec<PendingTileCopy>,
    rect: TileRect,
    bpp: u32,
    dst_row_bytes: usize,
    output: &mut [u8],
) -> Result<(), TiledCanvasError> {
    let mut receivers = Vec::with_capacity(pending.len());
    for item in &pending {
        let (tx, rx) = mpsc::channel();
        item.buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        receivers.push(rx);
    }

    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|err| TiledCanvasError::ReadbackFailed(err.to_string()))?;

    for (item, rx) in pending.into_iter().zip(receivers) {
        rx.recv()
            .map_err(|_| TiledCanvasError::ReadbackFailed("readback callback dropped".to_owned()))?
            .map_err(|err| TiledCanvasError::ReadbackFailed(err.to_string()))?;

        let slice = item.buffer.slice(..);
        let mapped = slice.get_mapped_range().map_err(|err| {
            TiledCanvasError::ReadbackFailed(format!("failed to map staging buffer: {err}"))
        })?;

        let dst_x_bytes = usize::try_from(u64::from(item.overlap.x - rect.x) * u64::from(bpp))
            .map_err(|_| TiledCanvasError::ReadbackOverflow { rect })?;
        let dst_y_base = usize::try_from(item.overlap.y - rect.y)
            .map_err(|_| TiledCanvasError::ReadbackOverflow { rect })?;
        let height = usize::try_from(item.overlap.height)
            .map_err(|_| TiledCanvasError::ReadbackOverflow { rect })?;

        for row in 0..height {
            let src_start = row * item.padded_bytes_per_row;
            let src_end = src_start + item.unpadded_bytes_per_row;
            let dst_start = (dst_y_base + row) * dst_row_bytes + dst_x_bytes;
            let dst_end = dst_start + item.unpadded_bytes_per_row;
            output[dst_start..dst_end].copy_from_slice(&mapped[src_start..src_end]);
        }
        drop(mapped);
        item.buffer.unmap();
    }
    Ok(())
}

const fn bytes_per_pixel_u32(format: PixelFormat) -> u32 {
    match format {
        PixelFormat::Rgba8
        | PixelFormat::Rgba8Unpremultiplied
        | PixelFormat::Bgra8
        | PixelFormat::Bgrx8
        | PixelFormat::Rgb10
        | PixelFormat::Rgb10A8 => 4,
        PixelFormat::Rgba16F => 8,
    }
}

const fn is_supported_tiled_format(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::Rgba8
            | PixelFormat::Rgba8Unpremultiplied
            | PixelFormat::Bgra8
            | PixelFormat::Bgrx8
            | PixelFormat::Rgba16F
    )
}

const fn rgb_alpha_for(format: PixelFormat) -> RgbAlpha {
    match format {
        PixelFormat::Bgrx8 => RgbAlpha::Opaque,
        PixelFormat::Rgba8Unpremultiplied => RgbAlpha::Straight,
        PixelFormat::Rgba8
        | PixelFormat::Bgra8
        | PixelFormat::Rgb10
        | PixelFormat::Rgb10A8
        | PixelFormat::Rgba16F => RgbAlpha::Premultiplied,
    }
}

const fn frame_color_for(format: PixelFormat, space: ColorSpace) -> FrameColor {
    match (format, space) {
        (PixelFormat::Rgba16F, ColorSpace::LinearSrgb | ColorSpace::ExtendedLinearSrgb) => {
            FrameColor {
                primaries: Primaries::Bt709,
                transfer: Transfer::Linear,
                ..FrameColor::LINEAR_P3
            }
        }
        (PixelFormat::Rgba16F, ColorSpace::DisplayP3) => FrameColor {
            primaries: Primaries::DisplayP3,
            transfer: Transfer::Srgb,
            ..FrameColor::LINEAR_P3
        },
        (PixelFormat::Rgba16F, ColorSpace::Srgb | ColorSpace::ExtendedSrgb) => FrameColor::SRGB,
        (PixelFormat::Rgba16F, _) => FrameColor::LINEAR_P3,
        (_, ColorSpace::DisplayP3 | ColorSpace::LinearDisplayP3) => FrameColor {
            primaries: Primaries::DisplayP3,
            transfer: Transfer::Srgb,
            ..FrameColor::SRGB
        },
        (_, ColorSpace::Rec2020) => FrameColor {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Pq,
            ..FrameColor::SRGB
        },
        (_, ColorSpace::LinearSrgb | ColorSpace::ExtendedLinearSrgb) => FrameColor {
            primaries: Primaries::Bt709,
            transfer: Transfer::Linear,
            ..FrameColor::SRGB
        },
        (_, ColorSpace::Srgb | ColorSpace::ExtendedSrgb) => FrameColor::SRGB,
    }
}

const fn transform_to_affine(t: Transform2d) -> Affine {
    Affine::new([t.a, t.b, t.c, t.d, t.e, t.f])
}

const fn rect_is_finite(rect: Rect) -> bool {
    rect.x0.is_finite() && rect.y0.is_finite() && rect.x1.is_finite() && rect.y1.is_finite()
}

fn max_transform_scale(affine: Affine) -> f64 {
    let c = affine.as_coeffs();
    let sx = c[0].hypot(c[1]);
    let sy = c[2].hypot(c[3]);
    let s = sx.max(sy);
    if s.is_finite() && s > 0.0 { s } else { 1.0 }
}

fn transform_rect_bounds(rect: Rect, affine: Affine) -> Rect {
    if affine == Affine::IDENTITY {
        return rect.abs();
    }
    let corners = [
        affine * Point::new(rect.x0, rect.y0),
        affine * Point::new(rect.x1, rect.y0),
        affine * Point::new(rect.x0, rect.y1),
        affine * Point::new(rect.x1, rect.y1),
    ];
    let mut x0 = corners[0].x;
    let mut y0 = corners[0].y;
    let mut x1 = corners[0].x;
    let mut y1 = corners[0].y;
    for p in &corners[1..] {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
    }
    Rect::new(x0, y0, x1, y1)
}

fn shape_local_bounds(shape: &SceneShape) -> Rect {
    match shape {
        SceneShape::Rect(rect) => rect.abs(),
        SceneShape::RoundedRect(rr) => rr.rect().abs(),
        SceneShape::Ellipse(ellipse) => ellipse.bounding_box(),
        SceneShape::Line(line) => Rect::from_points(line.p0, line.p1),
        SceneShape::Path { path, .. } => path.bounding_box(),
    }
}

fn glyph_run_bounds(
    glyphs: &[PositionedGlyph],
    size: f32,
    bold_px: f32,
    transform: Affine,
) -> Option<Rect> {
    if glyphs.is_empty() {
        return None;
    }
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for glyph in glyphs {
        let gx = f64::from(glyph.x);
        let gy = f64::from(glyph.y);
        x0 = x0.min(gx);
        y0 = y0.min(gy);
        x1 = x1.max(gx);
        y1 = y1.max(gy);
    }
    let pad = f64::from(size.abs()) * 2.0 + f64::from(bold_px.abs()) + 4.0;
    let local = Rect::new(x0 - pad, y0 - pad, x1 + pad, y1 + pad);
    Some(transform_rect_bounds(local, transform))
}

#[derive(Debug, Clone, Copy)]
enum ProgramBounds {
    Empty,
    Rect(Rect),
    Unbounded,
}

impl ProgramBounds {
    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unbounded, _) | (_, Self::Unbounded) => Self::Unbounded,
            (Self::Empty, x) | (x, Self::Empty) => x,
            (Self::Rect(a), Self::Rect(b)) => Self::Rect(a.union(b)),
        }
    }

    fn intersect_rect(self, clip: Rect) -> Self {
        match self {
            Self::Empty => Self::Empty,
            Self::Unbounded => Self::Rect(clip),
            Self::Rect(a) => {
                let inter = a.intersect(clip);
                if inter.width() <= 0.0 || inter.height() <= 0.0 {
                    Self::Empty
                } else {
                    Self::Rect(inter)
                }
            }
        }
    }

    fn inflate(self, pad: f64) -> Self {
        match self {
            Self::Rect(rect) if pad > 0.0 => Self::Rect(rect.inflate(pad, pad)),
            other => other,
        }
    }

    fn transformed(self, affine: Affine) -> Self {
        match self {
            Self::Rect(rect) => Self::Rect(transform_rect_bounds(rect, affine)),
            other => other,
        }
    }
}

fn estimate_program_bounds(ops: &[SceneOp]) -> ProgramBounds {
    let mut acc = ProgramBounds::Empty;
    for op in ops {
        acc = acc.union(estimate_op_bounds(op));
        if matches!(acc, ProgramBounds::Unbounded) {
            return ProgramBounds::Unbounded;
        }
    }
    acc
}

#[allow(clippy::too_many_lines)]
fn estimate_op_bounds(op: &SceneOp) -> ProgramBounds {
    match op {
        SceneOp::Fill {
            shape, transform, ..
        }
        | SceneOp::Clear { shape, transform } => {
            let bounds =
                transform_rect_bounds(shape_local_bounds(shape), *transform).inflate(1.0, 1.0);
            ProgramBounds::Rect(bounds)
        }
        SceneOp::Stroke {
            shape,
            transform,
            stroke,
            ..
        }
        | SceneOp::ClearStroke {
            shape,
            stroke,
            transform,
        }
        | SceneOp::ExternalPatternStroke {
            shape,
            stroke,
            transform,
            ..
        } => {
            let scale = max_transform_scale(*transform);
            let miter = stroke.miter_limit.max(1.0);
            let pad = stroke.width.abs() * 0.5 * miter * scale + 2.0;
            let bounds =
                transform_rect_bounds(shape_local_bounds(shape), *transform).inflate(pad, pad);
            ProgramBounds::Rect(bounds)
        }
        SceneOp::CircularArc {
            center,
            radius,
            half_width,
            ..
        } => {
            let ext = f64::from(*radius) + f64::from(*half_width) + 2.0;
            let cx = f64::from(center.0);
            let cy = f64::from(center.1);
            ProgramBounds::Rect(Rect::new(cx - ext, cy - ext, cx + ext, cy + ext))
        }
        SceneOp::Shadow {
            shape,
            transform,
            shadow,
        } => {
            let local = shape_local_bounds(shape);
            let shifted_local = Rect::new(
                local.x0 + shadow.offset.x,
                local.y0 + shadow.offset.y,
                local.x1 + shadow.offset.x,
                local.y1 + shadow.offset.y,
            );
            let scale = max_transform_scale(*transform);
            let margin = (shadow.sigma * 3.5 + shadow.spread.abs()) * scale + 4.0;
            let bounds = transform_rect_bounds(shifted_local, *transform).inflate(margin, margin);
            let base = transform_rect_bounds(local, *transform);
            ProgramBounds::Rect(base.union(bounds))
        }
        SceneOp::GlyphRun {
            size,
            glyphs,
            bold_px,
            transform,
            ..
        } => glyph_run_bounds(glyphs, *size, *bold_px, *transform)
            .map_or(ProgramBounds::Empty, ProgramBounds::Rect),
        SceneOp::Transform {
            transform,
            children,
        } => estimate_program_bounds(children).transformed(*transform),
        SceneOp::Clip { shape, children }
        | SceneOp::ImageMask {
            clip: shape,
            children,
            ..
        } => {
            let clip_rect = shape_local_bounds(shape).inflate(1.0, 1.0);
            estimate_program_bounds(children).intersect_rect(clip_rect)
        }
        SceneOp::Group {
            blur_sigma,
            children,
            ..
        } => {
            let pad = blur_sigma.map_or(0.0, |sigma| f64::from(sigma) * 3.5 + 2.0);
            estimate_program_bounds(children).inflate(pad)
        }
        SceneOp::ExternalImage { clip, .. } | SceneOp::CachedImage { clip, .. } => {
            ProgramBounds::Rect(shape_local_bounds(clip).inflate(1.0, 1.0))
        }
        SceneOp::FilteredImage { clip, .. } => match clip {
            Some(clip_shape) => {
                ProgramBounds::Rect(shape_local_bounds(clip_shape).inflate(1.0, 1.0))
            }
            None => ProgramBounds::Unbounded,
        },
    }
}

fn translate_scene_program(program: &SceneProgram, delta: Affine) -> SceneProgram {
    if delta == Affine::IDENTITY {
        return program.clone();
    }
    SceneProgram {
        ops: program
            .ops
            .iter()
            .map(|op| translate_scene_op(op, delta))
            .collect(),
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "exhaustive translation across all SceneOp variants"
)]
fn translate_scene_op(op: &SceneOp, delta: Affine) -> SceneOp {
    match op {
        SceneOp::Fill {
            shape,
            transform,
            paint,
            blend,
        } => SceneOp::Fill {
            shape: shape.clone(),
            transform: delta * *transform,
            paint: paint.clone(),
            blend: *blend,
        },
        SceneOp::Stroke {
            shape,
            transform,
            stroke,
            paint,
            blend,
        } => SceneOp::Stroke {
            shape: shape.clone(),
            transform: delta * *transform,
            stroke: stroke.clone(),
            paint: paint.clone(),
            blend: *blend,
        },
        SceneOp::CircularArc {
            center,
            radius,
            half_width,
            start_angle,
            sweep_angle,
            srgb,
            filled,
        } => {
            let shifted = delta * kurbo::Point::new(f64::from(center.0), f64::from(center.1));
            #[allow(clippy::cast_possible_truncation)]
            SceneOp::CircularArc {
                center: (shifted.x as f32, shifted.y as f32),
                radius: *radius,
                half_width: *half_width,
                start_angle: *start_angle,
                sweep_angle: *sweep_angle,
                srgb: *srgb,
                filled: *filled,
            }
        }
        SceneOp::Shadow {
            shape,
            transform,
            shadow,
        } => SceneOp::Shadow {
            shape: shape.clone(),
            transform: delta * *transform,
            shadow: *shadow,
        },
        SceneOp::GlyphRun {
            font_id,
            size,
            glyphs,
            variations,
            oblique_skew,
            bold_px,
            transform,
            paint,
            blend,
        } => SceneOp::GlyphRun {
            font_id: *font_id,
            size: *size,
            glyphs: glyphs.clone(),
            variations: variations.clone(),
            oblique_skew: *oblique_skew,
            bold_px: *bold_px,
            transform: delta * *transform,
            paint: paint.clone(),
            blend: *blend,
        },
        SceneOp::Clear { shape, transform } => SceneOp::Clear {
            shape: shape.clone(),
            transform: delta * *transform,
        },
        SceneOp::ClearStroke {
            shape,
            stroke,
            transform,
        } => SceneOp::ClearStroke {
            shape: shape.clone(),
            stroke: stroke.clone(),
            transform: delta * *transform,
        },
        SceneOp::Transform {
            transform,
            children,
        } => SceneOp::Transform {
            transform: delta * *transform,
            children: children.clone(),
        },
        SceneOp::Clip { shape, children } => SceneOp::Clip {
            shape: shape.transformed(delta),
            children: children
                .iter()
                .map(|child| translate_scene_op(child, delta))
                .collect(),
        },
        SceneOp::Group {
            opacity,
            blend,
            blur_sigma,
            children,
        } => SceneOp::Group {
            opacity: *opacity,
            blend: *blend,
            blur_sigma: *blur_sigma,
            children: children
                .iter()
                .map(|child| translate_scene_op(child, delta))
                .collect(),
        },
        SceneOp::ImageMask {
            image,
            image_transform,
            clip,
            children,
        } => SceneOp::ImageMask {
            image: image.clone(),
            image_transform: delta * *image_transform,
            clip: clip.transformed(delta),
            children: children
                .iter()
                .map(|child| translate_scene_op(child, delta))
                .collect(),
        },
        SceneOp::ExternalImage {
            image,
            clip,
            image_to_device,
            src_rect,
            cell_size,
            repeat_x,
            repeat_y,
            interpolation_quality,
            alpha,
            blend,
        } => SceneOp::ExternalImage {
            image: image.clone(),
            clip: clip.transformed(delta),
            image_to_device: delta * *image_to_device,
            src_rect: *src_rect,
            cell_size: *cell_size,
            repeat_x: *repeat_x,
            repeat_y: *repeat_y,
            interpolation_quality: *interpolation_quality,
            alpha: *alpha,
            blend: *blend,
        },
        SceneOp::CachedImage {
            image_id,
            clip,
            image_to_device,
            extend_x,
            extend_y,
            sampling,
            alpha,
            blend,
        } => SceneOp::CachedImage {
            image_id: *image_id,
            clip: clip.transformed(delta),
            image_to_device: delta * *image_to_device,
            extend_x: *extend_x,
            extend_y: *extend_y,
            sampling: *sampling,
            alpha: *alpha,
            blend: *blend,
        },
        SceneOp::ExternalPatternStroke {
            image,
            image_to_device,
            repeat_x,
            repeat_y,
            interpolation_quality,
            shape,
            stroke,
            transform,
            alpha,
            blend,
        } => SceneOp::ExternalPatternStroke {
            image: image.clone(),
            image_to_device: delta * *image_to_device,
            repeat_x: *repeat_x,
            repeat_y: *repeat_y,
            interpolation_quality: *interpolation_quality,
            shape: shape.clone(),
            stroke: stroke.clone(),
            transform: delta * *transform,
            alpha: *alpha,
            blend: *blend,
        },
        SceneOp::FilteredImage {
            index,
            clip,
            output_transform,
            alpha,
            blend,
        } => SceneOp::FilteredImage {
            index: *index,
            clip: clip.as_ref().map(|shape| shape.transformed(delta)),
            output_transform: delta * *output_transform,
            alpha: *alpha,
            blend: *blend,
        },
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127_u32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        let e = exp + (127 - 15);
        sign | (e << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_skips_tiling_when_within_tile_limit() {
        let grid = TiledCanvasGrid::new(1024, 768, 4096, None).expect("valid untiled grid");
        assert!(!grid.is_tiled());
        assert_eq!(grid.cols(), 1);
        assert_eq!(grid.rows(), 1);
        assert_eq!(grid.tile_count(), 1);
        assert_eq!(
            grid.tile_rect(TileCoord::new(0, 0)),
            Some(TileRect::new(0, 0, 1024, 768))
        );
    }

    #[test]
    fn grid_partitions_oversized_canvas_with_exact_edge_tiles() {
        let grid = TiledCanvasGrid::new(640, 400, 256, None).expect("valid 3x2 grid");
        assert!(grid.is_tiled());
        assert_eq!(grid.cols(), 3);
        assert_eq!(grid.rows(), 2);
        assert_eq!(grid.tile_count(), 6);
        assert_eq!(
            grid.tile_rect(TileCoord::new(0, 0)),
            Some(TileRect::new(0, 0, 256, 256))
        );
        assert_eq!(
            grid.tile_rect(TileCoord::new(2, 0)),
            Some(TileRect::new(512, 0, 128, 256))
        );
        assert_eq!(
            grid.tile_rect(TileCoord::new(2, 1)),
            Some(TileRect::new(512, 256, 128, 144))
        );
        assert_eq!(grid.tile_rect(TileCoord::new(3, 0)), None);
    }

    #[test]
    fn grid_rejects_zero_dimensions_and_invalid_limits() {
        assert!(matches!(
            TiledCanvasGrid::new(0, 256, 256, None),
            Err(TiledCanvasError::InvalidDimensions {
                width: 0,
                height: 256
            })
        ));
        assert!(matches!(
            TiledCanvasGrid::new(256, 0, 256, None),
            Err(TiledCanvasError::InvalidDimensions {
                width: 256,
                height: 0
            })
        ));
        assert!(matches!(
            TiledCanvasGrid::new(256, 256, 0, None),
            Err(TiledCanvasError::InvalidTileLimit { tile_limit: 0, .. })
        ));
        assert!(matches!(
            TiledCanvasGrid::new(512, 512, 256, Some(512)),
            Err(TiledCanvasError::InvalidTileEdge {
                tile_edge: 512,
                tile_limit: 256
            })
        ));
    }

    #[test]
    fn grid_intersects_subrects_accurately() {
        let grid = TiledCanvasGrid::new(640, 400, 256, None).expect("3x2 grid");
        let straddle = TileRect::new(240, 240, 32, 32);
        let coords = grid.tiles_in_rect(straddle);
        assert_eq!(
            coords,
            vec![
                TileCoord::new(0, 0),
                TileCoord::new(1, 0),
                TileCoord::new(0, 1),
                TileCoord::new(1, 1),
            ]
        );
    }

    #[test]
    fn draw_batch_tracks_conservative_dirty_bounds_across_transforms() {
        let mut batch = TiledDrawBatch::new();
        batch
            .save()
            .translate(500.0, 100.0)
            .fill_rect_with_color(
                Rect::new(0.0, 0.0, 40.0, 20.0),
                Rgba8 {
                    red: 255,
                    green: 0,
                    blue: 0,
                    alpha: 255,
                },
            )
            .restore();
        let bounds = batch.dirty_bounds().expect("dirty bounds recorded");
        assert!(bounds.x0 <= 500.0 && bounds.x1 >= 540.0);
        assert!(bounds.y0 <= 100.0 && bounds.y1 >= 120.0);
    }
}
