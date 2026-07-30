//! Vello scene recording for `WebCore` display-list operations.

use thiserror::Error;
use vello::{
    Scene,
    kurbo::{
        Affine, BezPath, Cap, Ellipse, Join, Line, Point, Rect, RoundedRect, RoundedRectRadii,
        Stroke,
    },
    peniko::{BlendMode, Color, Fill},
};

/// Physical page extent used for unclipped transparency layers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageExtent {
    width: f64,
    height: f64,
}

impl PageExtent {
    /// Creates a finite, nonempty page extent.
    ///
    /// # Errors
    ///
    /// Returns [`SceneConfigurationError`] when either dimension is not finite
    /// and positive.
    pub fn new(width: f64, height: f64) -> Result<Self, SceneConfigurationError> {
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return Err(SceneConfigurationError { width, height });
        }
        Ok(Self { width, height })
    }

    fn rect(self) -> Rect {
        Rect::new(0.0, 0.0, self.width, self.height)
    }
}

/// Invalid Vello page configuration.
#[derive(Debug, Error)]
#[error("Vello page extent must be finite and positive, received {width} by {height}")]
pub struct SceneConfigurationError {
    width: f64,
    height: f64,
}

/// An sRGB color with unpremultiplied 8-bit components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgba8 {
    /// Red component.
    pub red: u8,
    /// Green component.
    pub green: u8,
    /// Blue component.
    pub blue: u8,
    /// Alpha component.
    pub alpha: u8,
}

impl Rgba8 {
    fn color(self) -> Color {
        Color::from_rgba8(self.red, self.green, self.blue, self.alpha)
    }
}

/// WebCore-compatible affine transform components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform2d {
    /// Horizontal scale.
    pub a: f64,
    /// Vertical shear.
    pub b: f64,
    /// Horizontal shear.
    pub c: f64,
    /// Vertical scale.
    pub d: f64,
    /// Horizontal translation.
    pub e: f64,
    /// Vertical translation.
    pub f: f64,
}

impl Transform2d {
    /// Identity transform.
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    fn affine(self) -> Affine {
        Affine::new([self.a, self.b, self.c, self.d, self.e, self.f])
    }
}

/// Stroke cap semantics shared with `WebCore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrokeCap {
    /// Flat end at the final path coordinate.
    Butt,
    /// Square end extending by half the stroke width.
    Square,
    /// Circular end.
    Round,
}

impl StrokeCap {
    const fn kurbo(self) -> Cap {
        match self {
            Self::Butt => Cap::Butt,
            Self::Square => Cap::Square,
            Self::Round => Cap::Round,
        }
    }
}

/// Stroke join semantics shared with `WebCore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrokeJoin {
    /// Beveled corner.
    Bevel,
    /// Mitered corner.
    Miter,
    /// Rounded corner.
    Round,
}

impl StrokeJoin {
    const fn kurbo(self) -> Join {
        match self {
            Self::Bevel => Join::Bevel,
            Self::Miter => Join::Miter,
            Self::Round => Join::Round,
        }
    }
}

#[derive(Clone)]
struct GraphicsState {
    transform: Affine,
    fill: Color,
    stroke: Color,
    stroke_style: Stroke,
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            transform: Affine::IDENTITY,
            fill: Color::BLACK,
            stroke: Color::BLACK,
            stroke_style: Stroke::new(1.0),
        }
    }
}

struct SavedState {
    state: GraphicsState,
    layer_depth: usize,
}

/// Production Vello representation of one `WebCore` display list.
pub struct VelloScene {
    scene: Scene,
    extent: PageExtent,
    state: GraphicsState,
    saved_states: Vec<SavedState>,
    layer_depth: usize,
    current_path: Option<BezPath>,
    operation_count: usize,
}

impl VelloScene {
    /// Creates an empty scene for the exact physical page extent.
    pub fn new(extent: PageExtent) -> Self {
        Self {
            scene: Scene::new(),
            extent,
            state: GraphicsState::default(),
            saved_states: Vec::new(),
            layer_depth: 0,
            current_path: None,
            operation_count: 0,
        }
    }

    /// Saves graphics state and the current clip-layer depth.
    pub fn save(&mut self) {
        self.saved_states.push(SavedState {
            state: self.state.clone(),
            layer_depth: self.layer_depth,
        });
        self.operation_count += 1;
    }

    /// Restores graphics state and removes clips established after the save.
    ///
    /// # Panics
    ///
    /// Panics when the display list restores without a matching save.
    pub fn restore(&mut self) {
        let saved = self
            .saved_states
            .pop()
            .expect("WebCore display list restored Vello state without a matching save");
        while self.layer_depth > saved.layer_depth {
            self.scene.pop_layer();
            self.layer_depth -= 1;
        }
        self.state = saved.state;
        self.operation_count += 1;
    }

    /// Applies a translation to the current transform.
    pub fn translate(&mut self, x: f64, y: f64) {
        self.state.transform *= Affine::translate((x, y));
        self.operation_count += 1;
    }

    /// Applies a clockwise-positive `WebCore` rotation in radians.
    pub fn rotate(&mut self, radians: f64) {
        self.state.transform *= Affine::rotate(radians);
        self.operation_count += 1;
    }

    /// Applies a scale to the current transform.
    pub fn scale(&mut self, x: f64, y: f64) {
        self.state.transform *= Affine::scale_non_uniform(x, y);
        self.operation_count += 1;
    }

    /// Replaces the current transform.
    pub fn set_transform(&mut self, transform: Transform2d) {
        self.state.transform = transform.affine();
        self.operation_count += 1;
    }

    /// Concatenates a transform onto the current transform.
    pub fn concatenate_transform(&mut self, transform: Transform2d) {
        self.state.transform *= transform.affine();
        self.operation_count += 1;
    }

    /// Sets the solid fill brush.
    pub fn set_fill_color(&mut self, color: Rgba8) {
        self.state.fill = color.color();
        self.operation_count += 1;
    }

    /// Sets the solid stroke brush.
    pub fn set_stroke_color(&mut self, color: Rgba8) {
        self.state.stroke = color.color();
        self.operation_count += 1;
    }

    /// Sets stroke width.
    pub fn set_stroke_width(&mut self, width: f64) {
        self.state.stroke_style.width = width;
        self.operation_count += 1;
    }

    /// Sets both stroke caps.
    pub fn set_line_cap(&mut self, cap: StrokeCap) {
        self.state.stroke_style.start_cap = cap.kurbo();
        self.state.stroke_style.end_cap = cap.kurbo();
        self.operation_count += 1;
    }

    /// Sets stroke line joins.
    pub fn set_line_join(&mut self, join: StrokeJoin) {
        self.state.stroke_style.join = join.kurbo();
        self.operation_count += 1;
    }

    /// Sets the miter limit.
    pub fn set_miter_limit(&mut self, limit: f64) {
        self.state.stroke_style.miter_limit = limit;
        self.operation_count += 1;
    }

    /// Sets the ordered dash pattern and phase.
    pub fn set_line_dash(&mut self, pattern: Vec<f64>, offset: f64) {
        self.state.stroke_style.dash_pattern = pattern.into();
        self.state.stroke_style.dash_offset = offset;
        self.operation_count += 1;
    }

    /// Intersects subsequent drawing with a rectangle.
    pub fn clip_rect(&mut self, rect: Rect) {
        self.scene
            .push_clip_layer(Fill::NonZero, self.state.transform, &rect);
        self.layer_depth += 1;
        self.operation_count += 1;
    }

    /// Begins a source-over transparency layer.
    pub fn begin_transparency_layer(&mut self, opacity: f32) {
        self.scene.push_layer(
            Fill::NonZero,
            BlendMode::default(),
            opacity,
            Affine::IDENTITY,
            &self.extent.rect(),
        );
        self.layer_depth += 1;
        self.operation_count += 1;
    }

    /// Ends the most recent clip or transparency layer.
    ///
    /// # Panics
    ///
    /// Panics when no Vello layer is active.
    pub fn end_layer(&mut self) {
        assert!(
            self.layer_depth > 0,
            "WebCore display list ended a Vello layer without a matching begin"
        );
        self.scene.pop_layer();
        self.layer_depth -= 1;
        self.operation_count += 1;
    }

    /// Fills a rectangle using the current state.
    pub fn fill_rect(&mut self, rect: Rect) {
        self.scene.fill(
            Fill::NonZero,
            self.state.transform,
            self.state.fill,
            None,
            &rect,
        );
        self.operation_count += 1;
    }

    /// Fills a rectangle with an explicit solid color.
    pub fn fill_rect_with_color(&mut self, rect: Rect, color: Rgba8) {
        self.scene.fill(
            Fill::NonZero,
            self.state.transform,
            color.color(),
            None,
            &rect,
        );
        self.operation_count += 1;
    }

    /// Strokes a rectangle using the current state.
    pub fn stroke_rect(&mut self, rect: Rect, width: f64) {
        let mut stroke = self.state.stroke_style.clone();
        stroke.width = width;
        self.scene.stroke(
            &stroke,
            self.state.transform,
            self.state.stroke,
            None,
            &rect,
        );
        self.operation_count += 1;
    }

    /// Draws a line using the current stroke state.
    pub fn draw_line(&mut self, start: Point, end: Point) {
        self.scene.stroke(
            &self.state.stroke_style,
            self.state.transform,
            self.state.stroke,
            None,
            &Line::new(start, end),
        );
        self.operation_count += 1;
    }

    /// Fills an ellipse bounded by a rectangle.
    pub fn fill_ellipse(&mut self, rect: Rect) {
        self.scene.fill(
            Fill::NonZero,
            self.state.transform,
            self.state.fill,
            None,
            &Ellipse::from_rect(rect),
        );
        self.operation_count += 1;
    }

    /// Strokes an ellipse bounded by a rectangle.
    pub fn stroke_ellipse(&mut self, rect: Rect) {
        self.scene.stroke(
            &self.state.stroke_style,
            self.state.transform,
            self.state.stroke,
            None,
            &Ellipse::from_rect(rect),
        );
        self.operation_count += 1;
    }

    /// Fills a rounded rectangle with independent corner radii.
    pub fn fill_rounded_rect(&mut self, rect: Rect, radii: RoundedRectRadii) {
        self.scene.fill(
            Fill::NonZero,
            self.state.transform,
            self.state.fill,
            None,
            &RoundedRect::from_rect(rect, radii),
        );
        self.operation_count += 1;
    }

    /// Begins a path that must be consumed by a fill, stroke, or clip command.
    ///
    /// # Panics
    ///
    /// Panics when another path is already active.
    pub fn begin_path(&mut self) {
        assert!(
            self.current_path.is_none(),
            "WebCore began a Vello path while another path was active"
        );
        self.current_path = Some(BezPath::new());
    }

    /// Moves the active path cursor.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn path_move_to(&mut self, point: Point) {
        self.path().move_to(point);
    }

    /// Adds a line to the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn path_line_to(&mut self, point: Point) {
        self.path().line_to(point);
    }

    /// Adds a quadratic Bezier segment to the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn path_quad_to(&mut self, control: Point, end: Point) {
        self.path().quad_to(control, end);
    }

    /// Adds a cubic Bezier segment to the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn path_curve_to(&mut self, control1: Point, control2: Point, end: Point) {
        self.path().curve_to(control1, control2, end);
    }

    /// Closes the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn path_close(&mut self) {
        self.path().close_path();
    }

    /// Fills and consumes the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn fill_path(&mut self, even_odd: bool) {
        let path = self.take_path();
        let fill = if even_odd {
            Fill::EvenOdd
        } else {
            Fill::NonZero
        };
        self.scene
            .fill(fill, self.state.transform, self.state.fill, None, &path);
        self.operation_count += 1;
    }

    /// Strokes and consumes the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn stroke_path(&mut self) {
        let path = self.take_path();
        self.scene.stroke(
            &self.state.stroke_style,
            self.state.transform,
            self.state.stroke,
            None,
            &path,
        );
        self.operation_count += 1;
    }

    /// Clips and consumes the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn clip_path(&mut self, even_odd: bool) {
        let path = self.take_path();
        let fill = if even_odd {
            Fill::EvenOdd
        } else {
            Fill::NonZero
        };
        self.scene
            .push_clip_layer(fill, self.state.transform, &path);
        self.layer_depth += 1;
        self.operation_count += 1;
    }

    /// Returns the number of translated display-list operations.
    pub const fn operation_count(&self) -> usize {
        self.operation_count
    }

    /// Completes recording and returns the production Vello scene.
    ///
    /// # Panics
    ///
    /// Panics when the display list left a path, graphics state, or layer
    /// unbalanced.
    pub fn finish(self) -> Scene {
        assert!(
            self.current_path.is_none(),
            "WebCore finished a Vello scene with an unconsumed path"
        );
        assert!(
            self.saved_states.is_empty(),
            "WebCore finished a Vello scene with saved graphics state"
        );
        assert_eq!(
            self.layer_depth, 0,
            "WebCore finished a Vello scene with active layers"
        );
        self.scene
    }

    fn path(&mut self) -> &mut BezPath {
        self.current_path
            .as_mut()
            .expect("WebCore supplied a Vello path element without begin_path")
    }

    fn take_path(&mut self) -> BezPath {
        self.current_path
            .take()
            .expect("WebCore consumed a Vello path without begin_path")
    }
}

#[cfg(test)]
mod tests {
    use super::{PageExtent, Rgba8, Transform2d, VelloScene};
    use vello::kurbo::{Point, Rect};

    #[test]
    fn records_balanced_transforms_clips_and_geometry() {
        let extent = PageExtent::new(640.0, 480.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
        scene.save();
        scene.translate(12.0, 24.0);
        scene.set_fill_color(Rgba8 {
            red: 15,
            green: 30,
            blue: 45,
            alpha: 255,
        });
        scene.clip_rect(Rect::new(0.0, 0.0, 320.0, 240.0));
        scene.fill_rect(Rect::new(1.0, 2.0, 101.0, 52.0));
        scene.begin_path();
        scene.path_move_to(Point::new(0.0, 0.0));
        scene.path_line_to(Point::new(40.0, 0.0));
        scene.path_line_to(Point::new(20.0, 30.0));
        scene.path_close();
        scene.fill_path(false);
        scene.restore();
        assert_eq!(scene.operation_count(), 7);
        let encoded = scene.finish();
        assert!(!encoded.encoding().is_empty());
    }

    #[test]
    fn transform_component_order_matches_webcore() {
        let transform = Transform2d {
            a: 2.0,
            b: 3.0,
            c: 4.0,
            d: 5.0,
            e: 6.0,
            f: 7.0,
        }
        .affine();
        for (actual, expected) in transform
            .as_coeffs()
            .into_iter()
            .zip([2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        {
            assert!((actual - expected).abs() < f64::EPSILON);
        }
    }
}
