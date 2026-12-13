# WebKit Fork Migration Guide: Vello to Cherenkov (Phase A and Phase B)

This document specifies the exact C++ and CMake changes required in the Monel WebKit fork (`lexoliu/WebKit`, branch `monel`, pinned submodule commit `6086bcee6a385b628dee89c69638e1863f05fca6`, upstream base `ed12ae04be1437210d092774dd2033e051e15be3`) to migrate from Vello (`USE(VELLO)`) to Cherenkov (`USE(CHERENKOV)`).

All CXX bridge types and signatures in this guide match the Monel migration specification (`migration-plan.md` Section 3.1) and `crates/monel-bridge/src/lib.rs`.

## 1. Complete Inventory of Vello/Monel Graphics Files in `lexoliu/WebKit@6086bcee`

Audited across all files modified between `ed12ae04be1437210d092774dd2033e051e15be3` and `6086bcee6a385b628dee89c69638e1863f05fca6`:

1. `Source/cmake/OptionsMonel.cmake`
   - Line 4: `SET_AND_EXPOSE_TO_BUILD(USE_VELLO ON)`
2. `Source/WebCore/PlatformMonel.cmake`
   - Line 19: `platform/graphics/displaylists/DisplayListVello.cpp`
   - Line 23: `platform/graphics/displaylists/DisplayListVello.h`
3. `Source/WebKit/PlatformMonel.cmake`
   - Lines 4-5: `GPUProcess/graphics/monel/ImageBufferVelloBackend.cpp`, `GPUProcess/graphics/monel/VelloDisplayListSink.cpp`
4. `Source/WebCore/platform/graphics/displaylists/DisplayListVello.h` (243 lines)
   - `#if USE(VELLO)` guard, `VelloGradientStop`, `VelloGradient`, `Vello*Filter`, `VelloDisplayListSink`, `makeVelloGradient`, `replayDisplayListToVello`, `velloImageBufferSurface`.
5. `Source/WebCore/platform/graphics/displaylists/DisplayListVello.cpp` (548 lines)
   - `makeVelloGradient` (already samples stops into `ExtendedSRGBA<float>`), `makeVelloImageFilterGraph`, `VelloItemVisitor` (including `DrawGlyphs` lowering every glyph via `font->pathForGlyph(glyph)`), `replayDisplayListToVello`, `velloImageBufferSurface`.
6. `Source/WebCore/platform/graphics/displaylists/DisplayListRecorderImpl.cpp`
   - Lines 38, 368, 380: `#if USE(VELLO)` focus-ring `outlineWidth` and `zoomFactor` validation and default width lookup via `RenderTheme::singleton().platformFocusRingWidth()`.
7. `Source/WebKit/GPUProcess/graphics/monel/ImageBufferVelloBackend.h` (70 lines)
   - `#if ENABLE(GPU_PROCESS) && USE(VELLO) && HAVE(IOSURFACE)`, `ImageBufferVelloBackend` holding `monel::VelloRendererBridge&` and `std::unique_ptr<VelloDisplayListSink>`.
8. `Source/WebKit/GPUProcess/graphics/monel/ImageBufferVelloBackend.cpp` (179 lines)
   - Texture dimension limit check via `renderer.max_texture_dimension_2d()`, `IOSurface::create(..., UseLosslessCompression::No)`, `convertToLuminanceMask()`, and `renderPendingCommands()` calling `render_external_image` + `signal_metal_frame_completion()`.
9. `Source/WebKit/GPUProcess/graphics/monel/VelloDisplayListSink.h` (156 lines)
   - `#if USE(VELLO)`, `velloNativeImage(...)`, `VelloDisplayListSink` holding `rust::Box<monel::VelloSceneBridge>`.
10. `Source/WebKit/GPUProcess/graphics/monel/VelloDisplayListSink.cpp` (1580 lines)
    - Translates `VelloDisplayListSink` methods to `monel::VelloSceneBridge` calls; lowers `FloatRoundedRect` to Bezier paths in 7 places; casts `static_cast<uint8_t>(PixelFormat)`; asserts `!nativeImage->hasHDRContent()`, `IOSurface::Format::BGRA`, and `PixelFormat::BGRA8` in 4 places.
11. `Source/WebKit/GPUProcess/graphics/RemoteRenderingBackend.h`
    - Lines 96, 225-227: `class VelloRendererOwner;` and `#if USE(VELLO) std::unique_ptr<VelloRendererOwner> m_velloRendererOwner; #endif`.
12. `Source/WebKit/GPUProcess/graphics/RemoteRenderingBackend.cpp`
    - Lines 71-74, 103-113, 170-172, 187-189, 271-273, 281-287, 304-306, 339-358, 375-377: `#if USE(VELLO)` renderer initialization, `ImageBufferVelloBackend::create`, and Monel diagnostics.
13. `Source/WebKit/GPUProcess/graphics/RemoteImageBufferSet.cpp`
    - Line 163: Monel diagnostic string `"Monel failed to allocate a production Vello layer buffer"`.

Note on host and submodule handling:
- Monel's root `CMakeLists.txt` builds only `MonelRustBridge` and `MonelBridgeSmoke` (`tests/cxx/bridge_smoke.cpp`); it does not require the `WebKit/` submodule to be initialized.
- In `lexoliu/WebKit@6086bcee`, `Source/WebKit/PlatformMonel.cmake` (line 59) and `Source/WebCore/PlatformMonel.cmake` (line 15) currently support only `APPLE` and `WIN32` (`FATAL_ERROR` on Linux). Keep `WebKit/` uninitialized during Linux Rust and CXX smoke work, and apply these patches to `lexoliu/WebKit` when updating the WebKit fork.

---

## 2. Phase A: Engine Rename and Drop-In Parity Update

Per `AGENTS.md`, no alternate renderer macro may remain in production builds. Replace `USE(VELLO)` with `USE(CHERENKOV)` across WebKit in lockstep with `CMakeLists.txt` (`USE_CHERENKOV=1`).

### 2.1 CMake and Feature Macro Changes

- `Source/cmake/OptionsMonel.cmake`
  - Replace `SET_AND_EXPOSE_TO_BUILD(USE_VELLO ON)` with `SET_AND_EXPOSE_TO_BUILD(USE_CHERENKOV ON)`.
- `Source/WebCore/PlatformMonel.cmake`
  - Rename `DisplayListVello.cpp` -> `DisplayListCherenkov.cpp` and `DisplayListVello.h` -> `DisplayListCherenkov.h`.
- `Source/WebKit/PlatformMonel.cmake`
  - Rename `GPUProcess/graphics/monel/ImageBufferVelloBackend.cpp` -> `GPUProcess/graphics/monel/ImageBufferCherenkovBackend.cpp`.
  - Rename `GPUProcess/graphics/monel/VelloDisplayListSink.cpp` -> `GPUProcess/graphics/monel/CherenkovDisplayListSink.cpp`.

### 2.2 WebCore File and Symbol Renames

- Rename `Source/WebCore/platform/graphics/displaylists/DisplayListVello.{h,cpp}` to `DisplayListCherenkov.{h,cpp}`.
- Update header guard / `#if USE(VELLO)` -> `#if USE(CHERENKOV)`.
- Rename exported WebCore symbols:
  - `VelloGradientStop` -> `CherenkovGradientStop`
  - `VelloGradient` -> `CherenkovGradient`
  - `VelloGaussianFilter`, `VelloDropShadowFilter`, ..., `VelloImageFilterGraph` -> `Cherenkov*Filter`, `CherenkovImageFilterGraph`
  - `VelloDisplayListSink` -> `CherenkovDisplayListSink`
  - `VelloItemVisitor` -> `CherenkovItemVisitor`
  - `makeVelloGradient` -> `makeCherenkovGradient`
  - `replayDisplayListToVello` -> `replayDisplayListToCherenkov`
  - `velloImageBufferSurface` -> `cherenkovImageBufferSurface`
- Update diagnostic messages in `DisplayListCherenkov.cpp` (`"Monel Vello ..."` -> `"Monel Cherenkov ..."`).
- `Source/WebCore/platform/graphics/displaylists/DisplayListRecorderImpl.cpp`:
  - Replace `#if USE(VELLO)` (lines 38, 368, 380) with `#if USE(CHERENKOV)` and update assertion strings to `"Monel Cherenkov ..."`.

### 2.3 WebKit GPUProcess File and Symbol Renames

- Rename `Source/WebKit/GPUProcess/graphics/monel/ImageBufferVelloBackend.{h,cpp}` to `ImageBufferCherenkovBackend.{h,cpp}` (`#if ENABLE(GPU_PROCESS) && USE(CHERENKOV) && HAVE(IOSURFACE)`).
- Rename `Source/WebKit/GPUProcess/graphics/monel/VelloDisplayListSink.{h,cpp}` to `CherenkovDisplayListSink.{h,cpp}` (`#if USE(CHERENKOV)`).
- Update bridge types and entry points in `ImageBufferCherenkovBackend`, `CherenkovDisplayListSink`, and `RemoteRenderingBackend`:
  - `monel::VelloRendererBridge` -> `monel::CherenkovRendererBridge` (or `monel::RendererBridge` matching final `monel-bridge/src/lib.rs` naming)
  - `monel::new_vello_renderer_bridge()` -> `monel::new_renderer_bridge()`
  - `monel::VelloSceneBridge` -> `monel::SceneBridge`
  - `monel::new_vello_scene_bridge(...)` -> `monel::new_scene_bridge(...)`
  - `monel::VelloColor` -> `monel::Color` / `monel::ColorF32`
  - `monel::VelloPoint` -> `monel::Point`
  - `monel::VelloRect` -> `monel::Rect`
  - `monel::VelloTransform` -> `monel::Transform`
  - `monel::VelloGradientStop` / `monel::VelloGradient` -> `monel::GradientStop` / `monel::Gradient`
  - `monel::VelloNativeImage` -> `monel::NativeImage`
  - `monel::VelloExternalImageDraw` / `VelloExternalImagePattern` / `VelloExternalPatternBrush` -> `monel::ExternalImageDraw` / `ExternalImagePattern` / `ExternalPatternBrush`
  - `monel::VelloImageFilterStage` / `VelloExternalImageFilter` -> `monel::ImageFilterStage` / `ExternalImageFilter`
  - `monel::VelloMetalFrameCompletion` -> `monel::MetalFrameCompletion`
- `Source/WebKit/GPUProcess/graphics/RemoteRenderingBackend.{h,cpp}`:
  - Replace `VelloRendererOwner` -> `CherenkovRendererOwner`, `m_velloRendererOwner` -> `m_cherenkovRendererOwner`, and `#if USE(VELLO)` -> `#if USE(CHERENKOV)`.
  - Update PDF/allocation diagnostics (`"Monel PDF rendering must be implemented through Cherenkov"`, `"Monel failed to allocate a production Cherenkov image buffer"`).
- `Source/WebKit/GPUProcess/graphics/RemoteImageBufferSet.cpp`:
  - Update line 163 diagnostic string to `"Monel failed to allocate a production Cherenkov layer buffer"`.

---

## 3. Phase B: Semantic Primitives, Direct Text, and HDR Formats

Phase B eliminates lossy WebKit-to-Vello lowering and fixes the `PixelFormat` ABI hazard and HDR assertions identified in the audit.

### 3.1 ABI-Safe `PixelFormat` Mapping (Fixes `#if ENABLE(PIXEL_FORMAT_*)` Hazard)

In `Source/WebCore/platform/graphics/PixelFormat.h`, `PixelFormat::RGB10`, `PixelFormat::RGB10A8`, and `PixelFormat::RGBA16F` are guarded by `#if ENABLE(PIXEL_FORMAT_*)`. Casting `static_cast<uint8_t>(format)` directly across CXX shifts integer values between build configurations.

In `CherenkovDisplayListSink.cpp`, replace `static_cast<uint8_t>(format)` inside `cherenkovNativeImage(...)` with an explicit switch mapping `WebCore::PixelFormat` to the fixed-discriminant CXX enum `monel::PixelFormat`:

```cpp
static monel::PixelFormat monelPixelFormat(PixelFormat format)
{
    switch (format) {
    case PixelFormat::RGBA8:
        return monel::PixelFormat::Rgba8;
    case PixelFormat::BGRX8:
        return monel::PixelFormat::Bgrx8;
    case PixelFormat::BGRA8:
        return monel::PixelFormat::Bgra8;
#if ENABLE(PIXEL_FORMAT_RGB10)
    case PixelFormat::RGB10:
        return monel::PixelFormat::Rgb10;
#endif
#if ENABLE(PIXEL_FORMAT_RGB10A8)
    case PixelFormat::RGB10A8:
        return monel::PixelFormat::Rgb10A8;
#endif
#if ENABLE(PIXEL_FORMAT_RGBA16F)
    case PixelFormat::RGBA16F:
        return monel::PixelFormat::Rgba16F;
#endif
    }
    RELEASE_ASSERT_NOT_REACHED();
}
```

### 3.2 Wide-Gamut `ColorF32` + `ColorSpace`

Currently `velloColor(const Color&)` in `VelloDisplayListSink.cpp:47` quantizes every color to `SRGBA<uint8_t>`, discarding P3, Rec.2020, and extended-range HDR color values.

Update `CherenkovDisplayListSink.cpp` to emit `monel::ColorF32 { r, g, b, a, space }` using `monel::ColorSpace`:

- Map WebCore color spaces (`WebCore::ColorSpace`):
  - `ColorSpace::SRGB` -> `monel::ColorSpace::Srgb`
  - `ColorSpace::LinearSRGB` -> `monel::ColorSpace::LinearSrgb`
  - `ColorSpace::DisplayP3` -> `monel::ColorSpace::DisplayP3`
  - `ColorSpace::LinearDisplayP3` -> `monel::ColorSpace::LinearDisplayP3`
  - `ColorSpace::Rec2020` -> `monel::ColorSpace::Rec2020`
  - `ColorSpace::ExtendedSRGB` -> `monel::ColorSpace::ExtendedSrgb`
  - `ColorSpace::ExtendedLinearSRGB` -> `monel::ColorSpace::ExtendedLinearSrgb`
  - All other WebCore color spaces (e.g. Lab/Oklab/XYZ/HSL/CMYK): convert via `color.toColorTypeLossy<ExtendedSRGBA<float>>()` and tag `monel::ColorSpace::ExtendedSrgb` (or `ExtendedLinearDisplayP3` when `ExtendedDisplayP3` is added).
- Keep `makeCherenkovGradient` sampling in `ExtendedSRGBA<float>` (`DisplayListCherenkov.cpp:55`) and tag gradient color space explicitly so linear/HDR stops are never clipped to `[0, 1]`.

### 3.3 Direct Analytic `RoundedRect` and `Shadow` Primitives

`VelloDisplayListSink.cpp` currently lowers `FloatRoundedRect` to Bezier `Path` via `Path::addRoundedRect(..., PathRoundedRect::Strategy::PreferBezier)` at 7 call sites:
- `clipRoundedRect` (line 462)
- `clipOutRoundedRect` (line 479)
- `drawDotsForDocumentMarker` (line 589, autocorrection pill)
- `drawFocusRingRects` (line 655)
- `drawControlPart` (`fillRounded` helper, line 732; focus ring, line 775; switch/checkbox/slider/progress/meter)
- `fillRoundedRect` (line 1438)
- `fillRectWithRoundedHole` (line 1450)

Changes in `CherenkovDisplayListSink.cpp`:
1. Add a helper `monel::RoundedRect cherenkovRoundedRect(const FloatRoundedRect&)` passing `(rect, topLeft, topRight, bottomRight, bottomLeft)` when each corner has uniform circular radius (`width == height`), falling back to `appendPath` + `Path` only when a corner is elliptical (`rx != ry`).
2. Route `clipRoundedRect` -> `m_scene->clip_rounded_rect(...)`, `clipOutRoundedRect` -> `m_scene->clip_out_rounded_rect(...)`, `fillRoundedRect` -> `m_scene->fill_rounded_rect(...)`, and `drawControlPart`'s `fillRounded` helper to `m_scene->fill_rounded_rect(...)`.
3. Update `fillRectWithRoundedHole(const FloatRect& rect, const FloatRoundedRect& roundedHoleRect, const Color& color)` (lines 1450-1476):
   - When `m_state.dropShadow` is active and `roundedHoleRect` has circular radii, emit `m_scene->draw_box_shadow(...)` with `inset = true` instead of constructing `holePath` + `draw_inset_shadow(outer)`.
   - Keep `fill_path(true)` with `rect` + `roundedHoleRect` (or analytic rounded-hole fill) for the opaque frame fill.
4. For rectangular / rounded-rect `drawRect` and `fillRoundedRect` with active `m_state.dropShadow`, emit `m_scene->draw_box_shadow(rect, radii, offset_x, offset_y, blur_radius, spread, color, false)` directly (matching Cherenkov's `Draw::shadow` fast path).

### 3.4 Direct `GlyphRun` + Font Registration (Replacing `font->pathForGlyph`)

Currently `DisplayListVello.cpp` `VelloItemVisitor::operator()(const DrawGlyphs&)` (lines 440-485) outlines every single glyph on CPU with `font->pathForGlyph(glyph)`, tests `glyphPathIntersectsClip`, transforms the `Path`, and submits `drawGlyphPath` -> `fill_glyph_path` / `stroke_glyph_path`.

Changes across `DisplayListCherenkov.{h,cpp}`, `CherenkovDisplayListSink.{h,cpp}`, and `ImageBufferCherenkovBackend.cpp`:

1. **Font Registration Lifecycle (`CherenkovRendererBridge` / `DisplayListSink`)**:
   - Assign a stable `uint64_t fontID` per `WebCore::Font` / `FontPlatformData` (keyed in a cache on `CherenkovRendererOwner` or per `WebCore::Font` unique ID with destruction callback / weak cache).
   - Extract raw SFNT font bytes + `faceIndex` once on registration and call `renderer.register_font(fontID, data, faceIndex)`:
     - On macOS (`USE(CG)` / CoreText): obtain the backing font URL/data via `CTFontDescriptorCopyAttribute(descriptor, kCTFontURLAttribute)` (mmap/read for file-backed fonts) or assemble a valid SFNT container from `CGFontCopyTableTags` + `CGFontCopyTableForTag` for in-memory/web fonts (including `@font-face` blobs).
     - On Linux (`USE(FREETYPE)` / HarfBuzz) and Windows (`DirectWrite`): read the `FT_Face` stream / `IDWriteFontFace::GetFiles` font file bytes and face index directly.
   - Evict and call `renderer.unregister_font(fontID)` when the `WebCore::Font` / cache entry is released.
2. **Direct `DrawGlyphs` -> `draw_glyph_run` Submission**:
   - Add `virtual void drawGlyphs(const Font&, std::span<const GlyphBufferGlyph>, std::span<const GlyphBufferAdvance>, const FloatPoint& localAnchor, FontSmoothingMode) = 0;` to `WebCore::DisplayList::CherenkovDisplayListSink`.
   - In `DisplayListCherenkov.cpp`, replace the `font->pathForGlyph(glyph)` loop in `CherenkovItemVisitor::operator()(const DrawGlyphs&)` with `m_sink.drawGlyphs(item.font(), item.glyphs().span(), item.advances().span(), item.localAnchor(), item.fontSmoothingMode())`.
   - In `CherenkovDisplayListSink::drawGlyphs(...)`:
     - Ensure `font` is registered (`register_font` if unseen on the active renderer).
     - Compute positioned glyphs (`Vector<monel::PositionedGlyph>`) from `localAnchor` + cumulative `advances` (preserving `#if USE(CG)` `CTFontGetVerticalTranslationsForGlyphs` and `textMatrix` transforms; if per-glyph vertical rotation/transform is required, emit separate `save` / `concatenate_transform` or extend `PositionedGlyph` with transform if needed).
     - Extract normalized `F2Dot14` / `VariationSetting` axes from `FontPlatformData` (e.g., `CTFontCopyVariation` / `FT_Get_Var_Design_Coordinates`).
     - Compute `synthetic_oblique_skew` (`font.platformData().syntheticOblique()`) and `synthetic_bold_px` (`font.syntheticBoldOffset()`).
     - Call `m_scene->draw_glyph_run(fontID, font.platformData().size(), glyphsSlice, variationsSlice, syntheticObliqueSkew, syntheticBoldPx)`.
   - Keep `drawGlyphPath` / `fill_glyph_path` / `stroke_glyph_path` ONLY when `m_state.textDrawingMode` requires stroke outlines or when a platform font cannot provide SFNT/color-table data (e.g., bitmap/synthetic fallback).

### 3.5 HDR Image Buffers and External Images (`RGB10`, `RGB10A8`, `RGBA16F`)

Currently `VelloDisplayListSink.cpp` blocks all HDR images and hardcodes `BGRA8` in 4 places:
- `withVelloPattern` (lines 206, 211, 213): `RELEASE_ASSERT(!nativeImage->hasHDRContent())`, `IOSurface::Format::BGRA`, `PixelFormat::BGRA8`
- `drawFilteredImageBuffer` (`FEImage`, lines 1214, 1219, 1221): same
- `drawNativeImage` (lines 1301, 1336, 1344, 1351, 1353): same
- `drawPatternNativeImage` (lines 1375, 1380, 1382): same

Phase B updates:
1. `ImageBufferCherenkovBackend::create`:
   - `convertToIOSurfaceFormat(parameters.bufferFormat.pixelFormat)` already handles `PixelFormat::RGB10` / `RGB10A8` / `RGBA16F` in `Source/WebCore/platform/graphics/cocoa/IOSurface.mm` when `ENABLE(PIXEL_FORMAT_*)` is on.
   - Pass the target `monel::PixelFormat` (via `monelPixelFormat(pixelFormat())`) and `DestinationColorSpace` metadata across `render_external_image` so Cherenkov selects `BlendSpace::Linear` (`Rgba16Float` working buffer) for wide-gamut / HDR `ImageBuffer`s (`DisplayP3`, `ExtendedLinearSRGB`, `RGB10`, `RGBA16F`) and `BlendSpace::SrgbEncoded` for SDR 8-bit `ImageBuffer`s.
2. `CherenkovDisplayListSink`:
   - Remove the `!nativeImage->hasHDRContent()` `RELEASE_ASSERT`s once `NativeImage` / `IOSurface` HDR upload preserves `IOSurface::Format::RGBA16F` / `RGB10`.
   - Derive `PixelFormat` from `surface->pixelFormat()` (`IOSurface::Format::BGRA` -> `PixelFormat::BGRA8`, `RGB10` -> `PixelFormat::RGB10`, `RGB10A8` -> `PixelFormat::RGB10A8`, `RGBA16F` -> `PixelFormat::RGBA16F`) instead of hardcoding `PixelFormat::BGRA8`.
   - Update `IOSurface::createFromImage` / `drawNativeImage` tiled crop path (`CGImageCreateWithImageInRect`) to accept `RGBA16F` / `RGB10` IOSurfaces without asserting `IOSurface::Format::BGRA`.

---

## 4. Verification Checklist for WebKit Fork Updates

1. Verify zero remaining `USE(VELLO)`, `USE_VELLO`, `Vello*`, or `vello` references in `Source/` and `Tools/` of `lexoliu/WebKit`.
2. Verify `OptionsMonel.cmake` (`SET_AND_EXPOSE_TO_BUILD(USE_CHERENKOV ON)`) matches `CMakeLists.txt` (`USE_CHERENKOV=1`).
3. Verify `monel::PixelFormat` and `monel::ColorSpace` discriminants match `crates/monel-bridge/src/lib.rs` 1:1.
4. Build `MonelBridgeSmoke` (`cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build --output-on-failure`) against the updated `monel-bridge` crate, then build the WebKit fork on macOS/Windows and run canvas/HDR/shadow/text layout tests.
