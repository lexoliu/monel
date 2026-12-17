/*
 * Copyright (C) 2026 Monel Project. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED.
 */

#pragma once

#if USE(CHERENKOV)

#include <WebCore/DisplayList.h>
#include <WebCore/FloatPoint3D.h>
#include <WebCore/Font.h>
#include <WebCore/GlyphBufferMembers.h>
#include <WebCore/Gradient.h>
#include <WebCore/SourceImage.h>
#include <WebCore/TextFlags.h>
#include <span>

namespace WebCore {

#if HAVE(IOSURFACE)
class IOSurface;
#endif

namespace DisplayList {

struct CherenkovGradientStop {
    float offset;
    float red;
    float green;
    float blue;
    float alpha;
};

struct CherenkovGradient {
    Gradient::Data data;
    GradientSpreadMethod spreadMethod;
    AlphaPremultiplication alphaPremultiplication;
    Vector<CherenkovGradientStop> stops;
};

struct CherenkovGaussianFilter {
    float sigmaX;
    float sigmaY;
    uint8_t edgeMode;
};

struct CherenkovDropShadowFilter {
    float sigmaX;
    float sigmaY;
    float offsetX;
    float offsetY;
    Color color;
    float opacity;
};

struct CherenkovColorMatrixFilter {
    std::array<float, 20> values;
};

struct CherenkovComponentTransferFilter {
    std::array<uint8_t, 1024> values;
};

struct CherenkovSourceAlphaFilter { };

struct CherenkovFloodFilter {
    Color color;
    float opacity;
};

struct CherenkovOffsetFilter {
    float x;
    float y;
};

struct CherenkovBlendFilter {
    uint8_t mode;
};

struct CherenkovCompositeFilter {
    uint8_t operation;
    std::array<float, 4> coefficients;
};

struct CherenkovMorphologyFilter {
    uint8_t operation;
    float radiusX;
    float radiusY;
};

struct CherenkovDisplacementMapFilter {
    uint8_t xChannel;
    uint8_t yChannel;
    float scaleX;
    float scaleY;
};

struct CherenkovConvolveMatrixFilter {
    uint32_t width;
    uint32_t height;
    float divisor;
    float bias;
    uint32_t targetX;
    uint32_t targetY;
    uint8_t edgeMode;
    float unitLengthX;
    float unitLengthY;
    bool preserveAlpha;
    Vector<float> kernel;
};

struct CherenkovTileFilter {
    FloatRect tileRect;
};

struct CherenkovTurbulenceFilter {
    uint8_t type;
    float baseFrequencyX;
    float baseFrequencyY;
    uint32_t numOctaves;
    float seed;
    bool stitchTiles;
    FloatSize tileSize;
    FloatSize filterScale;
};

struct CherenkovLightingFilter {
    bool specular;
    uint8_t lightType;
    Color lightingColor;
    float surfaceScale;
    float constant;
    float specularExponent;
    FloatPoint3D lightPosition;
    FloatPoint3D lightDirection;
    float lightSpecularExponent;
    float limitingConeAngle;
};

struct CherenkovImageFilter {
    SourceImage sourceImage;
    FloatRect destinationRect;
    FloatRect sourceRect;
};

using CherenkovImageFilterStage = Variant<
    CherenkovGaussianFilter,
    CherenkovDropShadowFilter,
    CherenkovColorMatrixFilter,
    CherenkovComponentTransferFilter,
    CherenkovSourceAlphaFilter,
    CherenkovFloodFilter,
    CherenkovOffsetFilter,
    CherenkovBlendFilter,
    CherenkovCompositeFilter,
    CherenkovMorphologyFilter,
    CherenkovDisplacementMapFilter,
    CherenkovConvolveMatrixFilter,
    CherenkovTileFilter,
    CherenkovTurbulenceFilter,
    CherenkovLightingFilter,
    CherenkovImageFilter>;

struct CherenkovImageFilterNode {
    CherenkovImageFilterStage operation;
    Vector<uint32_t> inputs;
    FloatRect bounds;
};

struct CherenkovImageFilterGraph {
    Vector<CherenkovImageFilterNode> nodes;
    uint32_t output { 0 };
};

class CherenkovDisplayListSink {
public:
    virtual ~CherenkovDisplayListSink() = default;

    virtual void save() = 0;
    virtual void restore() = 0;
    virtual void translate(float, float) = 0;
    virtual void rotate(float) = 0;
    virtual void scale(const FloatSize&) = 0;
    virtual void setCTM(const AffineTransform&) = 0;
    virtual void concatenateCTM(const AffineTransform&) = 0;
    virtual void setState(const GraphicsContextState&) = 0;
    virtual void setInlineFillColor(const Color&) = 0;
    virtual void setInlineStroke(std::optional<Color>, std::optional<float>) = 0;
    virtual void setLineCap(LineCap) = 0;
    virtual void setLineDash(const DashArray&, float) = 0;
    virtual void setLineJoin(LineJoin) = 0;
    virtual void setMiterLimit(float) = 0;
    virtual void clip(const FloatRect&) = 0;
    virtual void clipRoundedRect(const FloatRoundedRect&) = 0;
    virtual void clipOut(const FloatRect&) = 0;
    virtual void clipOutRoundedRect(const FloatRoundedRect&) = 0;
    virtual void clipOutToPath(const Path&) = 0;
    virtual void clipPath(const Path&, WindRule) = 0;
    virtual void clipToImageBuffer(ImageBuffer&, const FloatRect& destination) = 0;
    virtual void resetClip() = 0;
    virtual void beginTransparencyLayer(float) = 0;
    virtual void beginTransparencyLayerWithCompositeMode(CompositeMode) = 0;
    virtual void endTransparencyLayer() = 0;
    virtual void drawRect(const FloatRect&, float) = 0;
    virtual void drawLine(const FloatPoint&, const FloatPoint&) = 0;
    virtual void drawLinesForText(const FloatPoint&, float thickness, std::span<const FloatSegment>, bool isPrinting, bool doubleLines, StrokeStyle) = 0;
    virtual void drawDotsForDocumentMarker(const FloatRect&, DocumentMarkerLineStyle) = 0;
    virtual void drawEllipse(const FloatRect&) = 0;
    virtual void drawPath(const Path&) = 0;
    virtual void drawFocusRingPath(const Path&, float outlineWidth, const Color&) = 0;
    virtual void drawFocusRingRects(const Vector<FloatRect>&, float outlineWidth, const Color&) = 0;
    virtual void drawGlyphs(const Font&, std::span<const GlyphBufferGlyph>, std::span<const GlyphBufferAdvance>, const FloatPoint& localAnchor, FontSmoothingMode) = 0;
    virtual bool glyphPathIntersectsClip(const Path&, const AffineTransform&) const = 0;
    virtual void drawGlyphPath(const Path&) = 0;
    virtual void drawControlPart(ControlPart&, const FloatRoundedRect&, const ControlStyle&) = 0;
    virtual void drawPlaceholder(const DrawPlaceholder&) = 0;
    virtual void drawSystemImage(const SystemImage&, const FloatRect&) = 0;
    virtual void drawFilteredImageBuffer(ImageBuffer*, const FloatRect& sourceImageRect, const CherenkovImageFilterGraph&) = 0;
    virtual void drawImageBuffer(ImageBuffer&, const FloatRect& destination, const FloatRect& source, ImagePaintingOptions) = 0;
    virtual void drawNativeImage(const NativeImage&, const FloatRect& destination, const FloatRect& source, ImagePaintingOptions) = 0;
    virtual void drawPatternImageBuffer(ImageBuffer&, const FloatRect& destination, const FloatRect& tile, const AffineTransform&, const FloatPoint& phase, const FloatSize& spacing, ImagePaintingOptions) = 0;
    virtual void drawPatternNativeImage(const NativeImage&, const FloatRect& destination, const FloatRect& tile, const AffineTransform&, const FloatPoint& phase, const FloatSize& spacing, ImagePaintingOptions) = 0;
    virtual void fillRect(const FloatRect&, GraphicsContext::RequiresClipToRect) = 0;
    virtual void fillRectWithColor(const FloatRect&, const Color&) = 0;
    virtual void fillCompositedRect(const FloatRect&, const Color&, CompositeOperator, BlendMode) = 0;
    virtual void fillGradient(const FloatRect&, const CherenkovGradient&, const AffineTransform&) = 0;
    virtual void fillRoundedRect(const FloatRoundedRect&, const Color&, BlendMode) = 0;
    virtual void fillRectWithRoundedHole(const FloatRect&, const FloatRoundedRect&, const Color&) = 0;
    virtual void fillPath(const Path&) = 0;
    virtual void fillEllipse(const FloatRect&) = 0;
    virtual void strokeRect(const FloatRect&, float) = 0;
    virtual void strokePath(const Path&) = 0;
    virtual void strokeEllipse(const FloatRect&) = 0;
    virtual void clearRect(const FloatRect&) = 0;
    virtual void applyDeviceScaleFactor(float) = 0;
    virtual void beginPage(const FloatRect&) = 0;
    virtual void endPage() = 0;
    virtual void setURLForRect(const URL&, const FloatRect&) = 0;
#if USE(CG)
    virtual void applyFillPattern() = 0;
    virtual void applyStrokePattern() = 0;
#endif
};

WEBCORE_EXPORT CherenkovGradient makeCherenkovGradient(const Gradient&);
WEBCORE_EXPORT void replayDisplayListToCherenkov(const DisplayList&, CherenkovDisplayListSink&);
#if HAVE(IOSURFACE)
WEBCORE_EXPORT IOSurface* cherenkovImageBufferSurface(ImageBuffer&);
#endif

} // namespace DisplayList
} // namespace WebCore

#endif // USE(CHERENKOV)
