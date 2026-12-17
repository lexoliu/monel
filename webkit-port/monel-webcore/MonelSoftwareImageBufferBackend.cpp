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
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.
 */

#include "config.h"
#include "MonelSoftwareImageBufferBackend.h"

#if USE(CHERENKOV) && !USE(CG) && !USE(SKIA)

#include <WebCore/AffineTransform.h>
#include <WebCore/Color.h>
#include <WebCore/ColorTypes.h>
#include <WebCore/FloatPoint.h>
#include <WebCore/FloatRect.h>
#include <WebCore/FloatRoundedRect.h>
#include <WebCore/Font.h>
#include <WebCore/GlyphBuffer.h>
#include <WebCore/Gradient.h>
#include <WebCore/GraphicsContext.h>
#include <WebCore/ImageBufferBackend.h>
#include <WebCore/IntPoint.h>
#include <WebCore/IntRect.h>
#include <WebCore/IntSize.h>
#include <WebCore/NativeImage.h>
#include <WebCore/Path.h>
#include <WebCore/PathElement.h>
#include <WebCore/PixelBuffer.h>
#include <WebCore/PlatformImageMonel.h>
#if USE(FREETYPE)
#include <WebCore/FontPlatformDataMonel.h>
#include <ft2build.h>
#include FT_FREETYPE_H
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <vector>
#include <wtf/TZoneMallocInlines.h>
#include <wtf/Vector.h>
#include <wtf/text/MakeString.h>

namespace Monel {

namespace {

struct PremulRGBA {
    float r { 0.0f };
    float g { 0.0f };
    float b { 0.0f };
    float a { 0.0f };
};

inline uint8_t floatToByte(float v)
{
    if (!(v > 0.0f))
        return 0;
    if (v >= 1.0f)
        return 255;
    return static_cast<uint8_t>(std::lround(v * 255.0f));
}

inline uint8_t premultiplyChannel(uint8_t c, uint8_t a)
{
    return static_cast<uint8_t>((static_cast<unsigned>(c) * static_cast<unsigned>(a) + 127u) / 255u);
}

inline uint8_t unpremultiplyChannel(uint8_t c, uint8_t a)
{
    if (a == 0)
        return 0;
    if (a == 255)
        return c;
    return static_cast<uint8_t>(std::min<unsigned>(255u, (static_cast<unsigned>(c) * 255u + static_cast<unsigned>(a) / 2u) / static_cast<unsigned>(a)));
}

inline bool isBgraOrder(WebCore::PixelFormat format)
{
    return format == WebCore::PixelFormat::BGRA8 || format == WebCore::PixelFormat::BGRX8;
}

inline PremulRGBA colorToPremul(const WebCore::Color& color, float globalAlpha)
{
    auto [r, g, b, a] = color.toColorTypeLossy<WebCore::SRGBA<float>>().resolved();
    float alpha = std::clamp(a * globalAlpha, 0.0f, 1.0f);
    return {
        std::clamp(r, 0.0f, 1.0f) * alpha,
        std::clamp(g, 0.0f, 1.0f) * alpha,
        std::clamp(b, 0.0f, 1.0f) * alpha,
        alpha
    };
}

inline PremulRGBA readPremulPixel(const uint8_t* px, bool bgra)
{
    float r = static_cast<float>(bgra ? px[2] : px[0]) / 255.0f;
    float g = static_cast<float>(px[1]) / 255.0f;
    float b = static_cast<float>(bgra ? px[0] : px[2]) / 255.0f;
    float a = static_cast<float>(px[3]) / 255.0f;
    return { r, g, b, a };
}

inline void writePremulPixel(uint8_t* px, const PremulRGBA& c, bool bgra)
{
    uint8_t rb = floatToByte(c.r);
    uint8_t gb = floatToByte(c.g);
    uint8_t bb = floatToByte(c.b);
    uint8_t ab = floatToByte(c.a);
    if (bgra) {
        px[0] = bb;
        px[1] = gb;
        px[2] = rb;
        px[3] = ab;
    } else {
        px[0] = rb;
        px[1] = gb;
        px[2] = bb;
        px[3] = ab;
    }
}

inline PremulRGBA compositePremul(const PremulRGBA& src, const PremulRGBA& dst, WebCore::CompositeOperator op)
{
    float sa = src.a;
    float da = dst.a;
    float invSa = 1.0f - sa;
    float invDa = 1.0f - da;

    switch (op) {
    case WebCore::CompositeOperator::Clear:
        return { 0.0f, 0.0f, 0.0f, 0.0f };
    case WebCore::CompositeOperator::Copy:
        return src;
    case WebCore::CompositeOperator::SourceOver:
        return {
            src.r + dst.r * invSa,
            src.g + dst.g * invSa,
            src.b + dst.b * invSa,
            sa + da * invSa
        };
    case WebCore::CompositeOperator::DestinationOver:
        return {
            dst.r + src.r * invDa,
            dst.g + src.g * invDa,
            dst.b + src.b * invDa,
            da + sa * invDa
        };
    case WebCore::CompositeOperator::SourceIn:
        return { src.r * da, src.g * da, src.b * da, sa * da };
    case WebCore::CompositeOperator::DestinationIn:
        return { dst.r * sa, dst.g * sa, dst.b * sa, da * sa };
    case WebCore::CompositeOperator::SourceOut:
        return { src.r * invDa, src.g * invDa, src.b * invDa, sa * invDa };
    case WebCore::CompositeOperator::DestinationOut:
        return { dst.r * invSa, dst.g * invSa, dst.b * invSa, da * invSa };
    case WebCore::CompositeOperator::SourceAtop:
        return {
            src.r * da + dst.r * invSa,
            src.g * da + dst.g * invSa,
            src.b * da + dst.b * invSa,
            da
        };
    case WebCore::CompositeOperator::DestinationAtop:
        return {
            dst.r * sa + src.r * invDa,
            dst.g * sa + src.g * invDa,
            dst.b * sa + src.b * invDa,
            sa
        };
    case WebCore::CompositeOperator::XOR:
        return {
            src.r * invDa + dst.r * invSa,
            src.g * invDa + dst.g * invSa,
            src.b * invDa + dst.b * invSa,
            sa * invDa + da * invSa
        };
    case WebCore::CompositeOperator::PlusLighter:
        return {
            std::min(1.0f, src.r + dst.r),
            std::min(1.0f, src.g + dst.g),
            std::min(1.0f, src.b + dst.b),
            std::min(1.0f, sa + da)
        };
    case WebCore::CompositeOperator::PlusDarker: {
        float outA = std::min(1.0f, sa + da);
        return {
            std::max(0.0f, outA - ((da - dst.r) + (sa - src.r))),
            std::max(0.0f, outA - ((da - dst.g) + (sa - src.g))),
            std::max(0.0f, outA - ((da - dst.b) + (sa - src.b))),
            outA
        };
    }
    case WebCore::CompositeOperator::Difference:
        return {
            src.r + dst.r - 2.0f * std::min(src.r * da, dst.r * sa),
            src.g + dst.g - 2.0f * std::min(src.g * da, dst.g * sa),
            src.b + dst.b - 2.0f * std::min(src.b * da, dst.b * sa),
            sa + da - sa * da
        };
    }
    return {
        src.r + dst.r * invSa,
        src.g + dst.g * invSa,
        src.b + dst.b * invSa,
        sa + da * invSa
    };
}

inline float applySpread(float t, WebCore::GradientSpreadMethod spread)
{
    if (!std::isfinite(t))
        return 0.0f;
    switch (spread) {
    case WebCore::GradientSpreadMethod::Pad:
        return std::clamp(t, 0.0f, 1.0f);
    case WebCore::GradientSpreadMethod::Repeat: {
        float f = std::fmod(t, 1.0f);
        return f < 0.0f ? f + 1.0f : f;
    }
    case WebCore::GradientSpreadMethod::Reflect: {
        float f = std::fmod(std::fabs(t), 2.0f);
        return f > 1.0f ? 2.0f - f : f;
    }
    }
    return std::clamp(t, 0.0f, 1.0f);
}

PremulRGBA sampleGradientColor(const WebCore::Gradient& gradient, float t, float globalAlpha)
{
    const auto& stops = gradient.stops().stops();
    if (stops.isEmpty())
        return { 0.0f, 0.0f, 0.0f, 0.0f };

    float u = applySpread(t, gradient.spreadMethod());
    if (u <= stops.first().offset)
        return colorToPremul(stops.first().color, globalAlpha);
    if (u >= stops.last().offset)
        return colorToPremul(stops.last().color, globalAlpha);

    for (size_t i = 1; i < stops.size(); ++i) {
        if (u <= stops[i].offset) {
            const auto& s0 = stops[i - 1];
            const auto& s1 = stops[i];
            float denom = s1.offset - s0.offset;
            float frac = denom > 1e-6f ? (u - s0.offset) / denom : 1.0f;
            auto [r0, g0, b0, a0] = s0.color.toColorTypeLossy<WebCore::SRGBA<float>>().resolved();
            auto [r1, g1, b1, a1] = s1.color.toColorTypeLossy<WebCore::SRGBA<float>>().resolved();
            float r = r0 + (r1 - r0) * frac;
            float g = g0 + (g1 - g0) * frac;
            float b = b0 + (b1 - b0) * frac;
            float a = std::clamp((a0 + (a1 - a0) * frac) * globalAlpha, 0.0f, 1.0f);
            return {
                std::clamp(r, 0.0f, 1.0f) * a,
                std::clamp(g, 0.0f, 1.0f) * a,
                std::clamp(b, 0.0f, 1.0f) * a,
                a
            };
        }
    }
    return colorToPremul(stops.last().color, globalAlpha);
}

struct Subpath {
    std::vector<WebCore::FloatPoint> points;
    bool closed { false };
};

void flattenQuadCurve(const WebCore::FloatPoint& p0, const WebCore::FloatPoint& p1, const WebCore::FloatPoint& p2, std::vector<WebCore::FloatPoint>& out)
{
    constexpr int steps = 16;
    for (int i = 1; i <= steps; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(steps);
        float mt = 1.0f - t;
        float x = mt * mt * p0.x() + 2.0f * mt * t * p1.x() + t * t * p2.x();
        float y = mt * mt * p0.y() + 2.0f * mt * t * p1.y() + t * t * p2.y();
        out.emplace_back(x, y);
    }
}

void flattenCubicCurve(const WebCore::FloatPoint& p0, const WebCore::FloatPoint& p1, const WebCore::FloatPoint& p2, const WebCore::FloatPoint& p3, std::vector<WebCore::FloatPoint>& out)
{
    constexpr int steps = 24;
    for (int i = 1; i <= steps; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(steps);
        float mt = 1.0f - t;
        float mt2 = mt * mt;
        float t2 = t * t;
        float x = mt2 * mt * p0.x() + 3.0f * mt2 * t * p1.x() + 3.0f * mt * t2 * p2.x() + t2 * t * p3.x();
        float y = mt2 * mt * p0.y() + 3.0f * mt2 * t * p1.y() + 3.0f * mt * t2 * p2.y() + t2 * t * p3.y();
        out.emplace_back(x, y);
    }
}

std::vector<Subpath> flattenPath(const WebCore::Path& path, const WebCore::AffineTransform& ctm)
{
    std::vector<Subpath> subpaths;
    WebCore::FloatPoint current;
    bool hasCurrent = false;

    path.applyElements([&](const WebCore::PathElement& element) {
        switch (element.type) {
        case WebCore::PathElement::Type::MoveToPoint: {
            WebCore::FloatPoint p = ctm.mapPoint(element.points[0]);
            Subpath sp;
            sp.points.push_back(p);
            subpaths.push_back(std::move(sp));
            current = p;
            hasCurrent = true;
            break;
        }
        case WebCore::PathElement::Type::AddLineToPoint: {
            WebCore::FloatPoint p = ctm.mapPoint(element.points[0]);
            if (subpaths.empty() || !hasCurrent) {
                Subpath sp;
                sp.points.push_back(p);
                subpaths.push_back(std::move(sp));
            } else {
                subpaths.back().points.push_back(p);
            }
            current = p;
            hasCurrent = true;
            break;
        }
        case WebCore::PathElement::Type::AddQuadCurveToPoint: {
            WebCore::FloatPoint p1 = ctm.mapPoint(element.points[0]);
            WebCore::FloatPoint p2 = ctm.mapPoint(element.points[1]);
            if (subpaths.empty() || !hasCurrent) {
                Subpath sp;
                sp.points.push_back(p2);
                subpaths.push_back(std::move(sp));
            } else {
                flattenQuadCurve(current, p1, p2, subpaths.back().points);
            }
            current = p2;
            hasCurrent = true;
            break;
        }
        case WebCore::PathElement::Type::AddCurveToPoint: {
            WebCore::FloatPoint p1 = ctm.mapPoint(element.points[0]);
            WebCore::FloatPoint p2 = ctm.mapPoint(element.points[1]);
            WebCore::FloatPoint p3 = ctm.mapPoint(element.points[2]);
            if (subpaths.empty() || !hasCurrent) {
                Subpath sp;
                sp.points.push_back(p3);
                subpaths.push_back(std::move(sp));
            } else {
                flattenCubicCurve(current, p1, p2, p3, subpaths.back().points);
            }
            current = p3;
            hasCurrent = true;
            break;
        }
        case WebCore::PathElement::Type::CloseSubpath: {
            if (!subpaths.empty() && !subpaths.back().points.empty()) {
                subpaths.back().closed = true;
                current = subpaths.back().points.front();
            }
            break;
        }
        }
    });

    return subpaths;
}

class MonelSoftwareGraphicsContext final : public WebCore::GraphicsContext {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelSoftwareGraphicsContext);
    WTF_MAKE_NONCOPYABLE(MonelSoftwareGraphicsContext);
public:
    MonelSoftwareGraphicsContext(
        std::vector<uint8_t>& pixels,
        const WebCore::IntSize& backendSize,
        unsigned bytesPerRow,
        WebCore::PixelFormat pixelFormat,
        const WebCore::DestinationColorSpace& colorSpace,
        const WebCore::AffineTransform& baseTransform)
        : m_pixels(pixels)
        , m_size(backendSize)
        , m_bytesPerRow(bytesPerRow)
        , m_isBgra(isBgraOrder(pixelFormat))
        , m_colorSpace(colorSpace)
        , m_ctm(baseTransform)
        , m_clipBounds(WebCore::IntPoint(), backendSize)
    {
    }

    ~MonelSoftwareGraphicsContext() final = default;

    bool hasPlatformContext() const final { return false; }
    const WebCore::DestinationColorSpace& colorSpace() const final { return m_colorSpace; }
    WebCore::RenderingMode renderingMode() const final { return WebCore::RenderingMode::Unaccelerated; }

    RefPtr<WebCore::ImageBuffer> createImageBuffer(
        const WebCore::FloatSize& size,
        float resolutionScale = 1,
        const WebCore::DestinationColorSpace& colorSpace = WebCore::DestinationColorSpace::SRGB(),
        std::optional<WebCore::RenderingMode> renderingMode = std::nullopt,
        std::optional<WebCore::RenderingMethod> = std::nullopt,
        WebCore::ImageBufferFormat pixelFormat = { WebCore::PixelFormat::BGRA8 }) const final
    {
        return createSoftwareImageBuffer(
            size,
            renderingMode.value_or(WebCore::RenderingMode::Unaccelerated),
            WebCore::RenderingPurpose::Unspecified,
            resolutionScale,
            colorSpace,
            pixelFormat);
    }

    RefPtr<WebCore::ImageBuffer> createAlignedImageBuffer(
        const WebCore::FloatSize& size,
        const WebCore::DestinationColorSpace& colorSpace = WebCore::DestinationColorSpace::SRGB(),
        std::optional<WebCore::RenderingMethod> renderingMethod = std::nullopt) const final
    {
        return createScaledImageBuffer(size, scaleFactor(), colorSpace, WebCore::RenderingMode::Unaccelerated, renderingMethod);
    }

    RefPtr<WebCore::ImageBuffer> createAlignedImageBuffer(
        const WebCore::FloatRect& rect,
        const WebCore::DestinationColorSpace& colorSpace = WebCore::DestinationColorSpace::SRGB(),
        std::optional<WebCore::RenderingMethod> renderingMethod = std::nullopt) const final
    {
        return createScaledImageBuffer(rect, scaleFactor(), colorSpace, WebCore::RenderingMode::Unaccelerated, renderingMethod);
    }

    void didUpdateState(WebCore::GraphicsContextState&) final { }

    void save(WebCore::GraphicsContextState::Purpose purpose = WebCore::GraphicsContextState::Purpose::SaveRestore) final
    {
        WebCore::GraphicsContext::save(purpose);
        m_savedStates.push_back({ m_ctm, m_clipBounds, m_layerAlpha });
    }

    void restore(WebCore::GraphicsContextState::Purpose purpose = WebCore::GraphicsContextState::Purpose::SaveRestore) final
    {
        WebCore::GraphicsContext::restore(purpose);
        if (!m_savedStates.empty()) {
            auto saved = m_savedStates.back();
            m_savedStates.pop_back();
            m_ctm = saved.ctm;
            m_clipBounds = saved.clipBounds;
            m_layerAlpha = saved.layerAlpha;
        }
    }

    void translate(float x, float y) final { m_ctm.translate(x, y); }
    void rotate(float angleInRadians) final { m_ctm.rotateRadians(angleInRadians); }
    using WebCore::GraphicsContext::scale;
    void scale(const WebCore::FloatSize& size) final { m_ctm.scale(size); }
    void concatCTM(const WebCore::AffineTransform& transform) final { m_ctm.multiply(transform); }
    void setCTM(const WebCore::AffineTransform& transform) final { m_ctm = transform; }
    WebCore::AffineTransform getCTM(IncludeDeviceScale = PossiblyIncludeDeviceScale) const final { return m_ctm; }

    void setLineCap(WebCore::LineCap) final { }
    void setLineDash(const WebCore::DashArray&, float) final { }
    void setLineJoin(WebCore::LineJoin) final { }
    void setMiterLimit(float) final { }

    void resetClip() final { m_clipBounds = WebCore::IntRect(WebCore::IntPoint(), m_size); }

    void clip(const WebCore::FloatRect& rect) final
    {
        m_clipBounds.intersect(WebCore::enclosingIntRect(m_ctm.mapRect(rect)));
    }

    void clipOut(const WebCore::FloatRect&) final { }
    void clipOut(const WebCore::Path&) final { }

    void clipPath(const WebCore::Path& path, WebCore::WindRule) final
    {
        m_clipBounds.intersect(WebCore::enclosingIntRect(m_ctm.mapRect(path.fastBoundingRect())));
    }

    WebCore::IntRect clipBounds() const final { return m_clipBounds; }

    void clipToImageBuffer(WebCore::ImageBuffer&, const WebCore::FloatRect& rect) final
    {
        m_clipBounds.intersect(WebCore::enclosingIntRect(m_ctm.mapRect(rect)));
    }

    void beginTransparencyLayer(float opacity) final
    {
        WebCore::GraphicsContext::beginTransparencyLayer(opacity);
        m_savedStates.push_back({ m_ctm, m_clipBounds, m_layerAlpha });
        m_layerAlpha *= std::clamp(opacity, 0.0f, 1.0f);
    }

    void beginTransparencyLayer(WebCore::CompositeOperator op, WebCore::BlendMode mode) final
    {
        WebCore::GraphicsContext::beginTransparencyLayer(op, mode);
        m_savedStates.push_back({ m_ctm, m_clipBounds, m_layerAlpha });
    }

    void endTransparencyLayer() final
    {
        WebCore::GraphicsContext::endTransparencyLayer();
        if (!m_savedStates.empty()) {
            auto saved = m_savedStates.back();
            m_savedStates.pop_back();
            m_ctm = saved.ctm;
            m_clipBounds = saved.clipBounds;
            m_layerAlpha = saved.layerAlpha;
        }
    }

    using WebCore::GraphicsContext::fillRect;

    void fillRect(const WebCore::FloatRect& rect, RequiresClipToRect = RequiresClipToRect::Yes) final
    {
        if (auto* gradient = fillGradient()) {
            fillRect(rect, *gradient, fillGradientSpaceTransform(), RequiresClipToRect::Yes);
            return;
        }
        fillRectWithColor(rect, fillColor(), compositeOperation(), effectiveAlpha());
    }

    void fillRect(const WebCore::FloatRect& rect, const WebCore::Color& color) final
    {
        fillRectWithColor(rect, color, compositeOperation(), effectiveAlpha());
    }

    void fillRect(const WebCore::FloatRect& rect, WebCore::Gradient& gradient) final
    {
        fillRect(rect, gradient, WebCore::AffineTransform(), RequiresClipToRect::Yes);
    }

    void fillRect(const WebCore::FloatRect& rect, WebCore::Gradient& gradient, const WebCore::AffineTransform& gradientSpaceTransform, RequiresClipToRect = RequiresClipToRect::Yes) final
    {
        rasterizeGradientRect(rect, gradient, gradientSpaceTransform, compositeOperation(), effectiveAlpha());
    }

    void fillRect(const WebCore::FloatRect& rect, const WebCore::Color& color, WebCore::CompositeOperator op, WebCore::BlendMode) final
    {
        fillRectWithColor(rect, color, op, effectiveAlpha());
    }

    void fillRoundedRectImpl(const WebCore::FloatRoundedRect& rect, const WebCore::Color& color) final
    {
        WebCore::Path path;
        path.addRoundedRect(rect);
        rasterizeFilledPath(path, color, WebCore::WindRule::NonZero, compositeOperation(), effectiveAlpha());
    }

    void fillRectWithRoundedHole(const WebCore::FloatRect& rect, const WebCore::FloatRoundedRect& roundedHoleRect, const WebCore::Color& color) final
    {
        WebCore::Path path;
        path.addRect(rect);
        path.addRoundedRect(roundedHoleRect);
        rasterizeFilledPath(path, color, WebCore::WindRule::EvenOdd, compositeOperation(), effectiveAlpha());
    }

    void clearRect(const WebCore::FloatRect& rect) final
    {
        fillRectWithColor(rect, WebCore::Color::transparentBlack, WebCore::CompositeOperator::Copy, 1.0f);
    }

    void strokeRect(const WebCore::FloatRect& rect, float lineWidth) final
    {
        float effectiveWidth = lineWidth > 0.0f ? lineWidth : strokeThickness();
        if (effectiveWidth <= 0.0f)
            return;
        WebCore::Path path;
        path.addRect(rect);
        rasterizeStrokedPath(path, effectiveWidth, strokeColor(), compositeOperation(), effectiveAlpha());
    }

    void fillPath(const WebCore::Path& path) final
    {
        if (auto* gradient = fillGradient()) {
            rasterizeGradientPath(path, *gradient, fillGradientSpaceTransform(), fillRule(), compositeOperation(), effectiveAlpha());
            return;
        }
        rasterizeFilledPath(path, fillColor(), fillRule(), compositeOperation(), effectiveAlpha());
    }

    void strokePath(const WebCore::Path& path) final
    {
        float width = strokeThickness();
        if (width <= 0.0f)
            width = 1.0f;
        rasterizeStrokedPath(path, width, strokeColor(), compositeOperation(), effectiveAlpha());
    }

    using WebCore::GraphicsContext::drawImageBuffer;

    void drawFilteredImageBuffer(WebCore::ImageBuffer* sourceImage, const WebCore::FloatRect& sourceImageRect, WebCore::Filter&, WebCore::FilterResults&) final
    {
        if (!sourceImage || sourceImageRect.isEmpty())
            return;
        drawImageBuffer(*sourceImage, sourceImageRect, WebCore::FloatRect(WebCore::FloatPoint(), sourceImage->logicalSize()), WebCore::ImagePaintingOptions {});
    }

    void drawImageBuffer(WebCore::ImageBuffer& imageBuffer, const WebCore::FloatRect& destRect, const WebCore::FloatRect& srcRect, WebCore::ImagePaintingOptions options = { }) final
    {
        if (destRect.isEmpty() || srcRect.isEmpty())
            return;
        auto nativeImage = imageBuffer.copyNativeImage();
        if (!nativeImage)
            return;
        WebCore::FloatRect scaledSrc = srcRect;
        scaledSrc.scale(imageBuffer.resolutionScale());
        drawNativeImage(*nativeImage, destRect, scaledSrc, options);
    }

    void drawNativeImage(const WebCore::NativeImage& image, const WebCore::FloatRect& destRect, const WebCore::FloatRect& srcRect, WebCore::ImagePaintingOptions options = { }) final
    {
        if (destRect.isEmpty() || srcRect.isEmpty() || m_clipBounds.isEmpty())
            return;
        const auto& platformImage = image.platformImage();
        if (!platformImage)
            return;

        const auto srcImgSize = platformImage->size();
        if (srcImgSize.isEmpty())
            return;

        auto srcBytes = platformImage->bytes();
        const unsigned srcStride = platformImage->bytesPerRow();
        const auto srcFmt = platformImage->pixelFormat();
        const bool srcBgra = isBgraOrder(srcFmt);
        const bool srcOpaque = srcFmt == WebCore::PixelFormat::BGRX8;
        const bool srcPremul = platformImage->isPremultiplied();
        const float globalAlpha = effectiveAlpha();
        const auto op = options.compositeOperator();

        auto invCtm = m_ctm.inverse();
        if (!invCtm)
            return;

        WebCore::IntRect mappedBounds = WebCore::enclosingIntRect(m_ctm.mapRect(destRect));
        mappedBounds.intersect(m_clipBounds);
        if (mappedBounds.isEmpty())
            return;

        const float srcScaleX = srcRect.width() / destRect.width();
        const float srcScaleY = srcRect.height() / destRect.height();

        for (int y = mappedBounds.y(); y < mappedBounds.maxY(); ++y) {
            uint8_t* dstRow = m_pixels.data() + static_cast<size_t>(y) * m_bytesPerRow;
            for (int x = mappedBounds.x(); x < mappedBounds.maxX(); ++x) {
                WebCore::FloatPoint local = invCtm->mapPoint(WebCore::FloatPoint(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f));
                if (local.x() < destRect.x() || local.x() >= destRect.maxX() || local.y() < destRect.y() || local.y() >= destRect.maxY())
                    continue;

                float sx = srcRect.x() + (local.x() - destRect.x()) * srcScaleX;
                float sy = srcRect.y() + (local.y() - destRect.y()) * srcScaleY;
                int ix = std::clamp(static_cast<int>(std::floor(sx)), 0, srcImgSize.width() - 1);
                int iy = std::clamp(static_cast<int>(std::floor(sy)), 0, srcImgSize.height() - 1);

                size_t offset = static_cast<size_t>(iy) * srcStride + static_cast<size_t>(ix) * 4u;
                if (offset + 4u > srcBytes.size())
                    continue;

                const uint8_t* sp = srcBytes.data() + offset;
                float r = static_cast<float>(srcBgra ? sp[2] : sp[0]) / 255.0f;
                float g = static_cast<float>(sp[1]) / 255.0f;
                float b = static_cast<float>(srcBgra ? sp[0] : sp[2]) / 255.0f;
                float a = srcOpaque ? 1.0f : static_cast<float>(sp[3]) / 255.0f;

                PremulRGBA srcColor;
                if (srcPremul) {
                    srcColor = { r * globalAlpha, g * globalAlpha, b * globalAlpha, a * globalAlpha };
                } else {
                    float effA = a * globalAlpha;
                    srcColor = { r * effA, g * effA, b * effA, effA };
                }

                uint8_t* dp = dstRow + static_cast<size_t>(x) * 4u;
                PremulRGBA out = compositePremul(srcColor, readPremulPixel(dp, m_isBgra), op);
                writePremulPixel(dp, out, m_isBgra);
            }
        }
    }

    void drawPattern(const WebCore::NativeImage& image, const WebCore::FloatRect& destRect, const WebCore::FloatRect& tileRect, const WebCore::AffineTransform& patternTransform, const WebCore::FloatPoint& phase, const WebCore::FloatSize& spacing, WebCore::ImagePaintingOptions options = { }) final
    {
        if (destRect.isEmpty() || tileRect.isEmpty() || m_clipBounds.isEmpty())
            return;
        const auto& platformImage = image.platformImage();
        if (!platformImage)
            return;
        const auto srcImgSize = platformImage->size();
        if (srcImgSize.isEmpty())
            return;

        auto srcBytes = platformImage->bytes();
        const unsigned srcStride = platformImage->bytesPerRow();
        const auto srcFmt = platformImage->pixelFormat();
        const bool srcBgra = isBgraOrder(srcFmt);
        const bool srcOpaque = srcFmt == WebCore::PixelFormat::BGRX8;
        const bool srcPremul = platformImage->isPremultiplied();
        const float globalAlpha = effectiveAlpha();
        const auto op = options.compositeOperator();

        auto invCtm = m_ctm.inverse();
        auto invPattern = patternTransform.inverse();
        if (!invCtm || !invPattern)
            return;

        float stepX = tileRect.width() + spacing.width();
        float stepY = tileRect.height() + spacing.height();
        if (stepX <= 0.0f || stepY <= 0.0f)
            return;

        WebCore::IntRect mappedBounds = WebCore::enclosingIntRect(m_ctm.mapRect(destRect));
        mappedBounds.intersect(m_clipBounds);
        if (mappedBounds.isEmpty())
            return;

        for (int y = mappedBounds.y(); y < mappedBounds.maxY(); ++y) {
            uint8_t* dstRow = m_pixels.data() + static_cast<size_t>(y) * m_bytesPerRow;
            for (int x = mappedBounds.x(); x < mappedBounds.maxX(); ++x) {
                WebCore::FloatPoint local = invCtm->mapPoint(WebCore::FloatPoint(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f));
                if (local.x() < destRect.x() || local.x() >= destRect.maxX() || local.y() < destRect.y() || local.y() >= destRect.maxY())
                    continue;
                WebCore::FloatPoint patPt = invPattern->mapPoint(WebCore::FloatPoint(local.x() - phase.x(), local.y() - phase.y()));
                float tx = std::fmod(patPt.x(), stepX);
                if (tx < 0.0f)
                    tx += stepX;
                float ty = std::fmod(patPt.y(), stepY);
                if (ty < 0.0f)
                    ty += stepY;
                if (tx >= tileRect.width() || ty >= tileRect.height())
                    continue;
                int ix = std::clamp(static_cast<int>(std::floor(tileRect.x() + tx)), 0, srcImgSize.width() - 1);
                int iy = std::clamp(static_cast<int>(std::floor(tileRect.y() + ty)), 0, srcImgSize.height() - 1);
                size_t offset = static_cast<size_t>(iy) * srcStride + static_cast<size_t>(ix) * 4u;
                if (offset + 4u > srcBytes.size())
                    continue;
                const uint8_t* sp = srcBytes.data() + offset;
                float r = static_cast<float>(srcBgra ? sp[2] : sp[0]) / 255.0f;
                float g = static_cast<float>(sp[1]) / 255.0f;
                float b = static_cast<float>(srcBgra ? sp[0] : sp[2]) / 255.0f;
                float a = srcOpaque ? 1.0f : static_cast<float>(sp[3]) / 255.0f;
                PremulRGBA srcColor = srcPremul
                    ? PremulRGBA { r * globalAlpha, g * globalAlpha, b * globalAlpha, a * globalAlpha }
                    : PremulRGBA { r * a * globalAlpha, g * a * globalAlpha, b * a * globalAlpha, a * globalAlpha };
                uint8_t* dp = dstRow + static_cast<size_t>(x) * 4u;
                writePremulPixel(dp, compositePremul(srcColor, readPremulPixel(dp, m_isBgra), op), m_isBgra);
            }
        }
    }

    void drawRect(const WebCore::FloatRect& rect, float borderThickness = 1.0f) final
    {
        fillRectWithColor(rect, fillColor(), compositeOperation(), effectiveAlpha());
        if (borderThickness > 0.0f)
            strokeRect(rect, borderThickness);
    }

    void drawLine(const WebCore::FloatPoint& from, const WebCore::FloatPoint& to) final
    {
        WebCore::Path path;
        path.moveTo(from);
        path.addLineTo(to);
        float width = strokeThickness() > 0.0f ? strokeThickness() : 1.0f;
        rasterizeStrokedPath(path, width, strokeColor(), compositeOperation(), effectiveAlpha());
    }

    void drawLinesForText(const WebCore::FloatPoint& origin, float thickness, std::span<const WebCore::FloatSegment> lineSegments, bool, bool, WebCore::StrokeStyle) final
    {
        float lineHeight = std::max(1.0f, thickness);
        for (const auto& segment : lineSegments) {
            WebCore::FloatRect r(origin.x() + segment.begin, origin.y(), segment.end - segment.begin, lineHeight);
            fillRectWithColor(r, strokeColor(), compositeOperation(), effectiveAlpha());
        }
    }

    void drawDotsForDocumentMarker(const WebCore::FloatRect& rect, WebCore::DocumentMarkerLineStyle) final
    {
        fillRectWithColor(rect, strokeColor(), compositeOperation(), effectiveAlpha());
    }

    void drawEllipse(const WebCore::FloatRect& rect) final
    {
        WebCore::Path path;
        path.addEllipseInRect(rect);
        if (fillColor().isVisible())
            rasterizeFilledPath(path, fillColor(), WebCore::WindRule::NonZero, compositeOperation(), effectiveAlpha());
        if (strokeColor().isVisible() && strokeThickness() > 0.0f)
            rasterizeStrokedPath(path, strokeThickness(), strokeColor(), compositeOperation(), effectiveAlpha());
    }

    void drawFocusRing(const WebCore::Path& path, float outlineWidth, const WebCore::Color& color, float) final
    {
        rasterizeStrokedPath(path, std::max(1.0f, outlineWidth), color, compositeOperation(), effectiveAlpha());
    }

    void drawFocusRing(const Vector<WebCore::FloatRect>& rects, float outlineWidth, const WebCore::Color& color, float) final
    {
        for (const auto& rect : rects) {
            WebCore::Path path;
            path.addRect(rect);
            rasterizeStrokedPath(path, std::max(1.0f, outlineWidth), color, compositeOperation(), effectiveAlpha());
        }
    }

    void drawGlyphs(
        const WebCore::Font& font,
        std::span<const WebCore::GlyphBufferGlyph> glyphs,
        std::span<const WebCore::GlyphBufferAdvance> advances,
        const WebCore::FloatPoint& localAnchor,
        WebCore::FontSmoothingMode smoothingMode) final
    {
        drawGlyphsImmediate(font, glyphs, advances, localAnchor, smoothingMode);
    }

    void drawGlyphsImmediate(
        const WebCore::Font& font,
        std::span<const WebCore::GlyphBufferGlyph> glyphs,
        std::span<const WebCore::GlyphBufferAdvance> advances,
        const WebCore::FloatPoint& localAnchor,
        WebCore::FontSmoothingMode) final
    {
        if (glyphs.empty() || m_clipBounds.isEmpty())
            return;

#if USE(FREETYPE)
        auto* monelFace = font.platformData().monelFontFace();
        if (!monelFace)
            return;
        FT_Face face = monelFace->ftFace();
        if (!face)
            return;

        const float fontSize = font.platformData().size();
        if (!std::isfinite(fontSize) || fontSize <= 0.0f)
            return;

        const auto mode = textDrawingMode();
        const bool wantsFill = mode.contains(WebCore::TextDrawingMode::Fill);
        const bool wantsStroke = mode.contains(WebCore::TextDrawingMode::Stroke);
        if (!wantsFill && !wantsStroke)
            return;

        const WebCore::Color textColor = wantsFill ? fillColor() : strokeColor();
        const float globalAlpha = effectiveAlpha();
        const PremulRGBA tint = colorToPremul(textColor, globalAlpha);
        const auto op = compositeOperation();

        float scaleX = static_cast<float>(std::hypot(m_ctm.a(), m_ctm.b()));
        float scaleY = static_cast<float>(std::hypot(m_ctm.c(), m_ctm.d()));
        if (!(scaleX > 0.0f) || !std::isfinite(scaleX))
            scaleX = 1.0f;
        if (!(scaleY > 0.0f) || !std::isfinite(scaleY))
            scaleY = 1.0f;

        const float targetPixelW = std::clamp(fontSize * scaleX, 1.0f, 1024.0f);
        const float targetPixelH = std::clamp(fontSize * scaleY, 1.0f, 1024.0f);

        Locker locker { WebCore::MonelFontFace::sharedFreeTypeLock() };

        float bitmapScale = 1.0f;
        if (FT_IS_SCALABLE(face)) {
            FT_F26Dot6 sizeW26_6 = static_cast<FT_F26Dot6>(std::lround(targetPixelW * 64.0f));
            FT_F26Dot6 sizeH26_6 = static_cast<FT_F26Dot6>(std::lround(targetPixelH * 64.0f));
            if (FT_Set_Char_Size(face, sizeW26_6, sizeH26_6, 72, 72))
                return;
        } else if (face->num_fixed_sizes > 0 && face->available_sizes) {
            int bestIndex = 0;
            float bestDiff = std::numeric_limits<float>::infinity();
            for (int i = 0; i < face->num_fixed_sizes; ++i) {
                float strikeH = static_cast<float>(face->available_sizes[i].height);
                float diff = std::fabs(strikeH - targetPixelH);
                if (diff < bestDiff) {
                    bestDiff = diff;
                    bestIndex = i;
                }
            }
            if (FT_Select_Size(face, bestIndex))
                return;
            float strikeH = static_cast<float>(face->available_sizes[bestIndex].height);
            if (strikeH > 0.0f)
                bitmapScale = targetPixelH / strikeH;
        } else {
            return;
        }

        const bool hasColor = FT_HAS_COLOR(face);
        const FT_Int32 loadFlags = hasColor ? (FT_LOAD_RENDER | FT_LOAD_COLOR) : FT_LOAD_RENDER;

        WebCore::FloatPoint pen = localAnchor;
        for (size_t i = 0; i < glyphs.size(); ++i) {
            const WebCore::GlyphBufferGlyph glyph = glyphs[i];
            if (std::isfinite(pen.x()) && std::isfinite(pen.y())) {
                if (!FT_Load_Glyph(face, static_cast<FT_UInt>(glyph), loadFlags)) {
                    FT_GlyphSlot slot = face->glyph;
                    if (slot && slot->bitmap.buffer && slot->bitmap.width > 0 && slot->bitmap.rows > 0) {
                        const FT_Bitmap& bm = slot->bitmap;
                        const int bmW = static_cast<int>(bm.width);
                        const int bmH = static_cast<int>(bm.rows);
                        const int pitch = bm.pitch;
                        const int absPitch = pitch >= 0 ? pitch : -pitch;

                        WebCore::FloatPoint deviceOrigin = m_ctm.mapPoint(pen);
                        const int baseX = static_cast<int>(std::lround(deviceOrigin.x() + static_cast<float>(slot->bitmap_left) * bitmapScale));
                        const int baseY = static_cast<int>(std::lround(deviceOrigin.y() - static_cast<float>(slot->bitmap_top) * bitmapScale));

                        if (bm.pixel_mode == FT_PIXEL_MODE_BGRA) {
                            const int outW = std::max(1, static_cast<int>(std::lround(static_cast<float>(bmW) * bitmapScale)));
                            const int outH = std::max(1, static_cast<int>(std::lround(static_cast<float>(bmH) * bitmapScale)));
                            for (int dy = 0; dy < outH; ++dy) {
                                int dstY = baseY + dy;
                                if (dstY < m_clipBounds.y() || dstY >= m_clipBounds.maxY())
                                    continue;
                                int sy = std::clamp(static_cast<int>(static_cast<float>(dy) / bitmapScale), 0, bmH - 1);
                                const uint8_t* srcRow = pitch >= 0
                                    ? (bm.buffer + static_cast<size_t>(sy) * static_cast<size_t>(absPitch))
                                    : (bm.buffer + static_cast<size_t>(bmH - 1 - sy) * static_cast<size_t>(absPitch));
                                for (int dx = 0; dx < outW; ++dx) {
                                    int dstX = baseX + dx;
                                    if (dstX < m_clipBounds.x() || dstX >= m_clipBounds.maxX())
                                        continue;
                                    int sx = std::clamp(static_cast<int>(static_cast<float>(dx) / bitmapScale), 0, bmW - 1);
                                    const uint8_t* sp = srcRow + static_cast<size_t>(sx) * 4u;
                                    PremulRGBA src {
                                        (static_cast<float>(sp[2]) / 255.0f) * globalAlpha,
                                        (static_cast<float>(sp[1]) / 255.0f) * globalAlpha,
                                        (static_cast<float>(sp[0]) / 255.0f) * globalAlpha,
                                        (static_cast<float>(sp[3]) / 255.0f) * globalAlpha
                                    };
                                    if (src.a > 0.0f)
                                        blendPixel(dstX, dstY, src, op);
                                }
                            }
                        } else if (bm.pixel_mode == FT_PIXEL_MODE_GRAY) {
                            for (int gy = 0; gy < bmH; ++gy) {
                                int dstY = baseY + gy;
                                if (dstY < m_clipBounds.y() || dstY >= m_clipBounds.maxY())
                                    continue;
                                const uint8_t* srcRow = pitch >= 0
                                    ? (bm.buffer + static_cast<size_t>(gy) * static_cast<size_t>(absPitch))
                                    : (bm.buffer + static_cast<size_t>(bmH - 1 - gy) * static_cast<size_t>(absPitch));
                                for (int gx = 0; gx < bmW; ++gx) {
                                    uint8_t covByte = srcRow[gx];
                                    if (covByte == 0)
                                        continue;
                                    int dstX = baseX + gx;
                                    if (dstX < m_clipBounds.x() || dstX >= m_clipBounds.maxX())
                                        continue;
                                    float cov = static_cast<float>(covByte) / 255.0f;
                                    PremulRGBA src { tint.r * cov, tint.g * cov, tint.b * cov, tint.a * cov };
                                    blendPixel(dstX, dstY, src, op);
                                }
                            }
                        } else if (bm.pixel_mode == FT_PIXEL_MODE_MONO) {
                            for (int gy = 0; gy < bmH; ++gy) {
                                int dstY = baseY + gy;
                                if (dstY < m_clipBounds.y() || dstY >= m_clipBounds.maxY())
                                    continue;
                                const uint8_t* srcRow = pitch >= 0
                                    ? (bm.buffer + static_cast<size_t>(gy) * static_cast<size_t>(absPitch))
                                    : (bm.buffer + static_cast<size_t>(bmH - 1 - gy) * static_cast<size_t>(absPitch));
                                for (int gx = 0; gx < bmW; ++gx) {
                                    if ((srcRow[gx >> 3] & (0x80u >> (gx & 7))) == 0)
                                        continue;
                                    int dstX = baseX + gx;
                                    if (dstX < m_clipBounds.x() || dstX >= m_clipBounds.maxX())
                                        continue;
                                    blendPixel(dstX, dstY, tint, op);
                                }
                            }
                        }
                    }
                }
            }
            if (i < advances.size())
                pen.move(WebCore::size(advances[i]));
        }
#else
        UNUSED_PARAM(font);
        UNUSED_PARAM(glyphs);
        UNUSED_PARAM(advances);
        UNUSED_PARAM(localAnchor);
#endif
    }

private:
    struct SavedState {
        WebCore::AffineTransform ctm;
        WebCore::IntRect clipBounds;
        float layerAlpha;
    };

    float effectiveAlpha() const
    {
        return std::clamp(alpha() * m_layerAlpha, 0.0f, 1.0f);
    }

    void blendPixel(int x, int y, const PremulRGBA& src, WebCore::CompositeOperator op)
    {
        if (x < m_clipBounds.x() || x >= m_clipBounds.maxX() || y < m_clipBounds.y() || y >= m_clipBounds.maxY())
            return;
        uint8_t* dp = m_pixels.data() + static_cast<size_t>(y) * m_bytesPerRow + static_cast<size_t>(x) * 4u;
        if (op == WebCore::CompositeOperator::Copy) {
            writePremulPixel(dp, src, m_isBgra);
            return;
        }
        if (op == WebCore::CompositeOperator::Clear) {
            dp[0] = dp[1] = dp[2] = dp[3] = 0;
            return;
        }
        if (op == WebCore::CompositeOperator::SourceOver && src.a >= 1.0f) {
            writePremulPixel(dp, src, m_isBgra);
            return;
        }
        writePremulPixel(dp, compositePremul(src, readPremulPixel(dp, m_isBgra), op), m_isBgra);
    }

    void fillRectWithColor(const WebCore::FloatRect& rect, const WebCore::Color& color, WebCore::CompositeOperator op, float globalAlpha)
    {
        if (rect.isEmpty() || m_clipBounds.isEmpty())
            return;

        PremulRGBA src = colorToPremul(color, globalAlpha);

        // Axis-aligned fast path when CTM has no rotation or skew.
        if (std::fabs(m_ctm.b()) < 1e-6 && std::fabs(m_ctm.c()) < 1e-6) {
            WebCore::FloatRect mapped = m_ctm.mapRect(rect);
            int x0 = std::max(m_clipBounds.x(), static_cast<int>(std::floor(mapped.x() + 0.5f)));
            int y0 = std::max(m_clipBounds.y(), static_cast<int>(std::floor(mapped.y() + 0.5f)));
            int x1 = std::min(m_clipBounds.maxX(), static_cast<int>(std::floor(mapped.maxX() + 0.5f)));
            int y1 = std::min(m_clipBounds.maxY(), static_cast<int>(std::floor(mapped.maxY() + 0.5f)));
            if (x0 >= x1 || y0 >= y1)
                return;

            for (int y = y0; y < y1; ++y) {
                uint8_t* row = m_pixels.data() + static_cast<size_t>(y) * m_bytesPerRow;
                for (int x = x0; x < x1; ++x) {
                    uint8_t* dp = row + static_cast<size_t>(x) * 4u;
                    if (op == WebCore::CompositeOperator::Copy || (op == WebCore::CompositeOperator::SourceOver && src.a >= 1.0f)) {
                        writePremulPixel(dp, src, m_isBgra);
                    } else if (op == WebCore::CompositeOperator::Clear) {
                        dp[0] = dp[1] = dp[2] = dp[3] = 0;
                    } else {
                        writePremulPixel(dp, compositePremul(src, readPremulPixel(dp, m_isBgra), op), m_isBgra);
                    }
                }
            }
            return;
        }

        // General transformed quad rasterization via polygon scanline filler.
        WebCore::Path path;
        path.addRect(rect);
        rasterizeFilledPath(path, color, WebCore::WindRule::NonZero, op, globalAlpha);
    }

    template<typename ColorFn>
    void scanlineFillSubpaths(const std::vector<Subpath>& subpaths, WebCore::WindRule windRule, WebCore::CompositeOperator op, ColorFn&& colorAtPixel)
    {
        if (subpaths.empty() || m_clipBounds.isEmpty())
            return;

        struct Edge {
            float x0;
            float y0;
            float x1;
            float y1;
            int dir;
        };

        std::vector<Edge> edges;
        float minY = std::numeric_limits<float>::infinity();
        float maxY = -std::numeric_limits<float>::infinity();

        for (const auto& sp : subpaths) {
            if (sp.points.size() < 2)
                continue;
            const size_t n = sp.points.size();
            for (size_t i = 0; i < n; ++i) {
                const auto& a = sp.points[i];
                const auto& b = sp.points[(i + 1) % n];
                if (std::fabs(a.y() - b.y()) < 1e-6f)
                    continue;
                if (a.y() < b.y()) {
                    edges.push_back({ a.x(), a.y(), b.x(), b.y(), 1 });
                    minY = std::min(minY, a.y());
                    maxY = std::max(maxY, b.y());
                } else {
                    edges.push_back({ b.x(), b.y(), a.x(), a.y(), -1 });
                    minY = std::min(minY, b.y());
                    maxY = std::max(maxY, a.y());
                }
            }
        }

        if (edges.empty())
            return;

        int yStart = std::max(m_clipBounds.y(), static_cast<int>(std::floor(minY)));
        int yEnd = std::min(m_clipBounds.maxY(), static_cast<int>(std::ceil(maxY)));
        if (yStart >= yEnd)
            return;

        struct Crossing {
            float x;
            int dir;
        };
        std::vector<Crossing> crossings;

        for (int y = yStart; y < yEnd; ++y) {
            float sampleY = static_cast<float>(y) + 0.5f;
            crossings.clear();
            for (const auto& e : edges) {
                if (sampleY >= e.y0 && sampleY < e.y1) {
                    float t = (sampleY - e.y0) / (e.y1 - e.y0);
                    float x = e.x0 + t * (e.x1 - e.x0);
                    crossings.push_back({ x, e.dir });
                }
            }
            if (crossings.size() < 2)
                continue;

            std::sort(crossings.begin(), crossings.end(), [](const Crossing& lhs, const Crossing& rhs) {
                return lhs.x < rhs.x;
            });

            if (windRule == WebCore::WindRule::EvenOdd) {
                for (size_t i = 0; i + 1 < crossings.size(); i += 2) {
                    int x0 = std::max(m_clipBounds.x(), static_cast<int>(std::ceil(crossings[i].x - 0.5f)));
                    int x1 = std::min(m_clipBounds.maxX(), static_cast<int>(std::floor(crossings[i + 1].x - 0.5f)) + 1);
                    for (int x = x0; x < x1; ++x)
                        blendPixel(x, y, colorAtPixel(static_cast<float>(x) + 0.5f, sampleY), op);
                }
            } else {
                int winding = 0;
                for (size_t i = 0; i + 1 < crossings.size(); ++i) {
                    winding += crossings[i].dir;
                    if (winding != 0) {
                        int x0 = std::max(m_clipBounds.x(), static_cast<int>(std::ceil(crossings[i].x - 0.5f)));
                        int x1 = std::min(m_clipBounds.maxX(), static_cast<int>(std::floor(crossings[i + 1].x - 0.5f)) + 1);
                        for (int x = x0; x < x1; ++x)
                            blendPixel(x, y, colorAtPixel(static_cast<float>(x) + 0.5f, sampleY), op);
                    }
                }
            }
        }
    }

    void rasterizeFilledPath(const WebCore::Path& path, const WebCore::Color& color, WebCore::WindRule windRule, WebCore::CompositeOperator op, float globalAlpha)
    {
        auto subpaths = flattenPath(path, m_ctm);
        PremulRGBA src = colorToPremul(color, globalAlpha);
        scanlineFillSubpaths(subpaths, windRule, op, [&](float, float) { return src; });
    }

    PremulRGBA evaluateGradientAtDevicePoint(const WebCore::Gradient& gradient, const WebCore::AffineTransform& invGradToDevice, float dx, float dy, float globalAlpha) const
    {
        WebCore::FloatPoint p = invGradToDevice.mapPoint(WebCore::FloatPoint(dx, dy));
        return WTF::switchOn(gradient.data(),
            [&](const WebCore::Gradient::LinearData& data) -> PremulRGBA {
                float vx = data.point1.x() - data.point0.x();
                float vy = data.point1.y() - data.point0.y();
                float lenSq = vx * vx + vy * vy;
                float t = lenSq > 1e-6f ? ((p.x() - data.point0.x()) * vx + (p.y() - data.point0.y()) * vy) / lenSq : 0.0f;
                return sampleGradientColor(gradient, t, globalAlpha);
            },
            [&](const WebCore::Gradient::RadialData& data) -> PremulRGBA {
                float cx = data.point1.x();
                float cy = data.point1.y();
                float dist = std::hypot(p.x() - cx, p.y() - cy);
                float denom = data.endRadius - data.startRadius;
                float t = std::fabs(denom) > 1e-6f ? (dist - data.startRadius) / denom : 1.0f;
                return sampleGradientColor(gradient, t, globalAlpha);
            },
            [&](const WebCore::Gradient::ConicData& data) -> PremulRGBA {
                float angle = std::atan2(p.y() - data.point0.y(), p.x() - data.point0.x()) - data.angleRadians;
                float twoPi = 6.28318530717958647692f;
                float t = std::fmod(angle / twoPi, 1.0f);
                if (t < 0.0f)
                    t += 1.0f;
                return sampleGradientColor(gradient, t, globalAlpha);
            });
    }

    void rasterizeGradientRect(const WebCore::FloatRect& rect, const WebCore::Gradient& gradient, const WebCore::AffineTransform& gradientSpaceTransform, WebCore::CompositeOperator op, float globalAlpha)
    {
        WebCore::Path path;
        path.addRect(rect);
        rasterizeGradientPath(path, gradient, gradientSpaceTransform, WebCore::WindRule::NonZero, op, globalAlpha);
    }

    void rasterizeGradientPath(const WebCore::Path& path, const WebCore::Gradient& gradient, const WebCore::AffineTransform& gradientSpaceTransform, WebCore::WindRule windRule, WebCore::CompositeOperator op, float globalAlpha)
    {
        WebCore::AffineTransform gradToDevice = m_ctm;
        gradToDevice.multiply(gradientSpaceTransform);
        auto invGrad = gradToDevice.inverse();
        if (!invGrad)
            return;
        auto subpaths = flattenPath(path, m_ctm);
        scanlineFillSubpaths(subpaths, windRule, op, [&](float dx, float dy) {
            return evaluateGradientAtDevicePoint(gradient, *invGrad, dx, dy, globalAlpha);
        });
    }

    void rasterizeStrokedPath(const WebCore::Path& path, float strokeWidth, const WebCore::Color& color, WebCore::CompositeOperator op, float globalAlpha)
    {
        if (strokeWidth <= 0.0f || m_clipBounds.isEmpty())
            return;

        auto subpaths = flattenPath(path, m_ctm);
        if (subpaths.empty())
            return;

        float sx = static_cast<float>(std::hypot(m_ctm.a(), m_ctm.b()));
        float sy = static_cast<float>(std::hypot(m_ctm.c(), m_ctm.d()));
        float deviceScale = 0.5f * (sx + sy);
        if (deviceScale <= 0.0f)
            deviceScale = 1.0f;
        float halfWidth = std::max(0.5f, 0.5f * strokeWidth * deviceScale);

        std::vector<Subpath> strokeQuads;
        auto emitSegmentQuad = [&](const WebCore::FloatPoint& a, const WebCore::FloatPoint& b) {
            float dx = b.x() - a.x();
            float dy = b.y() - a.y();
            float len = std::hypot(dx, dy);
            if (len < 1e-5f) {
                Subpath dot;
                dot.closed = true;
                dot.points = {
                    { a.x() - halfWidth, a.y() - halfWidth },
                    { a.x() + halfWidth, a.y() - halfWidth },
                    { a.x() + halfWidth, a.y() + halfWidth },
                    { a.x() - halfWidth, a.y() + halfWidth }
                };
                strokeQuads.push_back(std::move(dot));
                return;
            }
            float nx = (-dy / len) * halfWidth;
            float ny = (dx / len) * halfWidth;
            Subpath quad;
            quad.closed = true;
            quad.points = {
                { a.x() + nx, a.y() + ny },
                { b.x() + nx, b.y() + ny },
                { b.x() - nx, b.y() - ny },
                { a.x() - nx, a.y() - ny }
            };
            strokeQuads.push_back(std::move(quad));
        };

        for (const auto& sp : subpaths) {
            if (sp.points.size() < 2)
                continue;
            for (size_t i = 0; i + 1 < sp.points.size(); ++i)
                emitSegmentQuad(sp.points[i], sp.points[i + 1]);
            if (sp.closed && sp.points.size() >= 2)
                emitSegmentQuad(sp.points.back(), sp.points.front());
        }

        PremulRGBA src = colorToPremul(color, globalAlpha);
        scanlineFillSubpaths(strokeQuads, WebCore::WindRule::NonZero, op, [&](float, float) { return src; });
    }

    std::vector<uint8_t>& m_pixels;
    WebCore::IntSize m_size;
    unsigned m_bytesPerRow;
    bool m_isBgra;
    WebCore::DestinationColorSpace m_colorSpace;
    WebCore::AffineTransform m_ctm;
    WebCore::IntRect m_clipBounds;
    float m_layerAlpha { 1.0f };
    std::vector<SavedState> m_savedStates;
};

class MonelSoftwareImageBufferBackend final : public WebCore::ImageBufferBackend {
public:
    static constexpr WebCore::RenderingMode renderingMode = WebCore::RenderingMode::Unaccelerated;

    static size_t calculateMemoryCost(const Parameters& parameters)
    {
        auto backendSize = WebCore::ImageBufferBackend::calculateSafeBackendSize(parameters);
        if (backendSize.isEmpty())
            return 0;
        unsigned stride = static_cast<unsigned>(backendSize.width()) * 4u;
        return WebCore::ImageBufferBackend::calculateMemoryCost(backendSize, stride);
    }

    static std::unique_ptr<MonelSoftwareImageBufferBackend> create(const Parameters& parameters, const WebCore::ImageBufferCreationContext&)
    {
        auto backendSize = WebCore::ImageBufferBackend::calculateSafeBackendSize(parameters);
        if (backendSize.isEmpty())
            return nullptr;

        uint64_t totalBytes = static_cast<uint64_t>(backendSize.width()) * static_cast<uint64_t>(backendSize.height()) * 4u;
        if (totalBytes == 0 || totalBytes > (512ull * 1024ull * 1024ull))
            return nullptr;

        Parameters safeParams = parameters;
        safeParams.backendSize = backendSize;
        if (safeParams.bufferFormat.pixelFormat != WebCore::PixelFormat::RGBA8
            && safeParams.bufferFormat.pixelFormat != WebCore::PixelFormat::BGRA8
            && safeParams.bufferFormat.pixelFormat != WebCore::PixelFormat::BGRX8) {
            safeParams.bufferFormat.pixelFormat = WebCore::PixelFormat::BGRA8;
        }
        return std::unique_ptr<MonelSoftwareImageBufferBackend>(new MonelSoftwareImageBufferBackend(safeParams));
    }

    ~MonelSoftwareImageBufferBackend() final = default;

    WebCore::GraphicsContext& context() final
    {
        return *m_context;
    }

    bool canMapBackingStore() const final { return true; }

    RefPtr<WebCore::NativeImage> copyNativeImage() final
    {
        Vector<uint8_t> copy;
        copy.append(std::span<const uint8_t>(m_pixels.data(), m_pixels.size()));
        auto platformImage = WebCore::MonelPlatformImage::createFromBytes(
            WTF::move(copy),
            size(),
            bytesPerRow(),
            pixelFormat(),
            colorSpace(),
            true,
            true);
        return WebCore::NativeImage::create(RefPtr<WebCore::MonelPlatformImage> { WTF::move(platformImage) });
    }

    RefPtr<WebCore::NativeImage> createNativeImageReference() final
    {
        return copyNativeImage();
    }

    void getPixelBuffer(const WebCore::IntRect& srcRect, WebCore::PixelBuffer& destination) final
    {
        destination.zeroFill();
        if (srcRect.isEmpty() || size().isEmpty())
            return;

        auto dstSpan = destination.bytes();
        const auto dstFormat = destination.format();
        if (dstFormat.pixelFormat != WebCore::PixelFormat::RGBA8 && dstFormat.pixelFormat != WebCore::PixelFormat::BGRA8)
            return;

        const bool srcBgra = isBgraOrder(pixelFormat());
        const bool dstBgra = isBgraOrder(dstFormat.pixelFormat);
        const bool dstUnpremul = dstFormat.alphaFormat == WebCore::AlphaPremultiplication::Unpremultiplied;

        const int dstWidth = srcRect.width();
        const int dstHeight = srcRect.height();
        if (dstWidth <= 0 || dstHeight <= 0)
            return;

        const WebCore::IntRect backendRect(WebCore::IntPoint(), size());
        const WebCore::IntRect clipped = WebCore::intersection(backendRect, srcRect);
        if (clipped.isEmpty())
            return;

        const size_t dstRowBytes = static_cast<size_t>(dstWidth) * 4u;
        const size_t srcRowBytes = bytesPerRow();

        for (int y = 0; y < clipped.height(); ++y) {
            int sy = clipped.y() + y;
            int dy = sy - srcRect.y();
            if (dy < 0 || dy >= dstHeight)
                continue;
            const uint8_t* srcRow = m_pixels.data() + static_cast<size_t>(sy) * srcRowBytes;
            size_t dstRowOffset = static_cast<size_t>(dy) * dstRowBytes;
            if (dstRowOffset + dstRowBytes > dstSpan.size())
                continue;
            uint8_t* dstRow = dstSpan.data() + dstRowOffset;

            for (int x = 0; x < clipped.width(); ++x) {
                int sx = clipped.x() + x;
                int dx = sx - srcRect.x();
                if (dx < 0 || dx >= dstWidth)
                    continue;
                const uint8_t* sp = srcRow + static_cast<size_t>(sx) * 4u;
                uint8_t r = srcBgra ? sp[2] : sp[0];
                uint8_t g = sp[1];
                uint8_t b = srcBgra ? sp[0] : sp[2];
                uint8_t a = sp[3];

                if (dstUnpremul) {
                    r = unpremultiplyChannel(r, a);
                    g = unpremultiplyChannel(g, a);
                    b = unpremultiplyChannel(b, a);
                }

                uint8_t* dp = dstRow + static_cast<size_t>(dx) * 4u;
                if (dstBgra) {
                    dp[0] = b;
                    dp[1] = g;
                    dp[2] = r;
                    dp[3] = a;
                } else {
                    dp[0] = r;
                    dp[1] = g;
                    dp[2] = b;
                    dp[3] = a;
                }
            }
        }
    }

    void putPixelBuffer(const WebCore::PixelBufferSourceView& source, const WebCore::IntRect& srcRect, const WebCore::IntPoint& destPoint, WebCore::AlphaPremultiplication destFormat) final
    {
        if (srcRect.isEmpty() || source.size().isEmpty() || size().isEmpty())
            return;

        const auto srcFormat = source.format();
        if (srcFormat.pixelFormat != WebCore::PixelFormat::RGBA8 && srcFormat.pixelFormat != WebCore::PixelFormat::BGRA8)
            return;

        const auto srcSpan = source.bytes();
        const int srcBufW = source.size().width();
        const int srcBufH = source.size().height();
        const int dstBufW = size().width();
        const int dstBufH = size().height();

        // Clamp coordinates carefully across source buffer, srcRect, and destination backend.
        int startX = 0;
        int startY = 0;
        int copyW = srcRect.width();
        int copyH = srcRect.height();

        if (srcRect.x() < 0) {
            int shift = -srcRect.x();
            startX += shift;
            copyW -= shift;
        }
        if (srcRect.y() < 0) {
            int shift = -srcRect.y();
            startY += shift;
            copyH -= shift;
        }
        if (destPoint.x() + startX < 0) {
            int shift = -(destPoint.x() + startX);
            startX += shift;
            copyW -= shift;
        }
        if (destPoint.y() + startY < 0) {
            int shift = -(destPoint.y() + startY);
            startY += shift;
            copyH -= shift;
        }

        int srcX0 = srcRect.x() + startX;
        int srcY0 = srcRect.y() + startY;
        int dstX0 = destPoint.x() + startX;
        int dstY0 = destPoint.y() + startY;

        copyW = std::min(copyW, std::min(srcBufW - srcX0, dstBufW - dstX0));
        copyH = std::min(copyH, std::min(srcBufH - srcY0, dstBufH - dstY0));
        if (copyW <= 0 || copyH <= 0)
            return;

        const bool srcBgra = isBgraOrder(srcFormat.pixelFormat);
        const bool dstBgra = isBgraOrder(pixelFormat());
        const bool srcIsPremul = srcFormat.alphaFormat == WebCore::AlphaPremultiplication::Premultiplied;
        // Backing store is always premultiplied; honor destFormat if caller explicitly requests Premultiplied/Unpremultiplied conversion.
        const bool storePremul = (destFormat == WebCore::AlphaPremultiplication::Premultiplied);
        const size_t srcRowBytes = static_cast<size_t>(srcBufW) * 4u;
        const size_t dstRowBytes = bytesPerRow();

        for (int y = 0; y < copyH; ++y) {
            size_t srcRowOffset = static_cast<size_t>(srcY0 + y) * srcRowBytes;
            if (srcRowOffset + static_cast<size_t>(srcX0 + copyW) * 4u > srcSpan.size())
                continue;
            const uint8_t* srcRow = srcSpan.data() + srcRowOffset;
            uint8_t* dstRow = m_pixels.data() + static_cast<size_t>(dstY0 + y) * dstRowBytes;

            for (int x = 0; x < copyW; ++x) {
                const uint8_t* sp = srcRow + static_cast<size_t>(srcX0 + x) * 4u;
                uint8_t r = srcBgra ? sp[2] : sp[0];
                uint8_t g = sp[1];
                uint8_t b = srcBgra ? sp[0] : sp[2];
                uint8_t a = sp[3];

                if (!srcIsPremul && storePremul) {
                    r = premultiplyChannel(r, a);
                    g = premultiplyChannel(g, a);
                    b = premultiplyChannel(b, a);
                } else if (srcIsPremul && !storePremul) {
                    r = unpremultiplyChannel(r, a);
                    g = unpremultiplyChannel(g, a);
                    b = unpremultiplyChannel(b, a);
                }

                uint8_t* dp = dstRow + static_cast<size_t>(dstX0 + x) * 4u;
                if (dstBgra) {
                    dp[0] = b;
                    dp[1] = g;
                    dp[2] = r;
                    dp[3] = a;
                } else {
                    dp[0] = r;
                    dp[1] = g;
                    dp[2] = b;
                    dp[3] = a;
                }
            }
        }
    }

    String debugDescription() const final
    {
        return makeString("MonelSoftwareImageBufferBackend "_s, size().width(), 'x', size().height());
    }

protected:
    unsigned bytesPerRow() const final
    {
        return static_cast<unsigned>(size().width()) * 4u;
    }

private:
    explicit MonelSoftwareImageBufferBackend(const Parameters& parameters)
        : WebCore::ImageBufferBackend(parameters)
        , m_pixels(static_cast<size_t>(parameters.backendSize.width()) * static_cast<size_t>(parameters.backendSize.height()) * 4u, 0u)
        , m_context(std::make_unique<MonelSoftwareGraphicsContext>(
              m_pixels,
              parameters.backendSize,
              static_cast<unsigned>(parameters.backendSize.width()) * 4u,
              parameters.bufferFormat.pixelFormat,
              parameters.colorSpace,
              WebCore::ImageBufferBackend::calculateBaseTransform(parameters)))
    {
    }

    std::vector<uint8_t> m_pixels;
    std::unique_ptr<MonelSoftwareGraphicsContext> m_context;
};

} // namespace

RefPtr<WebCore::ImageBuffer> createSoftwareImageBuffer(
    const WebCore::FloatSize& size,
    WebCore::RenderingMode,
    WebCore::RenderingPurpose purpose,
    float resolutionScale,
    const WebCore::DestinationColorSpace& colorSpace,
    WebCore::ImageBufferFormat bufferFormat)
{
    if (size.isEmpty() || !std::isfinite(size.width()) || !std::isfinite(size.height()) || !(resolutionScale > 0.0f))
        return nullptr;

    return WebCore::ImageBuffer::create<MonelSoftwareImageBufferBackend>(
        size,
        resolutionScale,
        colorSpace,
        bufferFormat,
        purpose,
        WebCore::ImageBufferCreationContext { });
}

} // namespace Monel

#endif // USE(CHERENKOV) && !USE(CG) && !USE(SKIA)
