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
#include "MonelIpcGraphicsContext.h"

#include "MonelRemoteCanvasBackend.h"
#include "MonelWebCoreHost.h"
#if USE(CHERENKOV) && !USE(CG) && !USE(SKIA)
#include "MonelSoftwareImageBufferBackend.h"
#endif

#include <WebCore/Color.h>
#include <WebCore/ColorTypes.h>
#include <WebCore/ControlPart.h>
#include <WebCore/DestinationColorSpace.h>
#include <WebCore/DisplayListCherenkov.h>
#include <WebCore/FloatQuad.h>
#include <WebCore/FloatRoundedRect.h>
#include <WebCore/Font.h>
#include <WebCore/Gradient.h>
#include <WebCore/ImageBuffer.h>
#include <WebCore/NativeImage.h>
#include <WebCore/Path.h>
#include <WebCore/PathElement.h>
#include <WebCore/PixelFormat.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>
#include <wtf/TZoneMallocInlines.h>

#if OS(LINUX) && USE(FREETYPE)
#include <WebCore/FontPlatformDataMonel.h>
#include <WebCore/PlatformImageMonel.h>
#elif USE(CG)
#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <CoreText/CoreText.h>
#include <cstring>
#include <limits>
#include <wtf/RetainPtr.h>
#elif USE(SKIA)
#include <skia/core/SkFont.h>
#include <skia/core/SkImage.h>
#include <skia/core/SkImageInfo.h>
#include <skia/core/SkStream.h>
#include <skia/core/SkTypeface.h>
#endif

namespace Monel {

namespace {

bool isFiniteRect(const WebCore::FloatRect& rect)
{
    return std::isfinite(rect.x()) && std::isfinite(rect.y())
        && std::isfinite(rect.width()) && std::isfinite(rect.height())
        && std::isfinite(rect.maxX()) && std::isfinite(rect.maxY());
}

Ipc::RectF64 toIpcRect(const WebCore::FloatRect& rect)
{
    double x = rect.x();
    double y = rect.y();
    double w = rect.width();
    double h = rect.height();
    if (w < 0.0) {
        x += w;
        w = -w;
    }
    if (h < 0.0) {
        y += h;
        h = -h;
    }
    return { x, y, std::max(0.0, w), std::max(0.0, h) };
}

std::optional<Ipc::CornerRadii> toCircularCornerRadii(const WebCore::FloatRoundedRect& rrect)
{
    const auto& radii = rrect.radii();
    auto isCircular = [](const WebCore::FloatSize& s) {
        return std::isfinite(s.width()) && std::isfinite(s.height())
            && s.width() >= 0.0f && s.height() >= 0.0f
            && std::abs(s.width() - s.height()) <= 1e-3f;
    };
    if (!isCircular(radii.topLeft()) || !isCircular(radii.topRight())
        || !isCircular(radii.bottomRight()) || !isCircular(radii.bottomLeft()))
        return std::nullopt;
    return Ipc::CornerRadii {
        std::max(0.0, static_cast<double>(radii.topLeft().width())),
        std::max(0.0, static_cast<double>(radii.topRight().width())),
        std::max(0.0, static_cast<double>(radii.bottomRight().width())),
        std::max(0.0, static_cast<double>(radii.bottomLeft().width())),
    };
}

Ipc::Transform2d toIpcTransform(const WebCore::AffineTransform& t)
{
    return { t.a(), t.b(), t.c(), t.d(), t.e(), t.f() };
}

bool isFiniteTransform(const WebCore::AffineTransform& t)
{
    return std::isfinite(t.a()) && std::isfinite(t.b())
        && std::isfinite(t.c()) && std::isfinite(t.d())
        && std::isfinite(t.e()) && std::isfinite(t.f());
}

Ipc::ColorF32 toIpcColor(const WebCore::Color& color)
{
    auto clampAlpha = [](float a) {
        return std::isfinite(a) ? std::clamp(a, 0.0f, 1.0f) : 1.0f;
    };
    auto sanitizeChannel = [](float c) {
        return std::isfinite(c) ? c : 0.0f;
    };

    switch (color.colorSpace()) {
    case WebCore::ColorSpace::SRGB: {
        auto [r, g, b, a] = color.toColorTypeLossy<WebCore::SRGBA<float>>().resolved();
        return { sanitizeChannel(r), sanitizeChannel(g), sanitizeChannel(b), clampAlpha(a), Ipc::ColorSpace::Srgb };
    }
    case WebCore::ColorSpace::LinearSRGB: {
        auto [r, g, b, a] = color.toColorTypeLossy<WebCore::LinearSRGBA<float>>().resolved();
        return { sanitizeChannel(r), sanitizeChannel(g), sanitizeChannel(b), clampAlpha(a), Ipc::ColorSpace::LinearSrgb };
    }
    case WebCore::ColorSpace::DisplayP3: {
        auto [r, g, b, a] = color.toColorTypeLossy<WebCore::DisplayP3<float>>().resolved();
        return { sanitizeChannel(r), sanitizeChannel(g), sanitizeChannel(b), clampAlpha(a), Ipc::ColorSpace::DisplayP3 };
    }
    case WebCore::ColorSpace::ExtendedLinearSRGB: {
        auto [r, g, b, a] = color.toColorTypeLossy<WebCore::ExtendedLinearSRGBA<float>>().resolved();
        return { sanitizeChannel(r), sanitizeChannel(g), sanitizeChannel(b), clampAlpha(a), Ipc::ColorSpace::ExtendedLinearSrgb };
    }
    case WebCore::ColorSpace::Rec2020: {
        auto [r, g, b, a] = color.toColorTypeLossy<WebCore::Rec2020<float>>().resolved();
        return { sanitizeChannel(r), sanitizeChannel(g), sanitizeChannel(b), clampAlpha(a), Ipc::ColorSpace::Rec2020 };
    }
    default: {
        auto [r, g, b, a] = color.toColorTypeLossy<WebCore::SRGBA<float>>().resolved();
        return { sanitizeChannel(r), sanitizeChannel(g), sanitizeChannel(b), clampAlpha(a), Ipc::ColorSpace::Srgb };
    }
    }
}

Ipc::FillRule toIpcFillRule(WebCore::WindRule rule)
{
    return rule == WebCore::WindRule::EvenOdd ? Ipc::FillRule::EvenOdd : Ipc::FillRule::NonZero;
}

Ipc::StrokeCap toIpcStrokeCap(WebCore::LineCap cap)
{
    switch (cap) {
    case WebCore::LineCap::Butt: return Ipc::StrokeCap::Butt;
    case WebCore::LineCap::Round: return Ipc::StrokeCap::Round;
    case WebCore::LineCap::Square: return Ipc::StrokeCap::Square;
    }
    return Ipc::StrokeCap::Butt;
}

Ipc::StrokeJoin toIpcStrokeJoin(WebCore::LineJoin join)
{
    switch (join) {
    case WebCore::LineJoin::Miter: return Ipc::StrokeJoin::Miter;
    case WebCore::LineJoin::Round: return Ipc::StrokeJoin::Round;
    case WebCore::LineJoin::Bevel: return Ipc::StrokeJoin::Bevel;
    }
    return Ipc::StrokeJoin::Miter;
}

Ipc::CompositeOperator toIpcCompositeOperator(WebCore::CompositeOperator op)
{
    switch (op) {
    case WebCore::CompositeOperator::Clear: return Ipc::CompositeOperator::Clear;
    case WebCore::CompositeOperator::Copy: return Ipc::CompositeOperator::Copy;
    case WebCore::CompositeOperator::SourceOver: return Ipc::CompositeOperator::SourceOver;
    case WebCore::CompositeOperator::SourceIn: return Ipc::CompositeOperator::SourceIn;
    case WebCore::CompositeOperator::SourceOut: return Ipc::CompositeOperator::SourceOut;
    case WebCore::CompositeOperator::SourceAtop: return Ipc::CompositeOperator::SourceAtop;
    case WebCore::CompositeOperator::DestinationOver: return Ipc::CompositeOperator::DestinationOver;
    case WebCore::CompositeOperator::DestinationIn: return Ipc::CompositeOperator::DestinationIn;
    case WebCore::CompositeOperator::DestinationOut: return Ipc::CompositeOperator::DestinationOut;
    case WebCore::CompositeOperator::DestinationAtop: return Ipc::CompositeOperator::DestinationAtop;
    case WebCore::CompositeOperator::XOR: return Ipc::CompositeOperator::Xor;
    case WebCore::CompositeOperator::PlusDarker: return Ipc::CompositeOperator::PlusDarker;
    case WebCore::CompositeOperator::PlusLighter: return Ipc::CompositeOperator::PlusLighter;
    case WebCore::CompositeOperator::Difference: return Ipc::CompositeOperator::Difference;
    }
    return Ipc::CompositeOperator::SourceOver;
}

Ipc::BlendMode toIpcBlendMode(WebCore::BlendMode mode)
{
    switch (mode) {
    case WebCore::BlendMode::Normal: return Ipc::BlendMode::Normal;
    case WebCore::BlendMode::Multiply: return Ipc::BlendMode::Multiply;
    case WebCore::BlendMode::Screen: return Ipc::BlendMode::Screen;
    case WebCore::BlendMode::Darken: return Ipc::BlendMode::Darken;
    case WebCore::BlendMode::Lighten: return Ipc::BlendMode::Lighten;
    case WebCore::BlendMode::Overlay: return Ipc::BlendMode::Overlay;
    case WebCore::BlendMode::ColorDodge: return Ipc::BlendMode::ColorDodge;
    case WebCore::BlendMode::ColorBurn: return Ipc::BlendMode::ColorBurn;
    case WebCore::BlendMode::HardLight: return Ipc::BlendMode::HardLight;
    case WebCore::BlendMode::SoftLight: return Ipc::BlendMode::SoftLight;
    case WebCore::BlendMode::Difference: return Ipc::BlendMode::Difference;
    case WebCore::BlendMode::Exclusion: return Ipc::BlendMode::Exclusion;
    case WebCore::BlendMode::Hue: return Ipc::BlendMode::Hue;
    case WebCore::BlendMode::Saturation: return Ipc::BlendMode::Saturation;
    case WebCore::BlendMode::Color: return Ipc::BlendMode::Color;
    case WebCore::BlendMode::Luminosity: return Ipc::BlendMode::Luminosity;
    case WebCore::BlendMode::PlusDarker: return Ipc::BlendMode::PlusDarker;
    case WebCore::BlendMode::PlusLighter: return Ipc::BlendMode::PlusLighter;
    }
    return Ipc::BlendMode::Normal;
}

Ipc::GradientSpread toIpcGradientSpread(WebCore::GradientSpreadMethod spread)
{
    switch (spread) {
    case WebCore::GradientSpreadMethod::Pad: return Ipc::GradientSpread::Pad;
    case WebCore::GradientSpreadMethod::Reflect: return Ipc::GradientSpread::Reflect;
    case WebCore::GradientSpreadMethod::Repeat: return Ipc::GradientSpread::Repeat;
    }
    return Ipc::GradientSpread::Pad;
}

Ipc::ImageSampling toIpcImageSampling(WebCore::InterpolationQuality quality)
{
    switch (quality) {
    case WebCore::InterpolationQuality::DoNotInterpolate:
        return Ipc::ImageSampling::Nearest;
    case WebCore::InterpolationQuality::High:
        return Ipc::ImageSampling::Cubic;
    case WebCore::InterpolationQuality::Default:
    case WebCore::InterpolationQuality::Low:
    case WebCore::InterpolationQuality::Medium:
        return Ipc::ImageSampling::Linear;
    }
    return Ipc::ImageSampling::Linear;
}

#if OS(LINUX) && USE(FREETYPE)
Ipc::ImagePixelFormat toIpcImagePixelFormat(WebCore::PixelFormat format, bool isPremultiplied)
{
    switch (format) {
    case WebCore::PixelFormat::RGBA8:
        return isPremultiplied ? Ipc::ImagePixelFormat::Rgba8 : Ipc::ImagePixelFormat::Rgba8Unpremultiplied;
    case WebCore::PixelFormat::BGRA8:
        return Ipc::ImagePixelFormat::Bgra8;
    case WebCore::PixelFormat::BGRX8:
        return Ipc::ImagePixelFormat::Bgrx8;
#if ENABLE(PIXEL_FORMAT_RGB10)
    case WebCore::PixelFormat::RGB10:
        return Ipc::ImagePixelFormat::Rgb10;
#endif
#if ENABLE(PIXEL_FORMAT_RGB10A8)
    case WebCore::PixelFormat::RGB10A8:
        return Ipc::ImagePixelFormat::Rgb10A8;
#endif
#if ENABLE(PIXEL_FORMAT_RGBA16F)
    case WebCore::PixelFormat::RGBA16F:
        return Ipc::ImagePixelFormat::Rgba16F;
#endif
    }
    return Ipc::ImagePixelFormat::Rgba8;
}
#endif

// Keep the directed sweep until replay. A chord, an arcTo, or a curve
// already materialized by a platform path must stay on the general path.
struct CircularArc {
    WebCore::FloatPoint center;
    double radius;
    double start;
    double sweep;

    void appendTo(std::vector<uint8_t>&) const;
};

std::optional<CircularArc> circularArc(const WebCore::PathArc& arc)
{
    if (!(arc.radius > 0 && arc.radius <= Ipc::kMaxViewportDim)
        || !std::isfinite(arc.center.x()) || !std::isfinite(arc.center.y()))
        return std::nullopt;
    constexpr double turn = 2 * std::numbers::pi;
    const bool clockwise = arc.direction == WebCore::RotationDirection::Clockwise;
    const double direction = clockwise ? 1 : -1;
    double sweep = direction * (static_cast<double>(arc.endAngle) - arc.startAngle);
    // CanvasPath normalizes full turns in float precision. Leave ambiguous
    // multi-turn inputs to the platform path rather than rounding a short arc.
    if (arc.endAngle == arc.startAngle + static_cast<float>(direction * turn))
        sweep = turn;
    else if (sweep < 0 && sweep > -turn)
        sweep += turn;
    if (!(sweep > 0 && sweep <= turn))
        return std::nullopt;
    double start = std::fmod(arc.startAngle, turn);
    if (start < 0)
        start += turn;
    return CircularArc { arc.center, arc.radius, start == turn ? 0 : start, direction * sweep };
}

std::optional<CircularArc> circularPie(const WebCore::Path& path)
{
    const auto* segments = path.segmentsIfExists();
    if (!segments || segments->size() != 3)
        return std::nullopt;
    const auto* from = std::get_if<WebCore::PathMoveTo>(&(*segments)[0].data());
    const auto* arc = std::get_if<WebCore::PathArc>(&(*segments)[1].data());
    const auto* to = std::get_if<WebCore::PathLineTo>(&(*segments)[2].data());
    if (!from || !arc || !to || from->point != arc->center || to->point != arc->center)
        return std::nullopt;
    return circularArc(*arc);
}

void toIpcPathElements(const WebCore::Path& path, std::vector<Ipc::PathElement>& elements)
{
    elements.clear();
    path.applyElements([&](const WebCore::PathElement& el) {
        switch (el.type) {
        case WebCore::PathElement::Type::MoveToPoint:
            if (std::isfinite(el.points[0].x()) && std::isfinite(el.points[0].y()))
                elements.emplace_back(Ipc::PathMoveTo { el.points[0].x(), el.points[0].y() });
            break;
        case WebCore::PathElement::Type::AddLineToPoint:
            if (std::isfinite(el.points[0].x()) && std::isfinite(el.points[0].y()))
                elements.emplace_back(Ipc::PathLineTo { el.points[0].x(), el.points[0].y() });
            break;
        case WebCore::PathElement::Type::AddQuadCurveToPoint:
            if (std::isfinite(el.points[0].x()) && std::isfinite(el.points[0].y())
                && std::isfinite(el.points[1].x()) && std::isfinite(el.points[1].y())) {
                elements.emplace_back(Ipc::PathQuadTo {
                    el.points[0].x(), el.points[0].y(),
                    el.points[1].x(), el.points[1].y()
                });
            }
            break;
        case WebCore::PathElement::Type::AddCurveToPoint:
            if (std::isfinite(el.points[0].x()) && std::isfinite(el.points[0].y())
                && std::isfinite(el.points[1].x()) && std::isfinite(el.points[1].y())
                && std::isfinite(el.points[2].x()) && std::isfinite(el.points[2].y())) {
                elements.emplace_back(Ipc::PathCubicTo {
                    el.points[0].x(), el.points[0].y(),
                    el.points[1].x(), el.points[1].y(),
                    el.points[2].x(), el.points[2].y()
                });
            }
            break;
        case WebCore::PathElement::Type::CloseSubpath:
            elements.emplace_back(Ipc::PathClose {});
            break;
        }
    });
}

static_assert(std::endian::native == std::endian::little, "Monel direct packed DrawOp encoder assumes little-endian host");

inline void appendLE32(std::vector<uint8_t>& out, uint32_t v)
{
    const size_t pos = out.size();
    out.resize(pos + 4);
    std::memcpy(out.data() + pos, &v, 4);
}

inline void appendLE64(std::vector<uint8_t>& out, uint64_t v)
{
    const size_t pos = out.size();
    out.resize(pos + 8);
    std::memcpy(out.data() + pos, &v, 8);
}

inline void appendF32(std::vector<uint8_t>& out, float v)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    appendLE32(out, bits);
}

inline void appendF64(std::vector<uint8_t>& out, double v)
{
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    appendLE64(out, bits);
}

inline uint8_t packedColorSpace(Ipc::ColorSpace space)
{
    switch (space) {
    case Ipc::ColorSpace::Srgb: return 0;
    case Ipc::ColorSpace::LinearSrgb: return 1;
    case Ipc::ColorSpace::DisplayP3: return 2;
    case Ipc::ColorSpace::LinearDisplayP3: return 3;
    case Ipc::ColorSpace::Rec2020: return 4;
    case Ipc::ColorSpace::ExtendedSrgb: return 5;
    case Ipc::ColorSpace::ExtendedLinearSrgb: return 6;
    }
    return 0;
}

inline uint8_t packedCompositeOperator(Ipc::CompositeOperator op)
{
    switch (op) {
    case Ipc::CompositeOperator::Clear: return 0;
    case Ipc::CompositeOperator::Copy: return 1;
    case Ipc::CompositeOperator::SourceOver: return 2;
    case Ipc::CompositeOperator::SourceIn: return 3;
    case Ipc::CompositeOperator::SourceOut: return 4;
    case Ipc::CompositeOperator::SourceAtop: return 5;
    case Ipc::CompositeOperator::DestinationOver: return 6;
    case Ipc::CompositeOperator::DestinationIn: return 7;
    case Ipc::CompositeOperator::DestinationOut: return 8;
    case Ipc::CompositeOperator::DestinationAtop: return 9;
    case Ipc::CompositeOperator::Xor: return 10;
    case Ipc::CompositeOperator::PlusDarker: return 11;
    case Ipc::CompositeOperator::PlusLighter: return 12;
    case Ipc::CompositeOperator::Difference: return 13;
    }
    return 2;
}

inline uint8_t packedBlendMode(Ipc::BlendMode mode)
{
    switch (mode) {
    case Ipc::BlendMode::Normal: return 0;
    case Ipc::BlendMode::Multiply: return 1;
    case Ipc::BlendMode::Screen: return 2;
    case Ipc::BlendMode::Darken: return 3;
    case Ipc::BlendMode::Lighten: return 4;
    case Ipc::BlendMode::Overlay: return 5;
    case Ipc::BlendMode::ColorDodge: return 6;
    case Ipc::BlendMode::ColorBurn: return 7;
    case Ipc::BlendMode::HardLight: return 8;
    case Ipc::BlendMode::SoftLight: return 9;
    case Ipc::BlendMode::Difference: return 10;
    case Ipc::BlendMode::Exclusion: return 11;
    case Ipc::BlendMode::Hue: return 12;
    case Ipc::BlendMode::Saturation: return 13;
    case Ipc::BlendMode::Color: return 14;
    case Ipc::BlendMode::Luminosity: return 15;
    case Ipc::BlendMode::PlusDarker: return 16;
    case Ipc::BlendMode::PlusLighter: return 17;
    }
    return 0;
}

inline uint8_t packedFillRule(Ipc::FillRule rule)
{
    return rule == Ipc::FillRule::EvenOdd ? 1 : 0;
}

inline uint8_t packedStrokeCap(Ipc::StrokeCap cap)
{
    switch (cap) {
    case Ipc::StrokeCap::Butt: return 0;
    case Ipc::StrokeCap::Round: return 1;
    case Ipc::StrokeCap::Square: return 2;
    }
    return 0;
}

inline uint8_t packedStrokeJoin(Ipc::StrokeJoin join)
{
    switch (join) {
    case Ipc::StrokeJoin::Miter: return 0;
    case Ipc::StrokeJoin::Round: return 1;
    case Ipc::StrokeJoin::Bevel: return 2;
    }
    return 0;
}

inline uint8_t packedImageSampling(Ipc::ImageSampling sampling)
{
    switch (sampling) {
    case Ipc::ImageSampling::Nearest: return 0;
    case Ipc::ImageSampling::Linear: return 1;
    case Ipc::ImageSampling::Cubic: return 2;
    }
    return 1;
}

inline uint8_t packedGradientSpread(Ipc::GradientSpread spread)
{
    switch (spread) {
    case Ipc::GradientSpread::Pad: return 0;
    case Ipc::GradientSpread::Reflect: return 1;
    case Ipc::GradientSpread::Repeat: return 2;
    }
    return 0;
}

void CircularArc::appendTo(std::vector<uint8_t>& out) const
{
    appendF64(out, center.x());
    appendF64(out, center.y());
    appendF64(out, radius);
    appendF64(out, start);
    appendF64(out, sweep);
}

inline void appendPackedRect(std::vector<uint8_t>& out, const Ipc::RectF64& r)
{
    appendF64(out, r.x);
    appendF64(out, r.y);
    appendF64(out, r.width);
    appendF64(out, r.height);
}

inline void appendPackedRadii(std::vector<uint8_t>& out, const Ipc::CornerRadii& r)
{
    appendF64(out, r.topLeft);
    appendF64(out, r.topRight);
    appendF64(out, r.bottomRight);
    appendF64(out, r.bottomLeft);
}

inline void appendPackedColor(std::vector<uint8_t>& out, const Ipc::ColorF32& c)
{
    appendF32(out, c.r);
    appendF32(out, c.g);
    appendF32(out, c.b);
    appendF32(out, c.a);
    out.push_back(packedColorSpace(c.space));
}

void appendPackedPathElements(std::vector<uint8_t>& out, std::span<const Ipc::PathElement> elements)
{
    appendLE32(out, static_cast<uint32_t>(elements.size()));
    for (const auto& el : elements) {
        std::visit([&](const auto& e) {
            using E = std::decay_t<decltype(e)>;
            if constexpr (std::is_same_v<E, Ipc::PathMoveTo>) {
                out.push_back(0);
                appendF64(out, e.x);
                appendF64(out, e.y);
            } else if constexpr (std::is_same_v<E, Ipc::PathLineTo>) {
                out.push_back(1);
                appendF64(out, e.x);
                appendF64(out, e.y);
            } else if constexpr (std::is_same_v<E, Ipc::PathQuadTo>) {
                out.push_back(2);
                appendF64(out, e.cx);
                appendF64(out, e.cy);
                appendF64(out, e.x);
                appendF64(out, e.y);
            } else if constexpr (std::is_same_v<E, Ipc::PathCubicTo>) {
                out.push_back(3);
                appendF64(out, e.c1x);
                appendF64(out, e.c1y);
                appendF64(out, e.c2x);
                appendF64(out, e.c2y);
                appendF64(out, e.x);
                appendF64(out, e.y);
            } else if constexpr (std::is_same_v<E, Ipc::PathClose>) {
                out.push_back(4);
            }
        }, el);
    }
}

void appendPackedGradientStops(std::vector<uint8_t>& out, std::span<const Ipc::GradientStop> stops)
{
    appendLE32(out, static_cast<uint32_t>(stops.size()));
    for (const auto& s : stops) {
        appendF32(out, s.offset);
        appendPackedColor(out, s.color);
    }
}

#if USE(CG)
std::vector<Ipc::VariationSetting> extractCtFontVariations(CTFontRef ctFont)
{
    std::vector<Ipc::VariationSetting> computed;
    if (!ctFont)
        return computed;
    auto variationDict = adoptCF(CTFontCopyVariation(ctFont));
    if (!variationDict)
        return computed;
    auto axesArray = adoptCF(CTFontCopyVariationAxes(ctFont));
    if (!axesArray)
        return computed;
    const CFIndex axisCount = CFArrayGetCount(axesArray.get());
    bool hasNonDefault = false;
    computed.reserve(static_cast<size_t>(axisCount));
    for (CFIndex i = 0; i < axisCount; ++i) {
        auto axisDict = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(axesArray.get(), i));
        auto tagObj = CFDictionaryGetValue(axisDict, kCTFontVariationAxisIdentifierKey);
        auto minObj = CFDictionaryGetValue(axisDict, kCTFontVariationAxisMinimumValueKey);
        auto defObj = CFDictionaryGetValue(axisDict, kCTFontVariationAxisDefaultValueKey);
        auto maxObj = CFDictionaryGetValue(axisDict, kCTFontVariationAxisMaximumValueKey);
        int64_t axisTag = 0;
        double minVal = 0.0, defVal = 0.0, maxVal = 0.0;
        if (!tagObj || !minObj || !defObj || !maxObj
            || CFGetTypeID(tagObj) != CFNumberGetTypeID()
            || !CFNumberGetValue(static_cast<CFNumberRef>(tagObj), kCFNumberSInt64Type, &axisTag)
            || !CFNumberGetValue(static_cast<CFNumberRef>(minObj), kCFNumberFloat64Type, &minVal)
            || !CFNumberGetValue(static_cast<CFNumberRef>(defObj), kCFNumberFloat64Type, &defVal)
            || !CFNumberGetValue(static_cast<CFNumberRef>(maxObj), kCFNumberFloat64Type, &maxVal)) {
            computed.push_back(Ipc::VariationSetting { 0, 0.0f });
            continue;
        }
        double curVal = defVal;
        if (auto curObj = CFDictionaryGetValue(variationDict.get(), tagObj)) {
            if (CFGetTypeID(curObj) == CFNumberGetTypeID())
                CFNumberGetValue(static_cast<CFNumberRef>(curObj), kCFNumberFloat64Type, &curVal);
        }
        float norm = 0.0f;
        if (curVal < defVal && defVal > minVal)
            norm = static_cast<float>(std::clamp((curVal - defVal) / (defVal - minVal), -1.0, 0.0));
        else if (curVal > defVal && maxVal > defVal)
            norm = static_cast<float>(std::clamp((curVal - defVal) / (maxVal - defVal), 0.0, 1.0));
        if (std::abs(norm) > 1e-4f)
            hasNonDefault = true;
        computed.push_back(Ipc::VariationSetting { static_cast<uint32_t>(axisTag), norm });
    }
    if (!hasNonDefault)
        computed.clear();
    return computed;
}

bool extractCgImagePixels(
    CGImageRef cgImage,
    uint32_t& outWidth,
    uint32_t& outHeight,
    Ipc::ImagePixelFormat& outFormat,
    bool& outPremultiplied,
    std::span<const uint8_t>& outSpan,
    std::vector<uint8_t>& ownedPixels,
    RetainPtr<CFDataRef>& retainedData)
{
    if (!cgImage)
        return false;
    const size_t w = CGImageGetWidth(cgImage);
    const size_t h = CGImageGetHeight(cgImage);
    if (w == 0 || h == 0 || w > Ipc::kMaxViewportDim || h > Ipc::kMaxViewportDim)
        return false;
    const size_t rowBytes = w * 4u;
    const size_t expectedBytes = rowBytes * h;
    if (expectedBytes == 0 || expectedBytes > Ipc::kMaxMessageBytes - 1024u)
        return false;

    outWidth = static_cast<uint32_t>(w);
    outHeight = static_cast<uint32_t>(h);

    const size_t bytesPerRow = CGImageGetBytesPerRow(cgImage);
    if (CGImageGetBitsPerComponent(cgImage) == 8
        && CGImageGetBitsPerPixel(cgImage) == 32
        && bytesPerRow >= rowBytes) {
        const CGBitmapInfo info = CGImageGetBitmapInfo(cgImage);
        const uint32_t byteOrder = info & kCGBitmapByteOrderMask;
        const uint32_t alphaInfo = info & kCGBitmapAlphaInfoMask;
        std::optional<Ipc::ImagePixelFormat> directFormat;
        if (byteOrder == kCGBitmapByteOrder32Little
            && (alphaInfo == kCGImageAlphaPremultipliedFirst || alphaInfo == kCGImageAlphaNoneSkipFirst)) {
            directFormat = Ipc::ImagePixelFormat::Bgra8;
        } else if ((byteOrder == kCGBitmapByteOrder32Big || byteOrder == kCGBitmapByteOrderDefault)
            && (alphaInfo == kCGImageAlphaPremultipliedLast || alphaInfo == kCGImageAlphaNoneSkipLast)) {
            directFormat = Ipc::ImagePixelFormat::Rgba8;
        }
        if (directFormat) {
            retainedData = adoptCF(CGDataProviderCopyData(CGImageGetDataProvider(cgImage)));
            const size_t minProviderBytes = bytesPerRow * (h - 1u) + rowBytes;
            if (retainedData && static_cast<size_t>(CFDataGetLength(retainedData.get())) >= minProviderBytes) {
                const uint8_t* srcPtr = CFDataGetBytePtr(retainedData.get());
                outFormat = *directFormat;
                outPremultiplied = true;
                if (bytesPerRow == rowBytes) {
                    outSpan = std::span<const uint8_t>(srcPtr, expectedBytes);
                } else {
                    ownedPixels.resize(expectedBytes);
                    for (size_t row = 0; row < h; ++row)
                        std::memcpy(ownedPixels.data() + row * rowBytes, srcPtr + row * bytesPerRow, rowBytes);
                    outSpan = ownedPixels;
                }
                return true;
            }
        }
    }

    ownedPixels.assign(expectedBytes, 0);
    auto colorSpace = adoptCF(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    auto bitmapContext = adoptCF(CGBitmapContextCreate(
        ownedPixels.data(),
        w,
        h,
        8,
        rowBytes,
        colorSpace.get(),
        static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big)));
    if (!bitmapContext)
        return false;
    CGContextDrawImage(bitmapContext.get(), CGRectMake(0, 0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)), cgImage);
    outFormat = Ipc::ImagePixelFormat::Rgba8;
    outPremultiplied = true;
    outSpan = ownedPixels;
    return true;
}
#endif

uint64_t fnv1aHash64(std::span<const uint8_t> bytes)
{
    uint64_t hash = 14695981039346656037ULL;
    for (uint8_t b : bytes) {
        hash ^= b;
        hash *= 1099511628211ULL;
    }
    return hash;
}

uint64_t fastPixelHash64(std::span<const uint8_t> bytes, uint32_t width, uint32_t height, uint8_t formatTag)
{
    uint64_t h = 0x9E3779B97F4A7C15ULL
        ^ ((static_cast<uint64_t>(width) << 32) | static_cast<uint64_t>(height))
        ^ (static_cast<uint64_t>(formatTag) * 0xBF58476D1CE4E5B9ULL)
        ^ (static_cast<uint64_t>(bytes.size()) * 0x94D049BB133111EBULL);
    auto mixWord = [&](const uint8_t* p) {
        uint64_t word = 0;
        std::memcpy(&word, p, 8);
        h ^= word;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31;
    };

    const uint8_t* ptr = bytes.data();
    const size_t totalBytes = bytes.size();
    constexpr size_t kSmallBufferThreshold = 64u * 1024u;
    if (totalBytes <= kSmallBufferThreshold) {
        size_t offset = 0;
        for (; offset + 8 <= totalBytes; offset += 8)
            mixWord(ptr + offset);
        if (offset < totalBytes) {
            uint64_t tail = 0;
            std::memcpy(&tail, ptr + offset, totalBytes - offset);
            h ^= tail;
            h *= 0x94D049BB133111EBULL;
            h ^= h >> 31;
        }
        return h;
    }

    // Large canvas (> 64 KiB): sample 1024 evenly-spaced 64-bit words plus
    // corners and center row to avoid burning CPU scanning 2-4 MiB per frame.
    const size_t wordCount = totalBytes / 8u;
    const size_t step = std::max<size_t>(1u, wordCount / 1024u);
    for (size_t w = 0; w < wordCount; w += step)
        mixWord(ptr + w * 8u);

    const size_t rowBytes = static_cast<size_t>(width) * 4u;
    if (rowBytes >= 8u && height > 0 && rowBytes * static_cast<size_t>(height) <= totalBytes) {
        mixWord(ptr);
        mixWord(ptr + rowBytes - 8u);
        const size_t lastRow = static_cast<size_t>(height - 1u) * rowBytes;
        mixWord(ptr + lastRow);
        mixWord(ptr + lastRow + rowBytes - 8u);
        const size_t midRow = (static_cast<size_t>(height) / 2u) * rowBytes;
        const size_t rowWords = rowBytes / 8u;
        const size_t rowStep = std::max<size_t>(1u, rowWords / 64u);
        for (size_t rw = 0; rw < rowWords; rw += rowStep)
            mixWord(ptr + midRow + rw * 8u);
    }
    if (totalBytes >= 8u)
        mixWord(ptr + totalBytes - 8u);
    return h;
}

float normalizedShadowRadius(const WebCore::GraphicsDropShadow& shadow)
{
    if (!std::isfinite(shadow.radius) || shadow.radius <= 0.0f)
        return 0.0f;
    if (shadow.radiusMode != WebCore::ShadowRadiusMode::Legacy || shadow.radius <= 8.0f)
        return shadow.radius;
    return 8.0f + 4.0f * std::sqrt((shadow.radius - 8.0f) / 2.0f);
}

bool colorsEqual(const Ipc::ColorF32& a, const Ipc::ColorF32& b)
{
    return a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a && a.space == b.space;
}

bool strokeStylesEqual(const Ipc::StrokeStyle& a, const Ipc::StrokeStyle& b)
{
    return a.width == b.width
        && a.cap == b.cap
        && a.join == b.join
        && a.miterLimit == b.miterLimit
        && a.dashOffset == b.dashOffset
        && a.dashPattern == b.dashPattern;
}

} // namespace

MonelIpcGraphicsContext::MonelIpcGraphicsContext(
    const WebCore::FloatRect& viewportRect,
    uint64_t pageId,
    uint64_t frameNumber,
    Ipc::IpcWriter& writer,
    FontRegistrationCache& fontCache,
    ImageRegistrationCache& imageCache,
    std::vector<uint8_t>& packedOpsOut)
    : WebCore::DisplayList::Recorder(
        WebCore::GraphicsContextState {},
        viewportRect,
        WebCore::AffineTransform {},
        WebCore::DestinationColorSpace::SRGB(),
        DrawGlyphsMode::Normal)
    , m_viewportRect(viewportRect)
    , m_pageId(pageId)
    , m_frameNumber(frameNumber)
    , m_writer(writer)
    , m_fontCache(fontCache)
    , m_imageCache(imageCache)
    , m_packedOps(packedOpsOut)
{
    m_packedOps.clear();
    if (m_packedOps.capacity() < 8192u)
        m_packedOps.reserve(8192u);
    // Reserve 4-byte little-endian header for u32 op_count (patched in finishPackedOps).
    m_packedOps.resize(4, 0);
    m_opCount = 0;
    m_scopes.reserve(32);
    m_scopes.push_back(PendingScope { true, false, WebCore::AffineTransform {} });
    m_flushedScopePrefix = 1;
}

MonelIpcGraphicsContext::~MonelIpcGraphicsContext() = default;

void MonelIpcGraphicsContext::setOutputRootTransform(const WebCore::AffineTransform& transform)
{
    if (!isFiniteTransform(transform))
        return;
    m_outputRootTransform = transform;
    if (!m_scopes.empty()) {
        m_scopes[0].pendingTransform = m_outputRootTransform * m_scopes[0].pendingTransform;
        if (!m_scopes[0].pendingTransform.isIdentity())
            m_flushedScopePrefix = 0;
    }
}

bool MonelIpcGraphicsContext::canEmitNormalOp() const
{
    const uint64_t openScopes = static_cast<uint64_t>(m_emittedSaveDepth) + m_emittedLayerDepth;
    return static_cast<uint64_t>(m_opCount) + openScopes < Ipc::kMaxDrawOpsPerFrame
        && m_packedOps.size() + openScopes + 1024u < Ipc::kMaxMessageBytes;
}

bool MonelIpcGraphicsContext::canEmitScopedPushOp() const
{
    const uint64_t openScopes = static_cast<uint64_t>(m_emittedSaveDepth) + m_emittedLayerDepth;
    return static_cast<uint64_t>(m_opCount) + openScopes + 2u <= Ipc::kMaxDrawOpsPerFrame
        && openScopes < Ipc::kMaxStateStackDepth
        && m_packedOps.size() + openScopes + 1024u < Ipc::kMaxMessageBytes;
}

bool MonelIpcGraphicsContext::intersectsViewport(const WebCore::FloatRect& localRect) const
{
    if (m_viewportRect.isEmpty())
        return true;
    if (!isFiniteRect(localRect))
        return true;
    const WebCore::AffineTransform ctm = m_outputRootTransform.isIdentity()
        ? currentState().ctm
        : (m_outputRootTransform * currentState().ctm);
    if (!isFiniteTransform(ctm))
        return true;
    WebCore::FloatRect mapped = ctm.mapQuad(localRect).boundingBox();
    if (!isFiniteRect(mapped))
        return true;
    if (m_tracked.dropShadow.active) {
        const float blurPad = std::max(0.0f, static_cast<float>(m_tracked.dropShadow.blurRadius)) * 3.0f;
        WebCore::FloatRect shadowRect = mapped;
        shadowRect.move(static_cast<float>(m_tracked.dropShadow.offsetX), static_cast<float>(m_tracked.dropShadow.offsetY));
        shadowRect.inflate(blurPad);
        mapped.unite(shadowRect);
    }
    mapped.inflate(2.0f);
    return mapped.intersects(m_viewportRect);
}

void MonelIpcGraphicsContext::appendPendingTransform(const WebCore::AffineTransform& transform)
{
    if (transform.isIdentity() || !isFiniteTransform(transform))
        return;
    m_scopes.back().pendingTransform.multiply(transform);
    m_flushedScopePrefix = std::min(m_flushedScopePrefix, m_scopes.size() - 1);
}

bool MonelIpcGraphicsContext::flushPendingScopesAndTransforms()
{
    if (m_flushedScopePrefix >= m_scopes.size())
        return true;
    for (size_t i = m_flushedScopePrefix; i < m_scopes.size(); ++i) {
        auto& scope = m_scopes[i];
        if (!scope.emitted) {
            if (!emitSaveRaw())
                return false;
            scope.emitted = true;
            if (m_pendingSaves > 0)
                --m_pendingSaves;
            m_emittedStack.push_back(m_emitted);
        }
        if (!scope.pendingTransform.isIdentity()) {
            const auto ipcTransform = toIpcTransform(scope.pendingTransform);
            if (!emitConcatTransformRaw(ipcTransform))
                return false;
            scope.pendingTransform.makeIdentity();
        }
    }
    m_flushedScopePrefix = m_scopes.size();
    return true;
}

bool MonelIpcGraphicsContext::syncStateForDraw(uint8_t stateMask)
{
    if (!flushPendingScopesAndTransforms())
        return false;
    if ((stateMask & kStateNeedFill) && !colorsEqual(m_emitted.fillColor, m_tracked.fillColor)) {
        if (!emitSetFillColorRaw(m_tracked.fillColor))
            return false;
        m_emitted.fillColor = m_tracked.fillColor;
    }
    if (stateMask & kStateNeedStroke) {
        if (!colorsEqual(m_emitted.strokeColor, m_tracked.strokeColor)) {
            if (!emitSetStrokeColorRaw(m_tracked.strokeColor))
                return false;
            m_emitted.strokeColor = m_tracked.strokeColor;
        }
        if (!strokeStylesEqual(m_emitted.strokeStyle, m_tracked.strokeStyle)) {
            if (!emitStrokeStyleRaw(m_tracked.strokeStyle))
                return false;
            m_emitted.strokeStyle = m_tracked.strokeStyle;
        }
    }
    if (stateMask & kStateNeedCommon) {
        if (m_emitted.alpha != m_tracked.alpha) {
            if (!emitSetAlphaRaw(m_tracked.alpha))
                return false;
            m_emitted.alpha = m_tracked.alpha;
        }
        if (m_emitted.compositeOperator != m_tracked.compositeOperator || m_emitted.blendMode != m_tracked.blendMode) {
            if (!emitSetCompositeModeRaw(m_tracked.compositeOperator, m_tracked.blendMode))
                return false;
            m_emitted.compositeOperator = m_tracked.compositeOperator;
            m_emitted.blendMode = m_tracked.blendMode;
        }
        const bool shadowDiff = m_emitted.dropShadow.active != m_tracked.dropShadow.active
            || (m_tracked.dropShadow.active
                && (m_emitted.dropShadow.offsetX != m_tracked.dropShadow.offsetX
                    || m_emitted.dropShadow.offsetY != m_tracked.dropShadow.offsetY
                    || m_emitted.dropShadow.blurRadius != m_tracked.dropShadow.blurRadius
                    || m_emitted.dropShadow.opacity != m_tracked.dropShadow.opacity
                    || !colorsEqual(m_emitted.dropShadow.color, m_tracked.dropShadow.color)));
        if (shadowDiff) {
            if (m_tracked.dropShadow.active) {
                if (!emitSetDropShadowRaw(
                        m_tracked.dropShadow.offsetX,
                        m_tracked.dropShadow.offsetY,
                        m_tracked.dropShadow.blurRadius,
                        m_tracked.dropShadow.color,
                        m_tracked.dropShadow.opacity))
                    return false;
            } else {
                if (!emitClearDropShadowRaw())
                    return false;
            }
            m_emitted.dropShadow = m_tracked.dropShadow;
        }
    }
    return canEmitNormalOp();
}

bool MonelIpcGraphicsContext::pushInternalSave()
{
    if (!flushPendingScopesAndTransforms())
        return false;
    if (!emitSaveRaw())
        return false;
    m_emittedStack.push_back(m_emitted);
    return true;
}

void MonelIpcGraphicsContext::popInternalSave()
{
    emitRestoreRaw();
    if (!m_emittedStack.empty()) {
        m_emitted = std::move(m_emittedStack.back());
        m_emittedStack.pop_back();
    }
}

std::span<const uint8_t> MonelIpcGraphicsContext::finishPackedOps()
{
    while (!m_emittedScopes.empty()) {
        if (m_emittedScopes.back() == EmittedScope::TransparencyLayer)
            emitEndTransparencyLayerRaw();
        else
            emitRestoreRaw();
    }
    m_layerDepth = 0;
    m_saveDepth = 0;
    m_pendingSaves = 0;
    m_scopes.clear();
    m_layerEmittedStack.clear();
    m_emittedStack.clear();
    m_layerTrackedStack.clear();
    if (m_packedOps.size() >= 4)
        std::memcpy(m_packedOps.data(), &m_opCount, 4);
    return m_packedOps;
}

std::vector<uint8_t> MonelIpcGraphicsContext::takeCommittedOps(uint32_t& outOpCount, bool& outReset)
{
    outOpCount = 0;
    outReset = false;
    if (m_opCount == 0 && !m_pendingFullClear)
        return { };

    while (!m_emittedScopes.empty()) {
        if (m_emittedScopes.back() == EmittedScope::TransparencyLayer)
            emitEndTransparencyLayerRaw();
        else
            emitRestoreRaw();
    }
    if (m_packedOps.size() >= 4)
        std::memcpy(m_packedOps.data(), &m_opCount, 4);

    std::vector<uint8_t> committed = std::move(m_packedOps);
    outOpCount = m_opCount;
    outReset = m_pendingFullClear;

    m_packedOps.clear();
    if (m_packedOps.capacity() < 4096u)
        m_packedOps.reserve(4096u);
    m_packedOps.resize(4, 0);
    m_opCount = 0;
    m_pendingFullClear = false;

    m_emitted = EmittedState {};
    m_emittedStack.clear();
    m_emittedScopes.clear();
    m_emittedSaveDepth = 0;
    m_emittedLayerDepth = 0;
    std::fill(m_layerEmittedStack.begin(), m_layerEmittedStack.end(), false);

    // Re-seed pending scopes from WebCore's active stateStack() so subsequent
    // incremental draws re-establish the canvas's active CTM and save stack.
    m_scopes.clear();
    const auto& stack = stateStack();
    if (stack.isEmpty()) {
        m_scopes.push_back(PendingScope { true, false, m_outputRootTransform });
        m_pendingSaves = 0;
        m_flushedScopePrefix = m_outputRootTransform.isIdentity() ? 1 : 0;
    } else {
        m_scopes.reserve(stack.size());
        WebCore::AffineTransform rootCtm = m_outputRootTransform.isIdentity()
            ? stack[0].ctm
            : (m_outputRootTransform * stack[0].ctm);
        if (!isFiniteTransform(rootCtm))
            rootCtm.makeIdentity();
        m_scopes.push_back(PendingScope { true, false, rootCtm });
        for (size_t i = 1; i < stack.size(); ++i) {
            WebCore::AffineTransform delta;
            if (auto inv = stack[i - 1].ctm.inverse())
                delta = (*inv) * stack[i].ctm;
            else
                delta = stack[i].ctm;
            if (!isFiniteTransform(delta))
                delta.makeIdentity();
            m_scopes.push_back(PendingScope { false, false, delta });
        }
        m_pendingSaves = stack.size() > 1 ? static_cast<uint32_t>(stack.size() - 1) : 0u;
        m_flushedScopePrefix = 0;
    }

    return committed;
}

bool MonelIpcGraphicsContext::emitSaveRaw()
{
    if (!canEmitScopedPushOp())
        return false;
    ++m_opCount;
    ++m_emittedSaveDepth;
    m_emittedScopes.push_back(EmittedScope::Save);
    m_packedOps.push_back(0);
    return true;
}

void MonelIpcGraphicsContext::emitRestoreRaw()
{
    if (m_emittedSaveDepth == 0 || m_emittedScopes.empty() || m_emittedScopes.back() != EmittedScope::Save)
        return;
    ++m_opCount;
    --m_emittedSaveDepth;
    m_emittedScopes.pop_back();
    m_packedOps.push_back(1);
}

bool MonelIpcGraphicsContext::emitConcatTransformRaw(const Ipc::Transform2d& t)
{
    if (!canEmitNormalOp())
        return false;
    ++m_opCount;
    m_packedOps.push_back(2);
    appendF64(m_packedOps, t.a);
    appendF64(m_packedOps, t.b);
    appendF64(m_packedOps, t.c);
    appendF64(m_packedOps, t.d);
    appendF64(m_packedOps, t.e);
    appendF64(m_packedOps, t.f);
    return true;
}

void MonelIpcGraphicsContext::emitClipRect(const Ipc::RectF64& rect)
{
    if (!flushPendingScopesAndTransforms() || !canEmitNormalOp())
        return;
    ++m_opCount;
    m_packedOps.push_back(3);
    appendPackedRect(m_packedOps, rect);
}

void MonelIpcGraphicsContext::emitClipRoundedRect(const Ipc::RectF64& rect, const Ipc::CornerRadii& radii)
{
    if (!flushPendingScopesAndTransforms() || !canEmitNormalOp())
        return;
    ++m_opCount;
    m_packedOps.push_back(4);
    appendPackedRect(m_packedOps, rect);
    appendPackedRadii(m_packedOps, radii);
}

void MonelIpcGraphicsContext::emitClipPath(std::span<const Ipc::PathElement> elements, Ipc::FillRule fillRule)
{
    if (!flushPendingScopesAndTransforms() || !canEmitNormalOp())
        return;
    ++m_opCount;
    m_packedOps.push_back(5);
    m_packedOps.push_back(packedFillRule(fillRule));
    appendPackedPathElements(m_packedOps, elements);
}

bool MonelIpcGraphicsContext::emitSetFillColorRaw(const Ipc::ColorF32& color)
{
    if (!canEmitNormalOp())
        return false;
    ++m_opCount;
    m_packedOps.push_back(6);
    appendPackedColor(m_packedOps, color);
    return true;
}

bool MonelIpcGraphicsContext::emitSetStrokeColorRaw(const Ipc::ColorF32& color)
{
    if (!canEmitNormalOp())
        return false;
    ++m_opCount;
    m_packedOps.push_back(7);
    appendPackedColor(m_packedOps, color);
    return true;
}

bool MonelIpcGraphicsContext::emitStrokeStyleRaw(const Ipc::StrokeStyle& s)
{
    if (!canEmitNormalOp())
        return false;
    ++m_opCount;
    const float w = (std::isfinite(s.width) && s.width >= 0.0) ? static_cast<float>(s.width) : 1.0f;
    const float miter = (std::isfinite(s.miterLimit) && s.miterLimit > 0.0) ? static_cast<float>(s.miterLimit) : 10.0f;
    const float dashOff = std::isfinite(s.dashOffset) ? static_cast<float>(s.dashOffset) : 0.0f;
    m_packedOps.push_back(8);
    appendF32(m_packedOps, w);
    m_packedOps.push_back(packedStrokeCap(s.cap));
    m_packedOps.push_back(packedStrokeJoin(s.join));
    appendF32(m_packedOps, miter);
    appendF32(m_packedOps, dashOff);
    appendLE32(m_packedOps, static_cast<uint32_t>(s.dashPattern.size()));
    for (double d : s.dashPattern)
        appendF32(m_packedOps, static_cast<float>(d));
    return true;
}

bool MonelIpcGraphicsContext::emitSetAlphaRaw(float alpha)
{
    if (!canEmitNormalOp())
        return false;
    ++m_opCount;
    m_packedOps.push_back(9);
    appendF32(m_packedOps, alpha);
    return true;
}

bool MonelIpcGraphicsContext::emitSetCompositeModeRaw(Ipc::CompositeOperator op, Ipc::BlendMode mode)
{
    if (!canEmitNormalOp())
        return false;
    ++m_opCount;
    m_packedOps.push_back(10);
    m_packedOps.push_back(packedCompositeOperator(op));
    m_packedOps.push_back(packedBlendMode(mode));
    return true;
}

bool MonelIpcGraphicsContext::emitSetDropShadowRaw(double offsetX, double offsetY, double blurRadius, const Ipc::ColorF32& color, float opacity)
{
    if (!canEmitNormalOp())
        return false;
    ++m_opCount;
    m_packedOps.push_back(11);
    appendF64(m_packedOps, offsetX);
    appendF64(m_packedOps, offsetY);
    appendF64(m_packedOps, blurRadius);
    appendPackedColor(m_packedOps, color);
    appendF32(m_packedOps, opacity);
    return true;
}

bool MonelIpcGraphicsContext::emitClearDropShadowRaw()
{
    if (!canEmitNormalOp())
        return false;
    ++m_opCount;
    m_packedOps.push_back(12);
    return true;
}

bool MonelIpcGraphicsContext::emitBeginTransparencyLayerRaw(float opacity, Ipc::CompositeOperator op, Ipc::BlendMode mode, std::optional<float> blurSigma)
{
    if (!canEmitScopedPushOp())
        return false;
    ++m_opCount;
    ++m_emittedLayerDepth;
    m_emittedScopes.push_back(EmittedScope::TransparencyLayer);
    m_packedOps.push_back(13);
    appendF32(m_packedOps, opacity);
    m_packedOps.push_back(packedCompositeOperator(op));
    m_packedOps.push_back(packedBlendMode(mode));
    if (blurSigma) {
        m_packedOps.push_back(1);
        appendF32(m_packedOps, *blurSigma);
    } else {
        m_packedOps.push_back(0);
    }
    return true;
}

void MonelIpcGraphicsContext::emitEndTransparencyLayerRaw()
{
    if (m_emittedLayerDepth == 0 || m_emittedScopes.empty() || m_emittedScopes.back() != EmittedScope::TransparencyLayer)
        return;
    ++m_opCount;
    --m_emittedLayerDepth;
    m_emittedScopes.pop_back();
    m_packedOps.push_back(14);
}

void MonelIpcGraphicsContext::emitFillRect(const Ipc::RectF64& rect)
{
    if (!syncStateForDraw(kStateNeedFill | kStateNeedCommon))
        return;
    ++m_opCount;
    m_packedOps.push_back(15);
    appendPackedRect(m_packedOps, rect);
}

void MonelIpcGraphicsContext::emitFillRoundedRect(const Ipc::RectF64& rect, const Ipc::CornerRadii& radii)
{
    if (!syncStateForDraw(kStateNeedFill | kStateNeedCommon))
        return;
    ++m_opCount;
    m_packedOps.push_back(16);
    appendPackedRect(m_packedOps, rect);
    appendPackedRadii(m_packedOps, radii);
}

void MonelIpcGraphicsContext::emitFillPath(std::span<const Ipc::PathElement> elements, Ipc::FillRule fillRule)
{
    if (!syncStateForDraw(kStateNeedFill | kStateNeedCommon))
        return;
    ++m_opCount;
    m_packedOps.push_back(17);
    m_packedOps.push_back(packedFillRule(fillRule));
    appendPackedPathElements(m_packedOps, elements);
}

void MonelIpcGraphicsContext::emitStrokePath(std::span<const Ipc::PathElement> elements)
{
    if (!syncStateForDraw(kStateNeedStroke | kStateNeedCommon))
        return;
    ++m_opCount;
    m_packedOps.push_back(18);
    appendPackedPathElements(m_packedOps, elements);
}

void MonelIpcGraphicsContext::emitDrawImage(uint64_t imageId, const Ipc::RectF64& srcRect, const Ipc::RectF64& dstRect, Ipc::ImageSampling sampling, float opacity)
{
    if (!syncStateForDraw(kStateNeedCommon))
        return;
    ++m_opCount;
    m_packedOps.push_back(20);
    appendLE64(m_packedOps, imageId);
    appendPackedRect(m_packedOps, srcRect);
    appendPackedRect(m_packedOps, dstRect);
    m_packedOps.push_back(packedImageSampling(sampling));
    appendF32(m_packedOps, opacity);
}

void MonelIpcGraphicsContext::emitFillLinearGradient(const Ipc::RectF64& rect, double sx, double sy, double ex, double ey, Ipc::GradientSpread spread, std::span<const Ipc::GradientStop> stops)
{
    if (!syncStateForDraw(kStateNeedCommon))
        return;
    ++m_opCount;
    m_packedOps.push_back(22);
    appendPackedRect(m_packedOps, rect);
    appendF64(m_packedOps, sx);
    appendF64(m_packedOps, sy);
    appendF64(m_packedOps, ex);
    appendF64(m_packedOps, ey);
    m_packedOps.push_back(packedGradientSpread(spread));
    appendPackedGradientStops(m_packedOps, stops);
}

void MonelIpcGraphicsContext::emitFillRadialGradient(const Ipc::RectF64& rect, double sx, double sy, float sr, double ex, double ey, float er, float aspectRatio, Ipc::GradientSpread spread, std::span<const Ipc::GradientStop> stops)
{
    if (!syncStateForDraw(kStateNeedCommon))
        return;
    ++m_opCount;
    m_packedOps.push_back(23);
    appendPackedRect(m_packedOps, rect);
    appendF64(m_packedOps, sx);
    appendF64(m_packedOps, sy);
    appendF32(m_packedOps, sr);
    appendF64(m_packedOps, ex);
    appendF64(m_packedOps, ey);
    appendF32(m_packedOps, er);
    appendF32(m_packedOps, aspectRatio);
    m_packedOps.push_back(packedGradientSpread(spread));
    appendPackedGradientStops(m_packedOps, stops);
}

void MonelIpcGraphicsContext::save(WebCore::GraphicsContextState::Purpose purpose)
{
    updateStateForSave(purpose);
    m_trackedStack.push_back(m_tracked);
    ++m_saveDepth;
    ++m_pendingSaves;
    m_scopes.push_back(PendingScope { false, false, WebCore::AffineTransform {} });
    m_flushedScopePrefix = std::min(m_flushedScopePrefix, m_scopes.size() - 1);
}

void MonelIpcGraphicsContext::restore(WebCore::GraphicsContextState::Purpose purpose)
{
    if (stateStack().size() <= 1 || m_saveDepth == 0)
        return;
    if (!updateStateForRestore(purpose))
        return;
    --m_saveDepth;
    if (!m_trackedStack.empty()) {
        m_tracked = std::move(m_trackedStack.back());
        m_trackedStack.pop_back();
    }
    if (m_scopes.size() > 1 && !m_scopes.back().isTransparencyLayer) {
        const bool wasEmitted = m_scopes.back().emitted;
        m_scopes.pop_back();
        m_flushedScopePrefix = std::min(m_flushedScopePrefix, m_scopes.size());
        if (wasEmitted) {
            emitRestoreRaw();
            if (!m_emittedStack.empty()) {
                m_emitted = std::move(m_emittedStack.back());
                m_emittedStack.pop_back();
            }
        } else if (m_pendingSaves > 0) {
            --m_pendingSaves;
        }
    }
}

void MonelIpcGraphicsContext::translate(float x, float y)
{
    if (!std::isfinite(x) || !std::isfinite(y))
        return;
    if (!updateStateForTranslate(x, y))
        return;
    appendPendingTransform(WebCore::AffineTransform::makeTranslation({ x, y }));
}

void MonelIpcGraphicsContext::rotate(float angleInRadians)
{
    if (!std::isfinite(angleInRadians))
        return;
    if (!updateStateForRotate(angleInRadians))
        return;
    double c = std::cos(angleInRadians);
    double s = std::sin(angleInRadians);
    appendPendingTransform(WebCore::AffineTransform(c, s, -s, c, 0.0, 0.0));
}

void MonelIpcGraphicsContext::scale(const WebCore::FloatSize& scale)
{
    if (!std::isfinite(scale.width()) || !std::isfinite(scale.height()))
        return;
    if (!updateStateForScale(scale))
        return;
    appendPendingTransform(WebCore::AffineTransform::makeScale(scale));
}

void MonelIpcGraphicsContext::concatCTM(const WebCore::AffineTransform& transform)
{
    if (!isFiniteTransform(transform))
        return;
    if (!updateStateForConcatCTM(transform))
        return;
    appendPendingTransform(transform);
}

void MonelIpcGraphicsContext::setCTM(const WebCore::AffineTransform& transform)
{
    if (!isFiniteTransform(transform))
        return;
    auto prev = currentState().ctm;
    updateStateForSetCTM(transform);
    if (auto inv = prev.inverse()) {
        auto delta = (*inv) * transform;
        if (isFiniteTransform(delta))
            appendPendingTransform(delta);
    }
}

void MonelIpcGraphicsContext::setLineCap(WebCore::LineCap cap)
{
    m_tracked.strokeStyle.cap = toIpcStrokeCap(cap);
}

void MonelIpcGraphicsContext::setLineDash(const WebCore::DashArray& array, float dashOffset)
{
    m_tracked.strokeStyle.dashPattern.clear();
    m_tracked.strokeStyle.dashPattern.reserve(array.size());
    for (double d : array) {
        if (std::isfinite(d) && d >= 0.0)
            m_tracked.strokeStyle.dashPattern.push_back(d);
    }
    m_tracked.strokeStyle.dashOffset = std::isfinite(dashOffset) ? dashOffset : 0.0;
}

void MonelIpcGraphicsContext::setLineJoin(WebCore::LineJoin join)
{
    m_tracked.strokeStyle.join = toIpcStrokeJoin(join);
}

void MonelIpcGraphicsContext::setMiterLimit(float limit)
{
    if (std::isfinite(limit) && limit > 0.0f)
        m_tracked.strokeStyle.miterLimit = limit;
}

void MonelIpcGraphicsContext::resetClip()
{
    updateStateForResetClip();
    m_tracked.hasClip = false;
}

void MonelIpcGraphicsContext::clip(const WebCore::FloatRect& rect)
{
    if (!isFiniteRect(rect))
        return;
    updateStateForClip(rect);
    m_tracked.hasClip = true;
    emitClipRect(toIpcRect(rect));
}

void MonelIpcGraphicsContext::clipRoundedRect(const WebCore::FloatRoundedRect& rect)
{
    if (!isFiniteRect(rect.rect()))
        return;
    updateStateForClipRoundedRect(rect);
    m_tracked.hasClip = true;
    if (auto radii = toCircularCornerRadii(rect)) {
        emitClipRoundedRect(toIpcRect(rect.rect()), *radii);
    } else {
        WebCore::Path path;
        path.addRoundedRect(rect);
        toIpcPathElements(path, m_pathScratch);
        if (!m_pathScratch.empty())
            emitClipPath(m_pathScratch, Ipc::FillRule::NonZero);
    }
}

void MonelIpcGraphicsContext::clipOut(const WebCore::FloatRect& rect)
{
    updateStateForClipOut(rect);
}

void MonelIpcGraphicsContext::clipOut(const WebCore::Path& path)
{
    updateStateForClipOut(path);
}

void MonelIpcGraphicsContext::clipOutRoundedRect(const WebCore::FloatRoundedRect& rect)
{
    updateStateForClipOutRoundedRect(rect);
}

void MonelIpcGraphicsContext::clipPath(const WebCore::Path& path, WebCore::WindRule rule)
{
    updateStateForClipPath(path);
    m_tracked.hasClip = true;
    toIpcPathElements(path, m_pathScratch);
    if (!m_pathScratch.empty())
        emitClipPath(m_pathScratch, toIpcFillRule(rule));
}

void MonelIpcGraphicsContext::clipToImageBuffer(WebCore::ImageBuffer&, const WebCore::FloatRect& destRect)
{
    updateStateForClipToImageBuffer(destRect);
    m_tracked.hasClip = true;
    if (isFiniteRect(destRect))
        emitClipRect(toIpcRect(destRect));
}

void MonelIpcGraphicsContext::beginTransparencyLayer(float opacity)
{
    appendStateChangeItemIfNecessary();
    const auto layerOp = m_tracked.compositeOperator;
    const auto layerBlend = m_tracked.blendMode;
    updateStateForBeginTransparencyLayer(opacity);
    ++m_layerDepth;
    m_layerTrackedStack.push_back(m_tracked);
    m_tracked.alpha = 1.0f;
    m_tracked.compositeOperator = Ipc::CompositeOperator::SourceOver;
    m_tracked.blendMode = Ipc::BlendMode::Normal;
    m_tracked.dropShadow = {};
    float clamped = std::isfinite(opacity) ? std::clamp(opacity, 0.0f, 1.0f) : 1.0f;
    const bool emitted = flushPendingScopesAndTransforms()
        && emitBeginTransparencyLayerRaw(
            clamped,
            layerOp,
            layerBlend,
            std::nullopt);
    m_layerEmittedStack.push_back(emitted);
    if (emitted) {
        m_emittedStack.push_back(m_emitted);
        m_emitted.alpha = 1.0f;
        m_emitted.compositeOperator = Ipc::CompositeOperator::SourceOver;
        m_emitted.blendMode = Ipc::BlendMode::Normal;
        m_emitted.dropShadow = {};
        m_scopes.push_back(PendingScope { true, true, WebCore::AffineTransform {} });
        m_flushedScopePrefix = m_scopes.size();
    }
}

void MonelIpcGraphicsContext::beginTransparencyLayer(WebCore::CompositeOperator op, WebCore::BlendMode blend)
{
    appendStateChangeItemIfNecessary();
    const float layerAlpha = std::isfinite(m_tracked.alpha) ? std::clamp(m_tracked.alpha, 0.0f, 1.0f) : 1.0f;
    updateStateForBeginTransparencyLayer(op, blend);
    ++m_layerDepth;
    m_layerTrackedStack.push_back(m_tracked);
    m_tracked.alpha = 1.0f;
    m_tracked.compositeOperator = Ipc::CompositeOperator::SourceOver;
    m_tracked.blendMode = Ipc::BlendMode::Normal;
    m_tracked.dropShadow = {};
    const bool emitted = flushPendingScopesAndTransforms()
        && emitBeginTransparencyLayerRaw(
            layerAlpha,
            toIpcCompositeOperator(op),
            toIpcBlendMode(blend),
            std::nullopt);
    m_layerEmittedStack.push_back(emitted);
    if (emitted) {
        m_emittedStack.push_back(m_emitted);
        m_emitted.alpha = 1.0f;
        m_emitted.compositeOperator = Ipc::CompositeOperator::SourceOver;
        m_emitted.blendMode = Ipc::BlendMode::Normal;
        m_emitted.dropShadow = {};
        m_scopes.push_back(PendingScope { true, true, WebCore::AffineTransform {} });
        m_flushedScopePrefix = m_scopes.size();
    }
}

void MonelIpcGraphicsContext::endTransparencyLayer()
{
    if (m_layerDepth == 0)
        return;
    if (updateStateForEndTransparencyLayer()) {
        --m_layerDepth;
        if (!m_layerTrackedStack.empty()) {
            m_tracked = std::move(m_layerTrackedStack.back());
            m_layerTrackedStack.pop_back();
        }
        bool emitted = false;
        if (!m_layerEmittedStack.empty()) {
            emitted = m_layerEmittedStack.back();
            m_layerEmittedStack.pop_back();
        }
        if (emitted) {
            if (m_scopes.size() > 1 && m_scopes.back().isTransparencyLayer) {
                m_scopes.pop_back();
                m_flushedScopePrefix = std::min(m_flushedScopePrefix, m_scopes.size());
            }
            emitEndTransparencyLayerRaw();
            if (!m_emittedStack.empty()) {
                m_emitted = std::move(m_emittedStack.back());
                m_emittedStack.pop_back();
            }
        }
    }
}

void MonelIpcGraphicsContext::drawFilteredImageBuffer(WebCore::ImageBuffer* sourceImage, const WebCore::FloatRect& sourceImageRect, WebCore::Filter&, WebCore::FilterResults&)
{
    appendStateChangeItemIfNecessary();
    if (!sourceImage || sourceImageRect.isEmpty())
        return;
    drawImageBuffer(*sourceImage, sourceImageRect, WebCore::FloatRect(WebCore::FloatPoint(), sourceImage->logicalSize()), WebCore::ImagePaintingOptions {});
}

#if USE(CHERENKOV) && !USE(CG) && !USE(SKIA)
RefPtr<WebCore::ImageBuffer> MonelIpcGraphicsContext::createImageBuffer(
    const WebCore::FloatSize& size,
    float resolutionScale,
    const WebCore::DestinationColorSpace& colorSpace,
    std::optional<WebCore::RenderingMode> renderingMode,
    std::optional<WebCore::RenderingMethod>,
    WebCore::ImageBufferFormat pixelFormat) const
{
    return createSoftwareImageBuffer(
        size,
        renderingMode.value_or(WebCore::RenderingMode::Unaccelerated),
        WebCore::RenderingPurpose::Unspecified,
        resolutionScale,
        colorSpace,
        pixelFormat);
}

RefPtr<WebCore::ImageBuffer> MonelIpcGraphicsContext::createAlignedImageBuffer(
    const WebCore::FloatSize& size,
    const WebCore::DestinationColorSpace& colorSpace,
    std::optional<WebCore::RenderingMethod> renderingMethod) const
{
    return createScaledImageBuffer(size, scaleFactor(), colorSpace, WebCore::RenderingMode::Unaccelerated, renderingMethod);
}

RefPtr<WebCore::ImageBuffer> MonelIpcGraphicsContext::createAlignedImageBuffer(
    const WebCore::FloatRect& rect,
    const WebCore::DestinationColorSpace& colorSpace,
    std::optional<WebCore::RenderingMethod> renderingMethod) const
{
    return createScaledImageBuffer(rect, scaleFactor(), colorSpace, WebCore::RenderingMode::Unaccelerated, renderingMethod);
}
#endif

void MonelIpcGraphicsContext::drawImageBuffer(WebCore::ImageBuffer& imageBuffer, const WebCore::FloatRect& destRect, const WebCore::FloatRect& srcRect, WebCore::ImagePaintingOptions options)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(destRect) || !isFiniteRect(srcRect))
        return;
    auto dst = toIpcRect(destRect);
    auto src = toIpcRect(srcRect);
    if (dst.width <= 0.0 || dst.height <= 0.0 || src.width <= 0.0 || src.height <= 0.0)
        return;
    if (!intersectsViewport(destRect))
        return;

    // Fast path for Remote 2D Canvas: flush pending command ops and reference the
    // persistent Process-1 GPU canvas texture slot (0x2000... | canvas_id) with
    // zero CPU readback and zero RegisterImage pixel transfer.
    if (auto* remoteCanvas = MonelRemoteCanvasSharing::from(imageBuffer.toBackendSharing())) {
        remoteCanvas->flush();
        const auto logicalSize = imageBuffer.logicalSize();
        const auto backendSize = remoteCanvas->size();
        if (logicalSize.width() > 0.0f && logicalSize.height() > 0.0f
            && backendSize.width() > 0 && backendSize.height() > 0) {
            const double scaleX = static_cast<double>(backendSize.width()) / static_cast<double>(logicalSize.width());
            const double scaleY = static_cast<double>(backendSize.height()) / static_cast<double>(logicalSize.height());
            if (std::isfinite(scaleX) && std::isfinite(scaleY) && scaleX > 0.0 && scaleY > 0.0) {
                src.x *= scaleX;
                src.y *= scaleY;
                src.width *= scaleX;
                src.height *= scaleY;
            }
        }
        auto sampling = toIpcImageSampling(
            options.interpolationQuality() != WebCore::InterpolationQuality::Default
                ? options.interpolationQuality()
                : m_tracked.imageInterpolationQuality);
        const bool hasCustomComposite = options.compositeOperator() != WebCore::CompositeOperator::SourceOver
            || options.blendMode() != WebCore::BlendMode::Normal;
        const auto prevOp = m_tracked.compositeOperator;
        const auto prevBlend = m_tracked.blendMode;
        if (hasCustomComposite) {
            m_tracked.compositeOperator = toIpcCompositeOperator(options.compositeOperator());
            m_tracked.blendMode = toIpcBlendMode(options.blendMode());
        }
        emitDrawImage(remoteCanvas->gpuImageId(), src, dst, sampling, 1.0f);
        if (hasCustomComposite) {
            m_tracked.compositeOperator = prevOp;
            m_tracked.blendMode = prevBlend;
        }
        return;
    }

    auto nativeImage = imageBuffer.createNativeImageReference();
    if (!nativeImage)
        nativeImage = imageBuffer.copyNativeImage();
    if (!nativeImage)
        return;

    // Acquire a bounded reusable canvas slot (0x2000...) from persistent
    // m_imageCache so transient ImageBuffers recycle slot IDs after 4 unused
    // frames instead of leaking unbounded entries into Process 1's image cache.
    uint64_t rawId = imageBuffer.renderingResourceIdentifier().toUInt64();
    if (rawId == 0)
        rawId = reinterpret_cast<uintptr_t>(&imageBuffer);
    auto& slot = m_imageCache.acquireCanvasSlot(rawId, m_pageId, m_frameNumber);
    const uint64_t stableImageId = slot.slotImageId;

    uint32_t width = 0;
    uint32_t height = 0;
    Ipc::ImagePixelFormat format = Ipc::ImagePixelFormat::Rgba8;
    bool premultiplied = true;
    std::span<const uint8_t> pixelSpan;
    std::vector<uint8_t> ownedPixels;
#if USE(CG)
    RetainPtr<CFDataRef> retainedCgData;
#endif

#if OS(LINUX) && USE(FREETYPE)
    auto platformImage = nativeImage->platformImage();
    if (!platformImage)
        return;
    auto sz = platformImage->size();
    if (sz.isEmpty() || static_cast<uint32_t>(sz.width()) > Ipc::kMaxViewportDim || static_cast<uint32_t>(sz.height()) > Ipc::kMaxViewportDim)
        return;
    width = static_cast<uint32_t>(sz.width());
    height = static_cast<uint32_t>(sz.height());
    premultiplied = platformImage->isPremultiplied();
    format = toIpcImagePixelFormat(platformImage->pixelFormat(), premultiplied);
    pixelSpan = platformImage->bytes();
#elif USE(CG)
    CGImageRef cgImage = nativeImage->platformImage().get();
    if (!extractCgImagePixels(cgImage, width, height, format, premultiplied, pixelSpan, ownedPixels, retainedCgData))
        return;
#elif USE(SKIA)
    const auto& skImage = nativeImage->platformImage();
    if (!skImage)
        return;
    const int w = skImage->width();
    const int h = skImage->height();
    if (w <= 0 || h <= 0 || static_cast<uint32_t>(w) > Ipc::kMaxViewportDim || static_cast<uint32_t>(h) > Ipc::kMaxViewportDim)
        return;
    width = static_cast<uint32_t>(w);
    height = static_cast<uint32_t>(h);
    const size_t rowBytes = static_cast<size_t>(w) * 4u;
    const size_t expectedBytes = rowBytes * static_cast<size_t>(h);
    if (expectedBytes == 0 || expectedBytes > Ipc::kMaxMessageBytes - 1024u)
        return;
    ownedPixels.assign(expectedBytes, 0);
    SkImageInfo info = SkImageInfo::Make(w, h, kRGBA_8888_SkColorType, kPremul_SkAlphaType);
    if (!skImage->readPixels(nullptr, info, ownedPixels.data(), rowBytes, 0, 0))
        return;
    format = Ipc::ImagePixelFormat::Rgba8;
    premultiplied = true;
    pixelSpan = ownedPixels;
#else
    drawNativeImage(*nativeImage, destRect, srcRect, options);
    return;
#endif

    if (pixelSpan.empty() || pixelSpan.size() > Ipc::kMaxMessageBytes - 1024u)
        return;

    const uint64_t contentHash = fastPixelHash64(pixelSpan, width, height, static_cast<uint8_t>(format));
    if (!slot.hasHash || slot.contentHash != contentHash) {
        bool sent = false;
#if USE(CG)
        if (ownedPixels.empty() && retainedCgData) {
            CFDataRef rawCf = retainedCgData.leakRef();
            sent = m_writer.sendRegisterImageRetained(
                stableImageId,
                width,
                height,
                format,
                premultiplied,
                pixelSpan,
                const_cast<void*>(static_cast<const void*>(rawCf)),
                [](void* ptr) {
                    CFRelease(static_cast<CFTypeRef>(ptr));
                });
        } else if (!ownedPixels.empty()) {
            sent = m_writer.sendRegisterImageOwned(stableImageId, width, height, format, premultiplied, std::move(ownedPixels));
        } else {
            sent = m_writer.sendRegisterImage(stableImageId, width, height, format, premultiplied, pixelSpan);
        }
#else
        if (!ownedPixels.empty())
            sent = m_writer.sendRegisterImageOwned(stableImageId, width, height, format, premultiplied, std::move(ownedPixels));
        else
            sent = m_writer.sendRegisterImage(stableImageId, width, height, format, premultiplied, pixelSpan);
#endif
        if (!sent)
            return;
        slot.contentHash = contentHash;
        slot.hasHash = true;
    }

    auto sampling = toIpcImageSampling(
        options.interpolationQuality() != WebCore::InterpolationQuality::Default
            ? options.interpolationQuality()
            : m_tracked.imageInterpolationQuality);
    const bool hasCustomComposite = options.compositeOperator() != WebCore::CompositeOperator::SourceOver
        || options.blendMode() != WebCore::BlendMode::Normal;
    const auto prevOp = m_tracked.compositeOperator;
    const auto prevBlend = m_tracked.blendMode;
    if (hasCustomComposite) {
        m_tracked.compositeOperator = toIpcCompositeOperator(options.compositeOperator());
        m_tracked.blendMode = toIpcBlendMode(options.blendMode());
    }
    emitDrawImage(stableImageId, src, dst, sampling, 1.0f);
    if (hasCustomComposite) {
        m_tracked.compositeOperator = prevOp;
        m_tracked.blendMode = prevBlend;
    }
}

void MonelIpcGraphicsContext::drawExternalImage(uint64_t imageId, uint32_t width, uint32_t height, const WebCore::FloatRect& destRect)
{
    appendStateChangeItemIfNecessary();
    if (imageId == 0 || width == 0 || height == 0 || !isFiniteRect(destRect) || destRect.isEmpty())
        return;
    emitDrawImage(
        imageId,
        Ipc::RectF64 { 0.0, 0.0, static_cast<double>(width), static_cast<double>(height) },
        toIpcRect(destRect),
        Ipc::ImageSampling::Linear,
        1.0f);
}

bool MonelIpcGraphicsContext::ensureImageRegistered(const WebCore::NativeImage& image, uint64_t& outImageId, WebCore::IntSize& outSize)
{
#if OS(LINUX) && USE(FREETYPE)
    auto platformImage = image.platformImage();
    if (!platformImage)
        return false;
    outSize = platformImage->size();
    if (outSize.isEmpty())
        return false;
    outImageId = platformImage->uniqueID();
    if (outImageId == 0)
        return false;
    if (m_imageCache.registeredImageIds.contains(outImageId))
        return true;

    auto bytes = platformImage->bytes();
    auto format = toIpcImagePixelFormat(platformImage->pixelFormat(), platformImage->isPremultiplied());
    if (bytes.empty() || bytes.size() > Ipc::kMaxMessageBytes - 1024)
        return false;

    if (m_writer.sendRegisterImage(
            outImageId,
            static_cast<uint32_t>(outSize.width()),
            static_cast<uint32_t>(outSize.height()),
            format,
            platformImage->isPremultiplied(),
            bytes)) {
        m_imageCache.registeredImageIds.insert(outImageId);
        return true;
    }
    return false;
#elif USE(CG)
    CGImageRef cgImage = image.platformImage().get();
    if (!cgImage)
        return false;
    const size_t width = CGImageGetWidth(cgImage);
    const size_t height = CGImageGetHeight(cgImage);
    if (width == 0 || height == 0 || width > Ipc::kMaxViewportDim || height > Ipc::kMaxViewportDim)
        return false;
    outSize = WebCore::IntSize(static_cast<int>(width), static_cast<int>(height));
    uint64_t resourceId = image.renderingResourceIdentifier().toUInt64();
    if (resourceId == 0)
        resourceId = reinterpret_cast<uintptr_t>(cgImage);
    if (resourceId == 0)
        return false;
    if (auto it = m_imageCache.resourceIdToImageId.find(resourceId); it != m_imageCache.resourceIdToImageId.end()) {
        outImageId = it->second;
        return true;
    }
    if (m_imageCache.registeredImageIds.contains(resourceId)) {
        outImageId = resourceId;
        m_imageCache.resourceIdToImageId.emplace(resourceId, resourceId);
        return true;
    }

    // Secondary cache keyed by (CGImageGetDataProvider(cgImage), width, height)
    // so decoded images reused across SPA navigations skip ImageIO re-decode.
    CGDataProviderRef provider = CGImageGetDataProvider(cgImage);
    const CgImageProviderKey providerKey {
        reinterpret_cast<uintptr_t>(provider),
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(height),
    };
    if (provider) {
        if (auto pit = m_imageCache.cgProviderToImageId.find(providerKey); pit != m_imageCache.cgProviderToImageId.end()) {
            outImageId = pit->second;
            if (m_imageCache.resourceIdToImageId.size() >= ImageRegistrationCache::kMaxCgProviderEntries)
                m_imageCache.resourceIdToImageId.clear();
            m_imageCache.resourceIdToImageId.emplace(resourceId, outImageId);
            return true;
        }
    }

    outImageId = resourceId;
    uint32_t w = 0;
    uint32_t h = 0;
    Ipc::ImagePixelFormat format = Ipc::ImagePixelFormat::Rgba8;
    bool premultiplied = true;
    std::span<const uint8_t> pixelSpan;
    std::vector<uint8_t> ownedPixels;
    RetainPtr<CFDataRef> retainedCgData;
    if (!extractCgImagePixels(cgImage, w, h, format, premultiplied, pixelSpan, ownedPixels, retainedCgData))
        return false;
    bool sent = false;
    if (ownedPixels.empty() && retainedCgData) {
        CFDataRef rawCf = retainedCgData.leakRef();
        sent = m_writer.sendRegisterImageRetained(
            outImageId,
            w,
            h,
            format,
            premultiplied,
            pixelSpan,
            const_cast<void*>(static_cast<const void*>(rawCf)),
            [](void* ptr) {
                CFRelease(static_cast<CFTypeRef>(ptr));
            });
    } else if (!ownedPixels.empty()) {
        sent = m_writer.sendRegisterImageOwned(outImageId, w, h, format, premultiplied, std::move(ownedPixels));
    } else {
        sent = m_writer.sendRegisterImage(outImageId, w, h, format, premultiplied, pixelSpan);
    }
    if (sent) {
        m_imageCache.registeredImageIds.insert(outImageId);
        if (m_imageCache.resourceIdToImageId.size() >= ImageRegistrationCache::kMaxCgProviderEntries)
            m_imageCache.resourceIdToImageId.clear();
        m_imageCache.resourceIdToImageId.emplace(resourceId, outImageId);
        if (provider) {
            if (m_imageCache.cgProviderToImageId.size() >= ImageRegistrationCache::kMaxCgProviderEntries)
                m_imageCache.cgProviderToImageId.clear();
            m_imageCache.cgProviderToImageId.emplace(providerKey, outImageId);
        }
        return true;
    }
    return false;
#elif USE(SKIA)
    const auto& skImage = image.platformImage();
    if (!skImage)
        return false;
    const int width = skImage->width();
    const int height = skImage->height();
    if (width <= 0 || height <= 0 || static_cast<uint32_t>(width) > Ipc::kMaxViewportDim || static_cast<uint32_t>(height) > Ipc::kMaxViewportDim)
        return false;
    outSize = WebCore::IntSize(width, height);
    outImageId = image.renderingResourceIdentifier().toUInt64();
    if (outImageId == 0)
        outImageId = static_cast<uint64_t>(skImage->uniqueID());
    if (outImageId == 0)
        return false;
    if (m_imageCache.registeredImageIds.contains(outImageId))
        return true;

    const size_t rowBytes = static_cast<size_t>(width) * 4u;
    const size_t byteCount = rowBytes * static_cast<size_t>(height);
    if (byteCount == 0 || byteCount > Ipc::kMaxMessageBytes - 1024u)
        return false;
    std::vector<uint8_t> pixels(byteCount, 0);
    SkImageInfo info = SkImageInfo::Make(width, height, kRGBA_8888_SkColorType, kPremul_SkAlphaType);
    if (!skImage->readPixels(nullptr, info, pixels.data(), rowBytes, 0, 0))
        return false;
    if (m_writer.sendRegisterImageOwned(
            outImageId,
            static_cast<uint32_t>(width),
            static_cast<uint32_t>(height),
            Ipc::ImagePixelFormat::Rgba8,
            true,
            std::move(pixels))) {
        m_imageCache.registeredImageIds.insert(outImageId);
        return true;
    }
    return false;
#else
    UNUSED_PARAM(image);
    outImageId = 0;
    outSize = {};
    return false;
#endif
}

void MonelIpcGraphicsContext::drawNativeImage(const WebCore::NativeImage& image, const WebCore::FloatRect& destRect, const WebCore::FloatRect& srcRect, WebCore::ImagePaintingOptions options)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(destRect) || !isFiniteRect(srcRect))
        return;
    auto dst = toIpcRect(destRect);
    auto src = toIpcRect(srcRect);
    if (dst.width <= 0.0 || dst.height <= 0.0 || src.width <= 0.0 || src.height <= 0.0)
        return;
    if (!intersectsViewport(destRect))
        return;

    uint64_t imageId = 0;
    WebCore::IntSize size;
    if (!ensureImageRegistered(image, imageId, size))
        return;

    auto sampling = toIpcImageSampling(
        options.interpolationQuality() != WebCore::InterpolationQuality::Default
            ? options.interpolationQuality()
            : m_tracked.imageInterpolationQuality);
    const bool hasCustomComposite = options.compositeOperator() != WebCore::CompositeOperator::SourceOver
        || options.blendMode() != WebCore::BlendMode::Normal;
    const auto prevOp = m_tracked.compositeOperator;
    const auto prevBlend = m_tracked.blendMode;
    if (hasCustomComposite) {
        m_tracked.compositeOperator = toIpcCompositeOperator(options.compositeOperator());
        m_tracked.blendMode = toIpcBlendMode(options.blendMode());
    }
    emitDrawImage(imageId, src, dst, sampling, 1.0f);
    if (hasCustomComposite) {
        m_tracked.compositeOperator = prevOp;
        m_tracked.blendMode = prevBlend;
    }
}

void MonelIpcGraphicsContext::drawSystemImage(WebCore::SystemImage&, const WebCore::FloatRect&)
{
    appendStateChangeItemIfNecessary();
}

void MonelIpcGraphicsContext::drawRect(const WebCore::FloatRect& rect, float borderThickness)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(rect))
        return;
    auto ipcRect = toIpcRect(rect);
    if (ipcRect.width <= 0.0 || ipcRect.height <= 0.0)
        return;
    if (m_tracked.fillColor.a > 0.0f || m_tracked.compositeOperator != Ipc::CompositeOperator::SourceOver)
        emitFillRect(ipcRect);
    if (currentState().state.strokeStyle() != WebCore::StrokeStyle::NoStroke
        && borderThickness > 0.0f
        && std::isfinite(borderThickness)
        && m_tracked.strokeColor.a > 0.0f)
        strokeRect(rect, borderThickness);
}

void MonelIpcGraphicsContext::drawLine(const WebCore::FloatPoint& p1, const WebCore::FloatPoint& p2)
{
    appendStateChangeItemIfNecessary();
    if (currentState().state.strokeStyle() == WebCore::StrokeStyle::NoStroke)
        return;
    if (!std::isfinite(p1.x()) || !std::isfinite(p1.y()) || !std::isfinite(p2.x()) || !std::isfinite(p2.y()))
        return;
    const Ipc::PathElement elements[2] = {
        Ipc::PathMoveTo { p1.x(), p1.y() },
        Ipc::PathLineTo { p2.x(), p2.y() },
    };
    emitStrokePath(elements);
}

void MonelIpcGraphicsContext::drawLinesForText(const WebCore::FloatPoint& point, float thickness, std::span<const WebCore::FloatSegment> lineSegments, bool, bool doubleLines, WebCore::StrokeStyle)
{
    appendStateChangeItemIfNecessary();
    if (lineSegments.empty() || !std::isfinite(thickness) || thickness <= 0.0f)
        return;
    const auto prevFill = m_tracked.fillColor;
    m_tracked.fillColor = m_tracked.strokeColor;
    for (const auto& seg : lineSegments) {
        if (!std::isfinite(seg.begin) || !std::isfinite(seg.end) || seg.end <= seg.begin)
            continue;
        WebCore::FloatRect lineRect(point.x() + seg.begin, point.y(), seg.end - seg.begin, thickness);
        if (isFiniteRect(lineRect) && intersectsViewport(lineRect))
            emitFillRect(toIpcRect(lineRect));
        if (doubleLines) {
            WebCore::FloatRect secondRect(point.x() + seg.begin, point.y() + thickness * 2.0f, seg.end - seg.begin, thickness);
            if (isFiniteRect(secondRect) && intersectsViewport(secondRect))
                emitFillRect(toIpcRect(secondRect));
        }
    }
    m_tracked.fillColor = prevFill;
}

void MonelIpcGraphicsContext::drawDotsForDocumentMarker(const WebCore::FloatRect&, WebCore::DocumentMarkerLineStyle)
{
    appendStateChangeItemIfNecessary();
}

void MonelIpcGraphicsContext::drawEllipse(const WebCore::FloatRect& rect)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(rect))
        return;
    auto ipcRect = toIpcRect(rect);
    if (ipcRect.width <= 0.0 || ipcRect.height <= 0.0)
        return;
    WebCore::Path path;
    path.addEllipseInRect(rect);
    toIpcPathElements(path, m_pathScratch);
    if (m_pathScratch.empty())
        return;
    if (m_tracked.fillGradient) {
        if (pushInternalSave()) {
            emitClipPath(m_pathScratch, Ipc::FillRule::NonZero);
            emitGradientFill(rect, *m_tracked.fillGradient, m_tracked.fillGradientTransform);
            popInternalSave();
        }
    } else if (m_tracked.fillColor.a > 0.0f || m_tracked.compositeOperator != Ipc::CompositeOperator::SourceOver)
        emitFillPath(m_pathScratch, Ipc::FillRule::NonZero);
    if (currentState().state.strokeStyle() != WebCore::StrokeStyle::NoStroke && m_tracked.strokeColor.a > 0.0f)
        emitStrokePath(m_pathScratch);
}

void MonelIpcGraphicsContext::drawPath(const WebCore::Path& path)
{
    appendStateChangeItemIfNecessary();
    toIpcPathElements(path, m_pathScratch);
    if (m_pathScratch.empty())
        return;
    if (m_tracked.fillGradient) {
        auto bounds = path.fastBoundingRect();
        if (isFiniteRect(bounds) && !bounds.isEmpty() && pushInternalSave()) {
            emitClipPath(m_pathScratch, toIpcFillRule(m_tracked.fillRule));
            emitGradientFill(bounds, *m_tracked.fillGradient, m_tracked.fillGradientTransform);
            popInternalSave();
        }
    } else if (m_tracked.fillColor.a > 0.0f)
        emitFillPath(m_pathScratch, toIpcFillRule(m_tracked.fillRule));
    if (currentState().state.strokeStyle() != WebCore::StrokeStyle::NoStroke && m_tracked.strokeColor.a > 0.0f)
        emitStrokePath(m_pathScratch);
}

void MonelIpcGraphicsContext::drawFocusRing(const WebCore::Path& path, float outlineWidth, const WebCore::Color& color, float zoomFactor)
{
    appendStateChangeItemIfNecessary();
    toIpcPathElements(path, m_pathScratch);
    if (m_pathScratch.empty())
        return;
    float width = (std::isfinite(outlineWidth) && outlineWidth > 0.0f) ? outlineWidth : (3.0f * (std::isfinite(zoomFactor) && zoomFactor > 0.0f ? zoomFactor : 1.0f));
    const auto prevColor = m_tracked.strokeColor;
    const auto prevWidth = m_tracked.strokeStyle.width;
    m_tracked.strokeColor = toIpcColor(color);
    m_tracked.strokeStyle.width = width;
    emitStrokePath(m_pathScratch);
    m_tracked.strokeStyle.width = prevWidth;
    m_tracked.strokeColor = prevColor;
}

void MonelIpcGraphicsContext::drawFocusRing(const Vector<WebCore::FloatRect>& rects, float outlineWidth, const WebCore::Color& color, float zoomFactor)
{
    WebCore::Path path;
    for (const auto& rect : rects)
        path.addRect(rect);
    drawFocusRing(path, outlineWidth, color, zoomFactor);
}

void MonelIpcGraphicsContext::drawPattern(const WebCore::NativeImage& image, const WebCore::FloatRect& destRect, const WebCore::FloatRect& tileRect, const WebCore::AffineTransform&, const WebCore::FloatPoint&, const WebCore::FloatSize&, WebCore::ImagePaintingOptions options)
{
    drawNativeImage(image, destRect, tileRect, options);
}

void MonelIpcGraphicsContext::drawPattern(WebCore::ImageBuffer&, const WebCore::FloatRect&, const WebCore::FloatRect&, const WebCore::AffineTransform&, const WebCore::FloatPoint&, const WebCore::FloatSize&, WebCore::ImagePaintingOptions)
{
    appendStateChangeItemIfNecessary();
}

void MonelIpcGraphicsContext::fillEllipse(const WebCore::FloatRect& rect)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(rect))
        return;
    auto ipcRect = toIpcRect(rect);
    if (ipcRect.width <= 0.0 || ipcRect.height <= 0.0)
        return;
    if (!intersectsViewport(rect))
        return;
    if (!m_tracked.fillGradient && m_tracked.compositeOperator == Ipc::CompositeOperator::SourceOver && m_tracked.fillColor.a <= 0.0f)
        return;
    WebCore::Path path;
    path.addEllipseInRect(rect);
    toIpcPathElements(path, m_pathScratch);
    if (m_pathScratch.empty())
        return;
    if (m_tracked.fillGradient) {
        if (pushInternalSave()) {
            emitClipPath(m_pathScratch, Ipc::FillRule::NonZero);
            emitGradientFill(rect, *m_tracked.fillGradient, m_tracked.fillGradientTransform);
            popInternalSave();
        }
        return;
    }
    emitFillPath(m_pathScratch, Ipc::FillRule::NonZero);
}

void MonelIpcGraphicsContext::fillPath(const WebCore::Path& path)
{
    appendStateChangeItemIfNecessary();
    if (!m_tracked.fillGradient && m_tracked.compositeOperator == Ipc::CompositeOperator::SourceOver && m_tracked.fillColor.a <= 0.0f)
        return;
    if (!m_tracked.fillGradient) {
        if (auto pie = circularPie(path)) {
            if (syncStateForDraw(kStateNeedFill | kStateNeedCommon)) {
                ++m_opCount;
                m_packedOps.push_back(25); // FillCircularPie
                pie->appendTo(m_packedOps);
            }
            return;
        }
    }
    toIpcPathElements(path, m_pathScratch);
    if (m_pathScratch.empty())
        return;
    if (m_tracked.fillGradient) {
        auto bounds = path.fastBoundingRect();
        if (isFiniteRect(bounds) && !bounds.isEmpty() && pushInternalSave()) {
            emitClipPath(m_pathScratch, toIpcFillRule(m_tracked.fillRule));
            emitGradientFill(bounds, *m_tracked.fillGradient, m_tracked.fillGradientTransform);
            popInternalSave();
        }
        return;
    }
    emitFillPath(m_pathScratch, toIpcFillRule(m_tracked.fillRule));
}

void MonelIpcGraphicsContext::emitGradientFill(const WebCore::FloatRect& rect, WebCore::Gradient& gradient, const WebCore::AffineTransform& gradientSpaceTransform)
{
    if (!isFiniteRect(rect))
        return;
    auto ipcRect = toIpcRect(rect);
    if (ipcRect.width <= 0.0 || ipcRect.height <= 0.0)
        return;
    auto cherenkovGrad = WebCore::DisplayList::makeCherenkovGradient(gradient);
    if (cherenkovGrad.stops.size() < 2)
        return;

    m_stopScratch.clear();
    m_stopScratch.reserve(cherenkovGrad.stops.size());
    for (const auto& s : cherenkovGrad.stops) {
        float off = std::isfinite(s.offset) ? std::clamp(s.offset, 0.0f, 1.0f) : 0.0f;
        float a = std::isfinite(s.alpha) ? std::clamp(s.alpha, 0.0f, 1.0f) : 1.0f;
        m_stopScratch.push_back(Ipc::GradientStop {
            off,
            Ipc::ColorF32 {
                std::isfinite(s.red) ? s.red : 0.0f,
                std::isfinite(s.green) ? s.green : 0.0f,
                std::isfinite(s.blue) ? s.blue : 0.0f,
                a,
                Ipc::ColorSpace::ExtendedSrgb
            }
        });
    }

    auto spread = toIpcGradientSpread(cherenkovGrad.spreadMethod);

    WTF::switchOn(cherenkovGrad.data,
        [&](const WebCore::Gradient::LinearData& data) {
            auto p0 = gradientSpaceTransform.mapPoint(data.point0);
            auto p1 = gradientSpaceTransform.mapPoint(data.point1);
            if (!std::isfinite(p0.x()) || !std::isfinite(p0.y()) || !std::isfinite(p1.x()) || !std::isfinite(p1.y()))
                return;
            emitFillLinearGradient(ipcRect, p0.x(), p0.y(), p1.x(), p1.y(), spread, m_stopScratch);
        },
        [&](const WebCore::Gradient::RadialData& data) {
            auto p0 = gradientSpaceTransform.mapPoint(data.point0);
            auto p1 = gradientSpaceTransform.mapPoint(data.point1);
            float r0 = std::isfinite(data.startRadius) ? std::max(0.0f, data.startRadius) : 0.0f;
            float r1 = std::isfinite(data.endRadius) ? std::max(0.0f, data.endRadius) : 0.0f;
            float ar = (std::isfinite(data.aspectRatio) && data.aspectRatio > 0.0f) ? data.aspectRatio : 1.0f;
            if (!std::isfinite(p0.x()) || !std::isfinite(p0.y()) || !std::isfinite(p1.x()) || !std::isfinite(p1.y()))
                return;
            emitFillRadialGradient(ipcRect, p0.x(), p0.y(), r0, p1.x(), p1.y(), r1, ar, spread, m_stopScratch);
        },
        [&](const WebCore::Gradient::ConicData&) {
            if (!m_stopScratch.empty()) {
                const auto prevFill = m_tracked.fillColor;
                m_tracked.fillColor = m_stopScratch.front().color;
                emitFillRect(ipcRect);
                m_tracked.fillColor = prevFill;
            }
        });
}

void MonelIpcGraphicsContext::fillRect(const WebCore::FloatRect& rect, RequiresClipToRect)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(rect))
        return;
    auto ipcRect = toIpcRect(rect);
    if (ipcRect.width <= 0.0 || ipcRect.height <= 0.0)
        return;
    if (!intersectsViewport(rect))
        return;
    if (m_tracked.fillGradient) {
        emitGradientFill(rect, *m_tracked.fillGradient, m_tracked.fillGradientTransform);
        return;
    }
    if (m_tracked.compositeOperator == Ipc::CompositeOperator::SourceOver && m_tracked.fillColor.a <= 0.0f)
        return;
    emitFillRect(ipcRect);
}

void MonelIpcGraphicsContext::fillRect(const WebCore::FloatRect& rect, const WebCore::Color& color)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(rect))
        return;
    auto ipcRect = toIpcRect(rect);
    if (ipcRect.width <= 0.0 || ipcRect.height <= 0.0)
        return;
    if (!intersectsViewport(rect))
        return;
    auto ipcColor = toIpcColor(color);
    if (m_tracked.compositeOperator == Ipc::CompositeOperator::SourceOver && ipcColor.a <= 0.0f)
        return;
    const auto prevFill = m_tracked.fillColor;
    m_tracked.fillColor = ipcColor;
    emitFillRect(ipcRect);
    m_tracked.fillColor = prevFill;
}

void MonelIpcGraphicsContext::fillRect(const WebCore::FloatRect& rect, WebCore::Gradient& gradient)
{
    appendStateChangeItemIfNecessary();
    if (!intersectsViewport(rect))
        return;
    emitGradientFill(rect, gradient, WebCore::AffineTransform {});
}

void MonelIpcGraphicsContext::fillRect(const WebCore::FloatRect& rect, WebCore::Gradient& gradient, const WebCore::AffineTransform& gradientSpaceTransform, RequiresClipToRect)
{
    appendStateChangeItemIfNecessary();
    if (!intersectsViewport(rect))
        return;
    emitGradientFill(rect, gradient, gradientSpaceTransform);
}

void MonelIpcGraphicsContext::fillRect(const WebCore::FloatRect& rect, const WebCore::Color& color, WebCore::CompositeOperator op, WebCore::BlendMode mode)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(rect))
        return;
    auto ipcRect = toIpcRect(rect);
    if (ipcRect.width <= 0.0 || ipcRect.height <= 0.0)
        return;
    if (!intersectsViewport(rect))
        return;
    auto ipcColor = toIpcColor(color);
    if (op == WebCore::CompositeOperator::SourceOver && ipcColor.a <= 0.0f)
        return;
    const auto prevOp = m_tracked.compositeOperator;
    const auto prevBlend = m_tracked.blendMode;
    const auto prevFill = m_tracked.fillColor;
    m_tracked.compositeOperator = toIpcCompositeOperator(op);
    m_tracked.blendMode = toIpcBlendMode(mode);
    m_tracked.fillColor = ipcColor;
    emitFillRect(ipcRect);
    m_tracked.fillColor = prevFill;
    m_tracked.compositeOperator = prevOp;
    m_tracked.blendMode = prevBlend;
}

void MonelIpcGraphicsContext::fillRoundedRect(const WebCore::FloatRoundedRect& rect, const WebCore::Color& color, WebCore::BlendMode blendMode)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(rect.rect()))
        return;
    auto ipcRect = toIpcRect(rect.rect());
    if (ipcRect.width <= 0.0 || ipcRect.height <= 0.0)
        return;
    if (!intersectsViewport(rect.rect()))
        return;
    auto ipcColor = toIpcColor(color);
    if (m_tracked.compositeOperator == Ipc::CompositeOperator::SourceOver && ipcColor.a <= 0.0f)
        return;

    const auto prevOp = m_tracked.compositeOperator;
    const auto prevBlend = m_tracked.blendMode;
    const auto prevFill = m_tracked.fillColor;
    if (blendMode != WebCore::BlendMode::Normal) {
        m_tracked.compositeOperator = Ipc::CompositeOperator::SourceOver;
        m_tracked.blendMode = toIpcBlendMode(blendMode);
    }
    m_tracked.fillColor = ipcColor;

    if (auto radii = toCircularCornerRadii(rect)) {
        emitFillRoundedRect(ipcRect, *radii);
    } else {
        WebCore::Path path;
        path.addRoundedRect(rect);
        toIpcPathElements(path, m_pathScratch);
        if (!m_pathScratch.empty())
            emitFillPath(m_pathScratch, Ipc::FillRule::NonZero);
    }

    m_tracked.fillColor = prevFill;
    m_tracked.compositeOperator = prevOp;
    m_tracked.blendMode = prevBlend;
}

void MonelIpcGraphicsContext::fillRectWithRoundedHole(const WebCore::FloatRect& rect, const WebCore::FloatRoundedRect& roundedHoleRect, const WebCore::Color& color)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(rect) || !isFiniteRect(roundedHoleRect.rect()))
        return;
    auto ipcRect = toIpcRect(rect);
    if (ipcRect.width <= 0.0 || ipcRect.height <= 0.0)
        return;
    if (!intersectsViewport(rect))
        return;
    auto ipcColor = toIpcColor(color);
    if (m_tracked.compositeOperator == Ipc::CompositeOperator::SourceOver && ipcColor.a <= 0.0f)
        return;
    WebCore::Path path;
    path.addRect(rect);
    path.addRoundedRect(roundedHoleRect);
    toIpcPathElements(path, m_pathScratch);
    if (m_pathScratch.empty())
        return;
    const auto prevFill = m_tracked.fillColor;
    m_tracked.fillColor = ipcColor;
    emitFillPath(m_pathScratch, Ipc::FillRule::EvenOdd);
    m_tracked.fillColor = prevFill;
}

[[maybe_unused]] static bool isValidCherenkovSfnt(std::span<const uint8_t> data, uint32_t faceIndex)
{
    if (data.size() < 12)
        return false;
    auto readBE32 = [&](size_t off) -> uint32_t {
        return (static_cast<uint32_t>(data[off]) << 24)
            | (static_cast<uint32_t>(data[off + 1]) << 16)
            | (static_cast<uint32_t>(data[off + 2]) << 8)
            | static_cast<uint32_t>(data[off + 3]);
    };
    auto readBE16 = [&](size_t off) -> uint16_t {
        return static_cast<uint16_t>((static_cast<uint16_t>(data[off]) << 8) | data[off + 1]);
    };

    size_t sfntOffset = 0;
    const uint32_t topTag = readBE32(0);
    if (topTag == 0x74746366u) { // 'ttcf'
        const uint32_t numFonts = readBE32(8);
        if (faceIndex >= numFonts)
            return false;
        const size_t tablePos = 12u + static_cast<size_t>(faceIndex) * 4u;
        if (tablePos + 4u > data.size())
            return false;
        sfntOffset = static_cast<size_t>(readBE32(tablePos));
    } else if (faceIndex != 0) {
        return false;
    }

    if (sfntOffset + 12u > data.size())
        return false;
    const uint32_t sfntTag = readBE32(sfntOffset);
    const bool validTag = sfntTag == 0x00010000u
        || sfntTag == 0x4F54544Fu // 'OTTO'
        || sfntTag == 0x74727565u // 'true'
        || sfntTag == 0x74797031u; // 'typ1'
    if (!validTag)
        return false;

    const uint16_t numTables = readBE16(sfntOffset + 4u);
    if (numTables == 0)
        return false;
    const size_t dirStart = sfntOffset + 12u;
    const size_t dirEnd = dirStart + static_cast<size_t>(numTables) * 16u;
    if (dirEnd > data.size())
        return false;

    bool hasHead = false;
    bool hasOutline = false;
    for (uint16_t i = 0; i < numTables; ++i) {
        const uint32_t tblTag = readBE32(dirStart + static_cast<size_t>(i) * 16u);
        if (tblTag == 0x53564720u) // 'SVG '
            return false;
        if (tblTag == 0x68656164u) // 'head'
            hasHead = true;
        else if (tblTag == 0x676C7966u || tblTag == 0x43464620u || tblTag == 0x43464632u) // 'glyf', 'CFF ', 'CFF2'
            hasOutline = true;
    }
    return hasHead && hasOutline;
}

bool MonelIpcGraphicsContext::ensureFontRegistered(const WebCore::Font& font, const CachedFontEntry*& outEntry)
{
    outEntry = nullptr;
#if OS(LINUX) && USE(FREETYPE)
    auto* monelFace = font.platformData().monelFontFace();
    if (!monelFace)
        return false;
    const uint64_t resourceId = monelFace->cherenkovFontID();
    if (resourceId == 0)
        return false;
    if (auto it = m_fontCache.resourceCache.find(resourceId); it != m_fontCache.resourceCache.end()) {
        if (it->second.fontId == 0)
            return false;
        outEntry = &it->second;
        return true;
    }
    if (monelFace->isColorBitmapFont()) {
        m_fontCache.resourceCache.emplace(resourceId, CachedFontEntry {});
        return false;
    }

    auto collectVariations = [&]() {
        std::vector<Ipc::VariationSetting> vars;
        for (const auto& coord : monelFace->variationCoordinates()) {
            if (std::isfinite(coord.value))
                vars.push_back(Ipc::VariationSetting { coord.tag, std::clamp(coord.value, -1.0f, 1.0f) });
        }
        return vars;
    };

    auto bytes = monelFace->sfntBytes();
    if (bytes.empty()
        || bytes.size() > Ipc::kMaxMessageBytes - 1024
        || !isValidCherenkovSfnt(bytes, monelFace->faceIndex())) {
        m_fontCache.resourceCache.emplace(resourceId, CachedFontEntry {});
        return false;
    }

    const uint64_t contentHash = fnv1aHash64(bytes) ^ (static_cast<uint64_t>(monelFace->faceIndex()) * 0x9E3779B97F4A7C15ULL);
    if (auto it = m_fontCache.contentHashToFontId.find(contentHash); it != m_fontCache.contentHashToFontId.end()) {
        auto [inserted, _] = m_fontCache.resourceCache.emplace(
            resourceId,
            CachedFontEntry { it->second, 0.0f, collectVariations() });
        if (inserted->second.fontId == 0)
            return false;
        outEntry = &inserted->second;
        return true;
    }

    const uint64_t fontId = resourceId;
    if (m_writer.sendRegisterFont(fontId, contentHash, monelFace->faceIndex(), bytes)) {
        m_fontCache.registeredFontIds.insert(fontId);
        m_fontCache.contentHashToFontId.emplace(contentHash, fontId);
        auto [inserted, _] = m_fontCache.resourceCache.emplace(
            resourceId,
            CachedFontEntry { fontId, 0.0f, collectVariations() });
        outEntry = &inserted->second;
        return true;
    }
    return false;
#elif USE(CG)
    CTFontRef ctFont = font.platformData().ctFont();
    if (!ctFont)
        return false;
    uint64_t resourceId = font.renderingResourceIdentifier().toUInt64();
    if (resourceId == 0)
        resourceId = reinterpret_cast<uintptr_t>(ctFont);
    if (resourceId == 0)
        return false;
    if (auto it = m_fontCache.resourceCache.find(resourceId); it != m_fontCache.resourceCache.end()) {
        if (it->second.fontId == 0)
            return false;
        outEntry = &it->second;
        return true;
    }
    if (CTFontGetSymbolicTraits(ctFont) & kCTFontTraitColorGlyphs) {
        m_fontCache.resourceCache.emplace(resourceId, CachedFontEntry {});
        return false;
    }

    float matrixSkew = 0.0f;
    const CGAffineTransform ctMatrix = CTFontGetMatrix(ctFont);
    if (!CGAffineTransformIsIdentity(ctMatrix)) {
        const bool isPureHorizontalShear = std::isfinite(ctMatrix.c)
            && std::abs(ctMatrix.a - 1.0) < 1e-4
            && std::abs(ctMatrix.b) < 1e-4
            && std::abs(ctMatrix.d - 1.0) < 1e-4
            && std::abs(ctMatrix.tx) < 1e-4
            && std::abs(ctMatrix.ty) < 1e-4;
        if (!isPureHorizontalShear) {
            m_fontCache.resourceCache.emplace(resourceId, CachedFontEntry {});
            return false;
        }
        matrixSkew = -static_cast<float>(ctMatrix.c);
    }

    std::string canonicalKey;
    if (font.origin() == WebCore::Font::Origin::Local) {
        auto psName = adoptCF(CTFontCopyPostScriptName(ctFont));
        auto urlRef = adoptCF(static_cast<CFURLRef>(CTFontCopyAttribute(ctFont, kCTFontURLAttribute)));
        if (psName && urlRef) {
            if (CFStringRef urlString = CFURLGetString(urlRef.get())) {
                auto psUtf8 = String(psName.get()).utf8();
                auto urlUtf8 = String(urlString).utf8();
                canonicalKey.assign(urlUtf8.data(), urlUtf8.length());
                canonicalKey.push_back('|');
                canonicalKey.append(psUtf8.data(), psUtf8.length());
                if (auto it = m_fontCache.canonicalKeyToFontId.find(canonicalKey); it != m_fontCache.canonicalKeyToFontId.end()) {
                    auto [inserted, _] = m_fontCache.resourceCache.emplace(
                        resourceId,
                        CachedFontEntry { it->second, matrixSkew, it->second != 0 ? extractCtFontVariations(ctFont) : std::vector<Ipc::VariationSetting> {} });
                    if (inserted->second.fontId == 0)
                        return false;
                    outEntry = &inserted->second;
                    return true;
                }
            }
        }
    }

    auto recordUnsupported = [&]() {
        m_fontCache.resourceCache.emplace(resourceId, CachedFontEntry {});
        if (!canonicalKey.empty())
            m_fontCache.canonicalKeyToFontId.emplace(canonicalKey, 0);
    };

    auto tagsArray = adoptCF(CTFontCopyAvailableTables(ctFont, kCTFontTableOptionNoOptions));
    if (!tagsArray) {
        recordUnsupported();
        return false;
    }

    struct SfntTableEntry {
        uint32_t tag;
        RetainPtr<CFDataRef> data;
    };
    const CFIndex tagCount = CFArrayGetCount(tagsArray.get());
    std::vector<SfntTableEntry> tables;
    tables.reserve(static_cast<size_t>(tagCount));
    bool hasCff = false;
    bool hasOutline = false;
    constexpr uint32_t kCffTag = 0x43464620u;
    constexpr uint32_t kCff2Tag = 0x43464632u;
    constexpr uint32_t kGlyfTag = 0x676C7966u;
    for (CFIndex i = 0; i < tagCount; ++i) {
        auto tag = static_cast<CTFontTableTag>(reinterpret_cast<uintptr_t>(CFArrayGetValueAtIndex(tagsArray.get(), i)));
        if (static_cast<uint32_t>(tag) == 0x53564720u) { // 'SVG '
            recordUnsupported();
            return false;
        }
        auto tableData = adoptCF(CTFontCopyTable(ctFont, tag, kCTFontTableOptionNoOptions));
        if (!tableData)
            continue;
        if (tag == kCffTag || tag == kCff2Tag) {
            hasCff = true;
            hasOutline = true;
        } else if (tag == kGlyfTag) {
            hasOutline = true;
        }
        tables.push_back({ static_cast<uint32_t>(tag), WTF::move(tableData) });
    }
    if (tables.empty() || !hasOutline || tables.size() > std::numeric_limits<uint16_t>::max()) {
        recordUnsupported();
        return false;
    }

    std::sort(tables.begin(), tables.end(), [](const SfntTableEntry& a, const SfntTableEntry& b) {
        return a.tag < b.tag;
    });

    const uint16_t numTables = static_cast<uint16_t>(tables.size());
    uint16_t entrySelector = 0;
    uint16_t searchRange = 16;
    while (searchRange * 2u <= static_cast<uint32_t>(numTables) * 16u) {
        searchRange *= 2u;
        ++entrySelector;
    }
    const uint16_t rangeShift = static_cast<uint16_t>(numTables * 16u - searchRange);

    const size_t headerSize = 12u + static_cast<size_t>(numTables) * 16u;
    size_t totalSize = headerSize;
    for (const auto& entry : tables) {
        const size_t len = static_cast<size_t>(CFDataGetLength(entry.data.get()));
        totalSize += (len + 3u) & ~size_t(3u);
    }
    if (totalSize == 0 || totalSize > Ipc::kMaxMessageBytes - 1024u) {
        recordUnsupported();
        return false;
    }

    std::vector<uint8_t> sfnt(totalSize, 0);
    auto writeBE16 = [&](size_t offset, uint16_t value) {
        sfnt[offset] = static_cast<uint8_t>(value >> 8);
        sfnt[offset + 1] = static_cast<uint8_t>(value & 0xFFu);
    };
    auto writeBE32 = [&](size_t offset, uint32_t value) {
        sfnt[offset] = static_cast<uint8_t>(value >> 24);
        sfnt[offset + 1] = static_cast<uint8_t>((value >> 16) & 0xFFu);
        sfnt[offset + 2] = static_cast<uint8_t>((value >> 8) & 0xFFu);
        sfnt[offset + 3] = static_cast<uint8_t>(value & 0xFFu);
    };

    writeBE32(0, hasCff ? 0x4F54544Fu : 0x00010000u);
    writeBE16(4, numTables);
    writeBE16(6, searchRange);
    writeBE16(8, entrySelector);
    writeBE16(10, rangeShift);

    size_t dataOffset = headerSize;
    for (size_t i = 0; i < tables.size(); ++i) {
        const auto& entry = tables[i];
        const auto* bytes = CFDataGetBytePtr(entry.data.get());
        const size_t len = static_cast<size_t>(CFDataGetLength(entry.data.get()));
        if (len > 0)
            std::memcpy(sfnt.data() + dataOffset, bytes, len);
        uint32_t checksum = 0;
        const size_t paddedLen = (len + 3u) & ~size_t(3u);
        for (size_t pos = 0; pos < paddedLen; pos += 4u) {
            uint32_t word = (static_cast<uint32_t>(sfnt[dataOffset + pos]) << 24)
                | (static_cast<uint32_t>(sfnt[dataOffset + pos + 1]) << 16)
                | (static_cast<uint32_t>(sfnt[dataOffset + pos + 2]) << 8)
                | static_cast<uint32_t>(sfnt[dataOffset + pos + 3]);
            checksum += word;
        }
        const size_t recOffset = 12u + i * 16u;
        writeBE32(recOffset, entry.tag);
        writeBE32(recOffset + 4u, checksum);
        writeBE32(recOffset + 8u, static_cast<uint32_t>(dataOffset));
        writeBE32(recOffset + 12u, static_cast<uint32_t>(len));
        dataOffset += paddedLen;
    }

    const uint64_t contentHash = fnv1aHash64(sfnt) ^ (static_cast<uint64_t>(sfnt.size()) * 0xBF58476D1CE4E5B9ULL);
    if (auto it = m_fontCache.contentHashToFontId.find(contentHash); it != m_fontCache.contentHashToFontId.end()) {
        if (!canonicalKey.empty())
            m_fontCache.canonicalKeyToFontId.emplace(canonicalKey, it->second);
        auto [inserted, _] = m_fontCache.resourceCache.emplace(
            resourceId,
            CachedFontEntry { it->second, matrixSkew, it->second != 0 ? extractCtFontVariations(ctFont) : std::vector<Ipc::VariationSetting> {} });
        if (inserted->second.fontId == 0)
            return false;
        outEntry = &inserted->second;
        return true;
    }

    const uint64_t canonicalId = (1ULL << 62) | m_fontCache.nextCanonicalFontId++;
    if (m_writer.sendRegisterFont(canonicalId, contentHash, 0, sfnt)) {
        m_fontCache.registeredFontIds.insert(canonicalId);
        m_fontCache.contentHashToFontId.emplace(contentHash, canonicalId);
        if (!canonicalKey.empty())
            m_fontCache.canonicalKeyToFontId.emplace(canonicalKey, canonicalId);
        auto [inserted, _] = m_fontCache.resourceCache.emplace(
            resourceId,
            CachedFontEntry { canonicalId, matrixSkew, extractCtFontVariations(ctFont) });
        outEntry = &inserted->second;
        return true;
    }
    return false;
#elif USE(SKIA)
    SkTypeface* typeface = font.platformData().skFont().getTypeface();
    if (!typeface)
        return false;
    uint64_t resourceId = font.renderingResourceIdentifier().toUInt64();
    if (resourceId == 0)
        resourceId = static_cast<uint64_t>(typeface->uniqueID());
    if (resourceId == 0)
        return false;
    if (auto it = m_fontCache.resourceCache.find(resourceId); it != m_fontCache.resourceCache.end()) {
        if (it->second.fontId == 0)
            return false;
        outEntry = &it->second;
        return true;
    }

    int ttcIndex = 0;
    auto stream = typeface->openStream(&ttcIndex);
    if (!stream) {
        m_fontCache.resourceCache.emplace(resourceId, CachedFontEntry {});
        return false;
    }
    const size_t len = stream->getLength();
    if (len == 0 || len > Ipc::kMaxMessageBytes - 1024u) {
        m_fontCache.resourceCache.emplace(resourceId, CachedFontEntry {});
        return false;
    }
    std::vector<uint8_t> sfnt(len);
    if (stream->read(sfnt.data(), len) != len)
        return false;
    const uint32_t faceIndex = ttcIndex > 0 ? static_cast<uint32_t>(ttcIndex) : 0u;
    if (!isValidCherenkovSfnt(sfnt, faceIndex)) {
        m_fontCache.resourceCache.emplace(resourceId, CachedFontEntry {});
        return false;
    }
    const uint64_t contentHash = fnv1aHash64(sfnt) ^ (static_cast<uint64_t>(faceIndex) * 0x9E3779B97F4A7C15ULL);
    if (auto it = m_fontCache.contentHashToFontId.find(contentHash); it != m_fontCache.contentHashToFontId.end()) {
        auto [inserted, _] = m_fontCache.resourceCache.emplace(
            resourceId,
            CachedFontEntry { it->second, 0.0f, {} });
        if (inserted->second.fontId == 0)
            return false;
        outEntry = &inserted->second;
        return true;
    }

    const uint64_t canonicalId = (1ULL << 62) | m_fontCache.nextCanonicalFontId++;
    if (m_writer.sendRegisterFont(canonicalId, contentHash, faceIndex, sfnt)) {
        m_fontCache.registeredFontIds.insert(canonicalId);
        m_fontCache.contentHashToFontId.emplace(contentHash, canonicalId);
        auto [inserted, _] = m_fontCache.resourceCache.emplace(
            resourceId,
            CachedFontEntry { canonicalId, 0.0f, {} });
        outEntry = &inserted->second;
        return true;
    }
    return false;
#else
    UNUSED_PARAM(font);
    return false;
#endif
}

void MonelIpcGraphicsContext::drawGlyphs(const WebCore::Font& font, std::span<const WebCore::GlyphBufferGlyph> glyphs, std::span<const WebCore::GlyphBufferAdvance> advances, const WebCore::FloatPoint& localAnchor, WebCore::FontSmoothingMode smoothingMode)
{
    if (decomposeDrawGlyphsIfNeeded(font, glyphs, advances, localAnchor, smoothingMode))
        return;
    drawGlyphsImmediate(font, glyphs, advances, localAnchor, smoothingMode);
}

void MonelIpcGraphicsContext::drawGlyphsImmediate(const WebCore::Font& font, std::span<const WebCore::GlyphBufferGlyph> glyphs, std::span<const WebCore::GlyphBufferAdvance> advances, const WebCore::FloatPoint& localAnchor, WebCore::FontSmoothingMode)
{
    appendStateChangeItemIfNecessary();
    if (glyphs.empty())
        return;

    const bool wantsFill = m_tracked.textDrawingMode.contains(WebCore::TextDrawingMode::Fill);
    const bool wantsStroke = m_tracked.textDrawingMode.contains(WebCore::TextDrawingMode::Stroke);
    const bool isHorizontal = font.platformData().orientation() == WebCore::FontOrientation::Horizontal;
    const float fontSize = font.platformData().size();

    if (std::isfinite(localAnchor.x()) && std::isfinite(localAnchor.y()) && std::isfinite(fontSize) && fontSize > 0.0f) {
        float minX = localAnchor.x();
        float maxX = localAnchor.x();
        float minY = localAnchor.y();
        float maxY = localAnchor.y();
        WebCore::FloatPoint probe = localAnchor;
        bool allFinite = true;
        for (size_t i = 0; i < advances.size() && i < glyphs.size(); ++i) {
            auto adv = WebCore::size(advances[i]);
            if (!std::isfinite(adv.width()) || !std::isfinite(adv.height())) {
                allFinite = false;
                break;
            }
            probe.move(adv);
            minX = std::min(minX, probe.x());
            maxX = std::max(maxX, probe.x());
            minY = std::min(minY, probe.y());
            maxY = std::max(maxY, probe.y());
        }
        if (allFinite && !m_tracked.dropShadow.active) {
            const float pad = std::max(fontSize * 3.0f, 64.0f);
            WebCore::FloatRect runBounds(minX - pad, minY - pad, (maxX - minX) + 2.0f * pad, (maxY - minY) + 2.0f * pad);
            if (!intersectsViewport(runBounds))
                return;
        }
    }

    const CachedFontEntry* fontEntry = nullptr;
    if (wantsFill && !wantsStroke && isHorizontal && std::isfinite(fontSize) && fontSize > 0.0f && ensureFontRegistered(font, fontEntry) && fontEntry) {
        if (!syncStateForDraw(kStateNeedFill | kStateNeedCommon))
            return;

        float obliqueSkew = fontEntry->matrixSkew + (font.platformData().syntheticOblique() ? -0.25f : 0.0f);
        if (!std::isfinite(obliqueSkew))
            obliqueSkew = 0.0f;
        float boldPx = std::max(0.0f, font.syntheticBoldOffset());
        if (!std::isfinite(boldPx))
            boldPx = 0.0f;

        const size_t opStart = m_packedOps.size();
        m_packedOps.reserve(opStart + 32u + glyphs.size() * 12u + fontEntry->variations.size() * 8u);
        m_packedOps.push_back(19);
        appendLE64(m_packedOps, fontEntry->fontId);
        appendF32(m_packedOps, fontSize);
        appendF32(m_packedOps, obliqueSkew);
        appendF32(m_packedOps, boldPx);

        const size_t glyphCountOffset = m_packedOps.size();
        appendLE32(m_packedOps, 0);
        uint32_t writtenGlyphs = 0;
        WebCore::FloatPoint pen = localAnchor;
        for (size_t i = 0; i < glyphs.size(); ++i) {
            if (std::isfinite(pen.x()) && std::isfinite(pen.y())) {
                appendLE32(m_packedOps, static_cast<uint32_t>(glyphs[i]));
                appendF32(m_packedOps, pen.x());
                appendF32(m_packedOps, pen.y());
                ++writtenGlyphs;
            }
            if (i < advances.size())
                pen.move(WebCore::size(advances[i]));
        }

        if (writtenGlyphs == 0) {
            m_packedOps.resize(opStart);
            return;
        }
        std::memcpy(m_packedOps.data() + glyphCountOffset, &writtenGlyphs, 4);

        const uint32_t varCount = static_cast<uint32_t>(fontEntry->variations.size());
        appendLE32(m_packedOps, varCount);
        for (const auto& v : fontEntry->variations) {
            appendLE32(m_packedOps, v.tag);
            appendF32(m_packedOps, v.value);
        }
        ++m_opCount;
        return;
    }

#if USE(CG)
    // Fast CoreText bitmap-run path for macOS fonts that cannot be transferred as
    // standard SFNT (e.g. PingFang SC Apple 'hvgl' tables, >16 MB CJK collections,
    // and Apple Color Emoji). Avoids exploding every CJK character into hundreds of
    // Bezier FillPath ops and Gaussian DropShadow passes in Process 1.
    if (wantsFill && !wantsStroke && isHorizontal && std::isfinite(fontSize) && fontSize > 0.0f
        && !m_tracked.fillGradient
        && glyphs.size() <= 4096u) {
        CTFontRef ctFont = font.platformData().ctFont();
        if (ctFont && CGAffineTransformIsIdentity(CTFontGetMatrix(ctFont))) {
            const size_t count = glyphs.size();
            std::vector<CGGlyph> cgGlyphs(count);
            std::vector<float> relX(count);
            std::vector<float> relY(count);
            float penX = 0.0f;
            float penY = 0.0f;
            for (size_t i = 0; i < count; ++i) {
                cgGlyphs[i] = static_cast<CGGlyph>(glyphs[i]);
                relX[i] = penX;
                relY[i] = penY;
                if (i < advances.size()) {
                    const auto adv = WebCore::size(advances[i]);
                    if (std::isfinite(adv.width()) && std::isfinite(adv.height())) {
                        penX += adv.width();
                        penY += adv.height();
                    }
                }
            }

            std::vector<CGRect> bboxes(count);
            CTFontGetBoundingRectsForGlyphs(ctFont, kCTFontOrientationHorizontal, cgGlyphs.data(), bboxes.data(), static_cast<CFIndex>(count));
            double minX = std::numeric_limits<double>::infinity();
            double minY = std::numeric_limits<double>::infinity();
            double maxX = -std::numeric_limits<double>::infinity();
            double maxY = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < count; ++i) {
                const CGRect& br = bboxes[i];
                if (br.size.width <= 0.0 || br.size.height <= 0.0)
                    continue;
                const double gx0 = static_cast<double>(relX[i]) + br.origin.x;
                const double gx1 = gx0 + br.size.width;
                const double gy0 = static_cast<double>(relY[i]) - (br.origin.y + br.size.height);
                const double gy1 = static_cast<double>(relY[i]) - br.origin.y;
                minX = std::min(minX, gx0);
                maxX = std::max(maxX, gx1);
                minY = std::min(minY, gy0);
                maxY = std::max(maxY, gy1);
            }
            if (!std::isfinite(minX) || !std::isfinite(maxX) || maxX <= minX || maxY <= minY)
                return;

            const float boldPx = std::max(0.0f, font.syntheticBoldOffset());
            const double pad = 2.0 + std::ceil(static_cast<double>(boldPx));
            double boxMinX = minX - pad;
            double boxMinY = minY - pad;
            double boxMaxX = maxX + pad;
            double boxMaxY = maxY + pad;

            const bool hasShadow = m_tracked.dropShadow.active;
            if (hasShadow) {
                const double blurPad = std::ceil(std::max(0.0, m_tracked.dropShadow.blurRadius) * 2.5) + 2.0;
                const double sx0 = minX + m_tracked.dropShadow.offsetX - pad - blurPad;
                const double sy0 = minY + m_tracked.dropShadow.offsetY - pad - blurPad;
                const double sx1 = maxX + m_tracked.dropShadow.offsetX + pad + blurPad;
                const double sy1 = maxY + m_tracked.dropShadow.offsetY + pad + blurPad;
                const bool shadowOnlyOffscreen = std::abs(m_tracked.dropShadow.offsetX) > 256.0
                    || std::abs(m_tracked.dropShadow.offsetY) > 256.0;
                if (shadowOnlyOffscreen) {
                    boxMinX = sx0;
                    boxMinY = sy0;
                    boxMaxX = sx1;
                    boxMaxY = sy1;
                } else {
                    boxMinX = std::min(boxMinX, sx0);
                    boxMinY = std::min(boxMinY, sy0);
                    boxMaxX = std::max(boxMaxX, sx1);
                    boxMaxY = std::max(boxMaxY, sy1);
                }
            }
            boxMinX = std::floor(boxMinX);
            boxMinY = std::floor(boxMinY);
            boxMaxX = std::ceil(boxMaxX);
            boxMaxY = std::ceil(boxMaxY);

            const double logicalW = boxMaxX - boxMinX;
            const double logicalH = boxMaxY - boxMinY;
            const auto& ctm = currentState().ctm;
            const double ctmScale = std::max(
                std::hypot(ctm.a(), ctm.b()),
                std::hypot(ctm.c(), ctm.d()));
            const double rasterScale = std::clamp(std::max(ctmScale, 2.0), 1.0, 4.0);
            const uint32_t physW = static_cast<uint32_t>(std::ceil(logicalW * rasterScale));
            const uint32_t physH = static_cast<uint32_t>(std::ceil(logicalH * rasterScale));
            const size_t byteSize = static_cast<size_t>(physW) * static_cast<size_t>(physH) * 4u;

            if (logicalW > 0.0 && logicalH > 0.0 && physW >= 1u && physH >= 1u
                && physW <= 4096u && physH <= 1024u && byteSize <= 8u * 1024u * 1024u) {
                uint64_t fontKey = font.renderingResourceIdentifier().toUInt64();
                if (fontKey == 0)
                    fontKey = reinterpret_cast<uintptr_t>(ctFont);
                uint64_t runHash = 14695981039346656037ULL;
                auto mixU64 = [&](uint64_t v) {
                    runHash ^= v;
                    runHash *= 1099511628211ULL;
                };
                auto mixF32 = [&](float f) {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &f, 4);
                    mixU64(bits);
                };
                mixU64(fontKey);
                mixF32(fontSize);
                mixF32(boldPx);
                mixU64((static_cast<uint64_t>(physW) << 32) | physH);
                mixU64(static_cast<uint64_t>(std::llround(boxMinX * 4.0)));
                mixU64(static_cast<uint64_t>(std::llround(boxMinY * 4.0)));
                mixF32(static_cast<float>(logicalW));
                mixF32(static_cast<float>(logicalH));
                mixF32(m_tracked.fillColor.r);
                mixF32(m_tracked.fillColor.g);
                mixF32(m_tracked.fillColor.b);
                mixF32(m_tracked.fillColor.a);
                mixU64(hasShadow ? 1u : 0u);
                if (hasShadow) {
                    mixF32(static_cast<float>(m_tracked.dropShadow.offsetX));
                    mixF32(static_cast<float>(m_tracked.dropShadow.offsetY));
                    mixF32(static_cast<float>(m_tracked.dropShadow.blurRadius));
                    mixF32(m_tracked.dropShadow.color.r);
                    mixF32(m_tracked.dropShadow.color.g);
                    mixF32(m_tracked.dropShadow.color.b);
                    mixF32(m_tracked.dropShadow.color.a);
                    mixF32(m_tracked.dropShadow.opacity);
                }
                for (size_t i = 0; i < count; ++i) {
                    mixU64(cgGlyphs[i]);
                    mixU64(static_cast<uint64_t>(std::llround(relX[i] * 8.0f)));
                    mixU64(static_cast<uint64_t>(std::llround(relY[i] * 8.0f)));
                }

                ImageRegistrationCache::GlyphRunCacheEntry cachedEntry;
                uint64_t imageId = 0;
                uint32_t imgW = physW;
                uint32_t imgH = physH;
                if (m_imageCache.lookupGlyphRun(runHash, cachedEntry)
                    && cachedEntry.width == physW && cachedEntry.height == physH) {
                    imageId = cachedEntry.imageId;
                } else {
                    std::vector<uint8_t> pixels(byteSize, 0);
                    static CGColorSpaceRef srgbSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                    if (srgbSpace) {
                        auto cg = adoptCF(CGBitmapContextCreate(
                            pixels.data(),
                            physW,
                            physH,
                            8,
                            static_cast<size_t>(physW) * 4u,
                            srgbSpace,
                            static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big)));
                        if (cg) {
                            const double scaleX = static_cast<double>(physW) / logicalW;
                            const double scaleY = static_cast<double>(physH) / logicalH;
                            CGContextSetShouldAntialias(cg.get(), true);
                            CGContextSetAllowsAntialiasing(cg.get(), true);
                            CGContextSetShouldSmoothFonts(cg.get(), false);
                            CGContextSetAllowsFontSmoothing(cg.get(), false);
                            if (hasShadow) {
                                const CGFloat sc[4] = {
                                    m_tracked.dropShadow.color.r,
                                    m_tracked.dropShadow.color.g,
                                    m_tracked.dropShadow.color.b,
                                    m_tracked.dropShadow.color.a * m_tracked.dropShadow.opacity
                                };
                                auto shadowColor = adoptCF(CGColorCreate(srgbSpace, sc));
                                if (shadowColor) {
                                    CGContextSetShadowWithColor(
                                        cg.get(),
                                        CGSizeMake(m_tracked.dropShadow.offsetX * scaleX, -m_tracked.dropShadow.offsetY * scaleY),
                                        std::max(0.0, m_tracked.dropShadow.blurRadius) * std::max(scaleX, scaleY),
                                        shadowColor.get());
                                }
                            }
                            CGContextScaleCTM(cg.get(), scaleX, scaleY);
                            CGContextSetRGBFillColor(
                                cg.get(),
                                m_tracked.fillColor.r,
                                m_tracked.fillColor.g,
                                m_tracked.fillColor.b,
                                m_tracked.fillColor.a);

                            std::vector<CGPoint> cgPositions(count);
                            for (size_t i = 0; i < count; ++i) {
                                cgPositions[i] = CGPointMake(
                                    static_cast<double>(relX[i]) - boxMinX,
                                    boxMaxY - static_cast<double>(relY[i]));
                            }
                            CTFontDrawGlyphs(ctFont, cgGlyphs.data(), cgPositions.data(), count, cg.get());
                            if (boldPx > 0.0f) {
                                for (size_t i = 0; i < count; ++i)
                                    cgPositions[i].x += static_cast<double>(boldPx);
                                CTFontDrawGlyphs(ctFont, cgGlyphs.data(), cgPositions.data(), count, cg.get());
                            }

                            const uint64_t slotId = m_imageCache.allocateGlyphRunSlot(runHash, physW, physH);
                            if (m_writer.sendRegisterImageOwned(slotId, physW, physH, Ipc::ImagePixelFormat::Rgba8, true, std::move(pixels)))
                                imageId = slotId;
                        }
                    }
                }

                if (imageId != 0) {
                    const bool prevShadowActive = m_tracked.dropShadow.active;
                    if (hasShadow)
                        m_tracked.dropShadow.active = false;
                    emitDrawImage(
                        imageId,
                        Ipc::RectF64 { 0.0, 0.0, static_cast<double>(imgW), static_cast<double>(imgH) },
                        Ipc::RectF64 {
                            static_cast<double>(localAnchor.x()) + boxMinX,
                            static_cast<double>(localAnchor.y()) + boxMinY,
                            logicalW,
                            logicalH
                        },
                        Ipc::ImageSampling::Linear,
                        1.0f);
                    m_tracked.dropShadow.active = prevShadowActive;
                    return;
                }
            }
        }
    }
#endif

    // Fallback to vector glyph outlines when stroking text or when raw SFNT is unavailable.
    WebCore::FloatPoint pen = localAnchor;
    for (size_t i = 0; i < glyphs.size(); ++i) {
        auto path = font.pathForGlyph(glyphs[i]);
        if (!path.isEmpty()) {
#if USE(CG)
            // CoreText CTFontCreatePathForGlyph returns outlines in Y-up coordinates; flip Y to match WebCore Y-down.
            path.transform(WebCore::AffineTransform(1.0, 0.0, 0.0, -1.0, pen.x(), pen.y()));
#else
            path.transform(WebCore::AffineTransform::makeTranslation(WebCore::toFloatSize(pen)));
#endif
            toIpcPathElements(path, m_pathScratch);
            if (!m_pathScratch.empty()) {
                if (wantsFill)
                    emitFillPath(m_pathScratch, Ipc::FillRule::NonZero);
                if (wantsStroke)
                    emitStrokePath(m_pathScratch);
            }
        }
        if (i < advances.size())
            pen.move(WebCore::size(advances[i]));
    }
}

void MonelIpcGraphicsContext::drawDisplayList(const WebCore::DisplayList::DisplayList& displayList, WebCore::ControlFactory& controlFactory)
{
    appendStateChangeItemIfNecessary();
    WebCore::GraphicsContext::drawDisplayList(displayList, controlFactory);
}

#if ENABLE(VIDEO)
void MonelIpcGraphicsContext::drawVideoFrame(const WebCore::VideoFrame&, const WebCore::FloatRect&, WebCore::ImageOrientation, bool)
{
    appendStateChangeItemIfNecessary();
}
#endif

void MonelIpcGraphicsContext::strokeRect(const WebCore::FloatRect& rect, float lineWidth)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(rect) || !std::isfinite(lineWidth) || lineWidth < 0.0f)
        return;
    const double prevWidth = m_tracked.strokeStyle.width;
    m_tracked.strokeStyle.width = lineWidth;
    WebCore::Path path;
    path.addRect(rect);
    toIpcPathElements(path, m_pathScratch);
    if (!m_pathScratch.empty())
        emitStrokePath(m_pathScratch);
    m_tracked.strokeStyle.width = prevWidth;
}

void MonelIpcGraphicsContext::strokeEllipse(const WebCore::FloatRect& rect)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(rect))
        return;
    WebCore::Path path;
    path.addEllipseInRect(rect);
    toIpcPathElements(path, m_pathScratch);
    if (!m_pathScratch.empty())
        emitStrokePath(m_pathScratch);
}

void MonelIpcGraphicsContext::strokePath(const WebCore::Path& path)
{
    appendStateChangeItemIfNecessary();
    if (const auto* seg = path.singleSegmentIfExists()) {
        if (const auto* source = std::get_if<WebCore::PathArc>(&seg->data())) {
            if (auto arc = circularArc(*source)) {
                if (syncStateForDraw(kStateNeedStroke | kStateNeedCommon)) {
                    ++m_opCount;
                    m_packedOps.push_back(24); // StrokeCircularArc
                    arc->appendTo(m_packedOps);
                }
                return;
            }
        }
        if (const auto* line = std::get_if<WebCore::PathDataLine>(&seg->data())) {
            const auto p0 = line->start();
            const auto p1 = line->end();
            if (std::isfinite(p0.x()) && std::isfinite(p0.y())
                && std::isfinite(p1.x()) && std::isfinite(p1.y())) {
                const Ipc::PathElement lineElems[2] {
                    Ipc::PathMoveTo { p0.x(), p0.y() },
                    Ipc::PathLineTo { p1.x(), p1.y() },
                };
                emitStrokePath(lineElems);
                return;
            }
        }
    }
    toIpcPathElements(path, m_pathScratch);
    if (!m_pathScratch.empty())
        emitStrokePath(m_pathScratch);
}

void MonelIpcGraphicsContext::clearRect(const WebCore::FloatRect& rect)
{
    appendStateChangeItemIfNecessary();
    if (!isFiniteRect(rect))
        return;
    auto ipcRect = toIpcRect(rect);
    if (ipcRect.width <= 0.0 || ipcRect.height <= 0.0)
        return;
    if (!intersectsViewport(rect))
        return;

    if (m_allowFullClearReset
        && m_layerDepth == 0
        && !m_tracked.hasClip
        && !m_viewportRect.isEmpty()) {
        const WebCore::AffineTransform ctm = m_outputRootTransform.isIdentity()
            ? currentState().ctm
            : (m_outputRootTransform * currentState().ctm);
        if (isFiniteTransform(ctm) && ctm.b() == 0.0 && ctm.c() == 0.0) {
            const WebCore::FloatRect mapped = ctm.mapQuad(rect).boundingBox();
            if (isFiniteRect(mapped) && mapped.contains(m_viewportRect)) {
                m_packedOps.resize(4);
                m_opCount = 0;
                m_pendingFullClear = true;
                m_emitted = EmittedState {};
                m_emittedStack.clear();
                m_emittedScopes.clear();
                m_emittedSaveDepth = 0;
                m_emittedLayerDepth = 0;
                m_scopes.clear();
                const auto& stack = stateStack();
                if (stack.isEmpty()) {
                    m_scopes.push_back(PendingScope { true, false, m_outputRootTransform });
                    m_pendingSaves = 0;
                    m_flushedScopePrefix = m_outputRootTransform.isIdentity() ? 1 : 0;
                } else {
                    m_scopes.reserve(stack.size());
                    WebCore::AffineTransform rootCtm = m_outputRootTransform.isIdentity()
                        ? stack[0].ctm
                        : (m_outputRootTransform * stack[0].ctm);
                    if (!isFiniteTransform(rootCtm))
                        rootCtm.makeIdentity();
                    m_scopes.push_back(PendingScope { true, false, rootCtm });
                    for (size_t i = 1; i < stack.size(); ++i) {
                        WebCore::AffineTransform delta;
                        if (auto inv = stack[i - 1].ctm.inverse())
                            delta = (*inv) * stack[i].ctm;
                        else
                            delta = stack[i].ctm;
                        if (!isFiniteTransform(delta))
                            delta.makeIdentity();
                        m_scopes.push_back(PendingScope { false, false, delta });
                    }
                    m_pendingSaves = stack.size() > 1 ? static_cast<uint32_t>(stack.size() - 1) : 0u;
                    m_flushedScopePrefix = 0;
                }
                return;
            }
        }
    }

    const auto prevOp = m_tracked.compositeOperator;
    const auto prevBlend = m_tracked.blendMode;
    const bool prevShadowActive = m_tracked.dropShadow.active;
    m_tracked.compositeOperator = Ipc::CompositeOperator::Clear;
    m_tracked.blendMode = Ipc::BlendMode::Normal;
    m_tracked.dropShadow.active = false;
    emitFillRect(ipcRect);
    m_tracked.dropShadow.active = prevShadowActive;
    m_tracked.compositeOperator = prevOp;
    m_tracked.blendMode = prevBlend;
}

void MonelIpcGraphicsContext::drawControlPart(WebCore::ControlPart& part, const WebCore::FloatRoundedRect& borderRect, float deviceScaleFactor, const WebCore::ControlStyle& style)
{
    appendStateChangeItemIfNecessary();
#if PLATFORM(COCOA) || PLATFORM(WIN)
    // WebCore::ControlPart::draw is not WEBCORE_EXPORT in macOS WebCore.framework or Windows WebCore.dll;
    // render a crisp rounded control box directly through our IPC draw ops.
    UNUSED_PARAM(part);
    UNUSED_PARAM(deviceScaleFactor);
    UNUSED_PARAM(style);
    if (!isFiniteRect(borderRect.rect()) || !intersectsViewport(borderRect.rect()))
        return;
    fillRoundedRect(borderRect, WebCore::Color(WebCore::SRGBA<uint8_t> { 238, 238, 240, 255 }), WebCore::BlendMode::Normal);
    WebCore::Path borderPath;
    borderPath.addRoundedRect(borderRect);
    toIpcPathElements(borderPath, m_pathScratch);
    if (!m_pathScratch.empty()) {
        const auto prevColor = m_tracked.strokeColor;
        const auto prevWidth = m_tracked.strokeStyle.width;
        m_tracked.strokeColor = Ipc::ColorF32 { 0.65f, 0.65f, 0.68f, 1.0f, Ipc::ColorSpace::Srgb };
        m_tracked.strokeStyle.width = 1.0;
        emitStrokePath(m_pathScratch);
        m_tracked.strokeStyle.width = prevWidth;
        m_tracked.strokeColor = prevColor;
    }
#else
    part.draw(*this, borderRect, deviceScaleFactor, style);
#endif
}

#if USE(CG)
void MonelIpcGraphicsContext::applyStrokePattern()
{
    appendStateChangeItemIfNecessary();
}

void MonelIpcGraphicsContext::applyFillPattern()
{
    appendStateChangeItemIfNecessary();
}
#endif

void MonelIpcGraphicsContext::applyDeviceScaleFactor(float scaleFactor)
{
    if (!std::isfinite(scaleFactor) || scaleFactor <= 0.0f)
        return;
    updateStateForApplyDeviceScaleFactor(scaleFactor);
    m_viewportRect.scale(scaleFactor);
    appendPendingTransform(WebCore::AffineTransform::makeScale({ scaleFactor, scaleFactor }));
}

void MonelIpcGraphicsContext::beginPage(const WebCore::FloatRect&)
{
    appendStateChangeItemIfNecessary();
}

void MonelIpcGraphicsContext::endPage()
{
    appendStateChangeItemIfNecessary();
}

void MonelIpcGraphicsContext::setURLForRect(const WTF::URL&, const WebCore::FloatRect&)
{
    appendStateChangeItemIfNecessary();
}

void MonelIpcGraphicsContext::appendStateChangeItemIfNecessary()
{
    auto& state = currentState().state;
    auto changes = state.changes();
    if (!changes) {
        if (auto* grad = state.fillBrush().gradient()) {
            m_tracked.fillGradient = grad;
            m_tracked.fillGradientTransform = state.fillBrush().gradientSpaceTransform();
        } else {
            m_tracked.fillGradient = nullptr;
            m_tracked.fillColor = toIpcColor(state.fillBrush().color());
        }
        m_tracked.strokeColor = toIpcColor(state.strokeBrush().color());
        return;
    }

    if (changes.contains(WebCore::GraphicsContextState::Change::ImageInterpolationQuality))
        m_tracked.imageInterpolationQuality = state.imageInterpolationQuality();

    if (changes.contains(WebCore::GraphicsContextState::Change::FillBrush)) {
        const auto& brush = state.fillBrush();
        if (auto* grad = brush.gradient()) {
            m_tracked.fillGradient = grad;
            m_tracked.fillGradientTransform = brush.gradientSpaceTransform();
        } else {
            m_tracked.fillGradient = nullptr;
            m_tracked.fillColor = toIpcColor(brush.color());
        }
    }

    if (changes.contains(WebCore::GraphicsContextState::Change::StrokeBrush))
        m_tracked.strokeColor = toIpcColor(state.strokeBrush().color());

    if (changes.contains(WebCore::GraphicsContextState::Change::StrokeThickness)) {
        float thickness = state.strokeThickness();
        if (std::isfinite(thickness) && thickness >= 0.0f)
            m_tracked.strokeStyle.width = thickness;
    }

    if (changes.contains(WebCore::GraphicsContextState::Change::FillRule))
        m_tracked.fillRule = state.fillRule();

    if (changes.contains(WebCore::GraphicsContextState::Change::TextDrawingMode))
        m_tracked.textDrawingMode = state.textDrawingMode();

    if (changes.contains(WebCore::GraphicsContextState::Change::Alpha))
        m_tracked.alpha = std::isfinite(state.alpha()) ? std::clamp(state.alpha(), 0.0f, 1.0f) : 1.0f;

    if (changes.contains(WebCore::GraphicsContextState::Change::CompositeMode)) {
        auto cm = state.compositeMode();
        m_tracked.compositeOperator = toIpcCompositeOperator(cm.operation);
        m_tracked.blendMode = toIpcBlendMode(cm.blendMode);
    }

    if (changes.contains(WebCore::GraphicsContextState::Change::DropShadow)) {
        if (const auto& shadow = state.dropShadow()) {
            m_tracked.dropShadow.active = true;
            double ox = std::isfinite(shadow->offset.width()) ? shadow->offset.width() : 0.0;
            double oy = std::isfinite(shadow->offset.height()) ? shadow->offset.height() : 0.0;
            if (!m_outputRootTransform.isIdentity()) {
                const double mappedX = m_outputRootTransform.a() * ox + m_outputRootTransform.c() * oy;
                const double mappedY = m_outputRootTransform.b() * ox + m_outputRootTransform.d() * oy;
                ox = mappedX;
                oy = mappedY;
            }
            m_tracked.dropShadow.offsetX = ox;
            m_tracked.dropShadow.offsetY = oy;
            m_tracked.dropShadow.blurRadius = normalizedShadowRadius(*shadow);
            m_tracked.dropShadow.color = toIpcColor(shadow->color);
            m_tracked.dropShadow.opacity = std::isfinite(shadow->opacity) ? std::clamp(shadow->opacity, 0.0f, 1.0f) : 1.0f;
        } else {
            m_tracked.dropShadow.active = false;
        }
    }

    state.didApplyChanges();
    currentState().lastDrawingState = state;
}

} // namespace Monel
