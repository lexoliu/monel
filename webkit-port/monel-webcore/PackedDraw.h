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
 * PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL APPLE INC. OR ITS CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
 * THE POSSIBILITY OF SUCH DAMAGE.
 */

#pragma once

#include "IpcProtocol.h"

#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

namespace Monel::Ipc {

static_assert(std::endian::native == std::endian::little, "Monel packed DrawOps require a little-endian host");
static_assert(sizeof(float) == 4 && sizeof(double) == 8);

// Append adjacent fields as a single range. Only the fields go on the wire,
// never the padding or layout of the structure they came from.
template<typename T, size_t N>
inline void appendPackedFields(std::vector<uint8_t>& out, const std::array<T, N>& fields)
{
    out.append_range(std::bit_cast<std::array<uint8_t, N * sizeof(T)>>(fields));
}

inline void appendLE32(std::vector<uint8_t>& out, uint32_t value)
{
    appendPackedFields(out, std::array { value });
}

inline void appendLE64(std::vector<uint8_t>& out, uint64_t value)
{
    appendPackedFields(out, std::array { value });
}

inline void appendF32(std::vector<uint8_t>& out, float value)
{
    appendPackedFields(out, std::array { value });
}

inline void appendPackedTransform(std::vector<uint8_t>& out, const Transform2d& t)
{
    appendPackedFields(out, std::array { t.a, t.b, t.c, t.d, t.e, t.f });
}

inline void appendPackedGlyph(std::vector<uint8_t>& out, uint32_t id, float x, float y)
{
    appendPackedFields(out, std::array { id, std::bit_cast<uint32_t>(x), std::bit_cast<uint32_t>(y) });
}

inline void appendPackedVariation(std::vector<uint8_t>& out, const VariationSetting& setting)
{
    appendPackedFields(out, std::array { setting.tag, std::bit_cast<uint32_t>(setting.value) });
}

inline uint8_t encodePackedColorSpace(ColorSpace space)
{
    switch (space) {
    case ColorSpace::Srgb: return 0;
    case ColorSpace::LinearSrgb: return 1;
    case ColorSpace::DisplayP3: return 2;
    case ColorSpace::LinearDisplayP3: return 3;
    case ColorSpace::Rec2020: return 4;
    case ColorSpace::ExtendedSrgb: return 5;
    case ColorSpace::ExtendedLinearSrgb: return 6;
    }
    return 0;
}

inline uint8_t encodePackedCompositeOperator(CompositeOperator op)
{
    switch (op) {
    case CompositeOperator::Clear: return 0;
    case CompositeOperator::Copy: return 1;
    case CompositeOperator::SourceOver: return 2;
    case CompositeOperator::SourceIn: return 3;
    case CompositeOperator::SourceOut: return 4;
    case CompositeOperator::SourceAtop: return 5;
    case CompositeOperator::DestinationOver: return 6;
    case CompositeOperator::DestinationIn: return 7;
    case CompositeOperator::DestinationOut: return 8;
    case CompositeOperator::DestinationAtop: return 9;
    case CompositeOperator::Xor: return 10;
    case CompositeOperator::PlusDarker: return 11;
    case CompositeOperator::PlusLighter: return 12;
    case CompositeOperator::Difference: return 13;
    }
    return 2;
}

inline uint8_t encodePackedBlendMode(BlendMode mode)
{
    switch (mode) {
    case BlendMode::Normal: return 0;
    case BlendMode::Multiply: return 1;
    case BlendMode::Screen: return 2;
    case BlendMode::Darken: return 3;
    case BlendMode::Lighten: return 4;
    case BlendMode::Overlay: return 5;
    case BlendMode::ColorDodge: return 6;
    case BlendMode::ColorBurn: return 7;
    case BlendMode::HardLight: return 8;
    case BlendMode::SoftLight: return 9;
    case BlendMode::Difference: return 10;
    case BlendMode::Exclusion: return 11;
    case BlendMode::Hue: return 12;
    case BlendMode::Saturation: return 13;
    case BlendMode::Color: return 14;
    case BlendMode::Luminosity: return 15;
    case BlendMode::PlusDarker: return 16;
    case BlendMode::PlusLighter: return 17;
    }
    return 0;
}

inline uint8_t encodePackedFillRule(FillRule rule)
{
    return rule == FillRule::EvenOdd ? 1 : 0;
}

inline uint8_t encodePackedStrokeCap(StrokeCap cap)
{
    switch (cap) {
    case StrokeCap::Butt: return 0;
    case StrokeCap::Round: return 1;
    case StrokeCap::Square: return 2;
    }
    return 0;
}

inline uint8_t encodePackedStrokeJoin(StrokeJoin join)
{
    switch (join) {
    case StrokeJoin::Miter: return 0;
    case StrokeJoin::Round: return 1;
    case StrokeJoin::Bevel: return 2;
    }
    return 0;
}

inline uint8_t encodePackedImageSampling(ImageSampling sampling)
{
    switch (sampling) {
    case ImageSampling::Nearest: return 0;
    case ImageSampling::Linear: return 1;
    case ImageSampling::Cubic: return 2;
    }
    return 1;
}

inline uint8_t encodePackedVideoPlaneFormat(VideoPlaneFormat format)
{
    switch (format) {
    case VideoPlaneFormat::Nv12: return 0;
    case VideoPlaneFormat::I420: return 1;
    case VideoPlaneFormat::P010: return 2;
    case VideoPlaneFormat::Rgba8: return 3;
    case VideoPlaneFormat::Bgra8: return 4;
    }
    return 3;
}

inline uint8_t encodePackedGradientSpread(GradientSpread spread)
{
    switch (spread) {
    case GradientSpread::Pad: return 0;
    case GradientSpread::Reflect: return 1;
    case GradientSpread::Repeat: return 2;
    }
    return 0;
}

inline void appendPackedRect(std::vector<uint8_t>& out, const RectF64& r)
{
    appendPackedFields(out, std::array { r.x, r.y, r.width, r.height });
}

inline void appendPackedRadii(std::vector<uint8_t>& out, const CornerRadii& r)
{
    appendPackedFields(out, std::array { r.topLeft, r.topRight, r.bottomRight, r.bottomLeft });
}

inline void appendPackedColor(std::vector<uint8_t>& out, const ColorF32& c)
{
    appendPackedFields(out, std::array { c.r, c.g, c.b, c.a });
    out.push_back(encodePackedColorSpace(c.space));
}

inline void appendPackedPathElements(std::vector<uint8_t>& out, std::span<const PathElement> elements)
{
    appendLE32(out, static_cast<uint32_t>(elements.size()));
    for (const auto& el : elements) {
        std::visit([&](const auto& e) {
            using E = std::decay_t<decltype(e)>;
            if constexpr (std::is_same_v<E, PathMoveTo>) {
                out.push_back(0);
                appendPackedFields(out, std::array { e.x, e.y });
            } else if constexpr (std::is_same_v<E, PathLineTo>) {
                out.push_back(1);
                appendPackedFields(out, std::array { e.x, e.y });
            } else if constexpr (std::is_same_v<E, PathQuadTo>) {
                out.push_back(2);
                appendPackedFields(out, std::array { e.cx, e.cy, e.x, e.y });
            } else if constexpr (std::is_same_v<E, PathCubicTo>) {
                out.push_back(3);
                appendPackedFields(out, std::array { e.c1x, e.c1y, e.c2x, e.c2y, e.x, e.y });
            } else if constexpr (std::is_same_v<E, PathClose>) {
                out.push_back(4);
            }
        }, el);
    }
}

inline void appendPackedGradientStops(std::vector<uint8_t>& out, std::span<const GradientStop> stops)
{
    appendLE32(out, static_cast<uint32_t>(stops.size()));
    for (const auto& s : stops) {
        appendF32(out, s.offset);
        appendPackedColor(out, s.color);
    }
}

} // namespace Monel::Ipc
