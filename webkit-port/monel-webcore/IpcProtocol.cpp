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

#include "IpcProtocol.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <variant>

namespace Monel::Ipc {

namespace {

constexpr uint32_t kErrMalformed = 1001u;
constexpr uint32_t kErrUnsupportedVersion = 1002u;
constexpr uint32_t kErrInvalidField = 1003u;
constexpr uint32_t kErrUnknownType = 1004u;

// Let a burst drain to half the IPC queue budget before resuming producers.
constexpr size_t kMaxQueuedBytes = 64u * 1024u * 1024u;
constexpr size_t kResumeQueuedBytes = kMaxQueuedBytes / 2u;

std::string_view colorSpaceName(ColorSpace space)
{
    switch (space) {
    case ColorSpace::Srgb: return "Srgb";
    case ColorSpace::LinearSrgb: return "LinearSrgb";
    case ColorSpace::DisplayP3: return "DisplayP3";
    case ColorSpace::LinearDisplayP3: return "LinearDisplayP3";
    case ColorSpace::Rec2020: return "Rec2020";
    case ColorSpace::ExtendedSrgb: return "ExtendedSrgb";
    case ColorSpace::ExtendedLinearSrgb: return "ExtendedLinearSrgb";
    }
    return "Srgb";
}

std::string_view fillRuleName(FillRule rule)
{
    switch (rule) {
    case FillRule::NonZero: return "NonZero";
    case FillRule::EvenOdd: return "EvenOdd";
    }
    return "NonZero";
}

std::string_view strokeCapName(StrokeCap cap)
{
    switch (cap) {
    case StrokeCap::Butt: return "Butt";
    case StrokeCap::Square: return "Square";
    case StrokeCap::Round: return "Round";
    }
    return "Butt";
}

std::string_view strokeJoinName(StrokeJoin join)
{
    switch (join) {
    case StrokeJoin::Bevel: return "Bevel";
    case StrokeJoin::Miter: return "Miter";
    case StrokeJoin::Round: return "Round";
    }
    return "Miter";
}

std::string_view compositeOperatorName(CompositeOperator op)
{
    switch (op) {
    case CompositeOperator::Clear: return "Clear";
    case CompositeOperator::Copy: return "Copy";
    case CompositeOperator::SourceOver: return "SourceOver";
    case CompositeOperator::SourceIn: return "SourceIn";
    case CompositeOperator::SourceOut: return "SourceOut";
    case CompositeOperator::SourceAtop: return "SourceAtop";
    case CompositeOperator::DestinationOver: return "DestinationOver";
    case CompositeOperator::DestinationIn: return "DestinationIn";
    case CompositeOperator::DestinationOut: return "DestinationOut";
    case CompositeOperator::DestinationAtop: return "DestinationAtop";
    case CompositeOperator::Xor: return "Xor";
    case CompositeOperator::PlusDarker: return "PlusDarker";
    case CompositeOperator::PlusLighter: return "PlusLighter";
    case CompositeOperator::Difference: return "Difference";
    }
    return "SourceOver";
}

std::string_view blendModeName(BlendMode mode)
{
    switch (mode) {
    case BlendMode::Normal: return "Normal";
    case BlendMode::Multiply: return "Multiply";
    case BlendMode::Screen: return "Screen";
    case BlendMode::Darken: return "Darken";
    case BlendMode::Lighten: return "Lighten";
    case BlendMode::Overlay: return "Overlay";
    case BlendMode::ColorDodge: return "ColorDodge";
    case BlendMode::ColorBurn: return "ColorBurn";
    case BlendMode::HardLight: return "HardLight";
    case BlendMode::SoftLight: return "SoftLight";
    case BlendMode::Difference: return "Difference";
    case BlendMode::Exclusion: return "Exclusion";
    case BlendMode::Hue: return "Hue";
    case BlendMode::Saturation: return "Saturation";
    case BlendMode::Color: return "Color";
    case BlendMode::Luminosity: return "Luminosity";
    case BlendMode::PlusDarker: return "PlusDarker";
    case BlendMode::PlusLighter: return "PlusLighter";
    }
    return "Normal";
}

std::string_view gradientSpreadName(GradientSpread spread)
{
    switch (spread) {
    case GradientSpread::Pad: return "Pad";
    case GradientSpread::Reflect: return "Reflect";
    case GradientSpread::Repeat: return "Repeat";
    }
    return "Pad";
}

std::string_view imageSamplingName(ImageSampling sampling)
{
    switch (sampling) {
    case ImageSampling::Nearest: return "Nearest";
    case ImageSampling::Linear: return "Linear";
    case ImageSampling::Cubic: return "Cubic";
    }
    return "Linear";
}

std::string_view imagePixelFormatName(ImagePixelFormat format)
{
    switch (format) {
    case ImagePixelFormat::Rgba8: return "Rgba8";
    case ImagePixelFormat::Rgba8Unpremultiplied: return "Rgba8Unpremultiplied";
    case ImagePixelFormat::Bgra8: return "Bgra8";
    case ImagePixelFormat::Bgrx8: return "Bgrx8";
    case ImagePixelFormat::Rgb10: return "Rgb10";
    case ImagePixelFormat::Rgb10A8: return "Rgb10A8";
    case ImagePixelFormat::Rgba16F: return "Rgba16F";
    }
    return "Rgba8";
}

std::string_view cursorKindName(CursorKind cursor)
{
    switch (cursor) {
    case CursorKind::Default: return "Default";
    case CursorKind::Pointer: return "Pointer";
    case CursorKind::Text: return "Text";
    case CursorKind::VerticalText: return "VerticalText";
    case CursorKind::Crosshair: return "Crosshair";
    case CursorKind::Move: return "Move";
    case CursorKind::NotAllowed: return "NotAllowed";
    case CursorKind::Wait: return "Wait";
    case CursorKind::Progress: return "Progress";
    case CursorKind::Help: return "Help";
    case CursorKind::Grab: return "Grab";
    case CursorKind::Grabbing: return "Grabbing";
    case CursorKind::ZoomIn: return "ZoomIn";
    case CursorKind::ZoomOut: return "ZoomOut";
    case CursorKind::ResizeN: return "ResizeN";
    case CursorKind::ResizeS: return "ResizeS";
    case CursorKind::ResizeE: return "ResizeE";
    case CursorKind::ResizeW: return "ResizeW";
    case CursorKind::ResizeNe: return "ResizeNe";
    case CursorKind::ResizeNw: return "ResizeNw";
    case CursorKind::ResizeSe: return "ResizeSe";
    case CursorKind::ResizeSw: return "ResizeSw";
    case CursorKind::ResizeEw: return "ResizeEw";
    case CursorKind::ResizeNs: return "ResizeNs";
    case CursorKind::ResizeNesw: return "ResizeNesw";
    case CursorKind::ResizeNwse: return "ResizeNwse";
    case CursorKind::ColResize: return "ColResize";
    case CursorKind::RowResize: return "RowResize";
    case CursorKind::AllScroll: return "AllScroll";
    case CursorKind::Copy: return "Copy";
    case CursorKind::Alias: return "Alias";
    case CursorKind::ContextMenu: return "ContextMenu";
    case CursorKind::Cell: return "Cell";
    case CursorKind::None: return "None";
    }
    return "Default";
}

void writeRect(MsgPack::Encoder& enc, const RectF64& r)
{
    enc.writeMapHeader(4);
    enc.writeFieldFloat64("x", r.x);
    enc.writeFieldFloat64("y", r.y);
    enc.writeFieldFloat64("width", r.width);
    enc.writeFieldFloat64("height", r.height);
}

void writeCornerRadii(MsgPack::Encoder& enc, const CornerRadii& r)
{
    enc.writeMapHeader(4);
    enc.writeFieldFloat64("top_left", r.topLeft);
    enc.writeFieldFloat64("top_right", r.topRight);
    enc.writeFieldFloat64("bottom_right", r.bottomRight);
    enc.writeFieldFloat64("bottom_left", r.bottomLeft);
}

void writeTransform(MsgPack::Encoder& enc, const Transform2d& t)
{
    enc.writeMapHeader(6);
    enc.writeFieldFloat64("a", t.a);
    enc.writeFieldFloat64("b", t.b);
    enc.writeFieldFloat64("c", t.c);
    enc.writeFieldFloat64("d", t.d);
    enc.writeFieldFloat64("e", t.e);
    enc.writeFieldFloat64("f", t.f);
}

void writeColor(MsgPack::Encoder& enc, const ColorF32& c)
{
    enc.writeMapHeader(5);
    enc.writeFieldFloat32("r", c.r);
    enc.writeFieldFloat32("g", c.g);
    enc.writeFieldFloat32("b", c.b);
    enc.writeFieldFloat32("a", c.a);
    enc.writeFieldString("space", colorSpaceName(c.space));
}

void writePathElements(MsgPack::Encoder& enc, const std::vector<PathElement>& elements)
{
    enc.writeArrayHeader(elements.size());
    for (const auto& el : elements) {
        std::visit([&](const auto& seg) {
            using T = std::decay_t<decltype(seg)>;
            if constexpr (std::is_same_v<T, PathMoveTo>) {
                enc.writeMapHeader(3);
                enc.writeFieldString("type", "MoveTo");
                enc.writeFieldFloat64("x", seg.x);
                enc.writeFieldFloat64("y", seg.y);
            } else if constexpr (std::is_same_v<T, PathLineTo>) {
                enc.writeMapHeader(3);
                enc.writeFieldString("type", "LineTo");
                enc.writeFieldFloat64("x", seg.x);
                enc.writeFieldFloat64("y", seg.y);
            } else if constexpr (std::is_same_v<T, PathQuadTo>) {
                enc.writeMapHeader(5);
                enc.writeFieldString("type", "QuadTo");
                enc.writeFieldFloat64("cx", seg.cx);
                enc.writeFieldFloat64("cy", seg.cy);
                enc.writeFieldFloat64("x", seg.x);
                enc.writeFieldFloat64("y", seg.y);
            } else if constexpr (std::is_same_v<T, PathCubicTo>) {
                enc.writeMapHeader(7);
                enc.writeFieldString("type", "CubicTo");
                enc.writeFieldFloat64("c1x", seg.c1x);
                enc.writeFieldFloat64("c1y", seg.c1y);
                enc.writeFieldFloat64("c2x", seg.c2x);
                enc.writeFieldFloat64("c2y", seg.c2y);
                enc.writeFieldFloat64("x", seg.x);
                enc.writeFieldFloat64("y", seg.y);
            } else if constexpr (std::is_same_v<T, PathClose>) {
                enc.writeMapHeader(1);
                enc.writeFieldString("type", "Close");
            }
        }, el);
    }
}

void writeGradientStops(MsgPack::Encoder& enc, const std::vector<GradientStop>& stops)
{
    enc.writeArrayHeader(stops.size());
    for (const auto& stop : stops) {
        enc.writeMapHeader(2);
        enc.writeFieldFloat32("offset", stop.offset);
        enc.writeKey("color");
        writeColor(enc, stop.color);
    }
}

const char* layerAnimationDirectionName(LayerAnimationDirection dir)
{
    switch (dir) {
    case LayerAnimationDirection::Normal: return "Normal";
    case LayerAnimationDirection::Reverse: return "Reverse";
    case LayerAnimationDirection::Alternate: return "Alternate";
    case LayerAnimationDirection::AlternateReverse: return "AlternateReverse";
    }
    return "Normal";
}

const char* layerAnimationFillModeName(LayerAnimationFillMode fill)
{
    switch (fill) {
    case LayerAnimationFillMode::None: return "None";
    case LayerAnimationFillMode::Forwards: return "Forwards";
    case LayerAnimationFillMode::Backwards: return "Backwards";
    case LayerAnimationFillMode::Both: return "Both";
    }
    return "None";
}

void writeLayerTimingFunction(MsgPack::Encoder& enc, const LayerTimingFunction& timing)
{
    if (timing.kind == LayerTimingKind::CubicBezier) {
        enc.writeMapHeader(5);
        enc.writeFieldString("type", "CubicBezier");
        enc.writeFieldFloat64("x1", std::isfinite(timing.x1) ? timing.x1 : 0.0);
        enc.writeFieldFloat64("y1", std::isfinite(timing.y1) ? timing.y1 : 0.0);
        enc.writeFieldFloat64("x2", std::isfinite(timing.x2) ? timing.x2 : 1.0);
        enc.writeFieldFloat64("y2", std::isfinite(timing.y2) ? timing.y2 : 1.0);
    } else {
        enc.writeMapHeader(1);
        enc.writeFieldString("type", "Linear");
    }
}

void writeLayerAnimationValue(MsgPack::Encoder& enc, const LayerAnimationValue& val)
{
    if (val.kind == LayerAnimationValueKind::Transform) {
        enc.writeMapHeader(6);
        enc.writeFieldString("type", "Transform");
        enc.writeFieldFloat64("tx", std::isfinite(val.tx) ? val.tx : 0.0);
        enc.writeFieldFloat64("ty", std::isfinite(val.ty) ? val.ty : 0.0);
        enc.writeFieldFloat64("rotate_rad", std::isfinite(val.rotateRad) ? val.rotateRad : 0.0);
        enc.writeFieldFloat64("sx", std::isfinite(val.sx) ? val.sx : 1.0);
        enc.writeFieldFloat64("sy", std::isfinite(val.sy) ? val.sy : 1.0);
    } else {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Opacity");
        const float safeOpacity = std::isfinite(val.opacity) ? std::clamp(val.opacity, 0.0f, 1.0f) : 1.0f;
        enc.writeFieldFloat32("value", safeOpacity);
    }
}

void writeLayerAnimations(MsgPack::Encoder& enc, const std::vector<LayerAnimation>& animations)
{
    const size_t count = std::min<size_t>(animations.size(), kMaxAnimationsPerLayer);
    enc.writeArrayHeader(count);
    for (size_t i = 0; i < count; ++i) {
        const auto& anim = animations[i];
        enc.writeMapHeader(7);
        enc.writeFieldFloat64("duration_s", anim.durationSeconds);
        enc.writeFieldFloat64("elapsed_s", std::isfinite(anim.elapsedSeconds) ? anim.elapsedSeconds : 0.0);
        enc.writeFieldFloat64("iteration_count", anim.iterationCount);
        enc.writeFieldString("direction", layerAnimationDirectionName(anim.direction));
        enc.writeFieldString("fill_mode", layerAnimationFillModeName(anim.fillMode));
        enc.writeFieldBool("paused", anim.paused);
        enc.writeKey("keyframes");
        const size_t kfCount = std::min<size_t>(anim.keyframes.size(), kMaxKeyframesPerAnimation);
        enc.writeArrayHeader(kfCount);
        for (size_t k = 0; k < kfCount; ++k) {
            const auto& kf = anim.keyframes[k];
            enc.writeMapHeader(3);
            enc.writeFieldFloat64("offset", std::clamp(std::isfinite(kf.offset) ? kf.offset : 0.0, 0.0, 1.0));
            enc.writeKey("value");
            writeLayerAnimationValue(enc, kf.value);
            enc.writeKey("timing");
            writeLayerTimingFunction(enc, kf.timing);
        }
    }
}

void writeLayerProperties(MsgPack::Encoder& enc, const LayerProperties& props)
{
    enc.writeMapHeader(12);
    enc.writeKey("bounds");
    writeRect(enc, props.bounds);
    enc.writeKey("anchor_point");
    enc.writeArrayHeader(2);
    enc.writeFloat64(std::isfinite(props.anchorPoint[0]) ? props.anchorPoint[0] : 0.5);
    enc.writeFloat64(std::isfinite(props.anchorPoint[1]) ? props.anchorPoint[1] : 0.5);
    enc.writeKey("transform");
    writeTransform(enc, props.transform);
    enc.writeKey("scroll_offset");
    enc.writeArrayHeader(2);
    enc.writeFloat64(std::isfinite(props.scrollOffset[0]) ? props.scrollOffset[0] : 0.0);
    enc.writeFloat64(std::isfinite(props.scrollOffset[1]) ? props.scrollOffset[1] : 0.0);
    const float safeOpacity = std::isfinite(props.opacity) ? std::clamp(props.opacity, 0.0f, 1.0f) : 1.0f;
    enc.writeFieldFloat32("opacity", safeOpacity);
    enc.writeFieldString("blend_mode", blendModeName(props.blendMode));
    enc.writeFieldBool("masks_to_bounds", props.masksToBounds);
    enc.writeKey("rounded_clip");
    if (props.roundedClip) {
        enc.writeArrayHeader(2);
        writeRect(enc, props.roundedClip->first);
        writeCornerRadii(enc, props.roundedClip->second);
    } else {
        enc.writeNil();
    }
    if (props.blurSigma && std::isfinite(*props.blurSigma))
        enc.writeFieldFloat32("blur_sigma", std::clamp(*props.blurSigma, 0.0f, kMaxLayerBlurSigma));
    else
        enc.writeFieldNil("blur_sigma");
    if (props.backdropBlurSigma && std::isfinite(*props.backdropBlurSigma))
        enc.writeFieldFloat32("backdrop_blur_sigma", std::clamp(*props.backdropBlurSigma, 0.0f, kMaxLayerBlurSigma));
    else
        enc.writeFieldNil("backdrop_blur_sigma");
    enc.writeFieldInt("z_order", props.zOrder);
    enc.writeKey("animations");
    writeLayerAnimations(enc, props.animations);
}

void writeLayerContentKind(MsgPack::Encoder& enc, const LayerContentKind& content)
{
    std::visit([&](const auto& item) {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, LayerContentNone>) {
            enc.writeMapHeader(1);
            enc.writeFieldString("type", "None");
        } else if constexpr (std::is_same_v<T, LayerContentPicturePacked>) {
            enc.writeMapHeader(4);
            enc.writeFieldString("type", "PicturePacked");
            enc.writeFieldBinary("packed_ops", item.packedOps);
            enc.writeFieldUint("op_count", item.opCount);
            enc.writeKey("content_size");
            enc.writeArrayHeader(2);
            enc.writeUint(std::clamp(item.contentSize[0], 1u, kMaxViewportDim));
            enc.writeUint(std::clamp(item.contentSize[1], 1u, kMaxViewportDim));
        } else if constexpr (std::is_same_v<T, LayerContentExternalSlot>) {
            enc.writeMapHeader(4);
            enc.writeFieldString("type", "ExternalSlot");
            enc.writeFieldUint("image_id", item.imageId);
            enc.writeKey("src_size");
            enc.writeArrayHeader(2);
            enc.writeUint(std::clamp(item.srcSize[0], 1u, kMaxViewportDim));
            enc.writeUint(std::clamp(item.srcSize[1], 1u, kMaxViewportDim));
            enc.writeFieldString("sampling", imageSamplingName(item.sampling));
        }
    }, content);
}

void writeLayerMutation(MsgPack::Encoder& enc, const LayerMutation& mutation)
{
    std::visit([&](const auto& m) {
        using T = std::decay_t<decltype(m)>;
        if constexpr (std::is_same_v<T, LayerMutationCreate>) {
            enc.writeMapHeader(4);
            enc.writeFieldString("type", "Create");
            enc.writeFieldUint("layer_id", m.layerId);
            if (m.parentId)
                enc.writeFieldUint("parent_id", *m.parentId);
            else
                enc.writeFieldNil("parent_id");
            enc.writeKey("properties");
            writeLayerProperties(enc, m.properties);
        } else if constexpr (std::is_same_v<T, LayerMutationSetChildren>) {
            enc.writeMapHeader(3);
            enc.writeFieldString("type", "SetChildren");
            enc.writeFieldUint("parent_id", m.parentId);
            enc.writeKey("children");
            enc.writeArrayHeader(m.children.size());
            for (uint64_t childId : m.children)
                enc.writeUint(childId);
        } else if constexpr (std::is_same_v<T, LayerMutationUpdateProperties>) {
            enc.writeMapHeader(3);
            enc.writeFieldString("type", "UpdateProperties");
            enc.writeFieldUint("layer_id", m.layerId);
            enc.writeKey("properties");
            writeLayerProperties(enc, m.properties);
        } else if constexpr (std::is_same_v<T, LayerMutationUpdateContent>) {
            enc.writeMapHeader(3);
            enc.writeFieldString("type", "UpdateContent");
            enc.writeFieldUint("layer_id", m.layerId);
            enc.writeKey("content");
            writeLayerContentKind(enc, m.content);
        } else if constexpr (std::is_same_v<T, LayerMutationDestroy>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("type", "Destroy");
            enc.writeFieldUint("layer_id", m.layerId);
        }
    }, mutation);
}

void writePhase2Origin(MsgPack::Encoder& enc, const Phase2OriginKey& origin)
{
    enc.writeMapHeader(3);
    enc.writeFieldString("scheme", origin.scheme);
    enc.writeFieldString("host", origin.host);
    enc.writeFieldUint("port", origin.port);
}

void writePhase2Gpu3dCommand(MsgPack::Encoder& enc, const Phase2Gpu3dCommand& command)
{
    std::visit([&](const auto& cmd) {
        using T = std::decay_t<decltype(cmd)>;
        if constexpr (std::is_same_v<T, Phase2Gpu3dCreateBuffer>) {
            enc.writeMapHeader(5);
            enc.writeFieldString("op", "CreateBuffer");
            enc.writeFieldUint("buffer_id", cmd.bufferId);
            enc.writeFieldUint("size", cmd.size);
            enc.writeFieldUint("usage_bits", cmd.usageBits);
            enc.writeFieldString("label", cmd.label);
        } else if constexpr (std::is_same_v<T, Phase2Gpu3dWriteBuffer>) {
            enc.writeMapHeader(4);
            enc.writeFieldString("op", "WriteBuffer");
            enc.writeFieldUint("buffer_id", cmd.bufferId);
            enc.writeFieldUint("offset", cmd.offset);
            enc.writeFieldBinary("data", cmd.data);
        } else if constexpr (std::is_same_v<T, Phase2Gpu3dDestroyBuffer>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("op", "DestroyBuffer");
            enc.writeFieldUint("buffer_id", cmd.bufferId);
        } else if constexpr (std::is_same_v<T, Phase2Gpu3dCreateShaderModule>) {
            enc.writeMapHeader(4);
            enc.writeFieldString("op", "CreateShaderModule");
            enc.writeFieldUint("shader_id", cmd.shaderId);
            enc.writeFieldString("wgsl_source", cmd.wgslSource);
            enc.writeFieldString("label", cmd.label);
        } else if constexpr (std::is_same_v<T, Phase2Gpu3dDestroyShaderModule>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("op", "DestroyShaderModule");
            enc.writeFieldUint("shader_id", cmd.shaderId);
        } else if constexpr (std::is_same_v<T, Phase2Gpu3dCreateRenderPipeline>) {
            enc.writeMapHeader(6);
            enc.writeFieldString("op", "CreateRenderPipeline");
            enc.writeFieldUint("pipeline_id", cmd.pipelineId);
            enc.writeFieldUint("vertex_shader_id", cmd.vertexShaderId);
            enc.writeFieldUint("fragment_shader_id", cmd.fragmentShaderId);
            enc.writeFieldString("vertex_entry", cmd.vertexEntry);
            enc.writeFieldString("fragment_entry", cmd.fragmentEntry);
        } else if constexpr (std::is_same_v<T, Phase2Gpu3dCreateComputePipeline>) {
            enc.writeMapHeader(4);
            enc.writeFieldString("op", "CreateComputePipeline");
            enc.writeFieldUint("pipeline_id", cmd.pipelineId);
            enc.writeFieldUint("compute_shader_id", cmd.computeShaderId);
            enc.writeFieldString("entry_point", cmd.entryPoint);
        } else if constexpr (std::is_same_v<T, Phase2Gpu3dDestroyPipeline>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("op", "DestroyPipeline");
            enc.writeFieldUint("pipeline_id", cmd.pipelineId);
        } else if constexpr (std::is_same_v<T, Phase2Gpu3dRenderPass>) {
            enc.writeMapHeader(6);
            enc.writeFieldString("op", "RenderPass");
            enc.writeFieldUint("pipeline_id", cmd.pipelineId);
            enc.writeKey("clear_rgba");
            enc.writeArrayHeader(4);
            for (int i = 0; i < 4; ++i)
                enc.writeFloat32(std::clamp(std::isfinite(cmd.clearRgba[i]) ? cmd.clearRgba[i] : 0.0f, 0.0f, 1.0f));
            if (cmd.vertexBufferId && *cmd.vertexBufferId != 0)
                enc.writeFieldUint("vertex_buffer_id", *cmd.vertexBufferId);
            else
                enc.writeFieldNil("vertex_buffer_id");
            enc.writeFieldUint("vertex_count", cmd.vertexCount);
            enc.writeFieldUint("instance_count", cmd.instanceCount);
        } else if constexpr (std::is_same_v<T, Phase2Gpu3dComputePass>) {
            enc.writeMapHeader(3);
            enc.writeFieldString("op", "ComputePass");
            enc.writeFieldUint("pipeline_id", cmd.pipelineId);
            enc.writeKey("workgroups");
            enc.writeArrayHeader(3);
            for (int i = 0; i < 3; ++i)
                enc.writeUint(cmd.workgroups[i]);
        } else if constexpr (std::is_same_v<T, Phase2Gpu3dResizeSurface>) {
            enc.writeMapHeader(3);
            enc.writeFieldString("op", "ResizeSurface");
            enc.writeFieldUint("width", cmd.width);
            enc.writeFieldUint("height", cmd.height);
        }
    }, command);
}

void writeDrawOp(MsgPack::Encoder& enc, const DrawOp& op)
{
    std::visit([&](const auto& cmd) {
        using T = std::decay_t<decltype(cmd)>;
        if constexpr (std::is_same_v<T, OpSave>) {
            enc.writeMapHeader(1);
            enc.writeFieldString("type", "Save");
        } else if constexpr (std::is_same_v<T, OpRestore>) {
            enc.writeMapHeader(1);
            enc.writeFieldString("type", "Restore");
        } else if constexpr (std::is_same_v<T, OpConcatTransform>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("type", "ConcatTransform");
            enc.writeKey("transform");
            writeTransform(enc, cmd.transform);
        } else if constexpr (std::is_same_v<T, OpClipRect>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("type", "ClipRect");
            enc.writeKey("rect");
            writeRect(enc, cmd.rect);
        } else if constexpr (std::is_same_v<T, OpClipRoundedRect>) {
            enc.writeMapHeader(3);
            enc.writeFieldString("type", "ClipRoundedRect");
            enc.writeKey("rect");
            writeRect(enc, cmd.rect);
            enc.writeKey("radii");
            writeCornerRadii(enc, cmd.radii);
        } else if constexpr (std::is_same_v<T, OpClipPath>) {
            enc.writeMapHeader(3);
            enc.writeFieldString("type", "ClipPath");
            enc.writeKey("elements");
            writePathElements(enc, cmd.elements);
            enc.writeFieldString("fill_rule", fillRuleName(cmd.fillRule));
        } else if constexpr (std::is_same_v<T, OpSetFillColor>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("type", "SetFillColor");
            enc.writeKey("color");
            writeColor(enc, cmd.color);
        } else if constexpr (std::is_same_v<T, OpSetStrokeColor>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("type", "SetStrokeColor");
            enc.writeKey("color");
            writeColor(enc, cmd.color);
        } else if constexpr (std::is_same_v<T, OpSetStrokeStyle>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("type", "SetStrokeStyle");
            enc.writeKey("style");
            enc.writeMapHeader(6);
            enc.writeFieldFloat64("width", cmd.style.width);
            enc.writeFieldString("cap", strokeCapName(cmd.style.cap));
            enc.writeFieldString("join", strokeJoinName(cmd.style.join));
            enc.writeFieldFloat64("miter_limit", cmd.style.miterLimit);
            enc.writeKey("dash_pattern");
            enc.writeArrayHeader(cmd.style.dashPattern.size());
            for (double d : cmd.style.dashPattern)
                enc.writeFloat64(d);
            enc.writeFieldFloat64("dash_offset", cmd.style.dashOffset);
        } else if constexpr (std::is_same_v<T, OpSetAlpha>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("type", "SetAlpha");
            enc.writeFieldFloat32("alpha", cmd.alpha);
        } else if constexpr (std::is_same_v<T, OpSetCompositeMode>) {
            enc.writeMapHeader(3);
            enc.writeFieldString("type", "SetCompositeMode");
            enc.writeFieldString("operator", compositeOperatorName(cmd.op));
            enc.writeFieldString("blend_mode", blendModeName(cmd.blendMode));
        } else if constexpr (std::is_same_v<T, OpSetDropShadow>) {
            enc.writeMapHeader(6);
            enc.writeFieldString("type", "SetDropShadow");
            enc.writeFieldFloat64("offset_x", cmd.offsetX);
            enc.writeFieldFloat64("offset_y", cmd.offsetY);
            enc.writeFieldFloat64("blur_radius", cmd.blurRadius);
            enc.writeKey("color");
            writeColor(enc, cmd.color);
            enc.writeFieldFloat32("opacity", cmd.opacity);
        } else if constexpr (std::is_same_v<T, OpClearDropShadow>) {
            enc.writeMapHeader(1);
            enc.writeFieldString("type", "ClearDropShadow");
        } else if constexpr (std::is_same_v<T, OpBeginTransparencyLayer>) {
            enc.writeMapHeader(5);
            enc.writeFieldString("type", "BeginTransparencyLayer");
            enc.writeFieldFloat32("opacity", cmd.opacity);
            enc.writeFieldString("composite_operator", compositeOperatorName(cmd.compositeOperator));
            enc.writeFieldString("blend_mode", blendModeName(cmd.blendMode));
            if (cmd.blurSigma)
                enc.writeFieldFloat32("blur_sigma", *cmd.blurSigma);
            else
                enc.writeFieldNil("blur_sigma");
        } else if constexpr (std::is_same_v<T, OpEndTransparencyLayer>) {
            enc.writeMapHeader(1);
            enc.writeFieldString("type", "EndTransparencyLayer");
        } else if constexpr (std::is_same_v<T, OpFillRect>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("type", "FillRect");
            enc.writeKey("rect");
            writeRect(enc, cmd.rect);
        } else if constexpr (std::is_same_v<T, OpFillRoundedRect>) {
            enc.writeMapHeader(3);
            enc.writeFieldString("type", "FillRoundedRect");
            enc.writeKey("rect");
            writeRect(enc, cmd.rect);
            enc.writeKey("radii");
            writeCornerRadii(enc, cmd.radii);
        } else if constexpr (std::is_same_v<T, OpFillPath>) {
            enc.writeMapHeader(3);
            enc.writeFieldString("type", "FillPath");
            enc.writeKey("elements");
            writePathElements(enc, cmd.elements);
            enc.writeFieldString("fill_rule", fillRuleName(cmd.fillRule));
        } else if constexpr (std::is_same_v<T, OpStrokePath>) {
            enc.writeMapHeader(2);
            enc.writeFieldString("type", "StrokePath");
            enc.writeKey("elements");
            writePathElements(enc, cmd.elements);
        } else if constexpr (std::is_same_v<T, OpDrawGlyphs>) {
            enc.writeMapHeader(7);
            enc.writeFieldString("type", "DrawGlyphs");
            enc.writeFieldUint("font_id", cmd.fontId);
            enc.writeFieldFloat32("font_size", cmd.fontSize);
            enc.writeKey("glyphs");
            enc.writeArrayHeader(cmd.glyphs.size());
            for (const auto& g : cmd.glyphs) {
                enc.writeMapHeader(3);
                enc.writeFieldUint("glyph_id", g.glyphId);
                enc.writeFieldFloat32("x", g.x);
                enc.writeFieldFloat32("y", g.y);
            }
            enc.writeKey("variations");
            enc.writeArrayHeader(cmd.variations.size());
            for (const auto& v : cmd.variations) {
                enc.writeMapHeader(2);
                enc.writeFieldUint("tag", v.tag);
                enc.writeFieldFloat32("value", v.value);
            }
            enc.writeFieldFloat32("synthetic_oblique_skew", cmd.syntheticObliqueSkew);
            enc.writeFieldFloat32("synthetic_bold_px", cmd.syntheticBoldPx);
        } else if constexpr (std::is_same_v<T, OpDrawImage>) {
            enc.writeMapHeader(6);
            enc.writeFieldString("type", "DrawImage");
            enc.writeFieldUint("image_id", cmd.imageId);
            enc.writeKey("src_rect");
            writeRect(enc, cmd.srcRect);
            enc.writeKey("dst_rect");
            writeRect(enc, cmd.dstRect);
            enc.writeFieldString("sampling", imageSamplingName(cmd.sampling));
            enc.writeFieldFloat32("opacity", cmd.opacity);
        } else if constexpr (std::is_same_v<T, OpDrawVideoPlane>) {
            auto videoFormatName = [](VideoPlaneFormat fmt) -> std::string_view {
                switch (fmt) {
                case VideoPlaneFormat::Nv12: return "Nv12";
                case VideoPlaneFormat::I420: return "I420";
                case VideoPlaneFormat::P010: return "P010";
                case VideoPlaneFormat::Rgba8: return "Rgba8";
                case VideoPlaneFormat::Bgra8: return "Bgra8";
                }
                return "Rgba8";
            };
            enc.writeMapHeader(8);
            enc.writeFieldString("type", "DrawVideoPlane");
            enc.writeFieldUint("lease_id", cmd.leaseId);
            enc.writeFieldUint("width", cmd.width);
            enc.writeFieldUint("height", cmd.height);
            enc.writeFieldString("format", videoFormatName(cmd.format));
            enc.writeKey("src_rect");
            writeRect(enc, cmd.srcRect);
            enc.writeKey("dst_rect");
            writeRect(enc, cmd.dstRect);
            enc.writeFieldFloat32("opacity", cmd.opacity);
        } else if constexpr (std::is_same_v<T, OpFillLinearGradient>) {
            enc.writeMapHeader(8);
            enc.writeFieldString("type", "FillLinearGradient");
            enc.writeKey("rect");
            writeRect(enc, cmd.rect);
            enc.writeFieldFloat64("start_x", cmd.startX);
            enc.writeFieldFloat64("start_y", cmd.startY);
            enc.writeFieldFloat64("end_x", cmd.endX);
            enc.writeFieldFloat64("end_y", cmd.endY);
            enc.writeFieldString("spread", gradientSpreadName(cmd.spread));
            enc.writeKey("stops");
            writeGradientStops(enc, cmd.stops);
        } else if constexpr (std::is_same_v<T, OpFillRadialGradient>) {
            enc.writeMapHeader(11);
            enc.writeFieldString("type", "FillRadialGradient");
            enc.writeKey("rect");
            writeRect(enc, cmd.rect);
            enc.writeFieldFloat64("start_x", cmd.startX);
            enc.writeFieldFloat64("start_y", cmd.startY);
            enc.writeFieldFloat32("start_radius", cmd.startRadius);
            enc.writeFieldFloat64("end_x", cmd.endX);
            enc.writeFieldFloat64("end_y", cmd.endY);
            enc.writeFieldFloat32("end_radius", cmd.endRadius);
            enc.writeFieldFloat32("aspect_ratio", cmd.aspectRatio);
            enc.writeFieldString("spread", gradientSpreadName(cmd.spread));
            enc.writeKey("stops");
            writeGradientStops(enc, cmd.stops);
        }
    }, op);
}

std::optional<uint64_t> reqU64(const MsgPack::Value& obj, std::string_view key)
{
    const auto* v = obj.mapGet(key);
    return v ? v->asUint64() : std::nullopt;
}

std::optional<uint32_t> reqU32(const MsgPack::Value& obj, std::string_view key)
{
    auto v = reqU64(obj, key);
    if (!v || *v > std::numeric_limits<uint32_t>::max())
        return std::nullopt;
    return static_cast<uint32_t>(*v);
}

std::optional<uint16_t> reqU16(const MsgPack::Value& obj, std::string_view key)
{
    auto v = reqU64(obj, key);
    if (!v || *v > std::numeric_limits<uint16_t>::max())
        return std::nullopt;
    return static_cast<uint16_t>(*v);
}

std::optional<uint8_t> reqU8(const MsgPack::Value& obj, std::string_view key)
{
    auto v = reqU64(obj, key);
    if (!v || *v > std::numeric_limits<uint8_t>::max())
        return std::nullopt;
    return static_cast<uint8_t>(*v);
}

std::optional<bool> reqBool(const MsgPack::Value& obj, std::string_view key)
{
    const auto* v = obj.mapGet(key);
    return v ? v->asBool() : std::nullopt;
}

std::optional<double> reqFiniteDouble(const MsgPack::Value& obj, std::string_view key)
{
    const auto* v = obj.mapGet(key);
    if (!v)
        return std::nullopt;
    auto d = v->asDouble();
    if (!d || !std::isfinite(*d))
        return std::nullopt;
    return *d;
}

std::optional<float> reqFiniteFloat(const MsgPack::Value& obj, std::string_view key)
{
    auto d = reqFiniteDouble(obj, key);
    if (!d)
        return std::nullopt;
    float f = static_cast<float>(*d);
    if (!std::isfinite(f))
        return std::nullopt;
    return f;
}

std::optional<std::string> reqString(const MsgPack::Value& obj, std::string_view key, size_t maxBytes = kMaxMessageBytes)
{
    const auto* v = obj.mapGet(key);
    if (!v)
        return std::nullopt;
    auto s = v->asString();
    if (!s || s->size() > maxBytes)
        return std::nullopt;
    return std::string(*s);
}

std::optional<PointerButtonKind> parsePointerButton(std::string_view s)
{
    if (s == "Primary")
        return PointerButtonKind::Primary;
    if (s == "Middle")
        return PointerButtonKind::Middle;
    if (s == "Secondary")
        return PointerButtonKind::Secondary;
    if (s == "Back")
        return PointerButtonKind::Back;
    if (s == "Forward")
        return PointerButtonKind::Forward;
    return std::nullopt;
}

EnvelopeDecodeResult fail(uint32_t code, std::string msg)
{
    return { std::nullopt, std::move(msg), code };
}

} // namespace

EnvelopeDecodeResult decodeHostEnvelope(std::span<const uint8_t> frameBytes)
{
    auto decoded = MsgPack::decode(frameBytes);
    if (!decoded.ok())
        return fail(kErrMalformed, "MessagePack decode failed: " + decoded.error);

    auto& root = *decoded.value;
    if (!root.isMap())
        return fail(kErrMalformed, "IPC envelope must be a MessagePack map");

    auto version = reqU32(root, "version");
    if (!version)
        return fail(kErrMalformed, "IPC envelope missing u32 'version'");
    if (*version != kProtocolVersion)
        return fail(kErrUnsupportedVersion, "unsupported IPC protocol version");

    auto seq = reqU64(root, "seq");
    if (!seq)
        return fail(kErrMalformed, "IPC envelope missing u64 'seq'");

    auto* payload = root.mapGet("payload");
    if (!payload || !payload->isMap())
        return fail(kErrMalformed, "IPC envelope missing map 'payload'");

    auto typeStr = reqString(*payload, "type", 128);
    if (!typeStr)
        return fail(kErrMalformed, "IPC payload missing string 'type'");

    const std::string_view type = *typeStr;
    auto makeOk = [&](HostMessage msg) -> EnvelopeDecodeResult {
        return { DecodedEnvelope { *version, *seq, std::move(msg) }, {}, 0 };
    };

    if (type == "Hello") {
        auto pv = reqU32(*payload, "protocol_version");
        auto mmb = reqU32(*payload, "max_message_bytes");
        if (!pv || !mmb || *mmb == 0 || *mmb > kMaxMessageBytes)
            return fail(kErrInvalidField, "invalid Hello fields");
        if (*pv != kProtocolVersion)
            return fail(kErrUnsupportedVersion, "unsupported Hello protocol_version");
        return makeOk(MsgHello { *pv, *mmb });
    }
    if (type == "CreatePage") {
        auto pid = reqU64(*payload, "page_id");
        auto w = reqU32(*payload, "width");
        auto h = reqU32(*payload, "height");
        auto scale = reqFiniteFloat(*payload, "scale");
        if (!pid || *pid == 0 || !w || *w == 0 || *w > kMaxViewportDim || !h || *h == 0 || *h > kMaxViewportDim || !scale || *scale <= 0.0f || *scale > 16.0f)
            return fail(kErrInvalidField, "invalid CreatePage fields");
        return makeOk(MsgCreatePage { *pid, *w, *h, *scale });
    }
    if (type == "Navigate") {
        auto pid = reqU64(*payload, "page_id");
        auto url = reqString(*payload, "url", kMaxUrlBytes);
        if (!pid || *pid == 0 || !url || url->empty())
            return fail(kErrInvalidField, "invalid Navigate fields");
        return makeOk(MsgNavigate { *pid, std::move(*url) });
    }
    if (type == "LoadHtml") {
        auto pid = reqU64(*payload, "page_id");
        auto html = reqString(*payload, "html", kMaxMessageBytes);
        auto baseUrl = reqString(*payload, "base_url", kMaxUrlBytes);
        if (!pid || *pid == 0 || !html || !baseUrl)
            return fail(kErrInvalidField, "invalid LoadHtml fields");
        return makeOk(MsgLoadHtml { *pid, std::move(*html), std::move(*baseUrl) });
    }
    if (type == "Reload") {
        auto pid = reqU64(*payload, "page_id");
        if (!pid || *pid == 0)
            return fail(kErrInvalidField, "invalid Reload page_id");
        return makeOk(MsgReload { *pid });
    }
    if (type == "Stop") {
        auto pid = reqU64(*payload, "page_id");
        if (!pid || *pid == 0)
            return fail(kErrInvalidField, "invalid Stop page_id");
        return makeOk(MsgStop { *pid });
    }
    if (type == "GoBack") {
        auto pid = reqU64(*payload, "page_id");
        if (!pid || *pid == 0)
            return fail(kErrInvalidField, "invalid GoBack page_id");
        return makeOk(MsgGoBack { *pid });
    }
    if (type == "GoForward") {
        auto pid = reqU64(*payload, "page_id");
        if (!pid || *pid == 0)
            return fail(kErrInvalidField, "invalid GoForward page_id");
        return makeOk(MsgGoForward { *pid });
    }
    if (type == "Resize") {
        auto pid = reqU64(*payload, "page_id");
        auto w = reqU32(*payload, "width");
        auto h = reqU32(*payload, "height");
        auto scale = reqFiniteFloat(*payload, "scale");
        if (!pid || *pid == 0 || !w || *w == 0 || *w > kMaxViewportDim || !h || *h == 0 || *h > kMaxViewportDim || !scale || *scale <= 0.0f || *scale > 16.0f)
            return fail(kErrInvalidField, "invalid Resize fields");
        return makeOk(MsgResize { *pid, *w, *h, *scale });
    }
    if (type == "PointerMove") {
        auto pid = reqU64(*payload, "page_id");
        auto x = reqFiniteDouble(*payload, "x");
        auto y = reqFiniteDouble(*payload, "y");
        if (!pid || *pid == 0 || !x || !y)
            return fail(kErrInvalidField, "invalid PointerMove fields");
        return makeOk(MsgPointerMove { *pid, *x, *y });
    }
    if (type == "PointerButton") {
        auto pid = reqU64(*payload, "page_id");
        auto x = reqFiniteDouble(*payload, "x");
        auto y = reqFiniteDouble(*payload, "y");
        auto btnStr = reqString(*payload, "button", 32);
        auto pressed = reqBool(*payload, "pressed");
        auto clickCount = reqU8(*payload, "click_count");
        if (!pid || *pid == 0 || !x || !y || !btnStr || !pressed || !clickCount)
            return fail(kErrInvalidField, "invalid PointerButton fields");
        auto btn = parsePointerButton(*btnStr);
        if (!btn)
            return fail(kErrInvalidField, "unknown PointerButtonKind");
        return makeOk(MsgPointerButton { *pid, *x, *y, *btn, *pressed, *clickCount });
    }
    if (type == "Wheel") {
        auto pid = reqU64(*payload, "page_id");
        auto x = reqFiniteDouble(*payload, "x");
        auto y = reqFiniteDouble(*payload, "y");
        auto dx = reqFiniteFloat(*payload, "delta_x");
        auto dy = reqFiniteFloat(*payload, "delta_y");
        if (!pid || *pid == 0 || !x || !y || !dx || !dy)
            return fail(kErrInvalidField, "invalid Wheel fields");
        bool precise = true;
        if (auto p = reqBool(*payload, "precise"))
            precise = *p;
        uint8_t phase = 0;
        if (auto ph = reqU8(*payload, "phase"))
            phase = *ph;
        uint8_t momentumPhase = 0;
        if (auto mph = reqU8(*payload, "momentum_phase"))
            momentumPhase = *mph;
        if (phase > 4 || momentumPhase > 4)
            return fail(kErrInvalidField, "invalid Wheel phase");
        return makeOk(MsgWheel { *pid, *x, *y, *dx, *dy, precise, phase, momentumPhase });
    }
    if (type == "Key") {
        auto pid = reqU64(*payload, "page_id");
        auto key = reqString(*payload, "key", 128);
        auto code = reqString(*payload, "code", 128);
        auto pressed = reqBool(*payload, "pressed");
        auto mods = reqU8(*payload, "modifiers");
        if (!pid || *pid == 0 || !key || !code || !pressed || !mods || ((*mods) & ~kModifierValidMask) != 0)
            return fail(kErrInvalidField, "invalid Key fields");
        return makeOk(MsgKey { *pid, std::move(*key), std::move(*code), *pressed, *mods });
    }
    if (type == "TextInput") {
        auto pid = reqU64(*payload, "page_id");
        auto text = reqString(*payload, "text", 65536);
        if (!pid || *pid == 0 || !text)
            return fail(kErrInvalidField, "invalid TextInput fields");
        return makeOk(MsgTextInput { *pid, std::move(*text) });
    }
    if (type == "CompositionUpdate") {
        auto pid = reqU64(*payload, "page_id");
        auto text = reqString(*payload, "text", 65536);
        if (!pid || *pid == 0 || !text)
            return fail(kErrInvalidField, "invalid CompositionUpdate fields");
        return makeOk(MsgCompositionUpdate { *pid, std::move(*text) });
    }
    if (type == "CompositionCommit") {
        auto pid = reqU64(*payload, "page_id");
        auto text = reqString(*payload, "text", 65536);
        if (!pid || *pid == 0 || !text)
            return fail(kErrInvalidField, "invalid CompositionCommit fields");
        return makeOk(MsgCompositionCommit { *pid, std::move(*text) });
    }
    if (type == "EvalJs") {
        auto pid = reqU64(*payload, "page_id");
        auto rid = reqU64(*payload, "request_id");
        auto script = reqString(*payload, "script", kMaxMessageBytes);
        if (!pid || *pid == 0 || !rid || *rid == 0 || !script || script->empty())
            return fail(kErrInvalidField, "invalid EvalJs fields");
        return makeOk(MsgEvalJs { *pid, *rid, std::move(*script) });
    }
    if (type == "FindInPage") {
        auto pid = reqU64(*payload, "page_id");
        auto query = reqString(*payload, "query", kMaxUrlBytes);
        auto forward = reqBool(*payload, "forward");
        auto caseSensitive = reqBool(*payload, "case_sensitive");
        if (!pid || *pid == 0 || !query || !forward || !caseSensitive)
            return fail(kErrInvalidField, "invalid FindInPage fields");
        return makeOk(MsgFindInPage { *pid, std::move(*query), *forward, *caseSensitive });
    }
    if (type == "SetZoom") {
        auto pid = reqU64(*payload, "page_id");
        auto zoom = reqFiniteFloat(*payload, "zoom");
        if (!pid || *pid == 0 || !zoom || *zoom < 0.1f || *zoom > 10.0f)
            return fail(kErrInvalidField, "invalid SetZoom fields");
        return makeOk(MsgSetZoom { *pid, *zoom });
    }
    if (type == "VsyncTick") {
        auto pid = reqU64(*payload, "page_id");
        auto fps = reqU32(*payload, "nominal_fps");
        if (!pid || *pid == 0 || !fps || *fps == 0 || *fps > 240)
            return fail(kErrInvalidField, "invalid VsyncTick fields");
        return makeOk(MsgVsyncTick { *pid, *fps });
    }
    if (type == "FetchResponseHead") {
        auto rid = reqU64(*payload, "request_id");
        auto status = reqU16(*payload, "status");
        auto finalUrl = reqString(*payload, "final_url", kMaxUrlBytes);
        auto mimeType = reqString(*payload, "mime_type", 512);
        const auto* hdrVal = payload->mapGet("headers");
        if (!rid || *rid == 0 || !status || *status < 100 || *status > 599 || !finalUrl || !mimeType || !hdrVal || !hdrVal->isArray())
            return fail(kErrInvalidField, "invalid FetchResponseHead fields");
        std::vector<std::pair<std::string, std::string>> headers;
        const auto* arr = hdrVal->asArray();
        headers.reserve(arr->size());
        for (const auto& entry : *arr) {
            const auto* pair = entry.asArray();
            if (!pair || pair->size() != 2)
                return fail(kErrInvalidField, "invalid header tuple in FetchResponseHead");
            auto k = (*pair)[0].asString();
            auto v = (*pair)[1].asString();
            if (!k || !v)
                return fail(kErrInvalidField, "header tuple elements must be strings");
            headers.emplace_back(std::string(*k), std::string(*v));
        }
        return makeOk(MsgFetchResponseHead { *rid, *status, std::move(*finalUrl), std::move(headers), std::move(*mimeType) });
    }
    if (type == "FetchResponseChunk") {
        auto rid = reqU64(*payload, "request_id");
        auto* dataVal = payload->mapGet("data");
        if (!rid || *rid == 0 || !dataVal)
            return fail(kErrInvalidField, "invalid FetchResponseChunk fields");
        auto bytes = std::move(*dataVal).takeByteSequence();
        if (!bytes)
            return fail(kErrInvalidField, "invalid FetchResponseChunk data bytes");
        return makeOk(MsgFetchResponseChunk { *rid, std::move(*bytes) });
    }
    if (type == "FetchResponseComplete") {
        auto rid = reqU64(*payload, "request_id");
        if (!rid || *rid == 0)
            return fail(kErrInvalidField, "invalid FetchResponseComplete request_id");
        return makeOk(MsgFetchResponseComplete { *rid });
    }
    if (type == "FetchResponseFailed") {
        auto rid = reqU64(*payload, "request_id");
        auto err = reqString(*payload, "error", 65536);
        if (!rid || *rid == 0 || !err)
            return fail(kErrInvalidField, "invalid FetchResponseFailed fields");
        return makeOk(MsgFetchResponseFailed { *rid, std::move(*err) });
    }
    if (type == "CanvasReadbackReply") {
        auto rid = reqU64(*payload, "request_id");
        auto w = reqU32(*payload, "width");
        auto h = reqU32(*payload, "height");
        auto* rgbaVal = payload->mapGet("rgba");
        if (!rid || *rid == 0 || !w || !h || !rgbaVal)
            return fail(kErrInvalidField, "invalid CanvasReadbackReply fields");
        auto rgba = std::move(*rgbaVal).takeByteSequence();
        if (!rgba)
            return fail(kErrInvalidField, "invalid CanvasReadbackReply rgba bytes");
        return makeOk(MsgCanvasReadbackReply { *rid, *w, *h, std::move(*rgba) });
    }
    if (type == "Canvas2DReadbackReply") {
        auto pid = reqU64(*payload, "page_id");
        auto rid = reqU64(*payload, "request_id");
        auto ok = reqBool(*payload, "ok");
        auto w = reqU32(*payload, "width");
        auto h = reqU32(*payload, "height");
        auto* pixelsVal = payload->mapGet("pixels");
        auto err = reqString(*payload, "error", kMaxErrorBytes);
        if (!pid || *pid == 0 || !rid || *rid == 0 || !ok || !w || !h || !pixelsVal || !err)
            return fail(kErrInvalidField, "invalid Canvas2DReadbackReply fields");
        auto pixels = std::move(*pixelsVal).takeByteSequence();
        if (!pixels)
            return fail(kErrInvalidField, "invalid Canvas2DReadbackReply pixels bytes");
        return makeOk(MsgCanvas2DReadbackReply { *pid, *rid, *ok, *w, *h, std::move(*pixels), std::move(*err) });
    }
    if (type == "MediaCapabilities") {
        auto h264 = reqBool(*payload, "h264_hw");
        auto h265 = reqBool(*payload, "h265_hw");
        auto av1 = reqBool(*payload, "av1");
        auto aac = reqBool(*payload, "aac");
        if (!h264 || !h265 || !av1 || !aac)
            return fail(kErrInvalidField, "invalid MediaCapabilities fields");
        return makeOk(MsgMediaCapabilities { *h264, *h265, *av1, *aac });
    }
    if (type == "MediaAppendAck") {
        auto pid = reqU64(*payload, "player_id");
        auto tid = reqU32(*payload, "track_id");
        auto rid = reqU64(*payload, "request_id");
        auto ok = reqBool(*payload, "ok");
        auto quota = reqBool(*payload, "quota_exceeded");
        auto init = reqBool(*payload, "initialized");
        auto hasV = reqBool(*payload, "has_video");
        auto hasA = reqBool(*payload, "has_audio");
        auto w = reqU32(*payload, "width");
        auto h = reqU32(*payload, "height");
        auto dur = reqFiniteDouble(*payload, "duration_s");
        auto rs = reqU8(*payload, "ready_state");
        auto err = reqString(*payload, "error_message", 65536);
        const auto* bufVal = payload->mapGet("buffered");
        if (!pid || *pid == 0 || !tid || !rid || *rid == 0 || !ok || !quota || !init || !hasV || !hasA || !w || !h || !dur || !rs || !err || !bufVal || !bufVal->isArray())
            return fail(kErrInvalidField, "invalid MediaAppendAck fields");
        std::vector<std::pair<double, double>> buffered;
        const auto* bufArr = bufVal->asArray();
        buffered.reserve(bufArr->size());
        for (const auto& pairVal : *bufArr) {
            const auto* pairArr = pairVal.asArray();
            if (!pairArr || pairArr->size() != 2)
                return fail(kErrInvalidField, "invalid MediaAppendAck buffered pair");
            auto s = (*pairArr)[0].asDouble();
            auto e = (*pairArr)[1].asDouble();
            if (!s || !e || !std::isfinite(*s) || !std::isfinite(*e))
                return fail(kErrInvalidField, "invalid MediaAppendAck buffered floats");
            buffered.emplace_back(*s, *e);
        }
        return makeOk(MsgMediaAppendAck { *pid, *tid, *rid, *ok, *quota, *init, *hasV, *hasA, *w, *h, *dur, *rs, std::move(buffered), std::move(*err) });
    }
    if (type == "MediaStateUpdate") {
        auto pid = reqU64(*payload, "player_id");
        auto cur = reqFiniteDouble(*payload, "current_time_s");
        auto dur = reqFiniteDouble(*payload, "duration_s");
        auto w = reqU32(*payload, "width");
        auto h = reqU32(*payload, "height");
        auto rs = reqU8(*payload, "ready_state");
        auto paused = reqBool(*payload, "paused");
        auto ended = reqBool(*payload, "ended");
        auto hasV = reqBool(*payload, "has_video");
        auto hasA = reqBool(*payload, "has_audio");
        auto seek = reqU64(*payload, "completed_seek_id");
        auto seq = reqU64(*payload, "frame_sequence");
        auto imgId = reqU64(*payload, "video_image_id");
        auto err = reqString(*payload, "error_message", 65536);
        const auto* bufVal = payload->mapGet("buffered");
        if (!pid || *pid == 0 || !cur || !dur || !w || !h || !rs || !paused || !ended || !hasV || !hasA || !seek || !seq || !imgId || !err || !bufVal || !bufVal->isArray())
            return fail(kErrInvalidField, "invalid MediaStateUpdate fields");
        if (*seek && err->empty() && *hasV && (!*seq || !*imgId || !*w || !*h))
            return fail(kErrInvalidField, "video seek completed without a frame");
        std::vector<std::pair<double, double>> buffered;
        const auto* bufArr = bufVal->asArray();
        buffered.reserve(bufArr->size());
        for (const auto& pairVal : *bufArr) {
            const auto* pairArr = pairVal.asArray();
            if (!pairArr || pairArr->size() != 2)
                return fail(kErrInvalidField, "invalid MediaStateUpdate buffered pair");
            auto s = (*pairArr)[0].asDouble();
            auto e = (*pairArr)[1].asDouble();
            if (!s || !e || !std::isfinite(*s) || !std::isfinite(*e))
                return fail(kErrInvalidField, "invalid MediaStateUpdate buffered floats");
            buffered.emplace_back(*s, *e);
        }
        return makeOk(MsgMediaStateUpdate { *pid, *cur, *dur, *w, *h, *rs, *paused, *ended, *hasV, *hasA, *seek, *seq, *imgId, std::move(buffered), std::move(*err) });
    }
    if (type == "Phase2") {
        auto* inner = payload->mapGet("payload");
        if (!inner || !inner->isMap())
            return fail(kErrInvalidField, "Phase2 message missing payload map");
        auto innerType = reqString(*inner, "type", 64);
        if (!innerType)
            return fail(kErrInvalidField, "Phase2 payload missing type");

        MsgPhase2 msg;
        msg.payloadType = *innerType;

        if (*innerType == "SwReply") {
            auto kind = reqString(*inner, "kind", 64);
            auto rid = reqU64(*inner, "request_id");
            auto pid = reqU64(*inner, "page_id");
            if (!kind || !rid || *rid == 0 || !pid || *pid == 0)
                return fail(kErrInvalidField, "invalid Phase2 SwReply header");
            MsgPhase2SwReply sw;
            sw.kind = *kind;
            sw.requestId = *rid;
            sw.pageId = *pid;
            if (*kind == "Registered" || *kind == "LookupResult") {
                const auto* regVal = inner->mapGet("registration");
                if (regVal && regVal->isMap()) {
                    if (auto regId = reqU64(*regVal, "registration_id"))
                        sw.registrationId = *regId;
                    if (auto scope = reqString(*regVal, "scope", 4096))
                        sw.scope = std::move(*scope);
                    if (auto script = reqString(*regVal, "script_url", 4096))
                        sw.scriptUrl = std::move(*script);
                    if (auto st = reqString(*regVal, "state", 64))
                        sw.state = std::move(*st);
                }
            } else if (*kind == "Unregistered") {
                if (auto rem = reqBool(*inner, "removed"))
                    sw.removed = *rem;
            } else if (*kind == "MessageQueued") {
                if (auto regId = reqU64(*inner, "registration_id"))
                    sw.registrationId = *regId;
            } else if (*kind == "FetchResult") {
                auto fid = reqU64(*inner, "fetch_id");
                auto* dispVal = inner->mapGet("disposition");
                if (!fid || *fid == 0 || !dispVal || !dispVal->isMap())
                    return fail(kErrInvalidField, "invalid Phase2 SwReply FetchResult");
                sw.fetchId = *fid;
                auto disp = reqString(*dispVal, "disposition", 64);
                if (!disp)
                    return fail(kErrInvalidField, "invalid SwFetchDisposition");
                if (*disp == "HandledByWorker") {
                    sw.handledByWorker = true;
                    auto status = reqU16(*dispVal, "status");
                    const auto* hdrVal = dispVal->mapGet("headers");
                    auto* bodyVal = dispVal->mapGet("body");
                    if (!status || !hdrVal || !hdrVal->isArray() || !bodyVal)
                        return fail(kErrInvalidField, "invalid HandledByWorker fields");
                    sw.status = *status;
                    for (const auto& entry : *hdrVal->asArray()) {
                        const auto* pair = entry.asArray();
                        if (!pair || pair->size() != 2)
                            return fail(kErrInvalidField, "invalid SwReply header tuple");
                        auto k = (*pair)[0].asString();
                        auto v = (*pair)[1].asString();
                        if (!k || !v)
                            return fail(kErrInvalidField, "SwReply header must be string");
                        sw.headers.emplace_back(std::string(*k), std::string(*v));
                    }
                    auto bytes = std::move(*bodyVal).takeByteSequence();
                    if (!bytes)
                        return fail(kErrInvalidField, "invalid HandledByWorker body");
                    sw.body = std::move(*bytes);
                } else if (*disp == "FallbackToZenwaveNetwork") {
                    sw.handledByWorker = false;
                } else {
                    return fail(kErrInvalidField, "unknown SwFetchDisposition");
                }
            } else if (*kind == "Error") {
                if (auto err = reqString(*inner, "message", 65536))
                    sw.errorMessage = std::move(*err);
            }
            msg.body = std::move(sw);
            return makeOk(std::move(msg));
        }

        if (*innerType == "Gpu3dReply") {
            auto kind = reqString(*inner, "kind", 64);
            auto rid = reqU64(*inner, "request_id");
            auto pid = reqU64(*inner, "page_id");
            auto cid = reqU64(*inner, "context_id");
            if (!kind || !rid || *rid == 0 || !pid || *pid == 0 || !cid || *cid == 0)
                return fail(kErrInvalidField, "invalid Phase2 Gpu3dReply header");
            MsgPhase2Gpu3dReply gpu;
            gpu.kind = *kind;
            gpu.requestId = *rid;
            gpu.pageId = *pid;
            gpu.contextId = *cid;
            if (auto w = reqU32(*inner, "width"))
                gpu.width = *w;
            if (auto h = reqU32(*inner, "height"))
                gpu.height = *h;
            if (auto gen = reqU64(*inner, "frame_generation"))
                gpu.generation = *gen;
            if (auto imgId = reqU64(*inner, "target_image_id"))
                gpu.targetImageId = *imgId;
            if (auto exec = reqU32(*inner, "executed_commands"))
                gpu.executedCommands = *exec;
            if (auto err = reqString(*inner, "message", 65536))
                gpu.errorMessage = std::move(*err);
            msg.body = std::move(gpu);
            return makeOk(std::move(msg));
        }

        if (*innerType == "RtcEvent") {
            auto kind = reqString(*inner, "kind", 64);
            auto pid = reqU64(*inner, "page_id");
            auto peerId = reqU64(*inner, "peer_id");
            if (!kind || !pid || *pid == 0 || !peerId || *peerId == 0)
                return fail(kErrInvalidField, "invalid Phase2 RtcEvent header");
            MsgPhase2RtcEvent rtc;
            rtc.kind = *kind;
            rtc.pageId = *pid;
            rtc.peerId = *peerId;
            if (auto rid = reqU64(*inner, "request_id"))
                rtc.requestId = *rid;
            if (auto cid = reqU16(*inner, "channel_id"))
                rtc.channelId = *cid;
            if (auto label = reqString(*inner, "label", 1024))
                rtc.label = std::move(*label);
            if (auto st = reqString(*inner, "state", 64))
                rtc.state = std::move(*st);
            else if (auto sigSt = reqString(*inner, "signaling_state", 64))
                rtc.state = std::move(*sigSt);
            if (auto cand = reqString(*inner, "candidate", 4096))
                rtc.candidate = std::move(*cand);
            if (auto mid = reqString(*inner, "sdp_mid", 512))
                rtc.sdpMid = std::move(*mid);
            if (auto mline = reqU16(*inner, "sdp_mline_index"))
                rtc.sdpMLineIndex = *mline;
            if (auto err = reqString(*inner, "message", 65536))
                rtc.errorMessage = std::move(*err);
            if (rtc.kind == "DataChannelMessage") {
                auto* dcPayload = inner->mapGet("payload");
                if (!dcPayload || !dcPayload->isMap())
                    return fail(kErrInvalidField, "missing DataChannelMessage payload");
                auto encKind = reqString(*dcPayload, "encoding", 32);
                auto* dataVal = dcPayload->mapGet("data");
                if (!encKind || !dataVal)
                    return fail(kErrInvalidField, "invalid DataChannelMessage fields");
                if (*encKind == "Binary") {
                    auto bytes = std::move(*dataVal).takeByteSequence();
                    if (!bytes || bytes->size() > kMaxRtcDataChannelMessageBytes)
                        return fail(kErrInvalidField, "invalid DataChannelMessage binary data");
                    rtc.isBinary = true;
                    rtc.data = std::move(*bytes);
                } else if (*encKind == "Text") {
                    auto text = dataVal->asString();
                    if (!text || text->size() > kMaxRtcDataChannelMessageBytes)
                        return fail(kErrInvalidField, "invalid DataChannelMessage text data");
                    rtc.isBinary = false;
                    rtc.data.assign(text->begin(), text->end());
                } else
                    return fail(kErrInvalidField, "invalid DataChannelMessage encoding");
            }
            msg.body = std::move(rtc);
            return makeOk(std::move(msg));
        }

        if (*innerType == "IdbReply" || *innerType == "LocalStorageReply") {
            return makeOk(std::move(msg));
        }

        return fail(kErrUnknownType, "unknown Phase2HostToEngine payload type: " + *innerType);
    }
    if (type == "ReleaseLease") {
        auto lid = reqU64(*payload, "lease_id");
        if (!lid || *lid == 0)
            return fail(kErrInvalidField, "invalid ReleaseLease lease_id");
        return makeOk(MsgReleaseLease { *lid });
    }
    if (type == "WsOpened") {
        auto wsId = reqU64(*payload, "ws_id");
        auto protocol = reqString(*payload, "protocol", 1024);
        auto extensions = reqString(*payload, "extensions", 1024);
        if (!wsId || *wsId == 0 || !protocol || !extensions)
            return fail(kErrInvalidField, "invalid WsOpened fields");
        return makeOk(MsgWsOpened { *wsId, std::move(*protocol), std::move(*extensions) });
    }
    if (type == "WsMessage") {
        auto wsId = reqU64(*payload, "ws_id");
        auto binary = reqBool(*payload, "binary");
        auto* dataVal = payload->mapGet("data");
        if (!wsId || *wsId == 0 || !binary || !dataVal)
            return fail(kErrInvalidField, "invalid WsMessage fields");
        auto data = std::move(*dataVal).takeByteSequence();
        if (!data || data->size() > 4u * 1024u * 1024u)
            return fail(kErrInvalidField, "invalid WsMessage data");
        return makeOk(MsgWsMessage { *wsId, *binary, std::move(*data) });
    }
    if (type == "WsError") {
        auto wsId = reqU64(*payload, "ws_id");
        auto message = reqString(*payload, "message", 65536);
        if (!wsId || *wsId == 0 || !message)
            return fail(kErrInvalidField, "invalid WsError fields");
        return makeOk(MsgWsError { *wsId, std::move(*message) });
    }
    if (type == "WsClosed") {
        auto wsId = reqU64(*payload, "ws_id");
        auto clean = reqBool(*payload, "clean");
        auto code = reqU16(*payload, "code");
        auto reason = reqString(*payload, "reason", 1024);
        if (!wsId || *wsId == 0 || !clean || !code || !reason)
            return fail(kErrInvalidField, "invalid WsClosed fields");
        return makeOk(MsgWsClosed { *wsId, *clean, *code, std::move(*reason) });
    }
    if (type == "ClosePage") {
        auto pid = reqU64(*payload, "page_id");
        if (!pid || *pid == 0)
            return fail(kErrInvalidField, "invalid ClosePage page_id");
        return makeOk(MsgClosePage { *pid });
    }
    if (type == "Shutdown")
        return makeOk(MsgShutdown {});

    return fail(kErrUnknownType, "unknown HostToEngine message type: " + std::string(type));
}

namespace {

static_assert(std::endian::native == std::endian::little, "Monel packed DrawOp encoder assumes little-endian host");

void appendLE32(std::vector<uint8_t>& out, uint32_t v)
{
    const size_t pos = out.size();
    out.resize(pos + 4);
    std::memcpy(out.data() + pos, &v, 4);
}

void appendLE64(std::vector<uint8_t>& out, uint64_t v)
{
    const size_t pos = out.size();
    out.resize(pos + 8);
    std::memcpy(out.data() + pos, &v, 8);
}

void appendF32(std::vector<uint8_t>& out, float v)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    appendLE32(out, bits);
}

void appendF64(std::vector<uint8_t>& out, double v)
{
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    appendLE64(out, bits);
}

uint8_t encodePackedColorSpace(ColorSpace space)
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

uint8_t encodePackedCompositeOperator(CompositeOperator op)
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

uint8_t encodePackedBlendMode(BlendMode mode)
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

uint8_t encodePackedFillRule(FillRule rule)
{
    return rule == FillRule::EvenOdd ? 1 : 0;
}

uint8_t encodePackedStrokeCap(StrokeCap cap)
{
    switch (cap) {
    case StrokeCap::Butt: return 0;
    case StrokeCap::Round: return 1;
    case StrokeCap::Square: return 2;
    }
    return 0;
}

uint8_t encodePackedStrokeJoin(StrokeJoin join)
{
    switch (join) {
    case StrokeJoin::Miter: return 0;
    case StrokeJoin::Round: return 1;
    case StrokeJoin::Bevel: return 2;
    }
    return 0;
}

uint8_t encodePackedImageSampling(ImageSampling sampling)
{
    switch (sampling) {
    case ImageSampling::Nearest: return 0;
    case ImageSampling::Linear: return 1;
    case ImageSampling::Cubic: return 2;
    }
    return 1;
}

uint8_t encodePackedVideoPlaneFormat(VideoPlaneFormat format)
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

uint8_t encodePackedGradientSpread(GradientSpread spread)
{
    switch (spread) {
    case GradientSpread::Pad: return 0;
    case GradientSpread::Reflect: return 1;
    case GradientSpread::Repeat: return 2;
    }
    return 0;
}

void appendPackedRect(std::vector<uint8_t>& out, const RectF64& r)
{
    appendF64(out, r.x);
    appendF64(out, r.y);
    appendF64(out, r.width);
    appendF64(out, r.height);
}

void appendPackedRadii(std::vector<uint8_t>& out, const CornerRadii& r)
{
    appendF64(out, r.topLeft);
    appendF64(out, r.topRight);
    appendF64(out, r.bottomRight);
    appendF64(out, r.bottomLeft);
}

void appendPackedColor(std::vector<uint8_t>& out, const ColorF32& c)
{
    appendF32(out, c.r);
    appendF32(out, c.g);
    appendF32(out, c.b);
    appendF32(out, c.a);
    out.push_back(encodePackedColorSpace(c.space));
}

void appendPackedPathElements(std::vector<uint8_t>& out, const std::vector<PathElement>& elements)
{
    appendLE32(out, static_cast<uint32_t>(elements.size()));
    for (const auto& el : elements) {
        std::visit([&](const auto& e) {
            using E = std::decay_t<decltype(e)>;
            if constexpr (std::is_same_v<E, PathMoveTo>) {
                out.push_back(0);
                appendF64(out, e.x);
                appendF64(out, e.y);
            } else if constexpr (std::is_same_v<E, PathLineTo>) {
                out.push_back(1);
                appendF64(out, e.x);
                appendF64(out, e.y);
            } else if constexpr (std::is_same_v<E, PathQuadTo>) {
                out.push_back(2);
                appendF64(out, e.cx);
                appendF64(out, e.cy);
                appendF64(out, e.x);
                appendF64(out, e.y);
            } else if constexpr (std::is_same_v<E, PathCubicTo>) {
                out.push_back(3);
                appendF64(out, e.c1x);
                appendF64(out, e.c1y);
                appendF64(out, e.c2x);
                appendF64(out, e.c2y);
                appendF64(out, e.x);
                appendF64(out, e.y);
            } else if constexpr (std::is_same_v<E, PathClose>) {
                out.push_back(4);
            }
        }, el);
    }
}

void appendPackedGradientStops(std::vector<uint8_t>& out, const std::vector<GradientStop>& stops)
{
    appendLE32(out, static_cast<uint32_t>(stops.size()));
    for (const auto& s : stops) {
        appendF32(out, s.offset);
        appendPackedColor(out, s.color);
    }
}

} // namespace

std::vector<uint8_t> encodePackedDrawOps(const std::vector<DrawOp>& ops)
{
    std::vector<uint8_t> out;
    out.reserve(4 + ops.size() * 24);
    appendLE32(out, static_cast<uint32_t>(ops.size()));

    for (const auto& op : ops) {
        std::visit([&](const auto& cmd) {
            using T = std::decay_t<decltype(cmd)>;
            if constexpr (std::is_same_v<T, OpSave>) {
                out.push_back(0);
            } else if constexpr (std::is_same_v<T, OpRestore>) {
                out.push_back(1);
            } else if constexpr (std::is_same_v<T, OpConcatTransform>) {
                out.push_back(2);
                appendF64(out, cmd.transform.a);
                appendF64(out, cmd.transform.b);
                appendF64(out, cmd.transform.c);
                appendF64(out, cmd.transform.d);
                appendF64(out, cmd.transform.e);
                appendF64(out, cmd.transform.f);
            } else if constexpr (std::is_same_v<T, OpClipRect>) {
                out.push_back(3);
                appendPackedRect(out, cmd.rect);
            } else if constexpr (std::is_same_v<T, OpClipRoundedRect>) {
                out.push_back(4);
                appendPackedRect(out, cmd.rect);
                appendPackedRadii(out, cmd.radii);
            } else if constexpr (std::is_same_v<T, OpClipPath>) {
                out.push_back(5);
                out.push_back(encodePackedFillRule(cmd.fillRule));
                appendPackedPathElements(out, cmd.elements);
            } else if constexpr (std::is_same_v<T, OpSetFillColor>) {
                out.push_back(6);
                appendPackedColor(out, cmd.color);
            } else if constexpr (std::is_same_v<T, OpSetStrokeColor>) {
                out.push_back(7);
                appendPackedColor(out, cmd.color);
            } else if constexpr (std::is_same_v<T, OpSetStrokeStyle>) {
                out.push_back(8);
                appendF32(out, static_cast<float>(cmd.style.width));
                out.push_back(encodePackedStrokeCap(cmd.style.cap));
                out.push_back(encodePackedStrokeJoin(cmd.style.join));
                appendF32(out, static_cast<float>(cmd.style.miterLimit));
                appendF32(out, static_cast<float>(cmd.style.dashOffset));
                appendLE32(out, static_cast<uint32_t>(cmd.style.dashPattern.size()));
                for (double d : cmd.style.dashPattern)
                    appendF32(out, static_cast<float>(d));
            } else if constexpr (std::is_same_v<T, OpSetAlpha>) {
                out.push_back(9);
                appendF32(out, cmd.alpha);
            } else if constexpr (std::is_same_v<T, OpSetCompositeMode>) {
                out.push_back(10);
                out.push_back(encodePackedCompositeOperator(cmd.op));
                out.push_back(encodePackedBlendMode(cmd.blendMode));
            } else if constexpr (std::is_same_v<T, OpSetDropShadow>) {
                out.push_back(11);
                appendF64(out, cmd.offsetX);
                appendF64(out, cmd.offsetY);
                appendF64(out, cmd.blurRadius);
                appendPackedColor(out, cmd.color);
                appendF32(out, cmd.opacity);
            } else if constexpr (std::is_same_v<T, OpClearDropShadow>) {
                out.push_back(12);
            } else if constexpr (std::is_same_v<T, OpBeginTransparencyLayer>) {
                out.push_back(13);
                appendF32(out, cmd.opacity);
                out.push_back(encodePackedCompositeOperator(cmd.compositeOperator));
                out.push_back(encodePackedBlendMode(cmd.blendMode));
                if (cmd.blurSigma) {
                    out.push_back(1);
                    appendF32(out, *cmd.blurSigma);
                } else {
                    out.push_back(0);
                }
            } else if constexpr (std::is_same_v<T, OpEndTransparencyLayer>) {
                out.push_back(14);
            } else if constexpr (std::is_same_v<T, OpFillRect>) {
                out.push_back(15);
                appendPackedRect(out, cmd.rect);
            } else if constexpr (std::is_same_v<T, OpFillRoundedRect>) {
                out.push_back(16);
                appendPackedRect(out, cmd.rect);
                appendPackedRadii(out, cmd.radii);
            } else if constexpr (std::is_same_v<T, OpFillPath>) {
                out.push_back(17);
                out.push_back(encodePackedFillRule(cmd.fillRule));
                appendPackedPathElements(out, cmd.elements);
            } else if constexpr (std::is_same_v<T, OpStrokePath>) {
                out.push_back(18);
                appendPackedPathElements(out, cmd.elements);
            } else if constexpr (std::is_same_v<T, OpDrawGlyphs>) {
                out.push_back(19);
                appendLE64(out, cmd.fontId);
                appendF32(out, cmd.fontSize);
                appendF32(out, cmd.syntheticObliqueSkew);
                appendF32(out, cmd.syntheticBoldPx);
                appendLE32(out, static_cast<uint32_t>(cmd.glyphs.size()));
                for (const auto& g : cmd.glyphs) {
                    appendLE32(out, g.glyphId);
                    appendF32(out, g.x);
                    appendF32(out, g.y);
                }
                appendLE32(out, static_cast<uint32_t>(cmd.variations.size()));
                for (const auto& v : cmd.variations) {
                    appendLE32(out, v.tag);
                    appendF32(out, v.value);
                }
            } else if constexpr (std::is_same_v<T, OpDrawImage>) {
                out.push_back(20);
                appendLE64(out, cmd.imageId);
                appendPackedRect(out, cmd.srcRect);
                appendPackedRect(out, cmd.dstRect);
                out.push_back(encodePackedImageSampling(cmd.sampling));
                appendF32(out, cmd.opacity);
            } else if constexpr (std::is_same_v<T, OpDrawVideoPlane>) {
                out.push_back(21);
                appendLE64(out, cmd.leaseId);
                appendLE32(out, cmd.width);
                appendLE32(out, cmd.height);
                out.push_back(encodePackedVideoPlaneFormat(cmd.format));
                appendPackedRect(out, cmd.srcRect);
                appendPackedRect(out, cmd.dstRect);
                appendF32(out, cmd.opacity);
            } else if constexpr (std::is_same_v<T, OpFillLinearGradient>) {
                out.push_back(22);
                appendPackedRect(out, cmd.rect);
                appendF64(out, cmd.startX);
                appendF64(out, cmd.startY);
                appendF64(out, cmd.endX);
                appendF64(out, cmd.endY);
                out.push_back(encodePackedGradientSpread(cmd.spread));
                appendPackedGradientStops(out, cmd.stops);
            } else if constexpr (std::is_same_v<T, OpFillRadialGradient>) {
                out.push_back(23);
                appendPackedRect(out, cmd.rect);
                appendF64(out, cmd.startX);
                appendF64(out, cmd.startY);
                appendF32(out, cmd.startRadius);
                appendF64(out, cmd.endX);
                appendF64(out, cmd.endY);
                appendF32(out, cmd.endRadius);
                appendF32(out, cmd.aspectRatio);
                out.push_back(encodePackedGradientSpread(cmd.spread));
                appendPackedGradientStops(out, cmd.stops);
            }
        }, op);
    }

    return out;
}

IpcWriter::IpcWriter(int outFd)
    : m_outFd(outFd)
{
    m_writerThread = std::thread([this]() {
        writerThreadMain();
    });
}

IpcWriter::~IpcWriter()
{
    {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        m_stopping = true;
    }
    m_queueCv.notify_all();
    m_flushCv.notify_all();
    if (m_writerThread.joinable())
        m_writerThread.join();
}

void IpcWriter::flush()
{
    std::unique_lock<std::mutex> lock(m_queueMutex);
    m_flushCv.wait(lock, [this]() {
        return m_broken || (m_queue.empty() && !m_writing);
    });
}

void IpcWriter::updateQueuedBytes(size_t removed, size_t added)
{
    // The queue mutex protects the transition, including in-place replacements.
    const size_t previous = m_queuedBytes;
    m_queuedBytes = previous - removed + added;
    if (previous >= kResumeQueuedBytes && m_queuedBytes < kResumeQueuedBytes)
        m_flushCv.notify_all();
}

bool IpcWriter::enqueuePayload(QueuedPayload&& item)
{
    bool wakeWriter;
    const size_t itemBytes = item.payloadBytes.size() + item.rawTail.size;
    {
        std::unique_lock<std::mutex> lock(m_queueMutex);
        // Apply bounded memory backpressure so bursts of large image frames
        // cannot grow Process 2 RSS without limit and trigger OS OOM/Jetsam kills.
        if (m_queuedBytes >= kMaxQueuedBytes && std::this_thread::get_id() != m_writerThread.get_id()) {
            m_flushCv.wait(lock, [this]() {
                return m_stopping || m_broken || m_queuedBytes < kResumeQueuedBytes;
            });
        }
        if (m_stopping || m_broken)
            return false;
        if (item.replaceImageId != 0) {
            // Coalesce unsent canvas RegisterImage updates in-place so FIFO
            // ordering ahead of subsequent CommitFramePacked messages is preserved.
            for (auto& queued : m_queue) {
                if (queued.replaceImageId == item.replaceImageId) {
                    const size_t prevBytes = queued.payloadBytes.size() + queued.rawTail.size;
                    queued = std::move(item);
                    updateQueuedBytes(prevBytes, itemBytes);
                    return true;
                }
            }
        }
        // A busy writer checks the queue before sleeping. A nonempty queue
        // already has a wakeup, even if this commit replaces its last item.
        wakeWriter = m_queue.empty() && !m_writing;
        size_t removedBytes = 0;
        if (item.isCommitFrame && item.commitPageId != 0) {
            // Coalesce stale unsent frames for the same page while preserving
            // strict FIFO order for all preceding resource/control messages.
            m_queue.erase(
                std::remove_if(m_queue.begin(), m_queue.end(), [&](const QueuedPayload& queued) {
                    if (queued.isCommitFrame && queued.commitPageId == item.commitPageId) {
                        removedBytes += queued.payloadBytes.size() + queued.rawTail.size;
                        return true;
                    }
                    return false;
                }),
                m_queue.end());
        }
        m_queue.push_back(std::move(item));
        updateQueuedBytes(removedBytes, itemBytes);
    }
    if (wakeWriter)
        m_queueCv.notify_one();
    return true;
}

void IpcWriter::writerThreadMain()
{
    for (;;) {
        QueuedPayload item;
        {
            std::unique_lock<std::mutex> lock(m_queueMutex);
            m_queueCv.wait(lock, [this]() {
                return m_stopping || !m_queue.empty();
            });
            if (m_queue.empty()) {
                m_flushCv.notify_all();
                return;
            }
            item = std::move(m_queue.front());
            m_queue.pop_front();
            const size_t poppedBytes = item.payloadBytes.size() + item.rawTail.size;
            updateQueuedBytes(poppedBytes, 0);
            m_writing = true;
        }

        // Build only the small (~32-byte) envelope header and scatter-write
        // [len4, envHeader, payloadBytes, optional rawTail] via POSIX writev()
        // with zero second copy of large frames or image pixel buffers.
        MsgPack::Encoder env(40);
        env.writeMapHeader(3);
        env.writeFieldUint("version", kProtocolVersion);
        env.writeFieldUint("seq", m_nextSeq++);
        env.writeKey("payload");

        std::span<const uint8_t> segments[3] = {
            env.bytes(),
            item.payloadBytes,
            item.rawTail.span(),
        };
        const size_t segCount = item.rawTail.empty() ? 2u : 3u;

        std::string err;
        const bool ok = MsgPack::writeFramedMessageV(
            m_outFd,
            std::span<const std::span<const uint8_t>>(segments, segCount),
            err);

        {
            std::lock_guard<std::mutex> lock(m_queueMutex);
            m_writing = false;
            if (!ok) {
                m_broken = true;
                m_queue.clear();
                m_queuedBytes = 0;
                m_flushCv.notify_all();
                return;
            }
            if (m_queue.empty())
                m_flushCv.notify_all();
        }
    }
}

template<typename PayloadWriter>
bool IpcWriter::writeEnvelope(PayloadWriter&& writePayload, bool isCommitFrame, uint64_t commitPageId, size_t reserveHint)
{
    MsgPack::Encoder payloadEnc(reserveHint);
    writePayload(payloadEnc);
    QueuedPayload item;
    item.payloadBytes = payloadEnc.takeBytes();
    if (item.payloadBytes.empty() || item.payloadBytes.size() + 64u > kMaxMessageBytes)
        return false;
    item.isCommitFrame = isCommitFrame;
    item.commitPageId = commitPageId;
    return enqueuePayload(std::move(item));
}

bool IpcWriter::sendReady(std::string_view engineName)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "Ready");
        enc.writeFieldUint("protocol_version", kProtocolVersion);
        enc.writeFieldString("engine_name", engineName);
    });
}

bool IpcWriter::sendNavigationStarted(uint64_t pageId, std::string_view url)
{
    const auto safeUrl = truncateUtf8(url, kMaxUrlBytes);
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "NavigationStarted");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldString("url", safeUrl);
    }, false, 0, safeUrl.size() + 96u);
}

bool IpcWriter::sendNavigationCommitted(uint64_t pageId, std::string_view url, bool canGoBack, bool canGoForward, bool sameDocument)
{
    const auto safeUrl = truncateUtf8(url, kMaxUrlBytes);
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(6);
        enc.writeFieldString("type", "NavigationCommitted");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldString("url", safeUrl);
        enc.writeFieldBool("can_go_back", canGoBack);
        enc.writeFieldBool("can_go_forward", canGoForward);
        enc.writeFieldBool("same_document", sameDocument);
    }, false, 0, safeUrl.size() + 128u);
}

bool IpcWriter::sendLoadProgress(uint64_t pageId, float progress)
{
    float clamped = std::isfinite(progress) ? std::clamp(progress, 0.0f, 1.0f) : 0.0f;
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "LoadProgress");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldFloat32("progress", clamped);
    });
}

bool IpcWriter::sendSetVsyncActive(uint64_t pageId, bool active)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "SetVsyncActive");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldBool("active", active);
    });
}

bool IpcWriter::sendTitleChanged(uint64_t pageId, std::string_view title)
{
    const auto safeTitle = truncateUtf8(title, kMaxTitleBytes);
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "TitleChanged");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldString("title", safeTitle);
    }, false, 0, safeTitle.size() + 96u);
}

bool IpcWriter::sendFaviconChanged(uint64_t pageId, std::span<const uint8_t> rgba)
{
    if (pageId == 0 || rgba.size() != static_cast<size_t>(kFaviconSide) * kFaviconSide * 4u)
        return false;
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "FaviconChanged");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldBinary("rgba", rgba);
    });
}

bool IpcWriter::sendNavigationFinished(uint64_t pageId, std::string_view url)
{
    const auto safeUrl = truncateUtf8(url, kMaxUrlBytes);
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "NavigationFinished");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldString("url", safeUrl);
    }, false, 0, safeUrl.size() + 96u);
}

bool IpcWriter::sendNavigationFailed(uint64_t pageId, std::string_view url, std::string_view error)
{
    const auto safeUrl = truncateUtf8(url, kMaxUrlBytes);
    const auto safeError = truncateUtf8(error, kMaxErrorBytes);
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(4);
        enc.writeFieldString("type", "NavigationFailed");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldString("url", safeUrl);
        enc.writeFieldString("error", safeError);
    }, false, 0, safeUrl.size() + safeError.size() + 128u);
}

bool IpcWriter::sendCursorChanged(uint64_t pageId, CursorKind cursor)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "CursorChanged");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldString("cursor", cursorKindName(cursor));
    });
}

bool IpcWriter::sendDownloadRequested(uint64_t pageId, std::string_view url, std::string_view suggestedFilename, std::string_view mimeType)
{
    const auto safeUrl = truncateUtf8(url, kMaxUrlBytes);
    if (safeUrl.empty())
        return false;
    const auto safeFilename = truncateUtf8(suggestedFilename, kMaxSuggestedFilenameBytes);
    const auto safeMime = truncateUtf8(mimeType, kMaxMimeTypeBytes);
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(5);
        enc.writeFieldString("type", "DownloadRequested");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldString("url", safeUrl);
        enc.writeFieldString("suggested_filename", safeFilename);
        enc.writeFieldString("mime_type", safeMime);
    }, false, 0, safeUrl.size() + safeFilename.size() + safeMime.size() + 128u);
}

bool IpcWriter::sendFetchRequest(
    uint64_t requestId,
    uint64_t pageId,
    std::string_view method,
    std::string_view url,
    const std::vector<std::pair<std::string, std::string>>& headers,
    std::span<const uint8_t> body)
{
    if (requestId == 0 || pageId == 0
        || method.empty() || method.size() > kMaxMethodBytes
        || url.empty() || url.size() > kMaxUrlBytes
        || headers.size() > kMaxHeaders
        || body.size() > kMaxMessageBytes)
        return false;

    size_t reserveBytes = 256u + method.size() + url.size() + body.size();
    for (const auto& [k, v] : headers) {
        if (k.empty() || k.size() > kMaxHeaderNameBytes || v.size() > kMaxHeaderValueBytes)
            return false;
        reserveBytes += 12u + k.size() + v.size();
    }
    if (reserveBytes > kMaxMessageBytes)
        reserveBytes = kMaxMessageBytes;

    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(7);
        enc.writeFieldString("type", "FetchRequest");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldString("method", method);
        enc.writeFieldString("url", url);
        enc.writeKey("headers");
        enc.writeArrayHeader(headers.size());
        for (const auto& [k, v] : headers) {
            enc.writeArrayHeader(2);
            enc.writeString(k);
            enc.writeString(v);
        }
        enc.writeFieldBinary("body", body);
    }, false, 0, reserveBytes);
}

bool IpcWriter::sendFetchCancel(uint64_t requestId)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "FetchCancel");
        enc.writeFieldUint("request_id", requestId);
    });
}

bool IpcWriter::sendRegisterFont(uint64_t fontId, uint64_t contentHash, uint32_t faceIndex, std::span<const uint8_t> sfntBytes)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(6);
        enc.writeFieldString("type", "RegisterFont");
        enc.writeFieldUint("font_id", fontId);
        enc.writeFieldUint("content_hash", contentHash);
        enc.writeFieldUint("face_index", faceIndex);
        enc.writeFieldBinary("sfnt_bytes", sfntBytes);
        enc.writeFieldNil("shm_lease");
    }, false, 0, sfntBytes.size() + 160u);
}

bool IpcWriter::sendRegisterImageTail(
    uint64_t imageId,
    uint32_t width,
    uint32_t height,
    ImagePixelFormat format,
    bool premultiplied,
    TailBuffer&& pixelTail)
{
    if (imageId == 0 || width == 0 || height == 0
        || width > kMaxViewportDim || height > kMaxViewportDim
        || pixelTail.empty())
        return false;

    // Place "pixels" as the final map entry so its MessagePack bin header ends
    // payloadBytes and rawTail supplies the contiguous pixel span via writev().
    MsgPack::Encoder prefixEnc(160u);
    prefixEnc.writeMapHeader(8);
    prefixEnc.writeFieldString("type", "RegisterImage");
    prefixEnc.writeFieldUint("image_id", imageId);
    prefixEnc.writeFieldUint("width", width);
    prefixEnc.writeFieldUint("height", height);
    prefixEnc.writeFieldString("format", imagePixelFormatName(format));
    prefixEnc.writeFieldBool("premultiplied", premultiplied);
    prefixEnc.writeFieldNil("shm_lease");
    prefixEnc.writeKey("pixels");
    prefixEnc.writeBinaryHeader(pixelTail.size);

    auto prefixBytes = prefixEnc.takeBytes();
    if (prefixBytes.size() + pixelTail.size + 64u > kMaxMessageBytes)
        return false;

    QueuedPayload item;
    item.payloadBytes = std::move(prefixBytes);
    item.rawTail = std::move(pixelTail);
    item.replaceImageId = (imageId >= 0x2000000000000000ULL) ? imageId : 0;
    return enqueuePayload(std::move(item));
}

bool IpcWriter::sendRegisterImage(
    uint64_t imageId,
    uint32_t width,
    uint32_t height,
    ImagePixelFormat format,
    bool premultiplied,
    std::span<const uint8_t> pixels)
{
    if (pixels.empty() || pixels.size() + 256u > kMaxMessageBytes)
        return false;
    std::vector<uint8_t> owned(pixels.begin(), pixels.end());
    return sendRegisterImageTail(imageId, width, height, format, premultiplied, TailBuffer::fromVector(std::move(owned)));
}

bool IpcWriter::sendRegisterImageOwned(
    uint64_t imageId,
    uint32_t width,
    uint32_t height,
    ImagePixelFormat format,
    bool premultiplied,
    std::vector<uint8_t>&& pixels)
{
    return sendRegisterImageTail(imageId, width, height, format, premultiplied, TailBuffer::fromVector(std::move(pixels)));
}

bool IpcWriter::sendRegisterImageRetained(
    uint64_t imageId,
    uint32_t width,
    uint32_t height,
    ImagePixelFormat format,
    bool premultiplied,
    std::span<const uint8_t> pixels,
    void* owner,
    void (*releaseFn)(void*))
{
    // Wrap immediately so RAII releases owner even if validation fails.
    auto tail = TailBuffer::fromRetained(pixels.data(), pixels.size(), owner, releaseFn);
    return sendRegisterImageTail(imageId, width, height, format, premultiplied, std::move(tail));
}

bool IpcWriter::sendCommitFrame(
    uint64_t pageId,
    uint64_t generation,
    uint32_t width,
    uint32_t height,
    float scale,
    const std::vector<DrawOp>& ops,
    std::optional<uint64_t> leaseId)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(8);
        enc.writeFieldString("type", "CommitFrame");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("generation", generation);
        enc.writeFieldUint("width", width);
        enc.writeFieldUint("height", height);
        enc.writeFieldFloat32("scale", scale);
        enc.writeKey("ops");
        enc.writeArrayHeader(ops.size());
        for (const auto& op : ops)
            writeDrawOp(enc, op);
        if (leaseId)
            enc.writeFieldUint("lease_id", *leaseId);
        else
            enc.writeFieldNil("lease_id");
    }, true, pageId);
}

bool IpcWriter::sendCommitFramePacked(
    uint64_t pageId,
    uint64_t generation,
    uint32_t width,
    uint32_t height,
    float scale,
    const std::vector<DrawOp>& ops,
    std::optional<uint64_t> leaseId)
{
    auto packed = encodePackedDrawOps(ops);
    return sendCommitFrameRawPacked(pageId, generation, width, height, scale, packed, leaseId);
}

bool IpcWriter::sendCommitFrameRawPacked(
    uint64_t pageId,
    uint64_t generation,
    uint32_t width,
    uint32_t height,
    float scale,
    std::span<const uint8_t> packedOps,
    std::optional<uint64_t> leaseId)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(8);
        enc.writeFieldString("type", "CommitFramePacked");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("generation", generation);
        enc.writeFieldUint("width", width);
        enc.writeFieldUint("height", height);
        enc.writeFieldFloat32("scale", scale);
        enc.writeFieldBinary("packed_ops", packedOps);
        if (leaseId)
            enc.writeFieldUint("lease_id", *leaseId);
        else
            enc.writeFieldNil("lease_id");
    }, true, pageId, packedOps.size() + 160u);
}

bool IpcWriter::sendCreateCanvas2D(
    uint64_t pageId,
    uint64_t canvasId,
    uint32_t width,
    uint32_t height,
    ImagePixelFormat format,
    ColorSpace colorSpace)
{
    if (pageId == 0 || canvasId == 0 || (canvasId & 0xF000000000000000ULL) != 0)
        return false;
    if (width == 0 || height == 0 || width > kMaxCanvas2DDim || height > kMaxCanvas2DDim)
        return false;
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(7);
        enc.writeFieldString("type", "CreateCanvas2D");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("canvas_id", canvasId);
        enc.writeFieldUint("width", width);
        enc.writeFieldUint("height", height);
        enc.writeFieldString("format", imagePixelFormatName(format));
        enc.writeFieldString("color_space", colorSpaceName(colorSpace));
    }, false, 0, 192u);
}

bool IpcWriter::sendCanvas2DCommitOps(
    uint64_t pageId,
    uint64_t canvasId,
    uint64_t generation,
    bool reset,
    std::span<const uint8_t> packedOps,
    uint32_t opCount)
{
    if (pageId == 0 || canvasId == 0 || (canvasId & 0xF000000000000000ULL) != 0 || generation == 0)
        return false;
    if (opCount > kMaxDrawOpsPerFrame || packedOps.size() + 256u > kMaxMessageBytes)
        return false;
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(7);
        enc.writeFieldString("type", "Canvas2DCommitOps");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("canvas_id", canvasId);
        enc.writeFieldUint("generation", generation);
        enc.writeFieldBool("reset", reset);
        enc.writeFieldBinary("packed_ops", packedOps);
        enc.writeFieldUint("op_count", opCount);
    }, false, 0, packedOps.size() + 192u);
}

bool IpcWriter::sendCanvas2DPutPixels(
    uint64_t pageId,
    uint64_t canvasId,
    uint32_t x,
    uint32_t y,
    uint32_t width,
    uint32_t height,
    ImagePixelFormat format,
    bool premultiplied,
    std::vector<uint8_t>&& pixels)
{
    if (pageId == 0 || canvasId == 0 || (canvasId & 0xF000000000000000ULL) != 0)
        return false;
    if (width == 0 || height == 0 || width > kMaxCanvas2DDim || height > kMaxCanvas2DDim)
        return false;
    if (pixels.empty() || pixels.size() + 256u > kMaxMessageBytes)
        return false;
    auto pixelTail = TailBuffer::fromVector(std::move(pixels));

    MsgPack::Encoder prefixEnc(224u);
    prefixEnc.writeMapHeader(10);
    prefixEnc.writeFieldString("type", "Canvas2DPutPixels");
    prefixEnc.writeFieldUint("page_id", pageId);
    prefixEnc.writeFieldUint("canvas_id", canvasId);
    prefixEnc.writeFieldUint("x", x);
    prefixEnc.writeFieldUint("y", y);
    prefixEnc.writeFieldUint("width", width);
    prefixEnc.writeFieldUint("height", height);
    prefixEnc.writeFieldString("format", imagePixelFormatName(format));
    prefixEnc.writeFieldBool("premultiplied", premultiplied);
    prefixEnc.writeKey("pixels");
    prefixEnc.writeBinaryHeader(pixelTail.size);

    auto prefixBytes = prefixEnc.takeBytes();
    if (prefixBytes.size() + pixelTail.size + 64u > kMaxMessageBytes)
        return false;

    QueuedPayload item;
    item.payloadBytes = std::move(prefixBytes);
    item.rawTail = std::move(pixelTail);
    return enqueuePayload(std::move(item));
}

bool IpcWriter::sendCanvas2DReadbackRequest(
    uint64_t pageId,
    uint64_t requestId,
    uint64_t canvasId,
    uint32_t x,
    uint32_t y,
    uint32_t width,
    uint32_t height,
    ImagePixelFormat format,
    bool unpremultiplied)
{
    if (pageId == 0 || requestId == 0 || canvasId == 0 || (canvasId & 0xF000000000000000ULL) != 0)
        return false;
    if (width == 0 || height == 0 || width > kMaxCanvas2DDim || height > kMaxCanvas2DDim)
        return false;
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(10);
        enc.writeFieldString("type", "Canvas2DReadbackRequest");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("canvas_id", canvasId);
        enc.writeFieldUint("x", x);
        enc.writeFieldUint("y", y);
        enc.writeFieldUint("width", width);
        enc.writeFieldUint("height", height);
        enc.writeFieldString("format", imagePixelFormatName(format));
        enc.writeFieldBool("unpremultiplied", unpremultiplied);
    }, false, 0, 224u);
}

bool IpcWriter::sendDestroyCanvas2D(uint64_t pageId, uint64_t canvasId)
{
    if (pageId == 0 || canvasId == 0 || (canvasId & 0xF000000000000000ULL) != 0)
        return false;
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "DestroyCanvas2D");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("canvas_id", canvasId);
    }, false, 0, 96u);
}

bool IpcWriter::sendCommitLayerTree(
    uint64_t pageId,
    uint64_t generation,
    uint32_t viewportWidth,
    uint32_t viewportHeight,
    float scale,
    uint64_t wheelAck,
    uint64_t processedSeq,
    const std::optional<ScrollRoot>& scrollRoot,
    const std::vector<uint64_t>& rootLayers,
    const std::vector<LayerMutation>& mutations)
{
    if (pageId == 0 || generation == 0 || viewportWidth == 0 || viewportHeight == 0
        || viewportWidth > kMaxViewportDim || viewportHeight > kMaxViewportDim
        || !std::isfinite(scale) || !(scale > 0.0f)
        || rootLayers.size() > kMaxLayerChildren
        || mutations.size() > kMaxLayerMutationsPerCommit) {
        return false;
    }
    if (scrollRoot) {
        const bool geometryOk = scrollRoot->layerId != 0
            && std::isfinite(scrollRoot->offset[0]) && std::isfinite(scrollRoot->offset[1])
            && std::isfinite(scrollRoot->extent[0]) && std::isfinite(scrollRoot->extent[1])
            && scrollRoot->offset[0] >= 0.0 && scrollRoot->offset[1] >= 0.0
            && scrollRoot->extent[0] >= scrollRoot->offset[0]
            && scrollRoot->extent[1] >= scrollRoot->offset[1];
        if (!geometryOk)
            return false;
    }

    size_t reserveHint = 256u + rootLayers.size() * 10u + mutations.size() * 192u;
    for (const auto& m : mutations) {
        if (const auto* upd = std::get_if<LayerMutationUpdateContent>(&m)) {
            if (const auto* pic = std::get_if<LayerContentPicturePacked>(&upd->content))
                reserveHint += pic->packedOps.size();
        }
    }
    reserveHint = std::min<size_t>(reserveHint, kMaxMessageBytes);

    // IMPORTANT: isCommitFrame MUST be false so incremental layer Create/Destroy
    // mutations are never coalesced/dropped in the writer queue.
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(11);
        enc.writeFieldString("type", "CommitLayerTree");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("generation", generation);
        enc.writeFieldUint("viewport_width", viewportWidth);
        enc.writeFieldUint("viewport_height", viewportHeight);
        enc.writeFieldFloat32("scale", scale);
        enc.writeFieldUint("wheel_ack", wheelAck);
        enc.writeFieldUint("processed_seq", processedSeq);
        if (scrollRoot) {
            enc.writeKey("scroll_root");
            enc.writeMapHeader(3);
            enc.writeFieldUint("layer_id", scrollRoot->layerId);
            enc.writeKey("offset");
            enc.writeArrayHeader(2);
            enc.writeFloat64(scrollRoot->offset[0]);
            enc.writeFloat64(scrollRoot->offset[1]);
            enc.writeKey("extent");
            enc.writeArrayHeader(2);
            enc.writeFloat64(scrollRoot->extent[0]);
            enc.writeFloat64(scrollRoot->extent[1]);
        } else {
            enc.writeFieldNil("scroll_root");
        }
        enc.writeKey("root_layers");
        enc.writeArrayHeader(rootLayers.size());
        for (uint64_t rootId : rootLayers)
            enc.writeUint(rootId);
        enc.writeKey("mutations");
        enc.writeArrayHeader(mutations.size());
        for (const auto& mutation : mutations)
            writeLayerMutation(enc, mutation);
    }, false, 0, reserveHint);
}

bool IpcWriter::sendWsConnect(
    uint64_t wsId,
    uint64_t pageId,
    std::string_view url,
    const std::vector<std::string>& protocols)
{
    if (wsId == 0 || pageId == 0 || url.empty() || url.size() > kMaxWsUrlBytes)
        return false;
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(5);
        enc.writeFieldString("type", "WsConnect");
        enc.writeFieldUint("ws_id", wsId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldString("url", url);
        enc.writeKey("protocols");
        enc.writeArrayHeader(protocols.size());
        for (const auto& proto : protocols)
            enc.writeString(proto);
    }, false, 0, url.size() + 128u);
}

bool IpcWriter::sendWsSend(
    uint64_t wsId,
    bool binary,
    std::span<const uint8_t> data)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(4);
        enc.writeFieldString("type", "WsSend");
        enc.writeFieldUint("ws_id", wsId);
        enc.writeFieldBool("binary", binary);
        enc.writeFieldBinary("data", data);
    }, false, 0, data.size() + 96u);
}

bool IpcWriter::sendWsClose(
    uint64_t wsId,
    uint16_t code,
    std::string_view reason)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(4);
        enc.writeFieldString("type", "WsClose");
        enc.writeFieldUint("ws_id", wsId);
        enc.writeFieldUint("code", code);
        enc.writeFieldString("reason", reason);
    });
}

bool IpcWriter::sendJsResult(uint64_t requestId, bool ok, std::string_view value)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(4);
        enc.writeFieldString("type", "JsResult");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldBool("ok", ok);
        enc.writeFieldString("value", value);
    });
}

bool IpcWriter::sendFindResult(uint64_t pageId, uint32_t matchCount, uint32_t activeIndex)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(4);
        enc.writeFieldString("type", "FindResult");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("match_count", matchCount);
        enc.writeFieldUint("active_index", activeIndex);
    });
}

bool IpcWriter::sendOpenNewTab(uint64_t pageId, std::string_view url)
{
    const auto safeUrl = truncateUtf8(url, kMaxUrlBytes);
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "OpenNewTab");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldString("url", safeUrl);
    }, false, 0, safeUrl.size() + 96u);
}

bool IpcWriter::sendImeCaretChanged(uint64_t pageId, bool editing, float x, float y, float width, float height)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(7);
        enc.writeFieldString("type", "ImeCaretChanged");
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldBool("editing", editing);
        enc.writeFieldFloat32("x", x);
        enc.writeFieldFloat32("y", y);
        enc.writeFieldFloat32("width", width);
        enc.writeFieldFloat32("height", height);
    });
}

bool IpcWriter::sendMediaCreate(uint64_t playerId, uint64_t pageId, bool isMediaSource)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(4);
        enc.writeFieldString("type", "MediaCreate");
        enc.writeFieldUint("player_id", playerId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldBool("is_media_source", isMediaSource);
    });
}

bool IpcWriter::sendMediaDestroy(uint64_t playerId)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "MediaDestroy");
        enc.writeFieldUint("player_id", playerId);
    });
}

bool IpcWriter::sendMediaAppendBytes(uint64_t playerId, uint32_t trackId, uint64_t requestId, std::span<const uint8_t> data)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(5);
        enc.writeFieldString("type", "MediaAppendBytes");
        enc.writeFieldUint("player_id", playerId);
        enc.writeFieldUint("track_id", trackId);
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldBinary("data", data);
    }, false, 0, data.size() + 128u);
}

bool IpcWriter::sendMediaSetTimestampOffset(uint64_t playerId, uint32_t trackId, double offsetSeconds)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(4);
        enc.writeFieldString("type", "MediaSetTimestampOffset");
        enc.writeFieldUint("player_id", playerId);
        enc.writeFieldUint("track_id", trackId);
        enc.writeFieldFloat64("offset_s", std::isfinite(offsetSeconds) ? offsetSeconds : 0.0);
    });
}

bool IpcWriter::sendMediaSetDuration(uint64_t playerId, double durationSeconds)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "MediaSetDuration");
        enc.writeFieldUint("player_id", playerId);
        enc.writeFieldFloat64("duration_s", (std::isfinite(durationSeconds) && durationSeconds >= 0.0) ? durationSeconds : 0.0);
    });
}

bool IpcWriter::sendMediaRemoveRange(uint64_t playerId, uint32_t trackId, double startSeconds, double endSeconds)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(5);
        enc.writeFieldString("type", "MediaRemoveRange");
        enc.writeFieldUint("player_id", playerId);
        enc.writeFieldUint("track_id", trackId);
        enc.writeFieldFloat64("start_s", std::isfinite(startSeconds) ? startSeconds : 0.0);
        enc.writeFieldFloat64("end_s", std::isfinite(endSeconds) ? endSeconds : 0.0);
    });
}

bool IpcWriter::sendMediaAbortBuffer(uint64_t playerId, uint32_t trackId)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "MediaAbortBuffer");
        enc.writeFieldUint("player_id", playerId);
        enc.writeFieldUint("track_id", trackId);
    });
}

bool IpcWriter::sendMediaEndOfStream(uint64_t playerId)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "MediaEndOfStream");
        enc.writeFieldUint("player_id", playerId);
    });
}

bool IpcWriter::sendMediaControlSimple(uint64_t playerId, std::string_view action)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "MediaControl");
        enc.writeFieldUint("player_id", playerId);
        enc.writeKey("action");
        enc.writeMapHeader(1);
        enc.writeFieldString("action", action);
    });
}

bool IpcWriter::sendMediaControlSeek(uint64_t playerId, uint64_t requestId, double seconds)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "MediaControl");
        enc.writeFieldUint("player_id", playerId);
        enc.writeKey("action");
        enc.writeMapHeader(3);
        enc.writeFieldString("action", "Seek");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldFloat64("seconds", (std::isfinite(seconds) && seconds >= 0.0) ? seconds : 0.0);
    });
}

bool IpcWriter::sendMediaControlRate(uint64_t playerId, double rate)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "MediaControl");
        enc.writeFieldUint("player_id", playerId);
        enc.writeKey("action");
        enc.writeMapHeader(2);
        enc.writeFieldString("action", "SetRate");
        enc.writeFieldFloat64("rate", std::clamp(std::isfinite(rate) ? rate : 1.0, 0.0, 16.0));
    });
}

bool IpcWriter::sendMediaControlVolume(uint64_t playerId, double volume)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "MediaControl");
        enc.writeFieldUint("player_id", playerId);
        enc.writeKey("action");
        enc.writeMapHeader(2);
        enc.writeFieldString("action", "SetVolume");
        enc.writeFieldFloat64("volume", std::clamp(std::isfinite(volume) ? volume : 1.0, 0.0, 1.0));
    });
}

bool IpcWriter::sendMediaControlMuted(uint64_t playerId, bool muted)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "MediaControl");
        enc.writeFieldUint("player_id", playerId);
        enc.writeKey("action");
        enc.writeMapHeader(2);
        enc.writeFieldString("action", "SetMuted");
        enc.writeFieldBool("muted", muted);
    });
}

std::optional<Phase2OriginKey> parseOriginFromUrl(std::string_view url)
{
    size_t schemeEnd = url.find("://");
    if (schemeEnd == std::string_view::npos || schemeEnd == 0 || schemeEnd > 32)
        return std::nullopt;

    std::string scheme;
    scheme.reserve(schemeEnd);
    for (char ch : url.substr(0, schemeEnd))
        scheme.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));

    if (scheme != "http" && scheme != "https" && scheme != "monel")
        return std::nullopt;

    std::string_view rest = url.substr(schemeEnd + 3);
    size_t authorityEnd = rest.find_first_of("/?#");
    std::string_view authority = authorityEnd == std::string_view::npos ? rest : rest.substr(0, authorityEnd);
    if (authority.empty())
        return std::nullopt;

    // Reject userinfo in origin authority.
    if (authority.find('@') != std::string_view::npos)
        return std::nullopt;

    std::string_view hostPart = authority;
    std::string_view portPart;
    if (!authority.empty() && authority.front() == '[') {
        size_t closeBracket = authority.find(']');
        if (closeBracket == std::string_view::npos)
            return std::nullopt;
        hostPart = authority.substr(0, closeBracket + 1);
        if (closeBracket + 1 < authority.size()) {
            if (authority[closeBracket + 1] != ':')
                return std::nullopt;
            portPart = authority.substr(closeBracket + 2);
        }
    } else {
        size_t colon = authority.rfind(':');
        if (colon != std::string_view::npos) {
            hostPart = authority.substr(0, colon);
            portPart = authority.substr(colon + 1);
        }
    }

    if (hostPart.empty() || hostPart.size() > 253)
        return std::nullopt;

    std::string host;
    host.reserve(hostPart.size());
    for (char ch : hostPart)
        host.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));

    uint16_t port = scheme == "http" ? 80u : (scheme == "https" ? 443u : 1u);
    if (!portPart.empty()) {
        uint32_t parsed = 0;
        for (char ch : portPart) {
            if (ch < '0' || ch > '9')
                return std::nullopt;
            parsed = parsed * 10u + static_cast<uint32_t>(ch - '0');
            if (parsed > 65535u)
                return std::nullopt;
        }
        if (parsed == 0)
            return std::nullopt;
        port = static_cast<uint16_t>(parsed);
    }

    return Phase2OriginKey { std::move(scheme), std::move(host), port };
}

bool IpcWriter::sendPhase2SwRegister(
    uint64_t requestId,
    uint64_t pageId,
    const Phase2OriginKey& origin,
    std::string_view scope,
    std::string_view scriptUrl,
    std::string_view updateViaCache)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(7);
        enc.writeFieldString("type", "SwRegister");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeKey("origin");
        writePhase2Origin(enc, origin);
        enc.writeFieldString("scope", scope);
        enc.writeFieldString("script_url", scriptUrl);
        enc.writeFieldString("update_via_cache", updateViaCache);
    });
}

bool IpcWriter::sendPhase2SwUnregister(
    uint64_t requestId,
    uint64_t pageId,
    const Phase2OriginKey& origin,
    std::string_view scope)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(5);
        enc.writeFieldString("type", "SwUnregister");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeKey("origin");
        writePhase2Origin(enc, origin);
        enc.writeFieldString("scope", scope);
    });
}

bool IpcWriter::sendPhase2SwPostMessage(
    uint64_t requestId,
    uint64_t pageId,
    const Phase2OriginKey& origin,
    uint64_t registrationId,
    std::span<const uint8_t> payload)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(6);
        enc.writeFieldString("type", "SwPostMessage");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeKey("origin");
        writePhase2Origin(enc, origin);
        enc.writeFieldUint("registration_id", registrationId);
        enc.writeFieldBinary("payload", payload);
    });
}

bool IpcWriter::sendPhase2SwFetchIntercept(
    uint64_t requestId,
    uint64_t pageId,
    const Phase2OriginKey& origin,
    uint64_t registrationId,
    uint64_t fetchId,
    std::string_view method,
    std::string_view url,
    const std::vector<std::pair<std::string, std::string>>& headers,
    std::span<const uint8_t> body)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(10);
        enc.writeFieldString("type", "SwFetchIntercept");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeKey("origin");
        writePhase2Origin(enc, origin);
        enc.writeFieldUint("registration_id", registrationId);
        enc.writeFieldUint("fetch_id", fetchId);
        enc.writeFieldString("method", method);
        enc.writeFieldString("url", url);
        enc.writeKey("headers");
        enc.writeArrayHeader(headers.size());
        for (const auto& [k, v] : headers) {
            enc.writeArrayHeader(2);
            enc.writeString(k);
            enc.writeString(v);
        }
        enc.writeFieldBinary("body", body);
    });
}

bool IpcWriter::sendPhase2Gpu3dCreateContext(
    uint64_t requestId,
    uint64_t pageId,
    uint64_t contextId,
    std::string_view api,
    uint32_t width,
    uint32_t height,
    bool alpha,
    bool depth,
    bool stencil,
    bool antialias)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(11);
        enc.writeFieldString("type", "Gpu3dCreateContext");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("context_id", contextId);
        enc.writeFieldString("api", api);
        enc.writeFieldUint("width", width);
        enc.writeFieldUint("height", height);
        enc.writeFieldBool("alpha", alpha);
        enc.writeFieldBool("depth", depth);
        enc.writeFieldBool("stencil", stencil);
        enc.writeFieldBool("antialias", antialias);
    });
}

bool IpcWriter::sendPhase2Gpu3dDestroyContext(
    uint64_t requestId,
    uint64_t pageId,
    uint64_t contextId)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(4);
        enc.writeFieldString("type", "Gpu3dDestroyContext");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("context_id", contextId);
    });
}

bool IpcWriter::sendPhase2Gpu3dSubmitCommands(
    uint64_t requestId,
    uint64_t pageId,
    uint64_t contextId,
    uint64_t submissionId,
    const std::vector<Phase2Gpu3dCommand>& commands)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(6);
        enc.writeFieldString("type", "Gpu3dSubmitCommands");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("context_id", contextId);
        enc.writeFieldUint("submission_id", submissionId);
        enc.writeKey("commands");
        enc.writeArrayHeader(commands.size());
        for (const auto& cmd : commands)
            writePhase2Gpu3dCommand(enc, cmd);
    });
}

bool IpcWriter::sendPhase2Gpu3dPresentFrame(
    uint64_t requestId,
    uint64_t pageId,
    uint64_t contextId,
    uint64_t frameGeneration,
    uint64_t targetImageId)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(6);
        enc.writeFieldString("type", "Gpu3dPresentFrame");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("context_id", contextId);
        enc.writeFieldUint("frame_generation", frameGeneration);
        enc.writeFieldUint("target_image_id", targetImageId);
    });
}

bool IpcWriter::sendPhase2RtcCreatePeer(
    uint64_t requestId,
    uint64_t pageId,
    uint64_t peerId,
    const Phase2OriginKey& origin,
    const std::vector<Phase2RtcIceServer>& iceServers,
    std::string_view iceTransportPolicy)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(7);
        enc.writeFieldString("type", "RtcCreatePeer");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("peer_id", peerId);
        enc.writeKey("origin");
        writePhase2Origin(enc, origin);
        enc.writeKey("ice_servers");
        enc.writeArrayHeader(iceServers.size());
        for (const auto& srv : iceServers) {
            enc.writeMapHeader(3);
            enc.writeKey("urls");
            enc.writeArrayHeader(srv.urls.size());
            for (const auto& u : srv.urls)
                enc.writeString(u);
            if (srv.username)
                enc.writeFieldString("username", *srv.username);
            else
                enc.writeFieldNil("username");
            if (srv.credential)
                enc.writeFieldString("credential", *srv.credential);
            else
                enc.writeFieldNil("credential");
        }
        enc.writeFieldString("ice_transport_policy", iceTransportPolicy);
    });
}

bool IpcWriter::sendPhase2RtcClosePeer(
    uint64_t requestId,
    uint64_t pageId,
    uint64_t peerId)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(4);
        enc.writeFieldString("type", "RtcClosePeer");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("peer_id", peerId);
    });
}

bool IpcWriter::sendPhase2RtcSetLocalDescription(
    uint64_t requestId,
    uint64_t pageId,
    uint64_t peerId,
    std::string_view sdpType,
    std::string_view sdp)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(6);
        enc.writeFieldString("type", "RtcSetLocalDescription");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("peer_id", peerId);
        enc.writeFieldString("sdp_type", sdpType);
        enc.writeFieldString("sdp", sdp);
    });
}

bool IpcWriter::sendPhase2RtcSetRemoteDescription(
    uint64_t requestId,
    uint64_t pageId,
    uint64_t peerId,
    std::string_view sdpType,
    std::string_view sdp)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(6);
        enc.writeFieldString("type", "RtcSetRemoteDescription");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("peer_id", peerId);
        enc.writeFieldString("sdp_type", sdpType);
        enc.writeFieldString("sdp", sdp);
    });
}

bool IpcWriter::sendPhase2RtcAddIceCandidate(
    uint64_t requestId,
    uint64_t pageId,
    uint64_t peerId,
    std::string_view candidate,
    const std::optional<std::string>& sdpMid,
    std::optional<uint16_t> sdpMLineIndex)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(7);
        enc.writeFieldString("type", "RtcAddIceCandidate");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("peer_id", peerId);
        enc.writeFieldString("candidate", candidate);
        if (sdpMid)
            enc.writeFieldString("sdp_mid", *sdpMid);
        else
            enc.writeFieldNil("sdp_mid");
        if (sdpMLineIndex)
            enc.writeFieldUint("sdp_mline_index", *sdpMLineIndex);
        else
            enc.writeFieldNil("sdp_mline_index");
    });
}

bool IpcWriter::sendPhase2RtcSendDataChannel(
    uint64_t requestId,
    uint64_t pageId,
    uint64_t peerId,
    uint16_t channelId,
    std::string_view label,
    bool ordered,
    bool isBinary,
    std::span<const uint8_t> data)
{
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(2);
        enc.writeFieldString("type", "Phase2");
        enc.writeKey("payload");
        enc.writeMapHeader(8);
        enc.writeFieldString("type", "RtcSendDataChannel");
        enc.writeFieldUint("request_id", requestId);
        enc.writeFieldUint("page_id", pageId);
        enc.writeFieldUint("peer_id", peerId);
        enc.writeFieldUint("channel_id", channelId);
        enc.writeFieldString("label", label);
        enc.writeFieldBool("ordered", ordered);
        enc.writeKey("payload");
        enc.writeMapHeader(2);
        if (isBinary) {
            enc.writeFieldString("encoding", "Binary");
            enc.writeFieldBinary("data", data);
        } else {
            enc.writeFieldString("encoding", "Text");
            enc.writeFieldString("data", std::string_view(reinterpret_cast<const char*>(data.data()), data.size()));
        }
    });
}

bool IpcWriter::sendError(uint32_t code, std::string_view message)
{
    const auto safeMessage = truncateUtf8(message, kMaxErrorBytes);
    return writeEnvelope([&](MsgPack::Encoder& enc) {
        enc.writeMapHeader(3);
        enc.writeFieldString("type", "Error");
        enc.writeFieldUint("code", code);
        enc.writeFieldString("message", safeMessage);
    }, false, 0, safeMessage.size() + 96u);
}

} // namespace Monel::Ipc
