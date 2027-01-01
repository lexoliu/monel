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
#include "MonelGraphicsLayer.h"

#include "MonelIpcGraphicsContext.h"
#include "MonelMediaPlayer.h"

#include <WebCore/AffineTransform.h>
#include <WebCore/DocumentView.h>
#include <WebCore/FilterOperation.h>
#include <WebCore/FilterOperations.h>
#include <WebCore/FloatRect.h>
#include <WebCore/FloatRoundedRect.h>
#include <WebCore/FrameInlines.h>
#include <WebCore/FrameTree.h>
#include <WebCore/GraphicsLayerAnimation.h>
#include <WebCore/GraphicsLayerClient.h>
#include <WebCore/GraphicsLayerFloatAnimationValue.h>
#include <WebCore/GraphicsLayerKeyframeValueList.h>
#include <WebCore/GraphicsLayerTransformAnimationValue.h>
#include <WebCore/LocalFrameInlines.h>
#include <WebCore/LocalFrameView.h>
#include <WebCore/RenderLayer.h>
#include <WebCore/RenderLayerBacking.h>
#include <WebCore/RenderView.h>
#include <WebCore/TimingFunction.h>
#include <WebCore/TransformationMatrix.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace Monel {

namespace {

struct LiveLayerRegistry {
    std::mutex mutex;
    std::unordered_set<const WebCore::GraphicsLayer*> layers;
    std::atomic<uint64_t> nextLayerId { 1 };
};

LiveLayerRegistry& liveLayerRegistry()
{
    static LiveLayerRegistry reg;
    return reg;
}

inline double finiteOr(double v, double fallback)
{
    return std::isfinite(v) ? v : fallback;
}

inline float finiteOrF(float v, float fallback)
{
    return std::isfinite(v) ? v : fallback;
}

Ipc::BlendMode toIpcLayerBlendMode(WebCore::BlendMode mode)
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

bool areFiltersCompositorSupported(const WebCore::FilterOperations& filters)
{
    for (const auto& op : filters) {
        if (op->type() != WebCore::FilterOperation::Type::Blur)
            return false;
    }
    return true;
}

std::optional<float> extractBlurSigma(const WebCore::FilterOperations& filters)
{
    float totalSigma = 0.0f;
    bool hasBlur = false;
    for (const auto& op : filters) {
        if (op->type() == WebCore::FilterOperation::Type::Blur) {
            const auto& blur = downcast<WebCore::BlurFilterOperation>(op.get());
            const float sigma = blur.stdDeviation();
            if (std::isfinite(sigma) && sigma > 0.0f) {
                totalSigma += sigma;
                hasBlur = true;
            }
        }
    }
    if (!hasBlur)
        return std::nullopt;
    return std::clamp(totalSigma, 0.0f, Ipc::kMaxLayerBlurSigma);
}

std::optional<std::pair<Ipc::RectF64, Ipc::CornerRadii>> extractRoundedClip(const WebCore::FloatRoundedRect& rr)
{
    if (rr.radii().isZero())
        return std::nullopt;
    const auto& r = rr.rect();
    if (!std::isfinite(r.x()) || !std::isfinite(r.y()) || !std::isfinite(r.width()) || !std::isfinite(r.height()))
        return std::nullopt;
    if (r.width() <= 0.0f || r.height() <= 0.0f)
        return std::nullopt;

    const auto& radii = rr.radii();
    auto avgRadius = [](const WebCore::FloatSize& sz) -> double {
        const double w = finiteOr(sz.width(), 0.0);
        const double h = finiteOr(sz.height(), 0.0);
        return std::max(0.0, 0.5 * (w + h));
    };

    Ipc::RectF64 rect { r.x(), r.y(), r.width(), r.height() };
    Ipc::CornerRadii cornerRadii {
        avgRadius(radii.topLeft()),
        avgRadius(radii.topRight()),
        avgRadius(radii.bottomRight()),
        avgRadius(radii.bottomLeft())
    };
    return std::make_pair(rect, cornerRadii);
}

bool extractTimingFunction(const WebCore::TimingFunction* tf, Ipc::LayerTimingFunction& out)
{
    if (!tf) {
        out = Ipc::LayerTimingFunction { Ipc::LayerTimingKind::Linear, 0.0, 0.0, 1.0, 1.0 };
        return true;
    }
    if (auto* linear = dynamicDowncast<WebCore::LinearTimingFunction>(tf)) {
        if (!linear->points().isEmpty())
            return false;
        out = Ipc::LayerTimingFunction { Ipc::LayerTimingKind::Linear, 0.0, 0.0, 1.0, 1.0 };
        return true;
    }
    if (auto* bezier = dynamicDowncast<WebCore::CubicBezierTimingFunction>(tf)) {
        const double x1 = bezier->x1();
        const double y1 = bezier->y1();
        const double x2 = bezier->x2();
        const double y2 = bezier->y2();
        if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2))
            return false;
        if (x1 < 0.0 || x1 > 1.0 || x2 < 0.0 || x2 > 1.0)
            return false;
        out = Ipc::LayerTimingFunction { Ipc::LayerTimingKind::CubicBezier, x1, y1, x2, y2 };
        return true;
    }
    return false;
}

bool decompose2dTransform(const WebCore::TransformationMatrix& m, Ipc::LayerAnimationValue& out)
{
    constexpr double kEps = 1e-5;
    if (std::abs(m.m13()) > kEps || std::abs(m.m23()) > kEps
        || std::abs(m.m31()) > kEps || std::abs(m.m32()) > kEps
        || std::abs(m.m14()) > kEps || std::abs(m.m24()) > kEps
        || std::abs(m.m34()) > kEps || std::abs(m.m44() - 1.0) > kEps) {
        return false;
    }
    const double a = m.m11();
    const double b = m.m12();
    const double c = m.m21();
    const double d = m.m22();
    const double tx = m.m41();
    const double ty = m.m42();
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) || !std::isfinite(d)
        || !std::isfinite(tx) || !std::isfinite(ty)) {
        return false;
    }
    const double sx = std::hypot(a, b);
    const double syMag = std::hypot(c, d);
    if (sx < 1e-6 || syMag < 1e-6)
        return false;
    // Reject non-orthogonal shear/skew matrices so WebCore ticks them on the main thread.
    const double dot = a * c + b * d;
    if (std::abs(dot) > 1e-3 * sx * syMag)
        return false;
    const double det = a * d - b * c;
    const double sy = det < 0.0 ? -syMag : syMag;
    const double rot = std::atan2(b, a);
    out.kind = Ipc::LayerAnimationValueKind::Transform;
    out.tx = tx;
    out.ty = ty;
    out.rotateRad = rot;
    out.sx = sx;
    out.sy = sy;
    return true;
}

Ipc::LayerAnimationDirection toIpcDirection(WebCore::GraphicsLayerAnimation::Direction dir)
{
    switch (dir) {
    case WebCore::GraphicsLayerAnimation::Direction::Normal: return Ipc::LayerAnimationDirection::Normal;
    case WebCore::GraphicsLayerAnimation::Direction::Reverse: return Ipc::LayerAnimationDirection::Reverse;
    case WebCore::GraphicsLayerAnimation::Direction::Alternate: return Ipc::LayerAnimationDirection::Alternate;
    case WebCore::GraphicsLayerAnimation::Direction::AlternateReverse: return Ipc::LayerAnimationDirection::AlternateReverse;
    }
    return Ipc::LayerAnimationDirection::Normal;
}

Ipc::LayerAnimationFillMode toIpcFillMode(WebCore::GraphicsLayerAnimation::FillMode fill)
{
    switch (fill) {
    case WebCore::GraphicsLayerAnimation::FillMode::None: return Ipc::LayerAnimationFillMode::None;
    case WebCore::GraphicsLayerAnimation::FillMode::Forwards: return Ipc::LayerAnimationFillMode::Forwards;
    case WebCore::GraphicsLayerAnimation::FillMode::Backwards: return Ipc::LayerAnimationFillMode::Backwards;
    case WebCore::GraphicsLayerAnimation::FillMode::Both: return Ipc::LayerAnimationFillMode::Both;
    }
    return Ipc::LayerAnimationFillMode::None;
}

} // namespace

Ref<MonelGraphicsLayer> MonelGraphicsLayer::create(
    Type type,
    WebCore::GraphicsLayerClient& client,
    DirtyCallback onDirty)
{
    return adoptRef(*new MonelGraphicsLayer(type, client, std::move(onDirty)));
}

MonelGraphicsLayer::MonelGraphicsLayer(
    Type type,
    WebCore::GraphicsLayerClient& client,
    DirtyCallback onDirty)
    : WebCore::GraphicsLayer(type, client)
    , m_layerId(liveLayerRegistry().nextLayerId.fetch_add(1, std::memory_order_relaxed))
    , m_onDirty(std::move(onDirty))
{
    auto& reg = liveLayerRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    reg.layers.insert(this);
}

MonelGraphicsLayer::~MonelGraphicsLayer()
{
    {
        auto& reg = liveLayerRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        reg.layers.erase(this);
    }
    willBeDestroyed();
}

MonelGraphicsLayer* MonelGraphicsLayer::from(WebCore::GraphicsLayer* layer)
{
    if (!layer)
        return nullptr;
    auto& reg = liveLayerRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    if (!reg.layers.contains(layer))
        return nullptr;
    return static_cast<MonelGraphicsLayer*>(layer);
}

void MonelGraphicsLayer::notifyDirty()
{
    if (m_onDirty)
        m_onDirty();
}

void MonelGraphicsLayer::markPropertiesDirty()
{
    m_propertiesDirty = true;
    notifyDirty();
}

void MonelGraphicsLayer::markChildrenDirty()
{
    m_childrenDirty = true;
    notifyDirty();
}

void MonelGraphicsLayer::markContentDirty()
{
    m_contentDirty = true;
    const auto& sz = size();
    m_contentDirtyRect.unite(WebCore::FloatRect(0.0f, 0.0f, sz.width(), sz.height()));
    notifyDirty();
}

void MonelGraphicsLayer::markContentDirtyInRect(const WebCore::FloatRect& rect)
{
    m_contentDirty = true;
    m_contentDirtyRect.unite(rect);
    notifyDirty();
}

bool MonelGraphicsLayer::setChildren(Vector<Ref<WebCore::GraphicsLayer>>&& children)
{
    const bool changed = WebCore::GraphicsLayer::setChildren(WTF::move(children));
    if (changed)
        markChildrenDirty();
    return changed;
}

void MonelGraphicsLayer::addChild(Ref<WebCore::GraphicsLayer>&& child)
{
    WebCore::GraphicsLayer::addChild(WTF::move(child));
    markChildrenDirty();
}

void MonelGraphicsLayer::addChildAtIndex(Ref<WebCore::GraphicsLayer>&& child, int index)
{
    WebCore::GraphicsLayer::addChildAtIndex(WTF::move(child), index);
    markChildrenDirty();
}

void MonelGraphicsLayer::addChildAbove(Ref<WebCore::GraphicsLayer>&& child, WebCore::GraphicsLayer* sibling)
{
    WebCore::GraphicsLayer::addChildAbove(WTF::move(child), sibling);
    markChildrenDirty();
}

void MonelGraphicsLayer::addChildBelow(Ref<WebCore::GraphicsLayer>&& child, WebCore::GraphicsLayer* sibling)
{
    WebCore::GraphicsLayer::addChildBelow(WTF::move(child), sibling);
    markChildrenDirty();
}

bool MonelGraphicsLayer::replaceChild(WebCore::GraphicsLayer* oldChild, Ref<WebCore::GraphicsLayer>&& newChild)
{
    const bool replaced = WebCore::GraphicsLayer::replaceChild(oldChild, WTF::move(newChild));
    if (replaced)
        markChildrenDirty();
    return replaced;
}

void MonelGraphicsLayer::willModifyChildren()
{
    WebCore::GraphicsLayer::willModifyChildren();
    markChildrenDirty();
}

void MonelGraphicsLayer::setPosition(const WebCore::FloatPoint& p)
{
    if (p == position())
        return;
    WebCore::GraphicsLayer::setPosition(p);
    markPropertiesDirty();
}

void MonelGraphicsLayer::setApproximatePosition(const WebCore::FloatPoint& p)
{
    WebCore::GraphicsLayer::setApproximatePosition(p);
    markPropertiesDirty();
}

void MonelGraphicsLayer::syncPosition(const WebCore::FloatPoint& p)
{
    if (p == position())
        return;
    WebCore::GraphicsLayer::syncPosition(p);
    markPropertiesDirty();
}

void MonelGraphicsLayer::setAnchorPoint(const WebCore::FloatPoint3D& p)
{
    if (p == anchorPoint())
        return;
    WebCore::GraphicsLayer::setAnchorPoint(p);
    markPropertiesDirty();
}

void MonelGraphicsLayer::setSize(const WebCore::FloatSize& sz)
{
    if (sz == size())
        return;
    WebCore::GraphicsLayer::setSize(sz);
    markPropertiesDirty();
    if (drawsContent() || backgroundColor().isVisible() || m_solidColor.isVisible())
        markContentDirty();
}

void MonelGraphicsLayer::setBoundsOrigin(const WebCore::FloatPoint& origin)
{
    if (origin == boundsOrigin())
        return;
    WebCore::GraphicsLayer::setBoundsOrigin(origin);
    markPropertiesDirty();
}

void MonelGraphicsLayer::syncBoundsOrigin(const WebCore::FloatPoint& origin)
{
    if (origin == boundsOrigin())
        return;
    WebCore::GraphicsLayer::syncBoundsOrigin(origin);
    markPropertiesDirty();
}

void MonelGraphicsLayer::setTransform(const WebCore::TransformationMatrix& t)
{
    if (t == transform())
        return;
    WebCore::GraphicsLayer::setTransform(t);
    markPropertiesDirty();
}

void MonelGraphicsLayer::setChildrenTransform(const WebCore::TransformationMatrix& t)
{
    if (t == childrenTransform())
        return;
    WebCore::GraphicsLayer::setChildrenTransform(t);
    markPropertiesDirty();
}

void MonelGraphicsLayer::setMasksToBounds(bool masks)
{
    if (masks == masksToBounds())
        return;
    WebCore::GraphicsLayer::setMasksToBounds(masks);
    markPropertiesDirty();
}

void MonelGraphicsLayer::setDrawsContent(bool draws)
{
    if (draws == drawsContent())
        return;
    WebCore::GraphicsLayer::setDrawsContent(draws);
    markContentDirty();
}

void MonelGraphicsLayer::setContentsVisible(bool visible)
{
    if (visible == contentsAreVisible())
        return;
    WebCore::GraphicsLayer::setContentsVisible(visible);
    markContentDirty();
}

void MonelGraphicsLayer::setBackgroundColor(const WebCore::Color& color)
{
    if (color == backgroundColor())
        return;
    WebCore::GraphicsLayer::setBackgroundColor(color);
    markContentDirty();
}

void MonelGraphicsLayer::setOpacity(float opacity)
{
    if (opacity == this->opacity())
        return;
    WebCore::GraphicsLayer::setOpacity(opacity);
    markPropertiesDirty();
}

bool MonelGraphicsLayer::setFilters(const WebCore::FilterOperations& filters)
{
    if (!areFiltersCompositorSupported(filters)) {
        clearFilters();
        markPropertiesDirty();
        return false;
    }
    const bool changed = (filters != this->filters());
    const bool ok = WebCore::GraphicsLayer::setFilters(filters);
    if (changed)
        markPropertiesDirty();
    return ok;
}

bool MonelGraphicsLayer::setBackdropFilters(const WebCore::FilterOperations& filters)
{
    if (!areFiltersCompositorSupported(filters)) {
        clearBackdropFilters();
        markPropertiesDirty();
        return false;
    }
    const bool changed = (filters != this->backdropFilters());
    const bool ok = WebCore::GraphicsLayer::setBackdropFilters(filters);
    if (changed)
        markPropertiesDirty();
    return ok;
}

void MonelGraphicsLayer::setBlendMode(WebCore::BlendMode mode)
{
    if (mode == blendMode())
        return;
    WebCore::GraphicsLayer::setBlendMode(mode);
    markPropertiesDirty();
}

void MonelGraphicsLayer::setZPosition(float z)
{
    if (z == zPosition())
        return;
    WebCore::GraphicsLayer::setZPosition(z);
    markPropertiesDirty();
}

void MonelGraphicsLayer::setContentsRect(const WebCore::FloatRect& rect)
{
    if (rect == contentsRect())
        return;
    WebCore::GraphicsLayer::setContentsRect(rect);
    if (m_solidColor.isVisible())
        markContentDirty();
}

void MonelGraphicsLayer::setContentsClippingRect(const WebCore::FloatRoundedRect& rect)
{
    if (rect == contentsClippingRect())
        return;
    WebCore::GraphicsLayer::setContentsClippingRect(rect);
    markPropertiesDirty();
}

void MonelGraphicsLayer::setContentsRectClipsDescendants(bool clips)
{
    if (clips == contentsRectClipsDescendants())
        return;
    WebCore::GraphicsLayer::setContentsRectClipsDescendants(clips);
    markPropertiesDirty();
}

void MonelGraphicsLayer::setContentsToSolidColor(const WebCore::Color& color)
{
    if (color == m_solidColor)
        return;
    m_solidColor = color;
    markContentDirty();
}

bool MonelGraphicsLayer::isUnchangedCommittedVideoLayer() const
{
    if (!m_hadCommittedContent || m_videoToken == nullptr || drawsContent()
        || backgroundColor().isVisible() || m_solidColor.isVisible()) {
        return false;
    }
    MonelVideoSlotInfo slot;
    if (!lookupMonelVideoSlot(m_videoToken, slot)
        || slot.imageId == 0 || slot.width == 0 || slot.height == 0) {
        return false;
    }
    return slot.imageId == m_committedVideoImageId
        && slot.width == m_committedVideoWidth
        && slot.height == m_committedVideoHeight
        && size() == m_committedVideoSize
        && contentsRect() == m_committedVideoContentsRect;
}

void MonelGraphicsLayer::setContentsToPlatformLayer(PlatformLayer* layer, ContentsLayerPurpose purpose)
{
    const void* nextToken = (purpose == ContentsLayerPurpose::Media && layer != nullptr)
        ? static_cast<const void*>(layer)
        : nullptr;
    if (nextToken == m_videoToken) {
        if (nextToken == nullptr || isUnchangedCommittedVideoLayer())
            return;
    }
    m_videoToken = nextToken;
    m_committedVideoImageId = 0;
    markContentDirty();
}

void MonelGraphicsLayer::setContentsDisplayDelegate(RefPtr<WebCore::GraphicsLayerContentsDisplayDelegate>&&, ContentsLayerPurpose)
{
}

bool MonelGraphicsLayer::usesContentsLayer() const
{
    return m_videoToken != nullptr || m_solidColor.isVisible();
}

void MonelGraphicsLayer::setShadowPath(const WebCore::Path&)
{
}

void MonelGraphicsLayer::setNeedsDisplay()
{
    markContentDirty();
}

void MonelGraphicsLayer::setNeedsDisplayInRect(const WebCore::FloatRect& rect, ShouldClipToLayer clip)
{
    if (rect.isEmpty())
        return;
    if (clip == ShouldClipToLayer::Clip) {
        const auto& sz = size();
        WebCore::FloatRect clipped(0.0f, 0.0f, sz.width(), sz.height());
        clipped.intersect(rect);
        markContentDirtyInRect(clipped);
    } else {
        markContentDirtyInRect(rect);
    }
}

void MonelGraphicsLayer::setContentsNeedsDisplay()
{
    // Process 1 updates video textures in-place via ReplaceCachedImage, so a pure
    // video-slot layer does not need to re-emit UpdateContent when its slot ID,
    // dimensions, layer size, and contentsRect are unchanged.
    if (isUnchangedCommittedVideoLayer())
        return;
    markContentDirty();
}

bool MonelGraphicsLayer::addAnimation(
    const WebCore::GraphicsLayerKeyframeValueList& valueList,
    const WebCore::GraphicsLayerAnimation* animation,
    const String& animationName,
    double timeOffset)
{
    const auto prop = valueList.property();
    static const bool perfLog = std::getenv("MONEL_PERF_LOG") != nullptr;
    auto reject = [&](const char* reason) -> bool {
        if (perfLog) {
            std::fprintf(
                stderr,
                "[perf] addAnimation REJECT id=%llu name=%s prop=%d reason=%s\n",
                static_cast<unsigned long long>(m_layerId),
                animationName.utf8().data(),
                static_cast<int>(prop),
                reason);
        }
        return false;
    };
    if (!animation || animationName.isEmpty() || animation->isZeroDuration())
        return reject("empty_or_zero");
    const auto optDuration = animation->duration();
    if (!optDuration || !std::isfinite(*optDuration) || *optDuration <= 0.0)
        return reject("bad_duration");
    const double playbackRate = animation->playbackRate();
    if (!std::isfinite(playbackRate) || playbackRate <= 0.0)
        return reject("playback_rate");
    const double effectiveDuration = *optDuration / playbackRate;
    if (!std::isfinite(effectiveDuration) || effectiveDuration <= 0.0)
        return reject("bad_duration");
    if (animation->compositeOperation() != WebCore::CompositeOperation::Replace)
        return reject("composite_op");

    const bool isTransformLike = prop == WebCore::AnimatedProperty::Transform
        || prop == WebCore::AnimatedProperty::Translate
        || prop == WebCore::AnimatedProperty::Scale
        || prop == WebCore::AnimatedProperty::Rotate;
    if (!isTransformLike && prop != WebCore::AnimatedProperty::Opacity)
        return reject("unsupported_prop");

    const size_t count = valueList.size();
    if (count < 2 || count > Ipc::kMaxKeyframesPerAnimation)
        return reject("keyframe_count");

    const double iterCount = animation->iterationCount();
    const bool infinite = (iterCount == WebCore::GraphicsLayerAnimation::IterationCountInfinite);
    if (!infinite && (!std::isfinite(iterCount) || iterCount <= 0.0))
        return reject("iter_count");

    // WebCore KeyframeEffect::applyPendingAcceleratedActions() passes
    // timeOffset = currentTime - delay (already active elapsed time in animation
    // seconds, negative during the delay phase). Convert to wall-clock seconds
    // using playbackRate so elapsedSeconds never double-subtracts delay.
    const double safeOffset = std::isfinite(timeOffset) ? timeOffset : 0.0;
    const double effectiveOffset = safeOffset / playbackRate;

    Ipc::LayerTimingFunction defaultTiming;
    RefPtr<WebCore::TimingFunction> fallbackTf = animation->defaultTimingFunctionForKeyframes();
    if (!fallbackTf)
        fallbackTf = animation->timingFunction();
    if (!extractTimingFunction(fallbackTf.get(), defaultTiming))
        return reject("default_timing");

    std::vector<Ipc::LayerAnimationKeyframe> keyframes;
    keyframes.reserve(count);
    double prevKeyTime = -1.0;
    for (size_t i = 0; i < count; ++i) {
        const auto& rawVal = valueList.at(i);
        const double keyTime = rawVal.keyTime();
        if (!std::isfinite(keyTime) || keyTime < 0.0 || keyTime > 1.0 || keyTime < prevKeyTime)
            return reject("keytime");
        prevKeyTime = keyTime;

        Ipc::LayerTimingFunction kfTiming = defaultTiming;
        if (const auto* perKf = rawVal.timingFunction()) {
            if (!extractTimingFunction(perKf, kfTiming))
                return reject("kf_timing");
        }

        Ipc::LayerAnimationValue ipcVal;
        if (prop == WebCore::AnimatedProperty::Opacity) {
            if (!rawVal.isGraphicsLayerFloatAnimationValue())
                return reject("not_float");
            const float op = static_cast<const WebCore::GraphicsLayerFloatAnimationValue&>(rawVal).value();
            if (!std::isfinite(op))
                return reject("nonfinite_op");
            ipcVal.kind = Ipc::LayerAnimationValueKind::Opacity;
            ipcVal.opacity = std::clamp(op, 0.0f, 1.0f);
        } else {
            if (!rawVal.isGraphicsLayerTransformAnimationValue())
                return reject("not_transform");
            const auto& ops = static_cast<const WebCore::GraphicsLayerTransformAnimationValue&>(rawVal).value();
            WebCore::TransformationMatrix mat;
            for (size_t opIdx = 0; opIdx < ops.size(); ++opIdx)
                ops[opIdx]->apply(mat);
            if (!decompose2dTransform(mat, ipcVal))
                return reject("decompose_2d");
        }

        keyframes.push_back(Ipc::LayerAnimationKeyframe { keyTime, ipcVal, kfTiming });
    }

    // Replace existing animation with the same name+property, respecting cap.
    std::erase_if(m_animations, [&](const ActiveAnimation& existing) {
        return existing.name == animationName && existing.property == prop;
    });
    if (m_animations.size() >= Ipc::kMaxAnimationsPerLayer)
        return reject("max_anims");

    const bool isPaused = animation->playState() == WebCore::GraphicsLayerAnimation::PlayState::Paused;
    ActiveAnimation entry;
    entry.name = animationName;
    entry.property = prop;
    entry.durationSeconds = effectiveDuration;
    entry.playbackRate = playbackRate;
    entry.iterationCount = infinite ? -1.0 : iterCount;
    entry.direction = toIpcDirection(animation->direction());
    entry.fillMode = toIpcFillMode(animation->fillMode());
    entry.startTime = MonotonicTime::now() - Seconds(effectiveOffset);
    entry.paused = isPaused;
    entry.pausedOffsetSeconds = effectiveOffset;
    entry.needsStartNotification = true;
    entry.keyframes = std::move(keyframes);

    m_animations.push_back(std::move(entry));
    markPropertiesDirty();
    if (perfLog) {
        std::fprintf(
            stderr,
            "[perf] addAnimation ACCEPT id=%llu name=%s prop=%d dur=%.3f rate=%.3f offset=%.3f kfs=%zu paused=%d\n",
            static_cast<unsigned long long>(m_layerId),
            animationName.utf8().data(),
            static_cast<int>(prop),
            effectiveDuration,
            playbackRate,
            effectiveOffset,
            m_animations.back().keyframes.size(),
            isPaused ? 1 : 0);
    }
    return true;
}

void MonelGraphicsLayer::pauseAnimation(const String& animationName, double timeOffset)
{
    bool changed = false;
    const double safeOffset = std::isfinite(timeOffset) ? timeOffset : 0.0;
    for (auto& anim : m_animations) {
        if (anim.name == animationName) {
            anim.paused = true;
            anim.pausedOffsetSeconds = safeOffset / anim.playbackRate;
            changed = true;
        }
    }
    if (changed)
        markPropertiesDirty();
}

void MonelGraphicsLayer::removeAnimation(const String& animationName, std::optional<WebCore::AnimatedProperty> prop)
{
    const size_t before = m_animations.size();
    std::erase_if(m_animations, [&](const ActiveAnimation& anim) {
        return anim.name == animationName && (!prop || anim.property == *prop);
    });
    if (m_animations.size() != before)
        markPropertiesDirty();
}

void MonelGraphicsLayer::suspendAnimations(MonotonicTime time)
{
    WebCore::GraphicsLayer::suspendAnimations(time);
    if (m_animationsSuspended)
        return;
    m_animationsSuspended = true;
    m_suspendedAt = time;
    if (!m_animations.empty())
        markPropertiesDirty();
}

void MonelGraphicsLayer::resumeAnimations()
{
    WebCore::GraphicsLayer::resumeAnimations();
    if (!m_animationsSuspended)
        return;
    const Seconds delta = MonotonicTime::now() - m_suspendedAt;
    m_animationsSuspended = false;
    for (auto& anim : m_animations) {
        if (!anim.paused)
            anim.startTime += delta;
    }
    if (!m_animations.empty())
        markPropertiesDirty();
}

void MonelGraphicsLayer::flushAnimationNotifications()
{
    const MonotonicTime now = MonotonicTime::now();
    for (auto& anim : m_animations) {
        if (anim.needsStartNotification) {
            anim.needsStartNotification = false;
            client().notifyAnimationStarted(this, anim.name, now);
        }
    }
}

Ipc::LayerProperties MonelGraphicsLayer::extractProperties() const
{
    Ipc::LayerProperties props;

    const auto& pos = position();
    const auto& sz = size();
    props.bounds = Ipc::RectF64 {
        finiteOr(pos.x(), 0.0),
        finiteOr(pos.y(), 0.0),
        std::max(0.0, finiteOr(sz.width(), 0.0)),
        std::max(0.0, finiteOr(sz.height(), 0.0))
    };

    const auto& ap = anchorPoint();
    props.anchorPoint[0] = finiteOr(ap.x(), 0.5);
    props.anchorPoint[1] = finiteOr(ap.y(), 0.5);

    if (hasNonIdentityTransform()) {
        const auto affine = transform().toAffineTransform();
        if (std::isfinite(affine.a()) && std::isfinite(affine.b())
            && std::isfinite(affine.c()) && std::isfinite(affine.d())
            && std::isfinite(affine.e()) && std::isfinite(affine.f())) {
            props.transform = Ipc::Transform2d {
                affine.a(), affine.b(),
                affine.c(), affine.d(),
                affine.e(), affine.f()
            };
        }
    }

    const auto& origin = boundsOrigin();
    props.scrollOffset[0] = finiteOr(origin.x(), 0.0);
    props.scrollOffset[1] = finiteOr(origin.y(), 0.0);

    props.opacity = std::clamp(finiteOrF(opacity(), 1.0f), 0.0f, 1.0f);
    props.blendMode = toIpcLayerBlendMode(blendMode());
    props.masksToBounds = masksToBounds();

    if (contentsRectClipsDescendants() || masksToBounds())
        props.roundedClip = extractRoundedClip(contentsClippingRect());

    props.blurSigma = extractBlurSigma(filters());
    props.backdropBlurSigma = extractBlurSigma(backdropFilters());
    // WebCore already maintains children() in exact CSS paint order; keep zOrder 0
    // so Process 1's stable sort preserves WebCore's exact child ordering.
    props.zOrder = 0;

    if (!m_animations.empty()) {
        const MonotonicTime now = m_animationsSuspended ? m_suspendedAt : MonotonicTime::now();
        props.animations.reserve(m_animations.size());
        for (const auto& anim : m_animations) {
            Ipc::LayerAnimation out;
            out.durationSeconds = anim.durationSeconds;
            out.iterationCount = anim.iterationCount;
            out.direction = anim.direction;
            out.fillMode = anim.fillMode;
            out.paused = anim.paused || m_animationsSuspended;
            out.elapsedSeconds = anim.paused
                ? anim.pausedOffsetSeconds
                : (now - anim.startTime).seconds();
            out.keyframes = anim.keyframes;
            props.animations.push_back(std::move(out));
        }
    }

    return props;
}

void MonelGraphicsLayer::updatePageTiles(const WebCore::IntRect& viewport, double scale)
{
    std::vector<PageTile> previous = std::move(m_pageTiles);
    m_pageTiles.clear();
    const auto& sz = size();
    if (sz.isEmpty() || viewport.isEmpty())
        return;
    const WebCore::IntRect layerBounds(
        0, 0,
        static_cast<int>(std::ceil(sz.width())),
        static_cast<int>(std::ceil(sz.height())));
    if (layerBounds.isEmpty())
        return;

    // Tile edge in logical units, capped so the rasterized tile stays under
    // the packed picture dimension limit at the current contents scale.
    const int maxEdge = std::max(1, static_cast<int>(Ipc::kMaxViewportDim / std::max(1.0, scale)));
    const int tileW = std::clamp(viewport.width(), 1, maxEdge);
    const int tileH = std::clamp(viewport.height(), 1, maxEdge);

    // Resident coverage: the viewport plus one tile of overscan per side,
    // aligned to tile-size multiples and clipped to the layer extent.
    WebCore::IntRect coverage = viewport;
    coverage.inflateX(tileW);
    coverage.inflateY(tileH);
    coverage.intersect(layerBounds);
    if (coverage.isEmpty())
        return;
    const int col0 = coverage.x() / tileW;
    const int row0 = coverage.y() / tileH;
    const int col1 = (coverage.maxX() - 1) / tileW;
    const int row1 = (coverage.maxY() - 1) / tileH;

    // Every cell of the intersected rectangle in stable row-major order; a
    // stable rect keeps its id so pure grid shifts reuse the live tile layer.
    m_pageTiles.reserve((row1 - row0 + 1) * (col1 - col0 + 1));
    for (int row = row0; row <= row1; ++row) {
        for (int col = col0; col <= col1; ++col) {
            WebCore::IntRect rect(col * tileW, row * tileH, tileW, tileH);
            rect.intersect(layerBounds);
            if (rect.isEmpty())
                continue;
            PageTile tile;
            tile.rect = rect;
            for (const auto& old : previous) {
                if (old.rect == rect) {
                    tile.id = old.id;
                    tile.hadCommittedContent = old.hadCommittedContent;
                    break;
                }
            }
            if (tile.id == 0)
                tile.id = allocateSyntheticLayerId();
            m_pageTiles.push_back(tile);
        }
    }
}

void MonelGraphicsLayer::markPageTileCommitted(uint64_t tileId, bool hasContent)
{
    for (auto& tile : m_pageTiles) {
        if (tile.id == tileId) {
            tile.hadCommittedContent = hasContent;
            return;
        }
    }
}

Ipc::LayerContentKind MonelGraphicsLayer::paintContent(
    uint64_t pageId,
    uint64_t generation,
    Ipc::IpcWriter& writer,
    FontRegistrationCache& fontCache,
    ImageRegistrationCache& imageCache,
    std::vector<uint8_t>& scratchPackedOps,
    std::optional<WebCore::IntRect> tileRect) const
{
    if (!contentsAreVisible())
        return Ipc::LayerContentNone {};

    const WebCore::FloatSize sz = tileRect
        ? WebCore::FloatSize(static_cast<float>(tileRect->width()), static_cast<float>(tileRect->height()))
        : size();
    if (!std::isfinite(sz.width()) || !std::isfinite(sz.height()) || sz.width() <= 0.0f || sz.height() <= 0.0f)
        return Ipc::LayerContentNone {};

    const bool hasBg = !tileRect && backgroundColor().isVisible();
    const bool hasSolid = !tileRect && m_solidColor.isVisible();
    MonelVideoSlotInfo videoSlot;
    const bool hasVideoSlot = !tileRect
        && m_videoToken != nullptr
        && lookupMonelVideoSlot(m_videoToken, videoSlot)
        && videoSlot.imageId != 0
        && videoSlot.width > 0
        && videoSlot.height > 0;
    if (!tileRect && !drawsContent() && !hasBg && !hasSolid && !hasVideoSlot)
        return Ipc::LayerContentNone {};

    const WebCore::FloatRect localBounds(0.0f, 0.0f, sz.width(), sz.height());
    if (hasVideoSlot && !drawsContent() && !hasBg && !hasSolid) {
        m_committedVideoImageId = videoSlot.imageId;
        m_committedVideoWidth = videoSlot.width;
        m_committedVideoHeight = videoSlot.height;
        m_committedVideoSize = sz;
        m_committedVideoContentsRect = contentsRect();
        const auto cr = contentsRect();
        const bool fillsBounds = cr.isEmpty()
            || (std::abs(cr.x()) <= 0.5f
                && std::abs(cr.y()) <= 0.5f
                && std::abs(cr.width() - localBounds.width()) <= 0.5f
                && std::abs(cr.height() - localBounds.height()) <= 0.5f);
        if (fillsBounds) {
            Ipc::LayerContentExternalSlot slot;
            slot.imageId = videoSlot.imageId;
            slot.srcSize[0] = std::clamp(videoSlot.width, 1u, Ipc::kMaxViewportDim);
            slot.srcSize[1] = std::clamp(videoSlot.height, 1u, Ipc::kMaxViewportDim);
            slot.sampling = Ipc::ImageSampling::Linear;
            return slot;
        }
    } else {
        m_committedVideoImageId = 0;
    }

    const uint32_t contentW = std::clamp<uint32_t>(
        static_cast<uint32_t>(std::ceil(sz.width())),
        1u,
        Ipc::kMaxViewportDim);
    const uint32_t contentH = std::clamp<uint32_t>(
        static_cast<uint32_t>(std::ceil(sz.height())),
        1u,
        Ipc::kMaxViewportDim);

    MonelIpcGraphicsContext context(
        localBounds,
        pageId,
        generation,
        writer,
        fontCache,
        imageCache,
        scratchPackedOps);

    if (hasBg)
        context.fillRect(localBounds, backgroundColor());
    if (hasSolid) {
        const auto solidRect = contentsRect().isEmpty() ? localBounds : contentsRect();
        context.fillRect(solidRect, m_solidColor);
    }
    if (hasVideoSlot) {
        const auto videoRect = contentsRect().isEmpty() ? localBounds : contentsRect();
        context.drawExternalImage(videoSlot.imageId, videoSlot.width, videoSlot.height, videoRect);
    }
    if (tileRect) {
        // Tile-local origin: content is painted in document coordinates, so
        // shift the tile's document rect to the tile's [0, w/h] local space.
        ActiveMonelIpcGraphicsContextScope activeScope(&context);
        context.translate(
            -static_cast<float>(tileRect->x()),
            -static_cast<float>(tileRect->y()));
        paintGraphicsLayerContents(context, WebCore::FloatRect(*tileRect));
    } else if (drawsContent()) {
        ActiveMonelIpcGraphicsContextScope activeScope(&context);
        paintGraphicsLayerContents(context, localBounds);
    }

    auto packedSpan = context.finishPackedOps();
    const uint32_t opCount = context.opCount();
    if (opCount == 0 || packedSpan.size() < 4)
        return Ipc::LayerContentNone {};

    static const bool perfLog = std::getenv("MONEL_PERF_LOG") != nullptr;
    if (perfLog) {
        static std::atomic<uint64_t> dirtyPaintSeq { 0 };
        const uint64_t seq = dirtyPaintSeq.fetch_add(1, std::memory_order_relaxed);
        if (seq < 60 || (seq % 30) == 0) {
            const auto cr = contentsRect();
            std::fprintf(
                stderr,
                "[perf] dirty_layer id=%llu size=%.0fx%.0f ops=%u bytes=%zu video=%d draws=%d bg=%d solid=%d cr=(%.0f,%.0f %.0fx%.0f)\n",
                static_cast<unsigned long long>(m_layerId),
                sz.width(),
                sz.height(),
                opCount,
                packedSpan.size(),
                hasVideoSlot ? 1 : 0,
                drawsContent() ? 1 : 0,
                hasBg ? 1 : 0,
                hasSolid ? 1 : 0,
                cr.x(),
                cr.y(),
                cr.width(),
                cr.height());
        }
    }

    Ipc::LayerContentPicturePacked picture;
    picture.packedOps.assign(packedSpan.begin(), packedSpan.end());
    picture.opCount = opCount;
    picture.contentSize[0] = contentW;
    picture.contentSize[1] = contentH;
    return picture;
}

MonelGraphicsLayerFactory::MonelGraphicsLayerFactory(MonelGraphicsLayer::DirtyCallback onDirty)
    : m_onDirty(std::move(onDirty))
{
}

Ref<WebCore::GraphicsLayer> MonelGraphicsLayerFactory::createGraphicsLayer(
    WebCore::GraphicsLayer::Type type,
    WebCore::GraphicsLayerClient& client)
{
    return MonelGraphicsLayer::create(type, client, m_onDirty);
}

uint64_t allocateSyntheticLayerId()
{
    return liveLayerRegistry().nextLayerId.fetch_add(1, std::memory_order_relaxed);
}

// Each scroll offset is local to its document. Using the main viewport for
// a child frame drops visible tiles when the two frames scroll independently.
static void updateFrameTiles(WebCore::LocalFrame& mainFrame, double contentsScale)
{
    for (WebCore::Frame* frame = &mainFrame; frame; frame = frame->tree().traverseNext(&mainFrame)) {
        auto* local = dynamicDowncast<WebCore::LocalFrame>(frame);
        auto* view = local ? local->view() : nullptr;
        auto* renderer = view ? view->renderView() : nullptr;
        auto* layer = renderer ? renderer->layer() : nullptr;
        auto* backing = layer ? layer->backing() : nullptr;
        if (!backing || !backing->isFrameLayerWithTiledBacking())
            continue;
        if (auto* page = MonelGraphicsLayer::from(backing->graphicsLayer()))
            page->updatePageTiles({ view->scrollOffset(), view->visibleContentRectIncludingScrollbars().size() }, contentsScale);
    }
}

bool collectRetainedLayerTreeCommit(
    const std::vector<WebCore::GraphicsLayer*>& rootLayers,
    uint64_t rootWindowLayerId,
    WebCore::LocalFrame& mainFrame,
    uint32_t viewportWidth,
    uint32_t viewportHeight,
    double contentsScale,
    bool rootWindowPropertiesDirty,
    std::optional<Ipc::LayerContentKind>&& rootWindowContent,
    bool& rootWindowHadContent,
    std::unordered_set<uint64_t>& liveLayerIds,
    uint64_t pageId,
    uint64_t generation,
    Ipc::IpcWriter& writer,
    FontRegistrationCache& fontCache,
    ImageRegistrationCache& imageCache,
    std::vector<uint8_t>& scratchPackedOps,
    std::vector<uint64_t>& outRootIds,
    std::vector<Ipc::LayerMutation>& outMutations)
{
    outRootIds.clear();
    outMutations.clear();
    updateFrameTiles(mainFrame, contentsScale);

    std::vector<MonelGraphicsLayer*> reachableOrder;
    std::vector<MonelGraphicsLayer*> pageTiledLayers;
    std::unordered_set<uint64_t> reachableIds;
    std::unordered_map<uint64_t, std::vector<uint64_t>> currentChildrenById;

    // Reserve optional synthetic root-window layer first (paints non-composited
    // RenderView background/flow content behind composited GraphicsLayers when
    // WebCore's RenderLayerBacking::paintsIntoWindow() is true).
    if (rootWindowLayerId != 0) {
        reachableIds.insert(rootWindowLayerId);
        outRootIds.push_back(rootWindowLayerId);
    }

    // Reserve root GraphicsLayer IDs so no descendant can ever claim a root as its child.
    for (auto* rawRoot : rootLayers) {
        auto* root = MonelGraphicsLayer::from(rawRoot);
        if (!root)
            continue;
        const uint64_t id = root->layerId();
        if (id == 0 || !reachableIds.insert(id).second)
            continue;
        if (reachableIds.size() > Ipc::kMaxLayersPerPage || outRootIds.size() >= Ipc::kMaxLayerChildren)
            return false;
        outRootIds.push_back(id);
    }

    // BFS/DFS from roots to build reachableOrder and unique single-parent child lists.
    std::vector<MonelGraphicsLayer*> queue;
    queue.reserve(outRootIds.size());
    std::unordered_set<uint64_t> queuedRootIds;
    for (auto* rawRoot : rootLayers) {
        auto* root = MonelGraphicsLayer::from(rawRoot);
        if (root && queuedRootIds.insert(root->layerId()).second)
            queue.push_back(root);
    }

    for (size_t idx = 0; idx < queue.size(); ++idx) {
        MonelGraphicsLayer* layer = queue[idx];
        reachableOrder.push_back(layer);

        std::vector<uint64_t> childIds;
        if (layer->isPageTiledBacking()) {
            pageTiledLayers.push_back(layer);
            // Resident page tiles render below real children, inside the
            // layer's proper scroll subtree.
            const auto& tiles = layer->pageTiles();
            childIds.reserve(tiles.size());
            for (const auto& tile : tiles) {
                if (!reachableIds.insert(tile.id).second)
                    continue;
                if (reachableIds.size() > Ipc::kMaxLayersPerPage || childIds.size() >= Ipc::kMaxLayerChildren)
                    return false;
                childIds.push_back(tile.id);
            }
        }
        const auto& children = layer->children();
        childIds.reserve(childIds.size() + children.size());
        for (const auto& childRef : children) {
            auto* child = MonelGraphicsLayer::from(childRef.ptr());
            if (!child)
                continue;
            const uint64_t childId = child->layerId();
            if (childId == 0 || childId == layer->layerId())
                continue;
            if (!reachableIds.insert(childId).second)
                continue;
            if (reachableIds.size() > Ipc::kMaxLayersPerPage || childIds.size() >= Ipc::kMaxLayerChildren)
                return false;
            childIds.push_back(childId);
            queue.push_back(child);
        }
        currentChildrenById.emplace(layer->layerId(), std::move(childIds));
    }

    // Track which layers were already live before this commit so newly created
    // layers do not emit redundant UpdateProperties in Phase D.
    std::unordered_set<uint64_t> newlyCreatedIds;

    // Phase A: Destroy layers no longer reachable from roots.
    std::vector<uint64_t> toDestroy;
    for (uint64_t existingId : liveLayerIds) {
        if (!reachableIds.contains(existingId))
            toDestroy.push_back(existingId);
    }
    for (uint64_t deadId : toDestroy) {
        if (outMutations.size() >= Ipc::kMaxLayerMutationsPerCommit)
            return false;
        outMutations.push_back(Ipc::LayerMutationDestroy { deadId });
    }

    // Phase B: Create newly reachable layers (parent_id = None; parent links applied in Phase C).
    auto makeRootWindowProps = [&]() -> Ipc::LayerProperties {
        Ipc::LayerProperties props;
        props.bounds = Ipc::RectF64 { 0.0, 0.0, static_cast<double>(viewportWidth), static_cast<double>(viewportHeight) };
        props.anchorPoint[0] = 0.0;
        props.anchorPoint[1] = 0.0;
        props.opacity = 1.0f;
        props.blendMode = Ipc::BlendMode::Normal;
        props.masksToBounds = true;
        props.zOrder = 0;
        return props;
    };

    const bool rootWindowIsNew = rootWindowLayerId != 0 && !liveLayerIds.contains(rootWindowLayerId);
    if (rootWindowIsNew) {
        if (outMutations.size() >= Ipc::kMaxLayerMutationsPerCommit)
            return false;
        outMutations.push_back(Ipc::LayerMutationCreate {
            rootWindowLayerId,
            std::nullopt,
            makeRootWindowProps()
        });
        newlyCreatedIds.insert(rootWindowLayerId);
    }

    for (auto* layer : reachableOrder) {
        const uint64_t id = layer->layerId();
        if (liveLayerIds.contains(id))
            continue;
        if (outMutations.size() >= Ipc::kMaxLayerMutationsPerCommit)
            return false;
        outMutations.push_back(Ipc::LayerMutationCreate {
            id,
            std::nullopt,
            layer->extractProperties()
        });
        newlyCreatedIds.insert(id);
    }

    // Resident page tiles are synthetic retained layers: a tile sits at its
    // document rect inside the PageTiledBacking layer, masks to its own
    // bounds, and carries no parent link (Phase C attaches it).
    auto makePageTileProps = [](const WebCore::IntRect& rect) -> Ipc::LayerProperties {
        Ipc::LayerProperties props;
        props.bounds = Ipc::RectF64 {
            static_cast<double>(rect.x()),
            static_cast<double>(rect.y()),
            static_cast<double>(rect.width()),
            static_cast<double>(rect.height())
        };
        props.anchorPoint[0] = 0.0;
        props.anchorPoint[1] = 0.0;
        props.opacity = 1.0f;
        props.blendMode = Ipc::BlendMode::Normal;
        props.masksToBounds = true;
        props.zOrder = 0;
        return props;
    };
    for (auto* layer : pageTiledLayers) {
        for (const auto& tile : layer->pageTiles()) {
            if (liveLayerIds.contains(tile.id))
                continue;
            if (outMutations.size() >= Ipc::kMaxLayerMutationsPerCommit)
                return false;
            outMutations.push_back(Ipc::LayerMutationCreate {
                tile.id,
                std::nullopt,
                makePageTileProps(tile.rect)
            });
            newlyCreatedIds.insert(tile.id);
        }
    }

    // Phase C: SetChildren for any layer whose ordered child list changed.
    for (auto* layer : reachableOrder) {
        const uint64_t id = layer->layerId();
        const auto& newChildren = currentChildrenById[id];
        const bool isNew = newlyCreatedIds.contains(id);
        const bool childrenChanged = isNew
            ? !newChildren.empty()
            : (newChildren != layer->committedChildIds());
        if (childrenChanged) {
            if (outMutations.size() >= Ipc::kMaxLayerMutationsPerCommit)
                return false;
            outMutations.push_back(Ipc::LayerMutationSetChildren { id, newChildren });
        }
    }

    // Phase D: UpdateProperties for existing layers with dirty properties (zero repaint!).
    if (rootWindowLayerId != 0 && !rootWindowIsNew && rootWindowPropertiesDirty) {
        if (outMutations.size() >= Ipc::kMaxLayerMutationsPerCommit)
            return false;
        outMutations.push_back(Ipc::LayerMutationUpdateProperties {
            rootWindowLayerId,
            makeRootWindowProps()
        });
    }

    for (auto* layer : reachableOrder) {
        const uint64_t id = layer->layerId();
        if (newlyCreatedIds.contains(id) || !layer->isPropertiesDirty())
            continue;
        if (outMutations.size() >= Ipc::kMaxLayerMutationsPerCommit)
            return false;
        outMutations.push_back(Ipc::LayerMutationUpdateProperties {
            id,
            layer->extractProperties()
        });
    }

    // Phase E: UpdateContent ONLY for layers with dirty content (respecting message budget).
    size_t accumulatedContentBytes = 0;
    constexpr size_t kMaxContentPayloadBytes = Ipc::kMaxMessageBytes - (256u * 1024u);

    // Emits one UpdateContent under both budgets: a None content clears the
    // layer only when a previous commit gave it content. `hadContent` must
    // already account for whether the layer existed before this commit.
    auto appendContent = [&](uint64_t id, bool hadContent, Ipc::LayerContentKind&& content) -> bool {
        if (std::holds_alternative<Ipc::LayerContentNone>(content)) {
            if (!hadContent)
                return true;
            if (outMutations.size() >= Ipc::kMaxLayerMutationsPerCommit)
                return false;
            outMutations.push_back(Ipc::LayerMutationUpdateContent { id, std::move(content) });
            return true;
        }
        size_t contentBytes = 64u;
        if (const auto* pic = std::get_if<Ipc::LayerContentPicturePacked>(&content))
            contentBytes += pic->packedOps.size();
        if (accumulatedContentBytes + contentBytes > kMaxContentPayloadBytes)
            return false;
        if (outMutations.size() >= Ipc::kMaxLayerMutationsPerCommit)
            return false;
        accumulatedContentBytes += contentBytes;
        outMutations.push_back(Ipc::LayerMutationUpdateContent { id, std::move(content) });
        return true;
    };

    std::vector<std::pair<MonelGraphicsLayer*, bool>> paintedContentFlags;
    paintedContentFlags.reserve(reachableOrder.size());

    bool nextRootWindowHadContent = rootWindowHadContent;
    if (rootWindowLayerId != 0 && rootWindowContent.has_value()) {
        nextRootWindowHadContent = !std::holds_alternative<Ipc::LayerContentNone>(*rootWindowContent);
        if (!appendContent(rootWindowLayerId, !rootWindowIsNew && rootWindowHadContent, std::move(*rootWindowContent)))
            return false;
    }

    for (auto* layer : reachableOrder) {
        const uint64_t id = layer->layerId();
        const bool isNew = newlyCreatedIds.contains(id);
        // A PageTiledBacking layer never emits monolithic content: its pixels
        // live in the resident tile nodes below it.
        if (layer->isPageTiledBacking())
            continue;
        if (!isNew && !layer->isContentDirty())
            continue;

        auto content = layer->paintContent(pageId, generation, writer, fontCache, imageCache, scratchPackedOps);
        const bool hasContent = !std::holds_alternative<Ipc::LayerContentNone>(content);
        if (!appendContent(id, !isNew && layer->hadCommittedContent(), std::move(content)))
            return false;
        paintedContentFlags.emplace_back(layer, hasContent);
    }

    // Resident tiles re-record only when newly added or when the page layer's
    // invalidated region touches them; pure scrolling leaves tiles untouched.
    std::vector<std::tuple<MonelGraphicsLayer*, uint64_t, bool>> paintedTileFlags;
    for (auto* layer : pageTiledLayers) {
        const auto& dirtyRect = layer->contentDirtyRect();
        for (const auto& tile : layer->pageTiles()) {
            const bool isNew = newlyCreatedIds.contains(tile.id);
            const bool invalidated = layer->isContentDirty()
                && (dirtyRect.isEmpty() || dirtyRect.intersects(WebCore::FloatRect(tile.rect)));
            if (!isNew && !invalidated)
                continue;
            auto content = layer->paintContent(
                pageId, generation, writer, fontCache, imageCache,
                scratchPackedOps, tile.rect);
            const bool hasContent = !std::holds_alternative<Ipc::LayerContentNone>(content);
            if (!appendContent(tile.id, tile.hadCommittedContent, std::move(content)))
                return false;
            paintedTileFlags.emplace_back(layer, tile.id, hasContent);
        }
    }

    // Commit local dirty state ONLY once all bounds checks succeeded.
    for (uint64_t deadId : toDestroy)
        liveLayerIds.erase(deadId);
    for (uint64_t newId : newlyCreatedIds)
        liveLayerIds.insert(newId);
    for (auto* layer : reachableOrder) {
        layer->clearPropertiesDirty();
        layer->clearChildrenDirty();
        layer->setCommittedChildIds(currentChildrenById[layer->layerId()]);
        layer->flushAnimationNotifications();
    }
    for (const auto& [layer, hasContent] : paintedContentFlags) {
        layer->clearContentDirty();
        layer->setHadCommittedContent(hasContent);
    }
    for (auto* layer : pageTiledLayers) {
        layer->clearContentDirty();
        layer->clearContentDirtyRect();
    }
    for (const auto& [layer, tileId, hasContent] : paintedTileFlags)
        layer->markPageTileCommitted(tileId, hasContent);
    rootWindowHadContent = nextRootWindowHadContent;

    return true;
}

} // namespace Monel
