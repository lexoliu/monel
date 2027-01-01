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

#pragma once

#include "IpcProtocol.h"

#include <WebCore/Color.h>
#include <WebCore/FloatRect.h>
#include <WebCore/GraphicsLayer.h>
#include <WebCore/GraphicsLayerFactory.h>
#include <WebCore/IntRect.h>
#include <cstdint>
#include <functional>
#include <optional>
#include <unordered_set>
#include <vector>
#include <wtf/MonotonicTime.h>
#include <wtf/Ref.h>
#include <wtf/text/WTFString.h>

namespace Monel {

struct FontRegistrationCache;
struct ImageRegistrationCache;

class MonelGraphicsLayer final : public WebCore::GraphicsLayer {
public:
    using DirtyCallback = std::function<void()>;

    static Ref<MonelGraphicsLayer> create(Type, WebCore::GraphicsLayerClient&, DirtyCallback onDirty = { });
    ~MonelGraphicsLayer() final;

    // Safe lookup without RTTI (-fno-rtti compatible).
    static MonelGraphicsLayer* from(WebCore::GraphicsLayer* layer);

    uint64_t layerId() const { return m_layerId; }
    bool isPropertiesDirty() const { return m_propertiesDirty; }
    bool isChildrenDirty() const { return m_childrenDirty; }
    bool isContentDirty() const { return m_contentDirty; }
    bool hadCommittedContent() const { return m_hadCommittedContent; }
    const std::vector<uint64_t>& committedChildIds() const { return m_committedChildIds; }

    void clearPropertiesDirty() { m_propertiesDirty = false; }
    void clearChildrenDirty() { m_childrenDirty = false; }
    void clearContentDirty() { m_contentDirty = false; }
    void setHadCommittedContent(bool had) { m_hadCommittedContent = had; }
    void setCommittedChildIds(std::vector<uint64_t> ids) { m_committedChildIds = std::move(ids); }
    void clearCommittedChildIds() { m_committedChildIds.clear(); }
    void clearDirtyCallback() { m_onDirty = { }; }

    // A resident raster tile under a scrolling layer: the tile id is a
    // synthetic retained layer id and rect is in the page layer's document
    // coordinates. Stable rects keep their id across commits.
    struct PageTile {
        uint64_t id { 0 };
        WebCore::IntRect rect;
        bool hadCommittedContent { false };
    };

    bool isPageTiledBacking() const { return type() == Type::PageTiledBacking; }
    bool isOverflowBacking() const
    {
        return type() == Type::ScrolledContents && parent() && parent()->type() == Type::ScrollContainer;
    }
    bool usesResidentTiles() const { return isPageTiledBacking() || isOverflowBacking(); }
    const std::vector<PageTile>& pageTiles() const { return m_pageTiles; }
    // Recomputes the resident tile grid (viewport plus one tile of overscan
    // per side) for the current document-space viewport. `scale` is the page
    // contents scale used to cap tile edges under the packed picture
    // dimension limit.
    void updatePageTiles(const WebCore::IntRect& viewport, double scale);
    void markPageTileCommitted(uint64_t tileId, bool hasContent);
    // Union of rects invalidated since the last commit; non-empty whenever
    // content is dirty.
    const WebCore::FloatRect& contentDirtyRect() const { return m_contentDirtyRect; }
    void clearContentDirtyRect() { m_contentDirtyRect = WebCore::FloatRect(); }

    Ipc::LayerProperties extractProperties() const;
    Ipc::LayerContentKind paintContent(
        uint64_t pageId,
        uint64_t generation,
        Ipc::IpcWriter& writer,
        FontRegistrationCache& fontCache,
        ImageRegistrationCache& imageCache,
        std::vector<uint8_t>& scratchPackedOps,
        std::optional<WebCore::IntRect> tileRect = std::nullopt) const;

    // WebCore::GraphicsLayer overrides
    bool setChildren(Vector<Ref<WebCore::GraphicsLayer>>&&) final;
    void addChild(Ref<WebCore::GraphicsLayer>&&) final;
    void addChildAtIndex(Ref<WebCore::GraphicsLayer>&&, int index) final;
    void addChildAbove(Ref<WebCore::GraphicsLayer>&&, WebCore::GraphicsLayer* sibling) final;
    void addChildBelow(Ref<WebCore::GraphicsLayer>&&, WebCore::GraphicsLayer* sibling) final;
    bool replaceChild(WebCore::GraphicsLayer* oldChild, Ref<WebCore::GraphicsLayer>&& newChild) final;
    void willModifyChildren() final;

    void setPosition(const WebCore::FloatPoint&) final;
    void setApproximatePosition(const WebCore::FloatPoint&) final;
    void syncPosition(const WebCore::FloatPoint&) final;
    void setAnchorPoint(const WebCore::FloatPoint3D&) final;
    void setSize(const WebCore::FloatSize&) final;
    void setBoundsOrigin(const WebCore::FloatPoint&) final;
    void syncBoundsOrigin(const WebCore::FloatPoint&) final;
    void setTransform(const WebCore::TransformationMatrix&) final;
    void setChildrenTransform(const WebCore::TransformationMatrix&) final;
    void setMasksToBounds(bool) final;
    void setDrawsContent(bool) final;
    void setContentsVisible(bool) final;
    void setBackgroundColor(const WebCore::Color&) final;
    void setOpacity(float) final;
    bool setFilters(const WebCore::FilterOperations&) final;
    bool setBackdropFilters(const WebCore::FilterOperations&) final;
    void setBlendMode(WebCore::BlendMode) final;
    void setZPosition(float) final;
    void setContentsRect(const WebCore::FloatRect&) final;
    void setContentsClippingRect(const WebCore::FloatRoundedRect&) final;
    void setContentsRectClipsDescendants(bool) final;
    void setContentsToSolidColor(const WebCore::Color&) final;
    void setContentsToPlatformLayer(PlatformLayer*, ContentsLayerPurpose) final;
    void setContentsDisplayDelegate(RefPtr<WebCore::GraphicsLayerContentsDisplayDelegate>&&, ContentsLayerPurpose) final;
    bool usesContentsLayer() const final;
    void setShadowPath(const WebCore::Path&) final;

    void setNeedsDisplay() final;
    void setNeedsDisplayInRect(const WebCore::FloatRect&, ShouldClipToLayer = ShouldClipToLayer::Clip) final;
    void setContentsNeedsDisplay() final;

    bool addAnimation(const WebCore::GraphicsLayerKeyframeValueList&, const WebCore::GraphicsLayerAnimation*, const String& animationName, double timeOffset) final;
    void pauseAnimation(const String& animationName, double timeOffset) final;
    void removeAnimation(const String& animationName, std::optional<WebCore::AnimatedProperty>) final;
    void suspendAnimations(MonotonicTime) final;
    void resumeAnimations() final;

    void flushAnimationNotifications();

private:
    struct ActiveAnimation {
        String name;
        WebCore::AnimatedProperty property { WebCore::AnimatedProperty::Invalid };
        double durationSeconds { 0.0 };
        double playbackRate { 1.0 };
        double iterationCount { 1.0 };
        Ipc::LayerAnimationDirection direction { Ipc::LayerAnimationDirection::Normal };
        Ipc::LayerAnimationFillMode fillMode { Ipc::LayerAnimationFillMode::None };
        MonotonicTime startTime;
        bool paused { false };
        double pausedOffsetSeconds { 0.0 };
        bool needsStartNotification { true };
        std::vector<Ipc::LayerAnimationKeyframe> keyframes;
    };

    MonelGraphicsLayer(Type, WebCore::GraphicsLayerClient&, DirtyCallback onDirty);

    void markPropertiesDirty();
    void markChildrenDirty();
    void markContentDirty();
    void markContentDirtyInRect(const WebCore::FloatRect&);
    void notifyDirty();
    bool isUnchangedCommittedVideoLayer() const;

    uint64_t m_layerId { 0 };
    DirtyCallback m_onDirty;
    WebCore::Color m_solidColor;
    const void* m_videoToken { nullptr };
    mutable uint64_t m_committedVideoImageId { 0 };
    mutable uint32_t m_committedVideoWidth { 0 };
    mutable uint32_t m_committedVideoHeight { 0 };
    mutable WebCore::FloatSize m_committedVideoSize;
    mutable WebCore::FloatRect m_committedVideoContentsRect;
    bool m_propertiesDirty { true };
    bool m_childrenDirty { true };
    bool m_contentDirty { true };
    bool m_hadCommittedContent { false };
    bool m_animationsSuspended { false };
    MonotonicTime m_suspendedAt;
    std::vector<ActiveAnimation> m_animations;
    std::vector<uint64_t> m_committedChildIds;
    std::vector<PageTile> m_pageTiles;
    WebCore::FloatRect m_contentDirtyRect;
};

class MonelGraphicsLayerFactory final : public WebCore::GraphicsLayerFactory {
public:
    explicit MonelGraphicsLayerFactory(MonelGraphicsLayer::DirtyCallback onDirty);
    ~MonelGraphicsLayerFactory() final = default;

    Ref<WebCore::GraphicsLayer> createGraphicsLayer(WebCore::GraphicsLayer::Type, WebCore::GraphicsLayerClient&) final;

private:
    MonelGraphicsLayer::DirtyCallback m_onDirty;
};

uint64_t allocateSyntheticLayerId();

// Collects incremental CommitLayerTree mutations in strict Process-1 ProtocolSession
// order (Destroy -> Create -> SetChildren -> UpdateProperties -> UpdateContent).
// Returns false if the tree exceeds protocol bounds so the caller can fall back cleanly.
// `documentViewport` is the main frame's visible document rect (scroll position +
// logical viewport size) used to lay out PageTiledBacking resident tiles, and
// `contentsScale` caps tile edges against the packed picture dimension limit.
bool collectRetainedLayerTreeCommit(
    const std::vector<WebCore::GraphicsLayer*>& rootLayers,
    uint64_t rootWindowLayerId,
    const WebCore::IntRect& documentViewport,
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
    std::vector<Ipc::LayerMutation>& outMutations);

} // namespace Monel
