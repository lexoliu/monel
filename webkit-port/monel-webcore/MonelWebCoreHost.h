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
#include "MonelCookieJar.h"
#include "MonelNetworkProxy.h"
#include "MonelStorageProvider.h"

#include <WebCore/IntSize.h>
#include <WebCore/Page.h>
#include <array>
#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <wtf/Hasher.h>
#include <wtf/MonotonicTime.h>
#include <wtf/RefPtr.h>
#include <wtf/RunLoop.h>

namespace WebCore {
class GraphicsLayer;
class NativeImage;
}

namespace Monel {

class MonelBackForwardClient;
class MonelRemoteCanvasSharing;
class MonelWebCoreHost;
class MonelWebRTCProvider;

namespace Gpu3d {
class MonelGpu3dBridge;
}

struct CachedFontEntry {
    uint64_t fontId { 0 };
    float matrixSkew { 0.0f };
    std::vector<Ipc::VariationSetting> variations;
};

struct FontRegistrationCache {
    std::unordered_set<uint64_t> registeredFontIds;
    std::unordered_map<uint64_t, CachedFontEntry> resourceCache;
    std::unordered_map<uint64_t, uint64_t> contentHashToFontId;
    std::unordered_map<std::string, uint64_t> canonicalKeyToFontId;
    uint64_t nextCanonicalFontId { 1 };
};

struct CgImageProviderKey {
    uintptr_t provider { 0 };
    uint32_t width { 0 };
    uint32_t height { 0 };
    bool operator==(const CgImageProviderKey&) const = default;
};

struct CgImageProviderKeyHash {
    size_t operator()(const CgImageProviderKey& k) const noexcept
    {
        uint64_t h = static_cast<uint64_t>(k.provider) * 0x9E3779B97F4A7C15ULL;
        h ^= (static_cast<uint64_t>(k.width) << 32) | static_cast<uint64_t>(k.height);
        h ^= h >> 33;
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

struct CanvasSlotEntry {
    uint64_t slotImageId { 0 };
    uint64_t ownerPageId { 0 };
    uint64_t lastUsedFrame { 0 };
    uint64_t contentHash { 0 };
    bool hasHash { false };
};

struct ImageRegistrationCache {
    static constexpr size_t kMaxCgProviderEntries = 4096;
    // Keep fallback software/CG ImageBuffer slots in 0x2800... so they never
    // collide with Remote 2D Canvas slots (0x2000... | canvas_id).
    static constexpr uint64_t kCanvasImageIdBase = 0x2800000000000000ULL;
    static constexpr uint64_t kGlyphRunImageIdBase = 0x3000000000000000ULL;
    static constexpr uint64_t kCanvasStaleFrames = 4;
    static constexpr size_t kMaxGlyphRunSlots = 1024;

    // Compare the exact raster inputs even on a hash collision. The absolute
    // anchor is applied when drawing and is independent of the bitmap.
    struct GlyphRunKey {
        struct Position {
            float x;
            float y;
            bool operator==(const Position&) const = default;
        };
        struct Shadow {
            double offsetX;
            double offsetY;
            double blurRadius;
            std::array<float, 4> color;
            float opacity;
            bool operator==(const Shadow&) const = default;
        };

        uint64_t font;
        float size;
        float bold;
        double scale;
        std::array<float, 4> fill;
        std::optional<Shadow> shadow;
        std::vector<uint16_t> glyphs;
        std::vector<Position> positions;
        bool operator==(const GlyphRunKey&) const = default;
    };

    struct GlyphRunHash {
        size_t operator()(const GlyphRunKey& key) const noexcept
        {
            WTF::Hasher hasher;
            // WTF hashes floating point bit patterns. Equal zeros must
            // hash identically even for negative offsets and advances.
            auto addNumber = [&](auto value) { WTF::add(hasher, value == 0 ? decltype(value) { 0 } : value); };
            WTF::add(hasher, key.font);
            addNumber(key.size);
            addNumber(key.bold);
            addNumber(key.scale);
            for (auto component : key.fill)
                addNumber(component);
            if (auto& shadow = key.shadow) {
                addNumber(shadow->offsetX);
                addNumber(shadow->offsetY);
                addNumber(shadow->blurRadius);
                for (auto component : shadow->color)
                    addNumber(component);
                addNumber(shadow->opacity);
            }
            for (size_t i = 0; i < key.glyphs.size(); ++i) {
                WTF::add(hasher, key.glyphs[i]);
                addNumber(key.positions[i].x);
                addNumber(key.positions[i].y);
            }
            return hasher.hash();
        }
    };

    struct GlyphRunCacheEntry {
        uint64_t imageId { 0 };
        uint32_t width { 0 };
        uint32_t height { 0 };
        Ipc::RectF64 bounds;
        uint64_t lastUseSeq { 0 };
    };

    // A snapshot can name its original texture until the next write.
    std::unordered_map<const WebCore::NativeImage*, MonelRemoteCanvasSharing*> canvasSnapshots;
    std::unordered_set<uint64_t> registeredImageIds;
    std::unordered_map<uint64_t, uint64_t> resourceIdToImageId;
    std::unordered_map<CgImageProviderKey, uint64_t, CgImageProviderKeyHash> cgProviderToImageId;
    std::unordered_map<GlyphRunKey, GlyphRunCacheEntry, GlyphRunHash> glyphRuns;
    uint64_t nextGlyphRunSlot { 1 };
    uint64_t glyphRunUseSeq { 0 };

    const GlyphRunCacheEntry* lookupGlyphRun(const GlyphRunKey& key)
    {
        auto it = glyphRuns.find(key);
        if (it == glyphRuns.end())
            return nullptr;
        it->second.lastUseSeq = ++glyphRunUseSeq;
        return &it->second;
    }

    uint64_t allocateGlyphRunSlot()
    {
        uint64_t slotId = 0;
        if (glyphRuns.size() >= kMaxGlyphRunSlots) {
            auto victim = glyphRuns.begin();
            for (auto it = glyphRuns.begin(); it != glyphRuns.end(); ++it) {
                if (it->second.lastUseSeq < victim->second.lastUseSeq)
                    victim = it;
            }
            slotId = victim->second.imageId;
            glyphRuns.erase(victim);
        } else {
            slotId = kGlyphRunImageIdBase | ((nextGlyphRunSlot++) & 0x07FFFFFFFFFFFFFFULL);
        }
        return slotId;
    }

    // Persistent across frames: maps WebCore ImageBuffer rawId -> bounded reusable
    // Process-1 canvas slot (0x2000...) so transient ImageBuffers recycle slot IDs
    // instead of leaking unbounded entries into Process 1's CachedImageCache.
    std::unordered_map<uint64_t, CanvasSlotEntry> canvasSlotsByRawId;
    std::vector<uint64_t> freeCanvasSlotIds;
    uint64_t nextCanvasSlot { 1 };

    CanvasSlotEntry& acquireCanvasSlot(uint64_t rawId, uint64_t pageId, uint64_t frameNumber)
    {
        auto it = canvasSlotsByRawId.find(rawId);
        if (it != canvasSlotsByRawId.end()) {
            it->second.ownerPageId = pageId;
            it->second.lastUsedFrame = frameNumber;
            return it->second;
        }
        uint64_t slotId = 0;
        if (!freeCanvasSlotIds.empty()) {
            slotId = freeCanvasSlotIds.back();
            freeCanvasSlotIds.pop_back();
        } else {
            slotId = kCanvasImageIdBase | ((nextCanvasSlot++) & 0x07FFFFFFFFFFFFFFULL);
        }
        auto [inserted, _] = canvasSlotsByRawId.emplace(
            rawId,
            CanvasSlotEntry { slotId, pageId, frameNumber, 0, false });
        return inserted->second;
    }

    void sweepStaleCanvasSlots(uint64_t pageId, uint64_t currentFrame)
    {
        for (auto it = canvasSlotsByRawId.begin(); it != canvasSlotsByRawId.end();) {
            if (it->second.ownerPageId == pageId
                && currentFrame >= it->second.lastUsedFrame
                && (currentFrame - it->second.lastUsedFrame) >= kCanvasStaleFrames) {
                freeCanvasSlotIds.push_back(it->second.slotImageId);
                it = canvasSlotsByRawId.erase(it);
            } else {
                ++it;
            }
        }
    }

    void releaseCanvasSlotsForPage(uint64_t pageId)
    {
        for (auto it = canvasSlotsByRawId.begin(); it != canvasSlotsByRawId.end();) {
            if (it->second.ownerPageId == pageId) {
                freeCanvasSlotIds.push_back(it->second.slotImageId);
                it = canvasSlotsByRawId.erase(it);
            } else {
                ++it;
            }
        }
    }
};

class MonelWebCorePage {
public:
    static constexpr uint64_t kPopupPageIdMask = 0x2000000000000000ULL;

    MonelWebCorePage(
        MonelWebCoreHost& host,
        uint64_t pageId,
        uint32_t width,
        uint32_t height,
        float scale,
        uint64_t openerHostPageId = 0,
        WebCore::LocalFrame* openerFrame = nullptr);
    ~MonelWebCorePage();

    uint64_t pageId() const { return m_pageId; }
    bool isPopup() const { return (m_pageId & kPopupPageIdMask) != 0; }
    uint64_t hostPageId() const { return isPopup() ? m_openerHostPageId : m_pageId; }
    uint64_t openerHostPageId() const { return m_openerHostPageId; }
    WebCore::Page* corePage() const { return m_page.get(); }
    WebCore::LocalFrame* mainFrame() const;
    WebCore::LocalFrame* focusedOrMainFrame() const;
    WebCore::IntSize viewportSize() const { return { static_cast<int>(m_width), static_cast<int>(m_height) }; }
    uint32_t width() const { return m_width; }
    uint32_t height() const { return m_height; }
    float scale() const { return m_scale; }

    void navigate(const std::string& url);
    void loadHtml(const std::string& html, const std::string& baseUrl);
    void reload();
    void stop();
    void goBack();
    void goForward();
    void resize(uint32_t width, uint32_t height, float scale);
    void pointerMove(double x, double y);
    void pointerButton(double x, double y, Ipc::PointerButtonKind button, bool pressed, uint8_t clickCount);
    void wheel(double x, double y, float deltaX, float deltaY, bool precise = true, uint8_t phase = 0, uint8_t momentumPhase = 0, uint64_t wheelSeq = 0);
    void keyEvent(const std::string& key, const std::string& code, bool pressed, uint8_t modifiers);
    void textInput(const std::string& text);
    void compositionUpdate(const std::string& text);
    void compositionCommit(const std::string& text);
    void evalJs(uint64_t requestId, const std::string& script);
    void findInPage(const std::string& query, bool forward, bool caseSensitive);
    void setZoom(float zoom);
    void handleVsyncTick(uint32_t nominalFps);
    /// Records the host envelope sequence fully processed for this page so
    /// commits can watermark `processed_seq`.
    void noteHostEnvelopeProcessed(uint64_t seq) { m_lastProcessedSeq = seq; }
    void setVsyncActive(bool active);
    void setVsyncTickHandler(std::function<void(uint32_t)> handler) { m_vsyncTickHandler = std::move(handler); }
    const std::shared_ptr<MonelWebCorePage*>& aliveHandle() const { return m_aliveHandle; }

    void markDirty();
    void markDirtyAndSchedulePaint();
    void markRootWindowDirtyAndSchedulePaint();
    void scheduleRenderingUpdate();
    void schedulePaint();
    void scheduleImeCaretUpdate();
    void paintNow();
    void reportImeCaret();
    void stepSmoothScroll();
    void setDisplayRefreshDemand(bool active);
    void dispatchWheelImmediate(double x, double y, float deltaX, float deltaY, bool precise, uint8_t phase, uint8_t momentumPhase);
    void attachRootGraphicsLayer(WebCore::GraphicsLayer*);
    void attachViewOverlayGraphicsLayer(WebCore::GraphicsLayer*);
    bool hasRootGraphicsLayer() const { return m_rootGraphicsLayer != nullptr; }
    bool rootWindowHadContent() const { return m_rootWindowHadContent; }
    bool retainedLayersEnabled() const;

    bool canGoBack() const;
    bool canGoForward() const;
    std::string currentPageUrl() const;
    MonelWebCoreHost& host() { return m_host; }
    Gpu3d::MonelGpu3dBridge& gpu3dBridge() { return *m_gpu3dBridge; }
    MonelWebRTCProvider* webRTCProvider() const { return m_webRTCProvider; }

private:
    void updateVsyncDemand();
    std::optional<Ipc::ScrollRoot> computeScrollRoot() const;

    MonelWebCoreHost& m_host;
    uint64_t m_pageId { 0 };
    uint64_t m_openerHostPageId { 0 };
    uint32_t m_width { 800 };
    uint32_t m_height { 600 };
    float m_scale { 1.0f };
    uint64_t m_frameGeneration { 0 };
    bool m_hasDirtyPaint { true };
    bool m_needsImeCaretUpdate { false };
    bool m_paintScheduled { false };
    bool m_inPaint { false };
    bool m_suppressPaintScheduling { false };
    uint32_t m_tickNominalFps { 60 };

    MonotonicTime m_smoothScrollLastTick;
    double m_smoothScrollX { 0.0 };
    double m_smoothScrollY { 0.0 };
    float m_smoothScrollRemX { 0.0f };
    float m_smoothScrollRemY { 0.0f };
    std::string m_lastKeyInsertedText;
    MonotonicTime m_lastKeyInsertTime;
    std::string m_lastFindQuery;
    uint32_t m_lastFindActiveIndex { 0 };
    bool m_lastImeEditing { false };
    float m_lastImeX { -1.0f };
    float m_lastImeY { -1.0f };
    float m_lastImeW { -1.0f };
    float m_lastImeH { -1.0f };
    Ref<MonelBackForwardClient> m_backForwardClient;
    std::unique_ptr<Gpu3d::MonelGpu3dBridge> m_gpu3dBridge;
    MonelWebRTCProvider* m_webRTCProvider { nullptr };
    RefPtr<WebCore::Page> m_page;
    std::vector<uint8_t> m_packedOpsBuffer;
    WebCore::GraphicsLayer* m_rootGraphicsLayer { nullptr };
    WebCore::GraphicsLayer* m_overlayGraphicsLayer { nullptr };
    uint64_t m_rootWindowLayerId { 0 };
    bool m_rootWindowContentDirty { true };
    bool m_rootWindowPropertiesDirty { true };
    bool m_rootWindowHadContent { false };
    uint64_t m_lastRootWindowHash { 0 };
    size_t m_lastRootWindowBytes { 0 };
    bool m_vsyncActive { false };
    bool m_displayRefreshDemand { false };
    uint64_t m_lastWheelSeq { 0 };
    uint64_t m_lastProcessedSeq { 0 };
    std::function<void(uint32_t)> m_vsyncTickHandler;
    std::shared_ptr<MonelWebCorePage*> m_aliveHandle { std::make_shared<MonelWebCorePage*>(this) };
    std::unordered_set<uint64_t> m_liveLayerIds;
};

class MonelWebCoreHost {
public:
    explicit MonelWebCoreHost(int outFd);
    ~MonelWebCoreHost();

    void handleEnvelope(Ipc::DecodedEnvelope&& envelope);
    bool tryHandleSyncFetch(const Ipc::HostMessage& message);
    void cancelAllSyncFetches();
    void handleDecodeError(uint32_t code, const std::string& message);
    void paintPageIfAlive(uint64_t pageId);
    void requestShutdown();
    bool isShuttingDown() const { return m_shuttingDown; }

    Ipc::IpcWriter& writer() { return m_writer; }
    uint64_t nextPhase2RequestId() { return m_nextPhase2RequestId.fetch_add(1, std::memory_order_relaxed); }
    WebCore::PlatformDisplayID nextDisplayID() { return ++m_nextDisplayID; }
    FontRegistrationCache& fontCache() { return m_fontCache; }
    ImageRegistrationCache& imageCache() { return m_imageCache; }
    MonelStorageBundle& storageBundle() { return *m_storageBundle; }
    MonelCookieJar& cookieJar() { return m_cookieJar.get(); }

    RefPtr<WebCore::Page> createPopupPage(uint64_t openerHostPageId, WebCore::LocalFrame* openerFrame, const String& frameName, const WebCore::WindowFeatures& features);
    void closePopupPage(uint64_t popupPageId);
    void closePopupsForOpener(uint64_t openerHostPageId);

    uint64_t pageIdForCorePage(WebCore::Page* page) const;

private:
    static constexpr size_t kMaxPopupPages = 16;

    MonelWebCorePage* findPage(uint64_t pageId);
    void handlePhase2Message(const Ipc::MsgPhase2& msg);

    Ipc::IpcWriter m_writer;
    std::atomic<uint64_t> m_nextPhase2RequestId { 1 };
    uint64_t m_nextPopupSeq { 1 };
    WebCore::PlatformDisplayID m_nextDisplayID { 0 };
    Ref<MonelCookieJar> m_cookieJar;
    std::unique_ptr<MonelPlatformStrategies> m_strategies;
    std::unique_ptr<MonelStorageBundle> m_storageBundle;
    bool m_handshakeDone { false };
    bool m_shuttingDown { false };
    std::unordered_map<uint64_t, std::unique_ptr<MonelWebCorePage>> m_pages;
    std::unordered_map<uint64_t, std::unique_ptr<MonelWebCorePage>> m_popupPages;
    std::unordered_map<WebCore::Page*, uint64_t> m_corePageToId;
    FontRegistrationCache m_fontCache;
    ImageRegistrationCache m_imageCache;
};

} // namespace Monel
