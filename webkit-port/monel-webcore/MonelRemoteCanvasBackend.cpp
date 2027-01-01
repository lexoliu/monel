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
#include "MonelRemoteCanvasBackend.h"

#include "MonelIpcGraphicsContext.h"
#include "MonelWebCoreHost.h"

#include <WebCore/AffineTransform.h>
#include <WebCore/ColorSpace.h>
#include <WebCore/FloatRect.h>
#include <WebCore/ImageBuffer.h>
#include <WebCore/IntPoint.h>
#include <WebCore/IntRect.h>
#include <WebCore/IntSize.h>
#include <WebCore/NativeImage.h>
#include <WebCore/PixelBuffer.h>
#if OS(LINUX) && USE(FREETYPE)
#include <WebCore/PlatformImageMonel.h>
#elif USE(CG)
#include <CoreGraphics/CoreGraphics.h>
#include <wtf/RetainPtr.h>
#elif USE(SKIA)
#include <skia/core/SkData.h>
#include <skia/core/SkImage.h>
#include <skia/core/SkImageInfo.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <wtf/Vector.h>
#include <wtf/text/MakeString.h>

namespace Monel {

class MonelRemoteCanvasImageBufferBackend;

namespace {

struct PendingCanvasReadback {
    std::mutex mutex;
    std::condition_variable cv;
    bool done { false };
    Ipc::MsgCanvas2DReadbackReply reply;
};

constexpr size_t kMaxShadowCacheBytes = 4u * 1024u * 1024u;

struct CanvasDraw {
    int width;
    int height;
    WebCore::PixelFormat format;
    Ipc::ColorSpace colorSpace;
    std::vector<uint8_t> commands;

    auto operator<=>(const CanvasDraw&) const = default;
};

struct CanvasReadback {
    std::shared_ptr<const std::vector<uint8_t>> pixels;
};

struct PageCanvases {
    uint32_t count { 0 };
    size_t reservedBytes { 0 };
    std::map<CanvasDraw, std::shared_ptr<CanvasReadback>> draws;

    void clearReadbacks()
    {
        draws.clear();
        reservedBytes = 0;
    }

    // Charge pending commands and their eventual RGBA pixels against one
    // shadow's worth of storage per page. A canvas cannot pin evicted data.
    std::weak_ptr<CanvasReadback> track(CanvasDraw&& draw)
    {
        const size_t cost = draw.commands.capacity() + static_cast<size_t>(draw.width) * draw.height * 4u;
        if (cost > kMaxShadowCacheBytes)
            return { };
        if (auto it = draws.find(draw); it != draws.end())
            return it->second;
        if (reservedBytes + cost > kMaxShadowCacheBytes)
            clearReadbacks();
        reservedBytes += cost;
        auto entry = std::make_shared<CanvasReadback>();
        draws.emplace(std::move(draw), entry);
        return entry;
    }
};

struct RemoteCanvasState {
    std::mutex sharingMutex;
    std::unordered_set<const WebCore::ImageBufferBackendSharing*> liveSharings;

    std::mutex registryMutex;
    Ipc::IpcWriter* writer { nullptr };
    FontRegistrationCache* fontCache { nullptr };
    ImageRegistrationCache* imageCache { nullptr };
    std::atomic<uint64_t> nextCanvasId { 1 };
    std::atomic<uint64_t> nextReadbackRequestId { 1 };
    std::unordered_map<uint64_t, PageCanvases> pages;
    std::unordered_set<MonelRemoteCanvasImageBufferBackend*> liveBackends;

    std::mutex readbackMutex;
    std::unordered_map<uint64_t, std::shared_ptr<PendingCanvasReadback>> pendingReadbacks;
    bool cancelled { false };
};

RemoteCanvasState& remoteCanvasState()
{
    static RemoteCanvasState state;
    return state;
}

inline bool isBgraOrder(WebCore::PixelFormat format)
{
    return format == WebCore::PixelFormat::BGRA8 || format == WebCore::PixelFormat::BGRX8;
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

Ipc::ColorSpace toIpcColorSpace(const WebCore::ColorSpace& space)
{
#if ENABLE(DESTINATION_COLOR_SPACE_LINEAR_SRGB)
    if (space == WebCore::ColorSpace::LinearSRGB())
        return Ipc::ColorSpace::LinearSrgb;
#endif
#if ENABLE(DESTINATION_COLOR_SPACE_DISPLAY_P3)
    if (space == WebCore::ColorSpace::DisplayP3())
        return Ipc::ColorSpace::DisplayP3;
#endif
    UNUSED_PARAM(space);
    return Ipc::ColorSpace::Srgb;
}

Ipc::ImagePixelFormat toIpcCanvasPixelFormat(WebCore::PixelFormat format)
{
    switch (format) {
    case WebCore::PixelFormat::BGRA8:
        return Ipc::ImagePixelFormat::Bgra8;
    case WebCore::PixelFormat::BGRX8:
        return Ipc::ImagePixelFormat::Bgrx8;
    case WebCore::PixelFormat::RGBA8:
    default:
        return Ipc::ImagePixelFormat::Rgba8;
    }
}

bool requestSyncCanvasReadback(
    uint64_t pageId,
    uint64_t canvasId,
    uint32_t x,
    uint32_t y,
    uint32_t width,
    uint32_t height,
    Ipc::ImagePixelFormat format,
    bool unpremultiplied,
    Ipc::MsgCanvas2DReadbackReply& outReply)
{
    auto& st = remoteCanvasState();
    Ipc::IpcWriter* writer = nullptr;
    {
        std::lock_guard<std::mutex> lock(st.registryMutex);
        writer = st.writer;
    }
    if (!writer || pageId == 0 || canvasId == 0 || width == 0 || height == 0)
        return false;

    const uint64_t requestId = st.nextReadbackRequestId.fetch_add(1, std::memory_order_relaxed);
    auto waiter = std::make_shared<PendingCanvasReadback>();
    {
        std::lock_guard<std::mutex> lock(st.readbackMutex);
        if (st.cancelled)
            return false;
        st.pendingReadbacks.emplace(requestId, waiter);
    }

    if (!writer->sendCanvas2DReadbackRequest(pageId, requestId, canvasId, x, y, width, height, format, unpremultiplied)) {
        std::lock_guard<std::mutex> lock(st.readbackMutex);
        st.pendingReadbacks.erase(requestId);
        return false;
    }
    writer->flush();

    {
        std::unique_lock<std::mutex> lock(waiter->mutex);
        waiter->cv.wait_for(lock, std::chrono::seconds(5), [&]() {
            return waiter->done;
        });
    }

    {
        std::lock_guard<std::mutex> lock(st.readbackMutex);
        st.pendingReadbacks.erase(requestId);
    }

    if (!waiter->done || !waiter->reply.ok)
        return false;
    outReply = std::move(waiter->reply);
    return true;
}

WebCore::PlatformImagePtr createPlatformImageFromRgba8Premul(
    const WebCore::ColorSpace& space,
    const WebCore::IntSize& size,
    std::vector<uint8_t>&& rgbaPixels)
{
    if (size.isEmpty())
        return nullptr;
    const size_t rowBytes = static_cast<size_t>(size.width()) * 4u;
    const size_t expectedBytes = rowBytes * static_cast<size_t>(size.height());
    if (rgbaPixels.size() < expectedBytes)
        return nullptr;

#if OS(LINUX) && USE(FREETYPE)
    Vector<uint8_t> copy;
    copy.append(std::span<const uint8_t>(rgbaPixels.data(), expectedBytes));
    auto platformImage = WebCore::MonelPlatformImage::createFromBytes(
        WTF::move(copy),
        size,
        static_cast<unsigned>(rowBytes),
        WebCore::PixelFormat::RGBA8,
        space,
        true,
        true);
    return platformImage;
#elif USE(CG)
    auto* owned = new std::vector<uint8_t>(std::move(rgbaPixels));
    auto provider = adoptCF(CGDataProviderCreateWithData(
        owned,
        owned->data(),
        expectedBytes,
        [](void* info, const void*, size_t) {
            delete static_cast<std::vector<uint8_t>*>(info);
        }));
    if (!provider) {
        delete owned;
        return nullptr;
    }
    auto cgImage = adoptCF(CGImageCreate(
        static_cast<size_t>(size.width()),
        static_cast<size_t>(size.height()),
        8,
        32,
        rowBytes,
        space.platformColorSpace(),
        static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big),
        provider.get(),
        nullptr,
        true,
        kCGRenderingIntentDefault));
    if (!cgImage)
        return nullptr;
    return cgImage;
#elif USE(SKIA)
    auto skData = SkData::MakeWithCopy(rgbaPixels.data(), expectedBytes);
    if (!skData)
        return nullptr;
    SkImageInfo info = SkImageInfo::Make(size.width(), size.height(), kRGBA_8888_SkColorType, kPremul_SkAlphaType);
    auto skImage = SkImages::RasterFromData(info, std::move(skData), rowBytes);
    if (!skImage)
        return nullptr;
    return skImage;
#else
    UNUSED_PARAM(expectedBytes);
    return nullptr;
#endif
}

bool readbackRegion(
    uint64_t pageId,
    uint64_t canvasId,
    uint32_t x,
    uint32_t y,
    uint32_t width,
    uint32_t height,
    Ipc::ImagePixelFormat format,
    bool unpremultiplied,
    uint8_t* outPixels,
    size_t outRowBytes)
{
    const size_t rowBytes = static_cast<size_t>(width) * 4u;
    const size_t maxReplyBytes = Ipc::kMaxMessageBytes - 1024u;
    const uint32_t maxRowsPerChunk = std::max<uint32_t>(1u, static_cast<uint32_t>(maxReplyBytes / std::max<size_t>(1u, rowBytes)));

    for (uint32_t rowOffset = 0; rowOffset < height; rowOffset += maxRowsPerChunk) {
        const uint32_t chunkH = std::min(maxRowsPerChunk, height - rowOffset);
        Ipc::MsgCanvas2DReadbackReply reply;
        if (!requestSyncCanvasReadback(pageId, canvasId, x, y + rowOffset, width, chunkH, format, unpremultiplied, reply))
            return false;
        const size_t expectedBytes = rowBytes * static_cast<size_t>(chunkH);
        if (reply.width != width || reply.height != chunkH || reply.pixels.size() < expectedBytes)
            return false;
        for (uint32_t r = 0; r < chunkH; ++r) {
            std::memcpy(
                outPixels + static_cast<size_t>(rowOffset + r) * outRowBytes,
                reply.pixels.data() + static_cast<size_t>(r) * rowBytes,
                rowBytes);
        }
    }
    return true;
}

// WebCore caches a NativeImage between draws and invalidates it before a
// canvas write. Most snapshots therefore die without needing CPU pixels.
class CanvasSnapshot final : public WebCore::NativeImage {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(CanvasSnapshot);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(CanvasSnapshot);
public:
    CanvasSnapshot(const MonelRemoteCanvasSharing& source, const WebCore::ColorSpace& space, WebCore::PixelFormat format, bool cleared)
        : m_pageId(source.pageId())
        , m_canvasId(source.canvasId())
        , m_size(source.size())
        , m_space(space)
        , m_hasAlpha(format != WebCore::PixelFormat::BGRX8)
        , m_cleared(cleared)
    {
    }

    WebCore::IntSize size() const final { return m_size; }
    bool hasAlpha() const final { return m_hasAlpha; }
    WebCore::ColorSpace colorSpace() const final { return m_space; }

    WebCore::PlatformImagePtr platformImage() const final
    {
        Locker locker { m_lock };
        if (!m_platformImage && m_live) {
            const size_t rowBytes = static_cast<size_t>(m_size.width()) * 4;
            std::vector<uint8_t> pixels(rowBytes * m_size.height());
            if (!m_cleared && !readbackRegion(m_pageId, m_canvasId, 0, 0, m_size.width(), m_size.height(), Ipc::ImagePixelFormat::Rgba8, false, pixels.data(), rowBytes))
                return nullptr;
            m_platformImage = createPlatformImageFromRgba8Premul(m_space, m_size, std::move(pixels));
        }
        return m_platformImage;
    }

    void retire(bool revoked)
    {
        // A pattern or bitmap may retain a snapshot after the source changes.
        // Page revocation holds the registry lock and forbids further IPC.
        if (!revoked && !hasOneRef())
            platformImage();
        m_live = false;
    }

private:
    const uint64_t m_pageId;
    const uint64_t m_canvasId;
    const WebCore::IntSize m_size;
    const WebCore::ColorSpace m_space;
    const bool m_hasAlpha;
    const bool m_cleared;
    std::atomic<bool> m_live { true };
};

} // namespace

class MonelRemoteCanvasImageBufferBackend final : public WebCore::ImageBufferBackend {
public:
    static constexpr WebCore::RenderingMode renderingMode = WebCore::RenderingMode::Accelerated;

    static size_t calculateMemoryCost(const WebCore::ImageBufferParameters& parameters)
    {
        auto backendSize = calculateSafeBackendSize(parameters);
        if (backendSize.isEmpty())
            return 0;
        return WebCore::ImageBufferBackend::calculateMemoryCost(backendSize, static_cast<unsigned>(backendSize.width()) * 4u);
    }

    static std::unique_ptr<MonelRemoteCanvasImageBufferBackend> create(
        uint64_t pageId,
        const WebCore::ImageBufferParameters& parameters)
    {
        if (pageId == 0 || !MonelRemoteCanvasRegistry::isEnabled())
            return nullptr;

        auto backendSize = calculateSafeBackendSize(parameters);
        if (backendSize.isEmpty())
            return nullptr;
        const uint32_t width = static_cast<uint32_t>(backendSize.width());
        const uint32_t height = static_cast<uint32_t>(backendSize.height());
        if (width == 0 || height == 0 || width > Ipc::kMaxCanvas2DDim || height > Ipc::kMaxCanvas2DDim)
            return nullptr;
        const uint64_t totalBytes = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4u;
        if (totalBytes == 0 || totalBytes > Ipc::kMaxCanvas2DBytes)
            return nullptr;

        auto& st = remoteCanvasState();
        Ipc::IpcWriter* writer = nullptr;
        FontRegistrationCache* fontCache = nullptr;
        ImageRegistrationCache* imageCache = nullptr;
        uint64_t canvasId = 0;

        {
            std::lock_guard<std::mutex> lock(st.registryMutex);
            if (!st.writer || !st.fontCache || !st.imageCache)
                return nullptr;
            uint32_t& count = st.pages[pageId].count;
            if (count >= Ipc::kMaxCanvasesPerPage)
                return nullptr;
            canvasId = st.nextCanvasId.fetch_add(1, std::memory_order_relaxed);
            if (canvasId == 0 || (canvasId & 0xF000000000000000ULL) != 0)
                return nullptr;
            writer = st.writer;
            fontCache = st.fontCache;
            imageCache = st.imageCache;
            ++count;
        }

        WebCore::ImageBufferParameters safeParams = parameters;
        if (safeParams.bufferFormat.pixelFormat != WebCore::PixelFormat::RGBA8
            && safeParams.bufferFormat.pixelFormat != WebCore::PixelFormat::BGRA8
            && safeParams.bufferFormat.pixelFormat != WebCore::PixelFormat::BGRX8) {
            safeParams.bufferFormat.pixelFormat = WebCore::PixelFormat::RGBA8;
        }

        const auto ipcFormat = toIpcCanvasPixelFormat(safeParams.bufferFormat.pixelFormat);
        const auto ipcColorSpace = toIpcColorSpace(safeParams.colorSpace);
        if (!writer->sendCreateCanvas2D(pageId, canvasId, width, height, ipcFormat, ipcColorSpace)) {
            std::lock_guard<std::mutex> lock(st.registryMutex);
            if (auto it = st.pages.find(pageId); it != st.pages.end() && it->second.count)
                --it->second.count;
            return nullptr;
        }

        auto backend = std::unique_ptr<MonelRemoteCanvasImageBufferBackend>(new MonelRemoteCanvasImageBufferBackend(
            safeParams,
            pageId,
            canvasId,
            *writer,
            *fontCache,
            *imageCache));
        {
            std::lock_guard<std::mutex> lock(st.registryMutex);
            st.liveBackends.insert(backend.get());
        }
        return backend;
    }

    ~MonelRemoteCanvasImageBufferBackend() final
    {
        if (!m_revoked)
            m_sharing.flushReaders();
        retireSnapshot();
        m_sharing.detachBackend();
        auto& st = remoteCanvasState();
        Ipc::IpcWriter* writer = nullptr;
        {
            std::lock_guard<std::mutex> lock(st.registryMutex);
            st.liveBackends.erase(this);
            if (!m_revoked) {
                if (auto it = st.pages.find(m_pageId); it != st.pages.end() && it->second.count)
                    --it->second.count;
            }
            writer = st.writer;
        }
        if (!m_revoked && m_createdInHost && writer)
            writer->sendDestroyCanvas2D(m_pageId, m_canvasId);
    }

    uint64_t pageId() const { return m_pageId; }
    uint64_t canvasId() const { return m_canvasId; }

    void markRevoked()
    {
        m_revoked = true;
        retireSnapshot();
    }

    MonelIpcGraphicsContext* drawingContext(uint64_t pageId, WebCore::GraphicsContext& target) const
    {
        if (m_revoked || m_pageId != pageId || m_context.get() != &target)
            return nullptr;
        return m_context.get();
    }

    WebCore::GraphicsContext& context() final
    {
        return *m_context;
    }

    void flushContext() final
    {
        if (m_revoked || !m_context || !m_context->hasPendingOps())
            return;

        m_sharing.flushReaders();
        m_sharing.finishBatch();
        retireSnapshot();
        auto [packedOps, opCount, reset, referencesResources] = m_context->takeCommittedOps();
        // Only self-contained programs on transparent pixels have identical
        // results across canvases. Images and fonts can change behind an ID.
        const bool track = m_readsPixels && opCount && !referencesResources
            && (reset || m_shadowCleared || (m_shadowValid && std::ranges::all_of(m_shadowRgba, [](uint8_t value) { return !value; })));
        m_readback.reset();
        if (reset && opCount == 0) {
            m_shadowCleared = true;
            m_shadowValid = true;
        } else {
            invalidateShadow();
        }

        Ipc::IpcWriter* writer = nullptr;
        {
            auto& st = remoteCanvasState();
            std::lock_guard<std::mutex> lock(st.registryMutex);
            writer = st.writer;
        }
        if (!writer)
            return;

        ++m_generation;
        if (!writer->sendCanvas2DCommitOps(m_pageId, m_canvasId, m_generation, reset, packedOps, opCount) || !track)
            return;
        auto& st = remoteCanvasState();
        std::lock_guard<std::mutex> lock(st.registryMutex);
        if (auto it = st.pages.find(m_pageId); it != st.pages.end())
            m_readback = it->second.track({ size().width(), size().height(), pixelFormat(), toIpcColorSpace(colorSpace()), std::move(packedOps) });
    }

    void submitDrawingCommands() final
    {
        flushContext();
    }

    bool canMapBackingStore() const final { return false; }

    WebCore::ImageBufferBackendSharing* toBackendSharing() final
    {
        return &m_sharing;
    }

    RefPtr<WebCore::NativeImage> copyNativeImage() final
    {
        if (m_revoked || size().isEmpty())
            return nullptr;
        flushContext();
        if (!m_snapshot) {
            m_snapshot = adoptRef(*new CanvasSnapshot(m_sharing, colorSpace(), pixelFormat(), m_shadowCleared));
            m_imageCache.canvasSnapshots.emplace(m_snapshot.get(), &m_sharing);
        }
        return m_snapshot;
    }

    RefPtr<WebCore::NativeImage> createNativeImageReference() final
    {
        return copyNativeImage();
    }

    void getPixelBuffer(const WebCore::IntRect& srcRect, WebCore::PixelBuffer& destination) final
    {
        destination.zeroFill();
        if (m_revoked || srcRect.isEmpty() || size().isEmpty())
            return;

        const auto dstFormat = destination.format();
        if (dstFormat.pixelFormat != WebCore::PixelFormat::RGBA8 && dstFormat.pixelFormat != WebCore::PixelFormat::BGRA8)
            return;

        const int dstWidth = srcRect.width();
        const int dstHeight = srcRect.height();
        if (dstWidth <= 0 || dstHeight <= 0)
            return;

        const WebCore::IntRect backendRect(WebCore::IntPoint(), size());
        const WebCore::IntRect clipped = WebCore::intersection(backendRect, srcRect);
        if (clipped.isEmpty())
            return;

        m_readsPixels = true;
        if (m_context && m_context->hasPendingOps())
            flushContext();

        // A freshly cleared canvas needs no IPC.
        if (m_shadowCleared)
            return;

        const uint32_t canvasW = static_cast<uint32_t>(size().width());
        const uint32_t canvasH = static_cast<uint32_t>(size().height());
        const size_t canvasRowBytes = static_cast<size_t>(canvasW) * 4u;
        const size_t totalBytes = canvasRowBytes * static_cast<size_t>(canvasH);

        if (totalBytes <= kMaxShadowCacheBytes) {
            if (ensureShadow(canvasW, canvasH))
                copyShadowRectToDestination(srcRect, clipped, destination);
            return;
        }

        const bool unpremultiplied = dstFormat.alphaFormat == WebCore::AlphaPremultiplication::Unpremultiplied;
        const Ipc::ImagePixelFormat ipcFormat = isBgraOrder(dstFormat.pixelFormat)
            ? Ipc::ImagePixelFormat::Bgra8
            : (unpremultiplied ? Ipc::ImagePixelFormat::Rgba8Unpremultiplied : Ipc::ImagePixelFormat::Rgba8);

        const uint32_t clipW = static_cast<uint32_t>(clipped.width());
        const uint32_t clipH = static_cast<uint32_t>(clipped.height());
        const size_t clipRowBytes = static_cast<size_t>(clipW) * 4u;
        std::vector<uint8_t> readbackBytes(clipRowBytes * static_cast<size_t>(clipH), 0);
        if (!readbackRegion(
                m_pageId, m_canvasId,
                static_cast<uint32_t>(clipped.x()),
                static_cast<uint32_t>(clipped.y()),
                clipW,
                clipH,
                ipcFormat,
                unpremultiplied,
                readbackBytes.data(),
                clipRowBytes)) {
            return;
        }

        auto dstSpan = destination.bytes();
        const size_t dstRowBytes = static_cast<size_t>(dstWidth) * 4u;
        const int dstOffsetX = clipped.x() - srcRect.x();
        const int dstOffsetY = clipped.y() - srcRect.y();
        for (int y = 0; y < clipped.height(); ++y) {
            const int dy = dstOffsetY + y;
            if (dy < 0 || dy >= dstHeight)
                continue;
            const size_t dstOffset = static_cast<size_t>(dy) * dstRowBytes + static_cast<size_t>(dstOffsetX) * 4u;
            if (dstOffset + clipRowBytes > dstSpan.size())
                continue;
            std::memcpy(dstSpan.data() + dstOffset, readbackBytes.data() + static_cast<size_t>(y) * clipRowBytes, clipRowBytes);
        }
    }

    void putPixelBuffer(
        const WebCore::PixelBufferSourceView& source,
        const WebCore::IntRect& srcRect,
        const WebCore::IntPoint& destPoint,
        WebCore::AlphaPremultiplication destFormat) final
    {
        if (m_revoked || srcRect.isEmpty() || source.size().isEmpty() || size().isEmpty())
            return;

        const auto srcFormat = source.format();
        if (srcFormat.pixelFormat != WebCore::PixelFormat::RGBA8 && srcFormat.pixelFormat != WebCore::PixelFormat::BGRA8)
            return;

        const auto srcSpan = source.bytes();
        const int srcBufW = source.size().width();
        const int srcBufH = source.size().height();
        const int dstBufW = size().width();
        const int dstBufH = size().height();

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

        const int srcX0 = srcRect.x() + startX;
        const int srcY0 = srcRect.y() + startY;
        const int dstX0 = destPoint.x() + startX;
        const int dstY0 = destPoint.y() + startY;

        copyW = std::min(copyW, std::min(srcBufW - srcX0, dstBufW - dstX0));
        copyH = std::min(copyH, std::min(srcBufH - srcY0, dstBufH - dstY0));
        if (copyW <= 0 || copyH <= 0)
            return;

        if (m_context && m_context->hasPendingOps())
            flushContext();
        else
            m_sharing.flushReaders();
        retireSnapshot();
        m_readback.reset();

        Ipc::IpcWriter* writer = nullptr;
        {
            auto& st = remoteCanvasState();
            std::lock_guard<std::mutex> lock(st.registryMutex);
            writer = st.writer;
        }
        if (!writer)
            return;

        const bool srcBgra = isBgraOrder(srcFormat.pixelFormat);
        const bool srcIsPremul = srcFormat.alphaFormat == WebCore::AlphaPremultiplication::Premultiplied;
        const bool storePremul = (destFormat == WebCore::AlphaPremultiplication::Premultiplied);
        const size_t srcRowBytes = static_cast<size_t>(srcBufW) * 4u;
        const size_t chunkRowBytes = static_cast<size_t>(copyW) * 4u;
        const size_t maxPayloadBytes = Ipc::kMaxMessageBytes - 1024u;
        const int maxRowsPerChunk = std::max(1, static_cast<int>(maxPayloadBytes / std::max<size_t>(1u, chunkRowBytes)));

        // Maintain premultiplied-RGBA8 CPU shadow cache for canvases <= 4 MiB so
        // putImageData -> getImageData loops execute with zero GPU readback stalls.
        const size_t canvasRowBytes = static_cast<size_t>(dstBufW) * 4u;
        const size_t totalBytes = canvasRowBytes * static_cast<size_t>(dstBufH);
        bool updateShadow = false;
        if (totalBytes > 0 && totalBytes <= kMaxShadowCacheBytes) {
            const bool fullOverwrite = (dstX0 == 0 && dstY0 == 0 && copyW == dstBufW && copyH == dstBufH);
            if (fullOverwrite || m_shadowCleared || (m_shadowValid && m_shadowRgba.size() == totalBytes)) {
                if (m_shadowCleared)
                    m_shadowRgba.assign(totalBytes, 0);
                else if (m_shadowRgba.size() != totalBytes)
                    m_shadowRgba.resize(totalBytes, 0);
                updateShadow = true;
            } else {
                m_shadowValid = false;
            }
        } else {
            invalidateShadow();
        }

        std::vector<uint8_t> packed;
        for (int rowBase = 0; rowBase < copyH; rowBase += maxRowsPerChunk) {
            const int chunkH = std::min(maxRowsPerChunk, copyH - rowBase);
            packed.resize(chunkRowBytes * static_cast<size_t>(chunkH));
            for (int y = 0; y < chunkH; ++y) {
                const size_t srcRowOffset = static_cast<size_t>(srcY0 + rowBase + y) * srcRowBytes;
                uint8_t* dstRow = packed.data() + static_cast<size_t>(y) * chunkRowBytes;
                uint8_t* shadowRow = updateShadow
                    ? (m_shadowRgba.data() + static_cast<size_t>(dstY0 + rowBase + y) * canvasRowBytes + static_cast<size_t>(dstX0) * 4u)
                    : nullptr;
                if (srcRowOffset + static_cast<size_t>(srcX0 + copyW) * 4u > srcSpan.size()) {
                    std::memset(dstRow, 0, chunkRowBytes);
                    if (shadowRow)
                        std::memset(shadowRow, 0, chunkRowBytes);
                    continue;
                }
                const uint8_t* srcRow = srcSpan.data() + srcRowOffset + static_cast<size_t>(srcX0) * 4u;
                if (!srcBgra && srcIsPremul == storePremul) {
                    std::memcpy(dstRow, srcRow, chunkRowBytes);
                    if (shadowRow) {
                        if (srcIsPremul) {
                            std::memcpy(shadowRow, srcRow, chunkRowBytes);
                        } else {
                            for (int x = 0; x < copyW; ++x) {
                                const uint8_t* sp = srcRow + static_cast<size_t>(x) * 4u;
                                uint8_t* sd = shadowRow + static_cast<size_t>(x) * 4u;
                                const uint8_t a = sp[3];
                                sd[0] = premultiplyChannel(sp[0], a);
                                sd[1] = premultiplyChannel(sp[1], a);
                                sd[2] = premultiplyChannel(sp[2], a);
                                sd[3] = a;
                            }
                        }
                    }
                } else {
                    for (int x = 0; x < copyW; ++x) {
                        const uint8_t* sp = srcRow + static_cast<size_t>(x) * 4u;
                        const uint8_t rIn = srcBgra ? sp[2] : sp[0];
                        const uint8_t gIn = sp[1];
                        const uint8_t bIn = srcBgra ? sp[0] : sp[2];
                        const uint8_t a = sp[3];
                        uint8_t r = rIn;
                        uint8_t g = gIn;
                        uint8_t b = bIn;
                        if (!srcIsPremul && storePremul) {
                            r = premultiplyChannel(r, a);
                            g = premultiplyChannel(g, a);
                            b = premultiplyChannel(b, a);
                        } else if (srcIsPremul && !storePremul) {
                            r = unpremultiplyChannel(r, a);
                            g = unpremultiplyChannel(g, a);
                            b = unpremultiplyChannel(b, a);
                        }
                        uint8_t* dp = dstRow + static_cast<size_t>(x) * 4u;
                        dp[0] = r;
                        dp[1] = g;
                        dp[2] = b;
                        dp[3] = a;
                        if (shadowRow) {
                            uint8_t* sd = shadowRow + static_cast<size_t>(x) * 4u;
                            if (srcIsPremul) {
                                sd[0] = rIn;
                                sd[1] = gIn;
                                sd[2] = bIn;
                                sd[3] = a;
                            } else {
                                sd[0] = premultiplyChannel(rIn, a);
                                sd[1] = premultiplyChannel(gIn, a);
                                sd[2] = premultiplyChannel(bIn, a);
                                sd[3] = a;
                            }
                        }
                    }
                }
            }

            const auto wireFormat = storePremul ? Ipc::ImagePixelFormat::Rgba8 : Ipc::ImagePixelFormat::Rgba8Unpremultiplied;
            writer->sendCanvas2DPutPixels(
                m_pageId,
                m_canvasId,
                static_cast<uint32_t>(dstX0),
                static_cast<uint32_t>(dstY0 + rowBase),
                static_cast<uint32_t>(copyW),
                static_cast<uint32_t>(chunkH),
                wireFormat,
                storePremul,
                packed);
        }

        if (updateShadow) {
            m_shadowValid = true;
            m_shadowCleared = false;
        }
    }

    String debugDescription() const final
    {
        return makeString("MonelRemoteCanvasImageBufferBackend "_s, size().width(), 'x', size().height(), " id="_s, m_canvasId);
    }

protected:
    unsigned bytesPerRow() const final
    {
        return static_cast<unsigned>(size().width()) * 4u;
    }

private:
    MonelRemoteCanvasImageBufferBackend(
        const WebCore::ImageBufferParameters& parameters,
        uint64_t pageId,
        uint64_t canvasId,
        Ipc::IpcWriter& writer,
        FontRegistrationCache& fontCache,
        ImageRegistrationCache& imageCache)
        : WebCore::ImageBufferBackend(parameters)
        , m_pageId(pageId)
        , m_canvasId(canvasId)
        , m_createdInHost(true)
        , m_imageCache(imageCache)
        , m_sharing(pageId, canvasId, parameters.backendSize(), this)
        , m_context(std::make_unique<MonelIpcGraphicsContext>(
              WebCore::FloatRect(0.0f, 0.0f, static_cast<float>(parameters.backendSize().width()), static_cast<float>(parameters.backendSize().height())),
              pageId,
              0,
              writer,
              fontCache,
              imageCache,
              m_pendingOps))
    {
        m_context->setCanvasTarget(m_sharing);
#if USE(CG)
        // WebCore's ImageBuffer::baseTransform() includes a CoreGraphics
        // bottom-left Y-flip. Cherenkov canvas textures are top-left origin on
        // all platforms, so cancel the CG flip at the IPC output root while
        // keeping WebCore's getCTM() consistent with baseTransform().
        WebCore::AffineTransform cgUnflip;
        cgUnflip.scale(1.0, -1.0);
        cgUnflip.translate(0.0, -static_cast<double>(parameters.backendSize().height()));
        m_context->setOutputRootTransform(cgUnflip);
#endif
        const auto baseTransform = WebCore::ImageBufferBackend::calculateBaseTransform(parameters);
        if (!baseTransform.isIdentity())
            m_context->concatCTM(baseTransform);
    }

    void retireSnapshot()
    {
        if (!m_snapshot)
            return;
        m_imageCache.canvasSnapshots.erase(m_snapshot.get());
        m_snapshot->retire(m_revoked);
        m_snapshot = nullptr;
    }

    bool ensureShadow(uint32_t width, uint32_t height)
    {
        if (m_shadowValid)
            return true;

        auto entry = m_readback.lock();
        if (entry) {
            std::shared_ptr<const std::vector<uint8_t>> pixels;
            {
                std::lock_guard<std::mutex> lock(remoteCanvasState().registryMutex);
                pixels = entry->pixels;
            }
            if (pixels) {
                m_shadowRgba = *pixels;
                m_shadowValid = true;
                return true;
            }
        }

        const size_t rowBytes = static_cast<size_t>(width) * 4u;
        m_shadowRgba.resize(rowBytes * height);
        if (!readbackRegion(m_pageId, m_canvasId, 0, 0, width, height, Ipc::ImagePixelFormat::Rgba8, false, m_shadowRgba.data(), rowBytes))
            return false;
        m_shadowValid = true;
        if (entry) {
            auto pixels = std::make_shared<const std::vector<uint8_t>>(m_shadowRgba);
            std::lock_guard<std::mutex> lock(remoteCanvasState().registryMutex);
            entry->pixels = std::move(pixels);
        }
        return true;
    }

    void invalidateShadow()
    {
        m_shadowCleared = false;
        m_shadowValid = false;
    }

    void copyShadowRectToDestination(
        const WebCore::IntRect& srcRect,
        const WebCore::IntRect& clipped,
        WebCore::PixelBuffer& destination) const
    {
        auto dstSpan = destination.bytes();
        const auto dstFormat = destination.format();
        const bool dstBgra = isBgraOrder(dstFormat.pixelFormat);
        const bool dstUnpremul = dstFormat.alphaFormat == WebCore::AlphaPremultiplication::Unpremultiplied;
        const int dstWidth = srcRect.width();
        const int dstHeight = srcRect.height();
        const size_t dstRowBytes = static_cast<size_t>(dstWidth) * 4u;
        const size_t srcRowBytes = static_cast<size_t>(size().width()) * 4u;
        const size_t copyRowBytes = static_cast<size_t>(clipped.width()) * 4u;
        const int dstOffsetX = clipped.x() - srcRect.x();
        const int dstOffsetY = clipped.y() - srcRect.y();

        for (int y = 0; y < clipped.height(); ++y) {
            const int dy = dstOffsetY + y;
            if (dy < 0 || dy >= dstHeight)
                continue;
            const size_t dstOffset = static_cast<size_t>(dy) * dstRowBytes + static_cast<size_t>(dstOffsetX) * 4u;
            if (dstOffset + copyRowBytes > dstSpan.size())
                continue;
            const uint8_t* srcRow = m_shadowRgba.data()
                + static_cast<size_t>(clipped.y() + y) * srcRowBytes
                + static_cast<size_t>(clipped.x()) * 4u;
            uint8_t* dstRow = dstSpan.data() + dstOffset;
            if (!dstBgra && !dstUnpremul) {
                std::memcpy(dstRow, srcRow, copyRowBytes);
                continue;
            }
            for (int x = 0; x < clipped.width(); ++x) {
                const uint8_t* sp = srcRow + static_cast<size_t>(x) * 4u;
                uint8_t r = sp[0];
                uint8_t g = sp[1];
                uint8_t b = sp[2];
                const uint8_t a = sp[3];
                if (dstUnpremul) {
                    r = unpremultiplyChannel(r, a);
                    g = unpremultiplyChannel(g, a);
                    b = unpremultiplyChannel(b, a);
                }
                uint8_t* dp = dstRow + static_cast<size_t>(x) * 4u;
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

    uint64_t m_pageId { 0 };
    uint64_t m_canvasId { 0 };
    uint64_t m_generation { 0 };
    bool m_createdInHost { false };
    bool m_revoked { false };
    ImageRegistrationCache& m_imageCache;
    RefPtr<CanvasSnapshot> m_snapshot;
    MonelRemoteCanvasSharing m_sharing;
    std::vector<uint8_t> m_pendingOps;
    std::unique_ptr<MonelIpcGraphicsContext> m_context;
    std::vector<uint8_t> m_shadowRgba;
    std::weak_ptr<CanvasReadback> m_readback;
    bool m_readsPixels { false };
    bool m_shadowCleared { true };
    bool m_shadowValid { true };
};

MonelRemoteCanvasSharing::MonelRemoteCanvasSharing(
    uint64_t pageId,
    uint64_t canvasId,
    const WebCore::IntSize& size,
    MonelRemoteCanvasImageBufferBackend* backend)
    : m_pageId(pageId)
    , m_canvasId(canvasId)
    , m_size(size)
    , m_backend(backend)
{
    auto& st = remoteCanvasState();
    std::lock_guard<std::mutex> lock(st.sharingMutex);
    st.liveSharings.insert(this);
}

MonelRemoteCanvasSharing::~MonelRemoteCanvasSharing()
{
    auto& st = remoteCanvasState();
    std::lock_guard<std::mutex> lock(st.sharingMutex);
    st.liveSharings.erase(this);
}

MonelRemoteCanvasSharing* MonelRemoteCanvasSharing::from(WebCore::ImageBufferBackendSharing* sharing)
{
    if (!sharing)
        return nullptr;
    auto& st = remoteCanvasState();
    std::lock_guard<std::mutex> lock(st.sharingMutex);
    if (!st.liveSharings.contains(sharing))
        return nullptr;
    return static_cast<MonelRemoteCanvasSharing*>(sharing);
}

bool MonelRemoteCanvasSharing::flush()
{
    if (!m_backend)
        return false;
    m_backend->flushContext();
    return true;
}

void MonelRemoteCanvasSharing::addReader(MonelRemoteCanvasSharing& target)
{
    if (&target == this)
        return;
    // A canvas switching from source to destination must retire its own
    // readers first. This keeps dependencies one level deep even for A -> B -> A.
    target.flushReaders();
    m_readers.add(target);
}

void MonelRemoteCanvasSharing::flushReaders()
{
    // The image ID names mutable GPU storage. Submit the batches that still
    // read these pixels before a write or destruction can reach the host.
    // A submitted batch revokes its weak references in every source at once.
    for (auto& reader : m_readers)
        reader.flush();
    m_readers.clear();
}

void MonelRemoteCanvasRegistry::install(
    Ipc::IpcWriter& writer,
    FontRegistrationCache& fontCache,
    ImageRegistrationCache& imageCache)
{
    auto& st = remoteCanvasState();
    {
        std::lock_guard<std::mutex> lock(st.registryMutex);
        st.writer = &writer;
        st.fontCache = &fontCache;
        st.imageCache = &imageCache;
        st.pages.clear();
        st.liveBackends.clear();
    }
    {
        std::lock_guard<std::mutex> lock(st.readbackMutex);
        st.cancelled = false;
        st.pendingReadbacks.clear();
    }
}

void MonelRemoteCanvasRegistry::uninstall()
{
    cancelAllReadbacks();
    auto& st = remoteCanvasState();
    std::lock_guard<std::mutex> lock(st.registryMutex);
    for (auto* backend : st.liveBackends)
        backend->markRevoked();
    st.liveBackends.clear();
    st.pages.clear();
    st.writer = nullptr;
    st.fontCache = nullptr;
    st.imageCache = nullptr;
}

bool MonelRemoteCanvasRegistry::isEnabled()
{
    static const bool enabled = []() {
        const char* env = std::getenv("MONEL_REMOTE_CANVAS");
        return !env || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

// The caller owns the borrowed drawing target for the duration of paint.
// Resolve it under the registry lock, then release the lock before recording.
MonelIpcGraphicsContext* MonelRemoteCanvasRegistry::drawingContext(uint64_t pageId, WebCore::GraphicsContext& target)
{
    auto& st = remoteCanvasState();
    std::lock_guard<std::mutex> lock(st.registryMutex);
    for (auto* backend : st.liveBackends) {
        if (auto* context = backend->drawingContext(pageId, target))
            return context;
    }
    return nullptr;
}

void MonelRemoteCanvasRegistry::flushAllForPage(uint64_t pageId)
{
    if (pageId == 0)
        return;
    std::vector<MonelRemoteCanvasImageBufferBackend*> targets;
    {
        auto& st = remoteCanvasState();
        std::lock_guard<std::mutex> lock(st.registryMutex);
        targets.reserve(st.liveBackends.size());
        for (auto* backend : st.liveBackends) {
            if (backend->pageId() == pageId)
                targets.push_back(backend);
        }
    }
    for (auto* backend : targets)
        backend->flushContext();
}

void MonelRemoteCanvasRegistry::clearReadbacks(uint64_t pageId)
{
    auto& st = remoteCanvasState();
    std::lock_guard<std::mutex> lock(st.registryMutex);
    if (auto it = st.pages.find(pageId); it != st.pages.end())
        it->second.clearReadbacks();
}

void MonelRemoteCanvasRegistry::revokePage(uint64_t pageId)
{
    if (pageId == 0)
        return;
    auto& st = remoteCanvasState();
    {
        std::lock_guard<std::mutex> lock(st.registryMutex);
        for (auto* backend : st.liveBackends) {
            if (backend->pageId() == pageId)
                backend->markRevoked();
        }
        st.pages.erase(pageId);
    }
}

bool MonelRemoteCanvasRegistry::tryHandleReadbackReply(const Ipc::HostMessage& message)
{
    const auto* reply = std::get_if<Ipc::MsgCanvas2DReadbackReply>(&message);
    if (!reply)
        return false;

    std::shared_ptr<PendingCanvasReadback> waiter;
    {
        auto& st = remoteCanvasState();
        std::lock_guard<std::mutex> lock(st.readbackMutex);
        auto it = st.pendingReadbacks.find(reply->requestId);
        if (it == st.pendingReadbacks.end())
            return true;
        waiter = it->second;
    }

    if (waiter) {
        {
            std::lock_guard<std::mutex> lock(waiter->mutex);
            waiter->reply = *reply;
            waiter->done = true;
        }
        waiter->cv.notify_all();
    }
    return true;
}

void MonelRemoteCanvasRegistry::cancelAllReadbacks()
{
    std::vector<std::shared_ptr<PendingCanvasReadback>> waiters;
    {
        auto& st = remoteCanvasState();
        std::lock_guard<std::mutex> lock(st.readbackMutex);
        st.cancelled = true;
        waiters.reserve(st.pendingReadbacks.size());
        for (auto& [_, waiter] : st.pendingReadbacks)
            waiters.push_back(waiter);
        st.pendingReadbacks.clear();
    }
    for (auto& waiter : waiters) {
        {
            std::lock_guard<std::mutex> lock(waiter->mutex);
            waiter->reply.ok = false;
            waiter->reply.error = "canvas readback cancelled";
            waiter->done = true;
        }
        waiter->cv.notify_all();
    }
}

RefPtr<WebCore::ImageBuffer> createRemoteCanvasImageBuffer(
    uint64_t pageId,
    const WebCore::FloatSize& size,
    float resolutionScale,
    const WebCore::ColorSpace& colorSpace,
    WebCore::ImageBufferFormat bufferFormat)
{
    if (pageId == 0 || !MonelRemoteCanvasRegistry::isEnabled())
        return nullptr;
    if (size.isEmpty() || !std::isfinite(size.width()) || !std::isfinite(size.height())
        || !std::isfinite(resolutionScale) || !(resolutionScale > 0.0f)) {
        return nullptr;
    }

    WebCore::ImageBuffer::Parameters params {
        size,
        resolutionScale,
        colorSpace,
        bufferFormat,
        WebCore::RenderingPurpose::Canvas
    };
    auto backend = MonelRemoteCanvasImageBufferBackend::create(pageId, params);
    if (!backend)
        return nullptr;

    return WebCore::ImageBuffer::create(
        WTF::move(params),
        WebCore::ImageBufferCreationContext {},
        std::move(backend));
}

} // namespace Monel
