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

#include <WebCore/DestinationColorSpace.h>
#include <WebCore/FloatSize.h>
#include <WebCore/ImageBuffer.h>
#include <WebCore/ImageBufferBackend.h>
#include <WebCore/IntSize.h>
#include <WebCore/RenderingMode.h>
#include <cstdint>
#include <wtf/CanMakeWeakPtr.h>
#include <wtf/CheckedPtr.h>
#include <wtf/RefPtr.h>
#include <wtf/TZoneMalloc.h>
#include <wtf/WeakHashSet.h>

namespace Monel {

class MonelIpcGraphicsContext;
struct FontRegistrationCache;
struct ImageRegistrationCache;
class MonelRemoteCanvasImageBufferBackend;

class MonelRemoteCanvasSharing final : public WebCore::ImageBufferBackendSharing, public CanMakeWeakPtr<MonelRemoteCanvasSharing>, public CanMakeCheckedPtr<MonelRemoteCanvasSharing> {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelRemoteCanvasSharing);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(MonelRemoteCanvasSharing);
public:
    MonelRemoteCanvasSharing(
        uint64_t pageId,
        uint64_t canvasId,
        const WebCore::IntSize& size,
        MonelRemoteCanvasImageBufferBackend* backend);
    ~MonelRemoteCanvasSharing() final;

    // Safe lookup without RTTI (-fno-rtti compatible).
    static MonelRemoteCanvasSharing* from(WebCore::ImageBufferBackendSharing* sharing);

    uint64_t pageId() const { return m_pageId; }
    uint64_t canvasId() const { return m_canvasId; }
    uint64_t gpuImageId() const { return Ipc::kCanvas2DImageIdBase | m_canvasId; }
    WebCore::IntSize size() const { return m_size; }

    void detachBackend() { m_backend = nullptr; }
    bool flush();
    void addReader(MonelRemoteCanvasSharing&);
    void flushReaders();
    void finishBatch() { weakPtrFactory().revokeAll(); }

private:
    uint64_t m_pageId { 0 };
    uint64_t m_canvasId { 0 };
    WebCore::IntSize m_size;
    MonelRemoteCanvasImageBufferBackend* m_backend { nullptr };
    WeakHashSet<MonelRemoteCanvasSharing> m_readers;
};

class MonelRemoteCanvasRegistry {
public:
    static void install(
        Ipc::IpcWriter& writer,
        FontRegistrationCache& fontCache,
        ImageRegistrationCache& imageCache);
    static void uninstall();

    static bool isEnabled();
    static MonelIpcGraphicsContext* drawingContext(uint64_t pageId, WebCore::GraphicsContext&);
    static void flushAllForPage(uint64_t pageId);
    static void clearReadbacks(uint64_t pageId);
    static void revokePage(uint64_t pageId);

    // Called from the IPC reader thread to wake synchronous getImageData/toDataURL readbacks.
    static bool tryHandleReadbackReply(const Ipc::HostMessage& message);
    static void cancelAllReadbacks();
};

RefPtr<WebCore::ImageBuffer> createRemoteCanvasImageBuffer(
    uint64_t pageId,
    const WebCore::FloatSize& size,
    float resolutionScale,
    const WebCore::DestinationColorSpace& colorSpace,
    WebCore::ImageBufferFormat bufferFormat);

} // namespace Monel
