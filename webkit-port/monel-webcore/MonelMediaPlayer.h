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

#include "IpcProtocol.h"

#include <cstdint>
#include <functional>

namespace Monel {

class MonelIpcGraphicsContext;

// Thread-local active IPC graphics context guard used so MonelMediaPlayer::paint
// can identify our MonelIpcGraphicsContext without RTTI (-fno-rtti).
class ActiveMonelIpcGraphicsContextScope {
public:
    explicit ActiveMonelIpcGraphicsContextScope(MonelIpcGraphicsContext* context);
    ~ActiveMonelIpcGraphicsContextScope();

    ActiveMonelIpcGraphicsContextScope(const ActiveMonelIpcGraphicsContextScope&) = delete;
    ActiveMonelIpcGraphicsContextScope& operator=(const ActiveMonelIpcGraphicsContextScope&) = delete;

private:
    MonelIpcGraphicsContext* m_previous { nullptr };
};

MonelIpcGraphicsContext* activeMonelIpcGraphicsContext();

struct MonelVideoSlotInfo {
    uint64_t imageId { 0 };
    uint32_t width { 0 };
    uint32_t height { 0 };
};

// Resolves an opaque PlatformLayer* token returned by MonelIpcMediaPlayerPrivate::platformLayer()
// back to its Process-1 video image slot metadata (safe across macOS/Linux without RTTI or ObjC).
bool lookupMonelVideoSlot(const void* platformLayerToken, MonelVideoSlotInfo& outInfo);

// Process-2 dual-process media player registry bridging WebCore HTMLMediaElement
// and MediaSource/SourceBuffer to Process 1's WaterKit MediaBroker over typed IPC.
// Disables in-process AVFoundation/GStreamer so sandboxed MonelWebCore never
// touches CoreMedia/VideoToolbox/AudioHAL XPC services inside heel.
class MonelMediaRegistry {
public:
    static void install(Ipc::IpcWriter& writer, std::function<uint64_t()> activePageIdProvider);
    static void uninstall();

    static void setCapabilities(bool h264Hw, bool h265Hw, bool av1, bool aac);
    static void handleAppendAck(const Ipc::MsgMediaAppendAck& ack);
    static void handleStateUpdate(const Ipc::MsgMediaStateUpdate& update);
    static void revokePage(uint64_t pageId);
};

} // namespace Monel
