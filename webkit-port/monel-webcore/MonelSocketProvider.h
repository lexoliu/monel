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

#include <WebCore/SocketProvider.h>
#include <cstdint>
#include <wtf/Ref.h>

namespace Monel {

class MonelWebSocketRegistry {
public:
    static void install(Ipc::IpcWriter& writer);
    static void uninstall();

    static void handleOpened(const Ipc::MsgWsOpened& msg);
    static void handleMessage(const Ipc::MsgWsMessage& msg);
    static void handleError(const Ipc::MsgWsError& msg);
    static void handleClosed(const Ipc::MsgWsClosed& msg);

    static void revokePage(uint64_t pageId);
    static void cancelAll();
};

class MonelSocketProvider final : public WebCore::SocketProvider {
public:
    static Ref<MonelSocketProvider> create(uint64_t hostPageId);
    ~MonelSocketProvider() final = default;

    RefPtr<WebCore::ThreadableWebSocketChannel> createWebSocketChannel(
        WebCore::ScriptExecutionContext&,
        WebCore::WebSocketChannelClient&,
        WebCore::IsInitiatedByWorker) final;

    Ref<WebCore::WebTransportSession> createWebTransportSession(
        WebCore::ScriptExecutionContext&,
        WebCore::WebTransportSessionClient&) final;

private:
    explicit MonelSocketProvider(uint64_t hostPageId)
        : m_hostPageId(hostPageId)
    {
    }

    uint64_t m_hostPageId { 0 };
};

} // namespace Monel
