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
#include "MonelSocketProvider.h"

#include <JavaScriptCore/ArrayBuffer.h>
#include <WebCore/EmptyClients.h>
#include <WebCore/ResourceRequest.h>
#include <WebCore/ResourceResponse.h>
#include <WebCore/ThreadableWebSocketChannel.h>
#include <WebCore/WebSocketChannelClient.h>
#include <WebCore/WebTransportSession.h>
#include <atomic>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>
#include <wtf/MainThread.h>
#include <wtf/RefCounted.h>
#include <wtf/RunLoop.h>
#include <wtf/ThreadSafeWeakPtr.h>
#include <wtf/Vector.h>
#include <wtf/text/CString.h>

namespace Monel {

namespace {

constexpr size_t kMaxWsProtocols = 16;
constexpr size_t kMaxWsDataBytes = 4u * 1024u * 1024u;
constexpr size_t kMaxWsReasonBytes = 1024u;

std::string toStdUtf8(const String& s)
{
    auto utf8 = s.utf8();
    return std::string(utf8.data(), utf8.length());
}

String fromStdUtf8(const std::string& s)
{
    if (s.empty())
        return emptyString();
    return String::fromUTF8(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s.data()), s.size()));
}

std::vector<std::string> parseProtocolList(const String& protocolHeader)
{
    std::vector<std::string> result;
    std::string raw = toStdUtf8(protocolHeader);
    size_t pos = 0;
    while (pos < raw.size() && result.size() < kMaxWsProtocols) {
        size_t comma = raw.find(',', pos);
        std::string_view part = (comma == std::string::npos)
            ? std::string_view(raw).substr(pos)
            : std::string_view(raw).substr(pos, comma - pos);
        while (!part.empty() && (part.front() == ' ' || part.front() == '\t'))
            part.remove_prefix(1);
        while (!part.empty() && (part.back() == ' ' || part.back() == '\t'))
            part.remove_suffix(1);
        if (!part.empty() && part.size() <= 1024u) {
            bool hasCtrl = false;
            for (unsigned char c : part) {
                if (c < 0x20 || c == 0x7F) {
                    hasCtrl = true;
                    break;
                }
            }
            if (!hasCtrl)
                result.emplace_back(part);
        }
        if (comma == std::string::npos)
            break;
        pos = comma + 1;
    }
    return result;
}

class MonelSandboxedWebSocketChannel;

struct WsRegistryState {
    std::mutex mutex;
    Ipc::IpcWriter* writer { nullptr };
    std::atomic<uint64_t> nextWsId { 1 };
    struct Entry {
        uint64_t pageId { 0 };
        ThreadSafeWeakPtr<MonelSandboxedWebSocketChannel> channel;
    };
    std::unordered_map<uint64_t, Entry> channels;
};

WsRegistryState& wsRegistry()
{
    static WsRegistryState state;
    return state;
}

class MonelSandboxedWebSocketChannel final
    : public WebCore::ThreadableWebSocketChannel
    , public ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr<MonelSandboxedWebSocketChannel> {
public:
    static Ref<MonelSandboxedWebSocketChannel> create(uint64_t hostPageId, WebCore::WebSocketChannelClient& client)
    {
        return adoptRef(*new MonelSandboxedWebSocketChannel(hostPageId, client));
    }

    ~MonelSandboxedWebSocketChannel() final
    {
        unregisterSelf();
    }

    void ref() const final { ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr::ref(); }
    void deref() const final { ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr::deref(); }

    ConnectStatus connect(const URL& url, const String& protocol) final
    {
        m_url = url;
        m_requestedProtocol = protocol;

        if (!url.isValid() || (!url.protocolIs("ws"_s) && !url.protocolIs("wss"_s))) {
            scheduleImmediateFailure("WebSocket URL must use ws:// or wss:// scheme"_s);
            return ConnectStatus::OK;
        }

        std::string urlStr = toStdUtf8(url.string());
        if (urlStr.empty() || urlStr.size() > Ipc::kMaxWsUrlBytes) {
            scheduleImmediateFailure("WebSocket URL exceeds maximum IPC length"_s);
            return ConnectStatus::OK;
        }

        Ipc::IpcWriter* writer = nullptr;
        uint64_t wsId = 0;
        {
            auto& reg = wsRegistry();
            std::lock_guard<std::mutex> lock(reg.mutex);
            writer = reg.writer;
            if (writer && m_hostPageId != 0) {
                wsId = reg.nextWsId.fetch_add(1, std::memory_order_relaxed);
                reg.channels.emplace(wsId, WsRegistryState::Entry { m_hostPageId, ThreadSafeWeakPtr { *this } });
            }
        }

        if (!writer || wsId == 0) {
            scheduleImmediateFailure("WebSocket IPC broker is not available"_s);
            return ConnectStatus::OK;
        }

        m_wsId = wsId;
        m_hasCreatedHandshake = true;
        auto protocols = parseProtocolList(protocol);
        if (!writer->sendWsConnect(m_wsId, m_hostPageId, urlStr, protocols)) {
            unregisterSelf();
            scheduleImmediateFailure("Failed to send WsConnect IPC message"_s);
            return ConnectStatus::OK;
        }
        return ConnectStatus::OK;
    }

    String subprotocol() final { return m_subprotocol; }
    String extensions() final { return m_extensions; }

    void send(CString&& message) final
    {
        if (m_closed || m_disconnected || m_wsId == 0)
            return;
        if (message.length() > kMaxWsDataBytes) {
            fail("WebSocket message exceeds maximum IPC payload size"_s);
            return;
        }
        Ipc::IpcWriter* writer = currentWriter();
        if (!writer)
            return;
        auto bytes = std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(message.data()),
            message.length());
        writer->sendWsSend(m_wsId, false, bytes);
        if (RefPtr client = m_client.get())
            client->didUpdateBufferedAmount(0);
    }

    void send(const JSC::ArrayBuffer& binaryData, unsigned byteOffset, unsigned byteLength) final
    {
        if (m_closed || m_disconnected || m_wsId == 0)
            return;
        if (byteLength > kMaxWsDataBytes || byteOffset > binaryData.byteLength() || byteLength > binaryData.byteLength() - byteOffset) {
            fail("WebSocket binary payload out of bounds or exceeds maximum IPC size"_s);
            return;
        }
        Ipc::IpcWriter* writer = currentWriter();
        if (!writer)
            return;
        const auto* base = static_cast<const uint8_t*>(binaryData.data());
        auto bytes = std::span<const uint8_t>(base ? base + byteOffset : nullptr, base ? byteLength : 0u);
        writer->sendWsSend(m_wsId, true, bytes);
        if (RefPtr client = m_client.get())
            client->didUpdateBufferedAmount(0);
    }

    void send(WebCore::Blob&) final
    {
        if (m_closed || m_disconnected || m_wsId == 0)
            return;
        fail("WebSocket Blob send is not yet supported across IPC boundary"_s);
    }

    void close(int code, const String& reason) final
    {
        if (m_closed || m_closing || m_disconnected)
            return;
        m_closing = true;

        uint16_t wireCode = 0;
        if (code != CloseEventCodeNotSpecified && code >= 0 && code <= 65535)
            wireCode = static_cast<uint16_t>(code);

        std::string wireReason = toStdUtf8(reason);
        if (wireReason.size() > kMaxWsReasonBytes)
            wireReason.resize(kMaxWsReasonBytes);

        if (RefPtr client = m_client.get())
            client->didStartClosingHandshake();

        Ipc::IpcWriter* writer = currentWriter();
        if (writer && m_wsId != 0 && writer->sendWsClose(m_wsId, wireCode, wireReason))
            return;

        // No broker connection available to complete the handshake: close locally.
        m_closed = true;
        m_connected = false;
        unregisterSelf();
        const unsigned short finalCode = wireCode != 0 ? wireCode : CloseEventCodeNormalClosure;
        String finalReason = reason;
        WTF::RunLoop::mainSingleton().dispatch([weakThis = ThreadSafeWeakPtr { *this }, finalCode, finalReason = WTF::move(finalReason)]() {
            RefPtr self = weakThis.get();
            if (!self || self->m_disconnected)
                return;
            if (RefPtr client = self->m_client.get()) {
                client->didClose(
                    0,
                    WebCore::WebSocketChannelClient::ClosingHandshakeComplete,
                    finalCode,
                    finalReason);
            }
        });
    }

    void fail(String&& reason) final
    {
        if (m_closed || m_disconnected)
            return;
        m_closed = true;
        m_connected = false;
        if (auto* writer = currentWriter(); writer && m_wsId != 0)
            writer->sendWsClose(m_wsId, 0, "");
        unregisterSelf();
        if (RefPtr client = m_client.get()) {
            client->didReceiveMessageError(WTF::move(reason));
            client->didClose(
                0,
                WebCore::WebSocketChannelClient::ClosingHandshakeIncomplete,
                CloseEventCodeAbnormalClosure,
                emptyString());
        }
    }

    void disconnect() final
    {
        if (!m_closed && !m_closing && m_wsId != 0) {
            if (auto* writer = currentWriter())
                writer->sendWsClose(m_wsId, CloseEventCodeGoingAway, "");
        }
        m_disconnected = true;
        m_closed = true;
        m_connected = false;
        m_client = nullptr;
        unregisterSelf();
    }

    void suspend() final { }
    void resume() final { }

    WebCore::WebSocketChannelIdentifier progressIdentifier() const final { return m_progressId; }
    bool hasCreatedHandshake() const final { return m_hasCreatedHandshake; }
    bool isConnected() const final { return m_connected && !m_closed && !m_disconnected; }

    WebCore::ResourceRequest clientHandshakeRequest(const CookieGetter&) const final
    {
        return WebCore::ResourceRequest { URL { m_url } };
    }

    const WebCore::ResourceResponse& serverHandshakeResponse() const final
    {
        return m_response;
    }

    // Inbound Process-1 broker event dispatchers (called on main thread).
    void handleOpened(const std::string& protocol, const std::string& extensions)
    {
        if (m_closed || m_disconnected)
            return;
        m_connected = true;
        m_subprotocol = fromStdUtf8(protocol);
        m_extensions = fromStdUtf8(extensions);
        if (RefPtr client = m_client.get())
            client->didConnect();
    }

    void handleMessage(bool binary, const std::vector<uint8_t>& data)
    {
        if (m_closed || m_disconnected)
            return;
        RefPtr client = m_client.get();
        if (!client)
            return;
        if (binary) {
            Vector<uint8_t> payload;
            payload.reserveInitialCapacity(data.size());
            if (!data.empty())
                payload.append(std::span<const uint8_t>(data.data(), data.size()));
            client->didReceiveBinaryData(WTF::move(payload));
        } else {
            String text = data.empty()
                ? emptyString()
                : String::fromUTF8(std::span<const uint8_t>(data.data(), data.size()));
            client->didReceiveMessage(WTF::move(text));
        }
    }

    void handleError(const std::string& message)
    {
        if (m_closed || m_disconnected)
            return;
        if (RefPtr client = m_client.get())
            client->didReceiveMessageError(fromStdUtf8(message));
    }

    void handleClosed(bool clean, uint16_t code, const std::string& reason)
    {
        if (m_closed || m_disconnected)
            return;
        m_closed = true;
        m_connected = false;
        unregisterSelf();
        if (RefPtr client = m_client.get()) {
            client->didClose(
                0,
                clean
                    ? WebCore::WebSocketChannelClient::ClosingHandshakeComplete
                    : WebCore::WebSocketChannelClient::ClosingHandshakeIncomplete,
                code,
                fromStdUtf8(reason));
        }
    }

private:
    MonelSandboxedWebSocketChannel(uint64_t hostPageId, WebCore::WebSocketChannelClient& client)
        : m_hostPageId(hostPageId)
        , m_client(client)
        , m_progressId(WebCore::WebSocketChannelIdentifier::generate())
    {
    }

    static Ipc::IpcWriter* currentWriter()
    {
        auto& reg = wsRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        return reg.writer;
    }

    void unregisterSelf()
    {
        if (m_wsId == 0)
            return;
        const uint64_t id = m_wsId;
        m_wsId = 0;
        auto& reg = wsRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        reg.channels.erase(id);
    }

    void scheduleImmediateFailure(String&& reason)
    {
        WTF::RunLoop::mainSingleton().dispatch([weakThis = ThreadSafeWeakPtr { *this }, reason = WTF::move(reason)]() mutable {
            RefPtr self = weakThis.get();
            if (!self || self->m_closed || self->m_disconnected)
                return;
            self->m_closed = true;
            self->m_connected = false;
            if (RefPtr client = self->m_client.get()) {
                client->didReceiveMessageError(WTF::move(reason));
                client->didClose(
                    0,
                    WebCore::WebSocketChannelClient::ClosingHandshakeIncomplete,
                    CloseEventCodeAbnormalClosure,
                    emptyString());
            }
        });
    }

    uint64_t m_hostPageId { 0 };
    uint64_t m_wsId { 0 };
    ThreadSafeWeakPtr<WebCore::WebSocketChannelClient> m_client;
    WebCore::WebSocketChannelIdentifier m_progressId;
    URL m_url;
    String m_requestedProtocol;
    String m_subprotocol;
    String m_extensions;
    WebCore::ResourceResponse m_response;
    bool m_hasCreatedHandshake { false };
    bool m_connected { false };
    bool m_closing { false };
    bool m_closed { false };
    bool m_disconnected { false };
};

RefPtr<MonelSandboxedWebSocketChannel> lookupChannel(uint64_t wsId)
{
    auto& reg = wsRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.channels.find(wsId);
    if (it == reg.channels.end())
        return nullptr;
    return it->second.channel.get();
}

} // namespace

void MonelWebSocketRegistry::install(Ipc::IpcWriter& writer)
{
    auto& reg = wsRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    reg.writer = &writer;
}

void MonelWebSocketRegistry::uninstall()
{
    cancelAll();
    auto& reg = wsRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    reg.writer = nullptr;
}

void MonelWebSocketRegistry::handleOpened(const Ipc::MsgWsOpened& msg)
{
    if (auto ch = lookupChannel(msg.wsId))
        ch->handleOpened(msg.protocol, msg.extensions);
}

void MonelWebSocketRegistry::handleMessage(const Ipc::MsgWsMessage& msg)
{
    if (auto ch = lookupChannel(msg.wsId))
        ch->handleMessage(msg.binary, msg.data);
}

void MonelWebSocketRegistry::handleError(const Ipc::MsgWsError& msg)
{
    if (auto ch = lookupChannel(msg.wsId))
        ch->handleError(msg.message);
}

void MonelWebSocketRegistry::handleClosed(const Ipc::MsgWsClosed& msg)
{
    if (auto ch = lookupChannel(msg.wsId))
        ch->handleClosed(msg.clean, msg.code, msg.reason);
}

void MonelWebSocketRegistry::revokePage(uint64_t pageId)
{
    std::vector<RefPtr<MonelSandboxedWebSocketChannel>> victims;
    {
        auto& reg = wsRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        for (auto it = reg.channels.begin(); it != reg.channels.end(); ) {
            if (it->second.pageId == pageId) {
                if (auto ch = it->second.channel.get())
                    victims.push_back(WTF::move(ch));
                it = reg.channels.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& ch : victims)
        ch->handleClosed(false, WebCore::ThreadableWebSocketChannel::CloseEventCodeAbnormalClosure, "page closed");
}

void MonelWebSocketRegistry::cancelAll()
{
    std::vector<RefPtr<MonelSandboxedWebSocketChannel>> victims;
    {
        auto& reg = wsRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        victims.reserve(reg.channels.size());
        for (auto& [_, entry] : reg.channels) {
            if (auto ch = entry.channel.get())
                victims.push_back(WTF::move(ch));
        }
        reg.channels.clear();
    }
    for (auto& ch : victims)
        ch->handleClosed(false, WebCore::ThreadableWebSocketChannel::CloseEventCodeAbnormalClosure, "engine shutting down");
}

Ref<MonelSocketProvider> MonelSocketProvider::create(uint64_t hostPageId)
{
    return adoptRef(*new MonelSocketProvider(hostPageId));
}

RefPtr<WebCore::ThreadableWebSocketChannel> MonelSocketProvider::createWebSocketChannel(
    WebCore::Document&,
    WebCore::WebSocketChannelClient& client,
    WebCore::IsInitiatedByDedicatedWorker)
{
    return MonelSandboxedWebSocketChannel::create(m_hostPageId, client);
}

Ref<WebCore::WebTransportSession> MonelSocketProvider::createWebTransportSession(
    WebCore::ScriptExecutionContext& context,
    WebCore::WebTransportSessionClient& client)
{
    return WebCore::emptySocketProvider()->createWebTransportSession(context, client);
}

} // namespace Monel
