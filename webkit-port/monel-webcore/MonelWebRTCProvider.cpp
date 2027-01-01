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
#include "MonelWebRTCProvider.h"

#if ENABLE(WEB_RTC)
#include "Modules/mediastream/PeerConnectionBackend.h"
#include <WebCore/RTCDataChannelRemoteHandler.h>
#endif
#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <wtf/TZoneMallocInlines.h>
#include <wtf/WeakPtr.h>

namespace Monel {

struct MonelDataChannelEndpoint {
    std::mutex mutex;
    std::unordered_map<uint64_t, uint64_t> remoteToBrokerChannelId;
#if ENABLE(WEB_RTC)
    std::unordered_map<uint64_t, WeakPtr<WebCore::RTCDataChannelRemoteHandler>> handlers;
#endif

    void notifyRemoteState(uint64_t channelId, MonelDataChannelState state)
    {
#if ENABLE(WEB_RTC)
        WeakPtr<WebCore::RTCDataChannelRemoteHandler> handler;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = handlers.find(channelId);
            if (it != handlers.end())
                handler = it->second;
        }
        if (auto* ptr = handler.get()) {
            WebCore::RTCDataChannelState mapped = WebCore::RTCDataChannelState::Closed;
            switch (state) {
            case MonelDataChannelState::Connecting:
                mapped = WebCore::RTCDataChannelState::Connecting;
                break;
            case MonelDataChannelState::Open:
                mapped = WebCore::RTCDataChannelState::Open;
                break;
            case MonelDataChannelState::Closing:
                mapped = WebCore::RTCDataChannelState::Closing;
                break;
            case MonelDataChannelState::Closed:
                mapped = WebCore::RTCDataChannelState::Closed;
                break;
            }
            ptr->didChangeReadyState(mapped);
        }
#else
        (void)channelId;
        (void)state;
#endif
    }

    void notifyRemoteMessage(uint64_t channelId, bool isBinary, std::span<const uint8_t> data)
    {
#if ENABLE(WEB_RTC)
        WeakPtr<WebCore::RTCDataChannelRemoteHandler> handler;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = handlers.find(channelId);
            if (it != handlers.end())
                handler = it->second;
        }
        if (auto* ptr = handler.get()) {
            if (isBinary)
                ptr->didReceiveRawData(data);
            else
                ptr->didReceiveStringData(String::fromUTF8(data));
        }
#else
        (void)channelId;
        (void)isBinary;
        (void)data;
#endif
    }
};

struct MonelWebRTCSharedState {
    struct TrackedPeer {
        uint64_t peerId { 0 };
        MonelPeerConnectionState state { MonelPeerConnectionState::New };
        std::unordered_map<uint64_t, MonelDataChannelState> dataChannels;
        std::vector<std::weak_ptr<MonelDataChannelEndpoint>> endpoints;
    };

    uint64_t pageId { 0 };
    std::mutex mutex;
    MonelWebRTCCallbacks callbacks;
    uint64_t nextLocalPeerId { 1 };
    uint64_t nextLocalChannelId { 1 };
    bool revoked { false };
    std::unordered_map<uint64_t, TrackedPeer> peers;
};

namespace {

bool containsForbiddenControlChars(const std::string& text, bool allowNewlines)
{
    for (unsigned char ch : text) {
        if (ch == 0 || ch == 0x7F)
            return true;
        if (ch < 0x20 && !(allowNewlines && (ch == '\r' || ch == '\n')))
            return true;
    }
    return false;
}

bool validateSdpInput(MonelSdpType type, const std::string& sdp)
{
    if (type == MonelSdpType::Rollback)
        return sdp.empty();
    if (sdp.empty() || sdp.size() > kMaxRtcSdpBytes)
        return false;
    return !containsForbiddenControlChars(sdp, true);
}

bool validateIceCandidateInput(const std::string& candidate, const std::optional<std::string>& sdpMid)
{
    if (candidate.empty() || candidate.size() > kMaxRtcIceCandidateBytes)
        return false;
    if (containsForbiddenControlChars(candidate, false))
        return false;
    if (sdpMid && (sdpMid->empty() || sdpMid->size() > 256u || containsForbiddenControlChars(*sdpMid, false)))
        return false;
    return true;
}

bool validateDataChannelConfig(const MonelDataChannelConfig& config)
{
    if (config.label.size() > kMaxRtcDataChannelLabelBytes)
        return false;
    if (config.protocol.size() > kMaxRtcDataChannelProtocolBytes)
        return false;
    if (config.maxPacketLifeTime && config.maxRetransmits)
        return false;
    if (config.id && *config.id == 65535u)
        return false;
    if (config.negotiated && !config.id)
        return false;
    if (config.maxMessageSize == 0 || config.maxMessageSize > Ipc::kMaxRtcDataChannelMessageBytes)
        return false;
    return true;
}

uint64_t createDataChannelImpl(MonelWebRTCSharedState& shared, uint64_t peerId, const MonelDataChannelConfig& config)
{
    if (peerId == 0 || !validateDataChannelConfig(config))
        return 0;

    std::function<uint64_t(uint64_t, uint64_t, const MonelDataChannelConfig&)> cb;
    {
        std::lock_guard<std::mutex> lock(shared.mutex);
        if (shared.revoked)
            return 0;
        auto it = shared.peers.find(peerId);
        if (it == shared.peers.end() || it->second.state == MonelPeerConnectionState::Closed)
            return 0;
        cb = shared.callbacks.onCreateDataChannel;
    }

    uint64_t channelId = cb ? cb(shared.pageId, peerId, config) : 0;
    std::lock_guard<std::mutex> lock(shared.mutex);
    if (shared.revoked)
        return 0;
    auto it = shared.peers.find(peerId);
    if (it == shared.peers.end())
        return 0;
    if (channelId == 0 && !cb)
        channelId = shared.nextLocalChannelId++;
    if (channelId != 0)
        it->second.dataChannels[channelId] = MonelDataChannelState::Connecting;
    return channelId;
}

bool sendDataChannelMessageImpl(
    MonelWebRTCSharedState& shared,
    uint64_t peerId,
    uint64_t channelId,
    bool isBinary,
    std::span<const uint8_t> data)
{
    if (peerId == 0 || channelId == 0 || data.size() > Ipc::kMaxRtcDataChannelMessageBytes)
        return false;

    std::function<bool(uint64_t, uint64_t, uint64_t, bool, std::span<const uint8_t>)> cb;
    {
        std::lock_guard<std::mutex> lock(shared.mutex);
        if (shared.revoked)
            return false;
        auto peerIt = shared.peers.find(peerId);
        if (peerIt == shared.peers.end() || peerIt->second.state == MonelPeerConnectionState::Closed)
            return false;
        auto chIt = peerIt->second.dataChannels.find(channelId);
        if (chIt == peerIt->second.dataChannels.end() || chIt->second == MonelDataChannelState::Closed)
            return false;
        cb = shared.callbacks.onSendDataChannelMessage;
    }
    return cb ? cb(shared.pageId, peerId, channelId, isBinary, data) : true;
}

void closeDataChannelImpl(MonelWebRTCSharedState& shared, uint64_t peerId, uint64_t channelId)
{
    if (peerId == 0 || channelId == 0)
        return;

    std::function<void(uint64_t, uint64_t, uint64_t)> cb;
    {
        std::lock_guard<std::mutex> lock(shared.mutex);
        if (shared.revoked)
            return;
        auto peerIt = shared.peers.find(peerId);
        if (peerIt == shared.peers.end())
            return;
        auto chIt = peerIt->second.dataChannels.find(channelId);
        if (chIt == peerIt->second.dataChannels.end())
            return;
        chIt->second = MonelDataChannelState::Closed;
        cb = shared.callbacks.onCloseDataChannel;
    }
    if (cb)
        cb(shared.pageId, peerId, channelId);
}

std::vector<std::shared_ptr<MonelDataChannelEndpoint>> collectLiveEndpoints(
    MonelWebRTCSharedState::TrackedPeer& peer)
{
    std::vector<std::shared_ptr<MonelDataChannelEndpoint>> live;
    live.reserve(peer.endpoints.size());
    std::erase_if(peer.endpoints, [&live](const std::weak_ptr<MonelDataChannelEndpoint>& weak) {
        if (auto locked = weak.lock()) {
            live.push_back(WTF::move(locked));
            return false;
        }
        return true;
    });
    return live;
}

} // namespace

Ref<MonelRTCDataChannelRemoteHandlerConnection> MonelRTCDataChannelRemoteHandlerConnection::create(
    std::shared_ptr<MonelWebRTCSharedState> shared,
    uint64_t peerId)
{
    return adoptRef(*new MonelRTCDataChannelRemoteHandlerConnection(WTF::move(shared), peerId));
}

MonelRTCDataChannelRemoteHandlerConnection::MonelRTCDataChannelRemoteHandlerConnection(
    std::shared_ptr<MonelWebRTCSharedState> shared,
    uint64_t peerId)
    : m_shared(WTF::move(shared))
    , m_endpoint(std::make_shared<MonelDataChannelEndpoint>())
    , m_peerId(peerId)
{
    if (m_shared && m_peerId != 0) {
        std::lock_guard<std::mutex> lock(m_shared->mutex);
        auto it = m_shared->peers.find(m_peerId);
        if (it != m_shared->peers.end())
            it->second.endpoints.push_back(m_endpoint);
    }
}

MonelRTCDataChannelRemoteHandlerConnection::~MonelRTCDataChannelRemoteHandlerConnection() = default;

void MonelRTCDataChannelRemoteHandlerConnection::connectToSource(
    WebCore::RTCDataChannelRemoteHandler& handler,
    std::optional<WebCore::ScriptExecutionContextIdentifier>,
    WebCore::RTCDataChannelIdentifier,
    WebCore::RTCDataChannelIdentifier remoteId)
{
    if (!m_shared || !m_endpoint)
        return;

    const uint64_t remoteKey = remoteId.object().toUInt64();
    uint64_t brokerChannelId = 0;
    {
        std::lock_guard<std::mutex> lock(m_endpoint->mutex);
        auto it = m_endpoint->remoteToBrokerChannelId.find(remoteKey);
        if (it != m_endpoint->remoteToBrokerChannelId.end())
            brokerChannelId = it->second;
#if ENABLE(WEB_RTC)
        if (brokerChannelId != 0)
            m_endpoint->handlers[brokerChannelId] = handler;
#endif
    }

    if (brokerChannelId == 0 && m_peerId != 0) {
        MonelDataChannelConfig config;
        config.label = "remote-channel";
        brokerChannelId = createDataChannelImpl(*m_shared, m_peerId, config);
        if (brokerChannelId != 0) {
            std::lock_guard<std::mutex> lock(m_endpoint->mutex);
            m_endpoint->remoteToBrokerChannelId[remoteKey] = brokerChannelId;
#if ENABLE(WEB_RTC)
            m_endpoint->handlers[brokerChannelId] = handler;
#endif
        }
    }

#if ENABLE(WEB_RTC)
    handler.readyToSend();
#else
    (void)handler;
#endif
}

void MonelRTCDataChannelRemoteHandlerConnection::sendData(
    WebCore::RTCDataChannelIdentifier remoteId,
    bool isRaw,
    std::span<const uint8_t> data)
{
    if (!m_shared || !m_endpoint || m_peerId == 0)
        return;

    uint64_t channelId = 0;
    {
        std::lock_guard<std::mutex> lock(m_endpoint->mutex);
        auto it = m_endpoint->remoteToBrokerChannelId.find(remoteId.object().toUInt64());
        if (it != m_endpoint->remoteToBrokerChannelId.end())
            channelId = it->second;
    }
    if (channelId == 0)
        return;

    sendDataChannelMessageImpl(*m_shared, m_peerId, channelId, isRaw, data);
}

void MonelRTCDataChannelRemoteHandlerConnection::close(WebCore::RTCDataChannelIdentifier remoteId)
{
    if (!m_shared || !m_endpoint || m_peerId == 0)
        return;

    uint64_t channelId = 0;
    {
        std::lock_guard<std::mutex> lock(m_endpoint->mutex);
        const uint64_t key = remoteId.object().toUInt64();
        auto it = m_endpoint->remoteToBrokerChannelId.find(key);
        if (it != m_endpoint->remoteToBrokerChannelId.end()) {
            channelId = it->second;
            m_endpoint->remoteToBrokerChannelId.erase(it);
        }
#if ENABLE(WEB_RTC)
        if (channelId != 0)
            m_endpoint->handlers.erase(channelId);
#endif
    }
    if (channelId != 0)
        closeDataChannelImpl(*m_shared, m_peerId, channelId);
}

void MonelRTCDataChannelRemoteHandlerConnection::notifyRemoteState(uint64_t channelId, MonelDataChannelState state)
{
    if (m_endpoint)
        m_endpoint->notifyRemoteState(channelId, state);
}

void MonelRTCDataChannelRemoteHandlerConnection::notifyRemoteMessage(
    uint64_t channelId,
    bool isBinary,
    std::span<const uint8_t> data)
{
    if (m_endpoint)
        m_endpoint->notifyRemoteMessage(channelId, isBinary, data);
}

UniqueRef<MonelWebRTCProvider> MonelWebRTCProvider::create(uint64_t pageId, MonelWebRTCCallbacks callbacks)
{
    return makeUniqueRef<MonelWebRTCProvider>(pageId, WTF::move(callbacks));
}

MonelWebRTCProvider::MonelWebRTCProvider(uint64_t pageId, MonelWebRTCCallbacks callbacks)
    : m_shared(std::make_shared<MonelWebRTCSharedState>())
{
    m_shared->pageId = pageId;
    m_shared->callbacks = WTF::move(callbacks);
}

MonelWebRTCProvider::~MonelWebRTCProvider()
{
    revokeAllPeers();
}

uint64_t MonelWebRTCProvider::pageId() const
{
    return m_shared->pageId;
}

void MonelWebRTCProvider::setCallbacks(MonelWebRTCCallbacks callbacks)
{
    std::lock_guard<std::mutex> lock(m_shared->mutex);
    m_shared->callbacks = WTF::move(callbacks);
}

uint64_t MonelWebRTCProvider::createPeerConnection(const MonelPeerConnectionConfig& config)
{
    if (m_shared->pageId == 0)
        return 0;

    std::function<uint64_t(uint64_t, const MonelPeerConnectionConfig&)> cb;
    {
        std::lock_guard<std::mutex> lock(m_shared->mutex);
        if (m_shared->revoked)
            return 0;
        cb = m_shared->callbacks.onCreatePeerConnection;
    }

    uint64_t peerId = cb ? cb(m_shared->pageId, config) : 0;
    std::lock_guard<std::mutex> lock(m_shared->mutex);
    if (m_shared->revoked)
        return 0;
    if (peerId == 0 && !cb)
        peerId = m_shared->nextLocalPeerId++;
    if (peerId != 0) {
        MonelWebRTCSharedState::TrackedPeer tracked;
        tracked.peerId = peerId;
        m_shared->peers.emplace(peerId, WTF::move(tracked));
    }
    return peerId;
}

void MonelWebRTCProvider::closePeerConnection(uint64_t peerId)
{
    if (peerId == 0)
        return;

    std::function<void(uint64_t, uint64_t)> cb;
    {
        std::lock_guard<std::mutex> lock(m_shared->mutex);
        auto it = m_shared->peers.find(peerId);
        if (it == m_shared->peers.end())
            return;
        m_shared->peers.erase(it);
        cb = m_shared->callbacks.onClosePeerConnection;
    }
    if (cb)
        cb(m_shared->pageId, peerId);
}

bool MonelWebRTCProvider::setLocalDescription(uint64_t peerId, MonelSdpType type, const std::string& sdp)
{
    if (peerId == 0 || !validateSdpInput(type, sdp))
        return false;

    std::function<bool(uint64_t, uint64_t, MonelSdpType, const std::string&)> cb;
    {
        std::lock_guard<std::mutex> lock(m_shared->mutex);
        if (m_shared->revoked)
            return false;
        auto it = m_shared->peers.find(peerId);
        if (it == m_shared->peers.end() || it->second.state == MonelPeerConnectionState::Closed)
            return false;
        cb = m_shared->callbacks.onSetLocalDescription;
    }
    return cb ? cb(m_shared->pageId, peerId, type, sdp) : true;
}

bool MonelWebRTCProvider::setRemoteDescription(uint64_t peerId, MonelSdpType type, const std::string& sdp)
{
    if (peerId == 0 || !validateSdpInput(type, sdp))
        return false;

    std::function<bool(uint64_t, uint64_t, MonelSdpType, const std::string&)> cb;
    {
        std::lock_guard<std::mutex> lock(m_shared->mutex);
        if (m_shared->revoked)
            return false;
        auto it = m_shared->peers.find(peerId);
        if (it == m_shared->peers.end() || it->second.state == MonelPeerConnectionState::Closed)
            return false;
        cb = m_shared->callbacks.onSetRemoteDescription;
    }
    return cb ? cb(m_shared->pageId, peerId, type, sdp) : true;
}

bool MonelWebRTCProvider::addIceCandidate(
    uint64_t peerId,
    const std::string& candidate,
    const std::optional<std::string>& sdpMid,
    std::optional<uint16_t> sdpMLineIndex)
{
    if (peerId == 0 || !validateIceCandidateInput(candidate, sdpMid))
        return false;

    std::function<bool(uint64_t, uint64_t, const std::string&, const std::optional<std::string>&, std::optional<uint16_t>)> cb;
    {
        std::lock_guard<std::mutex> lock(m_shared->mutex);
        if (m_shared->revoked)
            return false;
        auto it = m_shared->peers.find(peerId);
        if (it == m_shared->peers.end() || it->second.state == MonelPeerConnectionState::Closed)
            return false;
        cb = m_shared->callbacks.onAddIceCandidate;
    }
    return cb ? cb(m_shared->pageId, peerId, candidate, sdpMid, sdpMLineIndex) : true;
}

uint64_t MonelWebRTCProvider::createDataChannel(uint64_t peerId, const MonelDataChannelConfig& config)
{
    return createDataChannelImpl(*m_shared, peerId, config);
}

bool MonelWebRTCProvider::sendDataChannelMessage(
    uint64_t peerId,
    uint64_t channelId,
    bool isBinary,
    std::span<const uint8_t> data)
{
    return sendDataChannelMessageImpl(*m_shared, peerId, channelId, isBinary, data);
}

void MonelWebRTCProvider::closeDataChannel(uint64_t peerId, uint64_t channelId)
{
    closeDataChannelImpl(*m_shared, peerId, channelId);
}

Ref<MonelRTCDataChannelRemoteHandlerConnection> MonelWebRTCProvider::createDataChannelConnectionForPeer(uint64_t peerId)
{
    return MonelRTCDataChannelRemoteHandlerConnection::create(m_shared, peerId);
}

void MonelWebRTCProvider::handlePeerStateChanged(uint64_t peerId, MonelPeerConnectionState state)
{
    std::function<void(uint64_t, MonelPeerConnectionState)> listener;
    {
        std::lock_guard<std::mutex> lock(m_shared->mutex);
        auto it = m_shared->peers.find(peerId);
        if (it != m_shared->peers.end())
            it->second.state = state;
        listener = m_shared->callbacks.onPeerStateChanged;
    }
    if (listener)
        listener(peerId, state);
}

void MonelWebRTCProvider::handleDataChannelStateChanged(
    uint64_t peerId,
    uint64_t channelId,
    MonelDataChannelState state)
{
    std::function<void(uint64_t, uint64_t, MonelDataChannelState)> listener;
    std::vector<std::shared_ptr<MonelDataChannelEndpoint>> endpoints;
    {
        std::lock_guard<std::mutex> lock(m_shared->mutex);
        auto peerIt = m_shared->peers.find(peerId);
        if (peerIt != m_shared->peers.end()) {
            peerIt->second.dataChannels[channelId] = state;
            endpoints = collectLiveEndpoints(peerIt->second);
        }
        listener = m_shared->callbacks.onDataChannelStateChanged;
    }
    for (const auto& endpoint : endpoints)
        endpoint->notifyRemoteState(channelId, state);
    if (listener)
        listener(peerId, channelId, state);
}

void MonelWebRTCProvider::handleDataChannelMessage(
    uint64_t peerId,
    uint64_t channelId,
    bool isBinary,
    std::span<const uint8_t> data)
{
    if (data.size() > Ipc::kMaxRtcDataChannelMessageBytes)
        return;

    std::function<void(uint64_t, uint64_t, bool, std::span<const uint8_t>)> listener;
    std::vector<std::shared_ptr<MonelDataChannelEndpoint>> endpoints;
    {
        std::lock_guard<std::mutex> lock(m_shared->mutex);
        auto peerIt = m_shared->peers.find(peerId);
        if (peerIt == m_shared->peers.end())
            return;
        endpoints = collectLiveEndpoints(peerIt->second);
        listener = m_shared->callbacks.onDataChannelMessage;
    }
    for (const auto& endpoint : endpoints)
        endpoint->notifyRemoteMessage(channelId, isBinary, data);
    if (listener)
        listener(peerId, channelId, isBinary, data);
}

void MonelWebRTCProvider::revokeAllPeers()
{
    std::vector<uint64_t> peerIds;
    std::function<void(uint64_t, uint64_t)> closeCb;
    {
        std::lock_guard<std::mutex> lock(m_shared->mutex);
        m_shared->revoked = true;
        peerIds.reserve(m_shared->peers.size());
        for (const auto& entry : m_shared->peers)
            peerIds.push_back(entry.first);
        m_shared->peers.clear();
        closeCb = m_shared->callbacks.onClosePeerConnection;
    }
    if (closeCb) {
        for (uint64_t peerId : peerIds)
            closeCb(m_shared->pageId, peerId);
    }
}

RefPtr<WebCore::RTCDataChannelRemoteHandlerConnection> MonelWebRTCProvider::createRTCDataChannelRemoteHandlerConnection()
{
    return MonelRTCDataChannelRemoteHandlerConnection::create(m_shared, 0);
}

#if ENABLE(WEB_RTC)
std::optional<WebCore::RTCRtpCapabilities> MonelWebRTCProvider::receiverCapabilities(const String&)
{
    return std::nullopt;
}

std::optional<WebCore::RTCRtpCapabilities> MonelWebRTCProvider::senderCapabilities(const String&)
{
    return std::nullopt;
}
#endif

void MonelWebRTCProvider::setLoggingLevel(WTFLogLevel)
{
}

void MonelWebRTCProvider::clearFactory()
{
    revokeAllPeers();
}

void MonelWebRTCProvider::initializeAudioDecodingCapabilities()
{
}

void MonelWebRTCProvider::initializeVideoDecodingCapabilities()
{
}

void MonelWebRTCProvider::initializeAudioEncodingCapabilities()
{
}

void MonelWebRTCProvider::initializeVideoEncodingCapabilities()
{
}

#if ENABLE(WEB_RTC)
static const std::unique_ptr<WebCore::PeerConnectionBackend> createMonelNoLibWebRTCBackend(
    WebCore::RTCPeerConnection&, WebCore::MediaEndpointConfiguration&&)
{
    return nullptr;
}

void installMonelPeerConnectionBackendFactory()
{
    WebCore::PeerConnectionBackend::create = createMonelNoLibWebRTCBackend;
}
#else
void installMonelPeerConnectionBackendFactory()
{
}
#endif

} // namespace Monel
