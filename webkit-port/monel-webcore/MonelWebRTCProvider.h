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

#include <WebCore/RTCDataChannelIdentifier.h>
#include <WebCore/RTCDataChannelRemoteHandlerConnection.h>
#include <WebCore/WebRTCProvider.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include <wtf/RefPtr.h>
#include <wtf/TZoneMalloc.h>
#include <wtf/TZoneMallocInlines.h>
#include <wtf/UniqueRef.h>

namespace Monel {

inline constexpr size_t kMaxRtcSdpBytes = 256u * 1024u;
inline constexpr size_t kMaxRtcIceCandidateBytes = 4096u;
inline constexpr size_t kMaxRtcDataChannelLabelBytes = 1024u;
inline constexpr size_t kMaxRtcDataChannelProtocolBytes = 1024u;
inline constexpr size_t kMaxRtcDataChannelMessageBytes = 1024u * 1024u;

enum class MonelSdpType : uint8_t {
    Offer,
    Answer,
    Pranswer,
    Rollback,
};

enum class MonelIceTransportPolicy : uint8_t {
    All,
    Relay,
};

enum class MonelBundlePolicy : uint8_t {
    Balanced,
    MaxCompat,
    MaxBundle,
};

enum class MonelPeerConnectionState : uint8_t {
    New,
    Connecting,
    Connected,
    Disconnected,
    Failed,
    Closed,
};

enum class MonelDataChannelState : uint8_t {
    Connecting,
    Open,
    Closing,
    Closed,
};

struct MonelIceServerConfig {
    std::vector<std::string> urls;
    std::optional<std::string> username;
    std::optional<std::string> credential;
};

struct MonelPeerConnectionConfig {
    std::vector<MonelIceServerConfig> iceServers;
    MonelIceTransportPolicy iceTransportPolicy { MonelIceTransportPolicy::All };
    MonelBundlePolicy bundlePolicy { MonelBundlePolicy::Balanced };
};

struct MonelDataChannelConfig {
    std::string label;
    bool ordered { true };
    std::optional<uint16_t> maxPacketLifeTime;
    std::optional<uint16_t> maxRetransmits;
    std::string protocol;
    bool negotiated { false };
    std::optional<uint16_t> id;
    size_t maxMessageSize { 256u * 1024u };
};

// Typed IPC callback sink implemented by MonelWebCoreHost / IPC layer.
// Zero raw pointers or native handles cross this boundary; all entities are
// addressed by explicit (pageId, peerId, channelId) identifiers.
struct MonelWebRTCCallbacks {
    std::function<uint64_t(uint64_t pageId, const MonelPeerConnectionConfig&)> onCreatePeerConnection;
    std::function<void(uint64_t pageId, uint64_t peerId)> onClosePeerConnection;
    std::function<bool(uint64_t pageId, uint64_t peerId, MonelSdpType, const std::string& sdp)> onSetLocalDescription;
    std::function<bool(uint64_t pageId, uint64_t peerId, MonelSdpType, const std::string& sdp)> onSetRemoteDescription;
    std::function<bool(uint64_t pageId, uint64_t peerId, const std::string& candidate, const std::optional<std::string>& sdpMid, std::optional<uint16_t> sdpMLineIndex)> onAddIceCandidate;
    std::function<uint64_t(uint64_t pageId, uint64_t peerId, const MonelDataChannelConfig&)> onCreateDataChannel;
    std::function<bool(uint64_t pageId, uint64_t peerId, uint64_t channelId, bool isBinary, std::span<const uint8_t> data)> onSendDataChannelMessage;
    std::function<void(uint64_t pageId, uint64_t peerId, uint64_t channelId)> onCloseDataChannel;

    // Inbound Process-1 -> Process-2 callbacks delivered back to WebCore observers.
    std::function<void(uint64_t peerId, MonelPeerConnectionState)> onPeerStateChanged;
    std::function<void(uint64_t peerId, uint64_t channelId, MonelDataChannelState)> onDataChannelStateChanged;
    std::function<void(uint64_t peerId, uint64_t channelId, bool isBinary, std::span<const uint8_t> data)> onDataChannelMessage;
};

struct MonelWebRTCSharedState;
struct MonelDataChannelEndpoint;

class MonelRTCDataChannelRemoteHandlerConnection final : public WebCore::RTCDataChannelRemoteHandlerConnection {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelRTCDataChannelRemoteHandlerConnection);
public:
    static Ref<MonelRTCDataChannelRemoteHandlerConnection> create(std::shared_ptr<MonelWebRTCSharedState>, uint64_t peerId);
    ~MonelRTCDataChannelRemoteHandlerConnection() final;

    void connectToSource(WebCore::RTCDataChannelRemoteHandler&, std::optional<WebCore::ScriptExecutionContextIdentifier>, WebCore::RTCDataChannelIdentifier localId, WebCore::RTCDataChannelIdentifier remoteId) final;
    void sendData(WebCore::RTCDataChannelIdentifier remoteId, bool isRaw, std::span<const uint8_t> data) final;
    void close(WebCore::RTCDataChannelIdentifier remoteId) final;

    void notifyRemoteState(uint64_t channelId, MonelDataChannelState state);
    void notifyRemoteMessage(uint64_t channelId, bool isBinary, std::span<const uint8_t> data);

private:
    MonelRTCDataChannelRemoteHandlerConnection(std::shared_ptr<MonelWebRTCSharedState>, uint64_t peerId);

    std::shared_ptr<MonelWebRTCSharedState> m_shared;
    std::shared_ptr<MonelDataChannelEndpoint> m_endpoint;
    uint64_t m_peerId { 0 };
};

// Monel WebRTCProvider implementation for Process 2 (sandboxed MonelWebCore).
// Because Process 2 runs with heel::DenyAll network and no device nodes, all
// PeerConnection, SDP, ICE, and DataChannel operations are forwarded over typed
// IPC to Process 1's WebRtcBroker.
class MonelWebRTCProvider final : public WebCore::WebRTCProvider {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelWebRTCProvider);
public:
    static UniqueRef<MonelWebRTCProvider> create(uint64_t pageId, MonelWebRTCCallbacks callbacks = { });
    explicit MonelWebRTCProvider(uint64_t pageId, MonelWebRTCCallbacks callbacks = { });
    ~MonelWebRTCProvider() final;

    uint64_t pageId() const;
    void setCallbacks(MonelWebRTCCallbacks callbacks);

    // PeerConnection & DataChannel lifecycle forwarded to Process 1.
    uint64_t createPeerConnection(const MonelPeerConnectionConfig& config);
    void closePeerConnection(uint64_t peerId);
    bool setLocalDescription(uint64_t peerId, MonelSdpType type, const std::string& sdp);
    bool setRemoteDescription(uint64_t peerId, MonelSdpType type, const std::string& sdp);
    bool addIceCandidate(uint64_t peerId, const std::string& candidate, const std::optional<std::string>& sdpMid, std::optional<uint16_t> sdpMLineIndex);
    uint64_t createDataChannel(uint64_t peerId, const MonelDataChannelConfig& config);
    bool sendDataChannelMessage(uint64_t peerId, uint64_t channelId, bool isBinary, std::span<const uint8_t> data);
    void closeDataChannel(uint64_t peerId, uint64_t channelId);

    // Creates a DataChannel connection bound to a specific brokered peerId.
    Ref<MonelRTCDataChannelRemoteHandlerConnection> createDataChannelConnectionForPeer(uint64_t peerId);

    // Process-1 -> Process-2 inbound IPC notifications.
    void handlePeerStateChanged(uint64_t peerId, MonelPeerConnectionState state);
    void handleDataChannelStateChanged(uint64_t peerId, uint64_t channelId, MonelDataChannelState state);
    void handleDataChannelMessage(uint64_t peerId, uint64_t channelId, bool isBinary, std::span<const uint8_t> data);
    void revokeAllPeers();

    // WebCore::WebRTCProvider
    RefPtr<WebCore::RTCDataChannelRemoteHandlerConnection> createRTCDataChannelRemoteHandlerConnection() final;
#if ENABLE(WEB_RTC)
    std::optional<WebCore::RTCRtpCapabilities> receiverCapabilities(const String& kind) final;
    std::optional<WebCore::RTCRtpCapabilities> senderCapabilities(const String& kind) final;
#endif
    void setLoggingLevel(WTFLogLevel) final;
    void clearFactory() final;
    bool isLibWebRTCProvider() const final { return false; }
    bool isWebCoreLibWebRTCProvider() const final { return false; }

private:
    void initializeAudioDecodingCapabilities() final;
    void initializeVideoDecodingCapabilities() final;
    void initializeAudioEncodingCapabilities() final;
    void initializeVideoEncodingCapabilities() final;

    std::shared_ptr<MonelWebRTCSharedState> m_shared;
};

// Replaces WebCore's default LibWebRTC PeerConnectionBackend factory with a
// sandbox-safe factory that never downcasts WebRTCProvider to LibWebRTCProvider
// inside Process 2 (preventing macOS USE(LIBWEBRTC) TypeCasts.h crashes).
void installMonelPeerConnectionBackendFactory();

} // namespace Monel
