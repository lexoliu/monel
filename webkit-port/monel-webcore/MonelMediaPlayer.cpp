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

#include "config.h"
#include "MonelMediaPlayer.h"

#include "MonelIpcGraphicsContext.h"
#include "MonelRemoteCanvasBackend.h"

#if ENABLE(VIDEO)

#include <WebCore/AudioHardwareListener.h>
#if USE(AUDIO_SESSION)
#include <WebCore/AudioSession.h>
#include <wtf/NativePromise.h>
#endif
#include <WebCore/AudioTrackPrivate.h>
#include <WebCore/Color.h>
#include <WebCore/ContentType.h>
#include <WebCore/DeprecatedGlobalSettings.h>
#include <WebCore/DestinationColorSpace.h>
#include <WebCore/GraphicsContext.h>
#include <WebCore/Logging.h>
#include <WebCore/MediaDescription.h>
#include <WebCore/MediaPlayer.h>
#include <WebCore/MediaPlayerPrivate.h>
#include <WebCore/MediaSample.h>
#include <WebCore/PlatformMediaCapabilitiesDecodingInfo.h>
#include <WebCore/PlatformMediaDecodingConfiguration.h>
#include <WebCore/PlatformMediaEngineConfigurationFactory.h>
#include <WebCore/PlatformMediaResourceLoader.h>
#include <WebCore/PlatformTimeRanges.h>
#include <WebCore/ResourceError.h>
#include <WebCore/ResourceRequest.h>
#include <WebCore/ResourceResponse.h>
#include <WebCore/SharedBuffer.h>
#include <WebCore/VideoFrame.h>
#include <WebCore/VideoFrameMetadata.h>
#include <WebCore/VideoPlaybackQualityMetrics.h>
#include <WebCore/VideoTrackPrivate.h>
#if ENABLE(MEDIA_SOURCE)
#include <WebCore/MediaSourcePrivate.h>
#include <WebCore/MediaSourcePrivateClient.h>
#include <WebCore/SourceBufferPrivate.h>
#endif
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <wtf/MainThread.h>
#include <wtf/NeverDestroyed.h>
#include <wtf/StringPrintStream.h>
#include <wtf/TZoneMallocInlines.h>
#include <wtf/ThreadSafeRefCounted.h>
#include <wtf/ThreadSafeWeakPtr.h>

namespace Monel {

namespace {

bool mediaDebugEnabled()
{
    static const bool enabled = std::getenv("MONEL_MEDIA_DEBUG") != nullptr;
    return enabled;
}

class MonelNullAudioHardwareListener final
    : public WebCore::AudioHardwareListener
    , public RefCounted<MonelNullAudioHardwareListener> {
public:
    static Ref<MonelNullAudioHardwareListener> create(WebCore::AudioHardwareListener::Client& client)
    {
        return adoptRef(*new MonelNullAudioHardwareListener(client));
    }

    void ref() const final { RefCounted::ref(); }
    void deref() const final { RefCounted::deref(); }

private:
    explicit MonelNullAudioHardwareListener(WebCore::AudioHardwareListener::Client& client)
        : AudioHardwareListener(client)
    {
        setSupportedBufferSizes({ 128, 4096 });
    }
};

#if USE(AUDIO_SESSION)
class MonelNullAudioSession final
    : public WebCore::AudioSession
    , public ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr<MonelNullAudioSession> {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelNullAudioSession);
public:
    static Ref<MonelNullAudioSession> create()
    {
        return adoptRef(*new MonelNullAudioSession());
    }

    void ref() const final { ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr::ref(); }
    void deref() const final { ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr::deref(); }
    WTF::ThreadSafeWeakPtrControlBlock& controlBlock() const final
    {
        return ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr::controlBlock();
    }
    uint32_t weakRefCount() const final
    {
        return controlBlock().weakRefCount();
    }

    CategoryType category() const final { return m_category; }
    Mode mode() const final { return m_mode; }
    void setCategory(CategoryType category, Mode mode, WebCore::RouteSharingPolicy policy) final
    {
        m_category = category;
        m_mode = mode;
        m_routeSharingPolicy = policy;
    }
    WebCore::RouteSharingPolicy routeSharingPolicy() const final { return m_routeSharingPolicy; }
    float sampleRate() const final { return 48000.0f; }
    size_t bufferSize() const final { return m_preferredBufferSize; }
    size_t numberOfOutputChannels() const final { return 2; }
    size_t maximumNumberOfOutputChannels() const final { return 2; }
    size_t preferredBufferSize() const final { return m_preferredBufferSize; }
    void setPreferredBufferSize(size_t size) final
    {
        if (size > 0)
            m_preferredBufferSize = size;
    }

protected:
    Ref<SetActivePromise> tryToSetActiveInternal(bool active) final
    {
        setActive(active);
        return SetActivePromise::createAndResolve();
    }

private:
    MonelNullAudioSession() = default;

    CategoryType m_category { CategoryType::MediaPlayback };
    Mode m_mode { Mode::Default };
    WebCore::RouteSharingPolicy m_routeSharingPolicy { WebCore::RouteSharingPolicy::Default };
    size_t m_preferredBufferSize { 512 };
};
#endif

thread_local MonelIpcGraphicsContext* g_activeIpcContext = nullptr;

// Maximum bytes sent in a single MediaAppendBytes IPC message (1 MiB, well below 8 MiB ceiling).
constexpr size_t kMaxMediaAppendChunkBytes = 1024u * 1024u;

struct MediaCaps {
    bool h264Hw { false };
    bool h265Hw { false };
    bool av1 { true };
    bool aac { true };
};

class MonelIpcMediaPlayerPrivate;

struct RegistryState {
    Ipc::IpcWriter* writer { nullptr };
    std::function<uint64_t()> activePageIdProvider;
    MediaCaps caps;
    bool enginesRegistered { false };
    std::atomic<uint64_t> nextPlayerId { 1 };
    std::atomic<uint64_t> nextAppendRequestId { 1 };
    std::unordered_map<uint64_t, WTF::ThreadSafeWeakPtr<MonelIpcMediaPlayerPrivate>> players;
    std::unordered_map<const void*, MonelVideoSlotInfo> videoSlots;
};

RegistryState& registryState()
{
    static NeverDestroyed<RegistryState> state;
    return state.get();
}

WebCore::MediaPlayer::ReadyState toReadyState(uint8_t value)
{
    switch (value) {
    case 1:
        return WebCore::MediaPlayer::ReadyState::HaveMetadata;
    case 2:
        return WebCore::MediaPlayer::ReadyState::HaveCurrentData;
    case 3:
        return WebCore::MediaPlayer::ReadyState::HaveFutureData;
    case 4:
        return WebCore::MediaPlayer::ReadyState::HaveEnoughData;
    default:
        return WebCore::MediaPlayer::ReadyState::HaveNothing;
    }
}

WebCore::PlatformTimeRanges toPlatformTimeRanges(const std::vector<std::pair<double, double>>& ranges)
{
    WebCore::PlatformTimeRanges result;
    for (const auto& [startS, endS] : ranges) {
        if (std::isfinite(startS) && std::isfinite(endS) && endS > startS && startS >= 0.0)
            result.add(MediaTime::createWithDouble(startS), MediaTime::createWithDouble(endS));
    }
    return result;
}

bool isValidAvcCodec(const String& token)
{
    if (token == "h264"_s)
        return true;
    if (!token.startsWith("avc1."_s) && !token.startsWith("avc3."_s))
        return false;
    // RFC 6381 AVC profile/constraint/level: 6 hex digits after "avc1." / "avc3."
    if (token.length() != 11)
        return false;
    for (unsigned i = 5; i < 11; ++i) {
        if (!isASCIIHexDigit(token[i]))
            return false;
    }
    return true;
}

bool isValidHevcCodec(const String& token)
{
    if (token == "h265"_s || token == "hevc"_s)
        return true;
    return (token.startsWith("hvc1."_s) || token.startsWith("hev1."_s)) && token.length() > 5;
}

bool isValidAv1Codec(const String& token)
{
    if (token == "av1"_s)
        return true;
    return token.startsWith("av01."_s) && token.length() > 5;
}

bool isValidAacCodec(const String& token)
{
    if (token == "aac"_s || token == "mp4a.67"_s)
        return true;
    if (!token.startsWith("mp4a.40."_s) || token.length() <= 8)
        return false;
    for (unsigned i = 8; i < token.length(); ++i) {
        if (!isASCIIDigit(token[i]))
            return false;
    }
    return true;
}

bool hasExplicitCodecsParameter(const String& rawMime)
{
    bool first = true;
    for (auto part : rawMime.split(';')) {
        if (first) {
            first = false;
            continue;
        }
        String trimmed = part.trim(isASCIIWhitespace);
        size_t eq = trimmed.find('=');
        String key = (eq == notFound ? trimmed : trimmed.left(eq)).trim(isASCIIWhitespace);
        if (equalLettersIgnoringASCIICase(key, "codecs"_s))
            return true;
    }
    return false;
}

WebCore::MediaPlayer::SupportsType evaluateTypeSupport(const WebCore::MediaEngineSupportParameters& parameters)
{
    const auto& contentType = parameters.type;
    String container = contentType.containerType().convertToASCIILowercase();
    if (container.isEmpty()) {
        if (parameters.platformType == WebCore::PlatformMediaDecodingType::MediaSource)
            return WebCore::MediaPlayer::SupportsType::MayBeSupported;
        return WebCore::MediaPlayer::SupportsType::IsNotSupported;
    }

    bool isVideoMp4 = (container == "video/mp4"_s || container == "video/quicktime"_s || container == "application/mp4"_s);
    bool isAudioMp4 = (container == "audio/mp4"_s);
    if (!isVideoMp4 && !isAudioMp4)
        return WebCore::MediaPlayer::SupportsType::IsNotSupported;

    const auto& caps = registryState().caps;
    String codecsParam = contentType.parameter(WebCore::ContentType::codecsParameter());
    if (codecsParam.isEmpty()) {
        if (hasExplicitCodecsParameter(contentType.raw()))
            return WebCore::MediaPlayer::SupportsType::IsNotSupported;
        bool any = isVideoMp4 ? (caps.av1 || caps.h264Hw || caps.h265Hw) : caps.aac;
        return any ? WebCore::MediaPlayer::SupportsType::MayBeSupported : WebCore::MediaPlayer::SupportsType::IsNotSupported;
    }

    bool sawAny = false;
    for (auto rawCodec : codecsParam.splitAllowingEmptyEntries(',')) {
        String token = rawCodec.trim(isASCIIWhitespace).convertToASCIILowercase();
        if (token.startsWith('"') || token.startsWith('\''))
            token = token.substring(1);
        if (token.endsWith('"') || token.endsWith('\''))
            token = token.left(token.length() - 1);
        token = token.trim(isASCIIWhitespace);
        if (token.isEmpty())
            return WebCore::MediaPlayer::SupportsType::IsNotSupported;
        sawAny = true;
        bool supported = false;
        if (isValidAv1Codec(token))
            supported = isVideoMp4 && caps.av1;
        else if (isValidAvcCodec(token))
            supported = isVideoMp4 && caps.h264Hw;
        else if (isValidHevcCodec(token))
            supported = isVideoMp4 && caps.h265Hw;
        else if (isValidAacCodec(token))
            supported = caps.aac;
        else if (token == "opus"_s)
            supported = caps.aac;

        if (!supported)
            return WebCore::MediaPlayer::SupportsType::IsNotSupported;
    }

    return sawAny ? WebCore::MediaPlayer::SupportsType::IsSupported : WebCore::MediaPlayer::SupportsType::IsNotSupported;
}

#if ENABLE(MEDIA_SOURCE)

class MonelVideoTrackPrivate final : public WebCore::VideoTrackPrivate {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelVideoTrackPrivate);
public:
    static Ref<MonelVideoTrackPrivate> create(WebCore::TrackID trackId)
    {
        return adoptRef(*new MonelVideoTrackPrivate(trackId));
    }

    WebCore::TrackID id() const final { return m_trackId; }
    int trackIndex() const final { return static_cast<int>(m_trackId); }
    Kind kind() const final { return Kind::Main; }

private:
    explicit MonelVideoTrackPrivate(WebCore::TrackID trackId)
        : m_trackId(trackId)
    {
    }

    WebCore::TrackID m_trackId;
};

class MonelAudioTrackPrivate final : public WebCore::AudioTrackPrivate {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelAudioTrackPrivate);
public:
    static Ref<MonelAudioTrackPrivate> create(WebCore::TrackID trackId)
    {
        return adoptRef(*new MonelAudioTrackPrivate(trackId));
    }

    WebCore::TrackID id() const final { return m_trackId; }
    int trackIndex() const final { return static_cast<int>(m_trackId); }
    Kind kind() const final { return Kind::Main; }

private:
    explicit MonelAudioTrackPrivate(WebCore::TrackID trackId)
        : m_trackId(trackId)
    {
    }

    WebCore::TrackID m_trackId;
};

class MonelMediaDescription final : public WebCore::MediaDescription {
public:
    static Ref<MonelMediaDescription> create(String&& codec, bool isVideo, bool isAudio)
    {
        return adoptRef(*new MonelMediaDescription(WTF::move(codec), isVideo, isAudio));
    }

    bool isVideo() const final { return m_isVideo; }
    bool isAudio() const final { return m_isAudio; }
    bool isText() const final { return false; }

private:
    MonelMediaDescription(String&& codec, bool isVideo, bool isAudio)
        : MediaDescription(WTF::move(codec))
        , m_isVideo(isVideo)
        , m_isAudio(isAudio)
    {
    }

    bool m_isVideo { false };
    bool m_isAudio { false };
};

class MonelMediaSample final : public WebCore::MediaSample {
public:
    static Ref<MonelMediaSample> create(WebCore::TrackID trackId, MediaTime pts, MediaTime duration, size_t sizeBytes, WebCore::FloatSize videoSize, SampleFlags flags = IsSync)
    {
        return adoptRef(*new MonelMediaSample(trackId, pts, duration, sizeBytes, videoSize, flags));
    }

private:
    MonelMediaSample(WebCore::TrackID trackId, MediaTime pts, MediaTime duration, size_t sizeBytes, WebCore::FloatSize videoSize, SampleFlags flags)
        : m_trackId(trackId)
        , m_pts(pts)
        , m_dts(pts)
        , m_duration(duration)
        , m_sizeBytes(sizeBytes)
        , m_videoSize(videoSize)
        , m_flags(flags)
    {
    }

    MediaTime presentationTime() const final { return m_pts; }
    MediaTime decodeTime() const final { return m_dts; }
    MediaTime duration() const final { return m_duration; }
    WebCore::TrackID trackID() const final { return m_trackId; }
    size_t sizeInBytes() const final { return m_sizeBytes; }
    WebCore::FloatSize presentationSize() const final { return m_videoSize; }
    void offsetTimestampsBy(const MediaTime& offset) final
    {
        m_pts += offset;
        m_dts += offset;
    }
    void setTimestamps(const MediaTime& pts, const MediaTime& dts) final
    {
        m_pts = pts;
        m_dts = dts;
    }
    Ref<WebCore::MediaSample> createNonDisplayingCopy() const final
    {
        return MonelMediaSample::create(m_trackId, m_pts, m_duration, m_sizeBytes, m_videoSize, static_cast<SampleFlags>(m_flags | IsNonDisplaying));
    }
    Ref<WebCore::MediaSample> createCopyWithAdjustedStartTime(const MediaTime& offset) const final
    {
        MediaTime clamped = std::max(MediaTime::zeroTime(), std::min(offset, m_duration));
        return MonelMediaSample::create(m_trackId, m_pts + clamped, m_duration - clamped, m_sizeBytes, m_videoSize, m_flags);
    }
    SampleFlags flags() const final { return m_flags; }
    WebCore::PlatformSample platformSample() const final { return WebCore::PlatformSample { static_cast<const WebCore::MockSampleBox*>(nullptr) }; }
    Type type() const final { return Type::None; }
    void dump(PrintStream& out) const final
    {
        out.print("{MonelIpcSample track=", m_trackId, " PTS=", m_pts, " DUR=", m_duration, "}");
    }

    WebCore::TrackID m_trackId;
    MediaTime m_pts;
    MediaTime m_dts;
    MediaTime m_duration;
    size_t m_sizeBytes;
    WebCore::FloatSize m_videoSize;
    SampleFlags m_flags;
};

class MonelIpcMediaSourcePrivate;
class MonelIpcSourceBufferPrivate;

#endif // ENABLE(MEDIA_SOURCE)

class MonelIpcMediaPlayerPrivate final
    : public WebCore::MediaPlayerPrivateInterface
    , public ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr<MonelIpcMediaPlayerPrivate, WTF::DestructionThread::Main>
#if !RELEASE_LOG_DISABLED
    , public LoggerHelper
#endif
{
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelIpcMediaPlayerPrivate);
public:
    static Ref<MonelIpcMediaPlayerPrivate> create(WebCore::MediaPlayer& player, bool isMediaSource)
    {
        return adoptRef(*new MonelIpcMediaPlayerPrivate(player, isMediaSource));
    }

    ~MonelIpcMediaPlayerPrivate() final
    {
        cancelLoad();
        registryState().videoSlots.erase(&m_platformLayerToken);
        if (m_createdInHost) {
            if (auto* writer = registryState().writer)
                writer->sendMediaDestroy(m_playerId);
            m_createdInHost = false;
        }
        registryState().players.erase(m_playerId);
    }

    void ref() const final { ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr::ref(); }
    void deref() const final { ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr::deref(); }

    constexpr WebCore::MediaPlayerType mediaPlayerType() const final
    {
        return m_isMediaSource ? WebCore::MediaPlayerType::MonelMSE : WebCore::MediaPlayerType::Monel;
    }

    uint64_t playerId() const { return m_playerId; }
    uint64_t pageId() const { return m_pageId; }

#if !RELEASE_LOG_DISABLED
    const Logger& logger() const final { return m_logger.get(); }
    uint64_t logIdentifier() const final { return m_logIdentifier; }
    ASCIILiteral logClassName() const final { return "MonelIpcMediaPlayerPrivate"_s; }
    WTFLogChannel& logChannel() const final { return WebCore::LogMedia; }
#endif

    void sendAppendChunked(uint32_t trackId, std::span<const uint8_t> data, uint64_t finalRequestId)
    {
        ensureCreatedInHost();
        auto* writer = registryState().writer;
        if (!writer)
            return;

        if (data.empty()) {
            if (finalRequestId != 0)
                writer->sendMediaAppendBytes(m_playerId, trackId, finalRequestId, data);
            return;
        }

        size_t offset = 0;
        while (offset < data.size()) {
            size_t chunkLen = std::min(kMaxMediaAppendChunkBytes, data.size() - offset);
            bool isLast = (offset + chunkLen >= data.size());
            writer->sendMediaAppendBytes(
                m_playerId,
                trackId,
                isLast ? finalRequestId : 0u,
                data.subspan(offset, chunkLen));
            offset += chunkLen;
        }
    }

    void setTimestampOffsetForTrack(uint32_t trackId, double offsetSeconds)
    {
        ensureCreatedInHost();
        if (auto* writer = registryState().writer)
            writer->sendMediaSetTimestampOffset(m_playerId, trackId, offsetSeconds);
    }

    void removeRangeForTrack(uint32_t trackId, double startSeconds, double endSeconds)
    {
        ensureCreatedInHost();
        if (auto* writer = registryState().writer)
            writer->sendMediaRemoveRange(m_playerId, trackId, startSeconds, endSeconds);
    }

    void abortBufferForTrack(uint32_t trackId)
    {
        if (!m_createdInHost)
            return;
        if (auto* writer = registryState().writer)
            writer->sendMediaAbortBuffer(m_playerId, trackId);
    }

    void setMediaSourceDuration(const MediaTime& duration)
    {
        if (!duration.isValid())
            return;
        ensureCreatedInHost();
        if (auto* writer = registryState().writer)
            writer->sendMediaSetDuration(m_playerId, duration.isFinite() ? duration.toDouble() : 0.0);

        callOnMainThread([weakThis = ThreadSafeWeakPtr { *this }, duration] {
            RefPtr self = weakThis.get();
            if (!self)
                return;
            if (self->m_duration != duration) {
                self->m_duration = duration;
                if (RefPtr player = self->m_player.get())
                    player->durationChanged();
            }
        });
    }

    void markEndOfStreamFromMediaSource(bool hadError)
    {
        ensureCreatedInHost();
        if (auto* writer = registryState().writer)
            writer->sendMediaEndOfStream(m_playerId);

        callOnMainThread([weakThis = ThreadSafeWeakPtr { *this }, hadError] {
            RefPtr self = weakThis.get();
            if (!self)
                return;
            self->m_networkState = hadError
                ? WebCore::MediaPlayer::NetworkState::DecodeError
                : WebCore::MediaPlayer::NetworkState::Idle;
            if (RefPtr player = self->m_player.get())
                player->networkStateChanged();
        });
    }

    void unmarkEndOfStreamFromMediaSource()
    {
        callOnMainThread([weakThis = ThreadSafeWeakPtr { *this }] {
            RefPtr self = weakThis.get();
            if (!self)
                return;
            self->m_ended = false;
            if (self->m_networkState == WebCore::MediaPlayer::NetworkState::Idle)
                self->m_networkState = WebCore::MediaPlayer::NetworkState::Loading;
            if (RefPtr player = self->m_player.get())
                player->networkStateChanged();
        });
    }

    void notifyMediaSourceStateUpdated()
    {
        m_didLoadingProgress = true;
        if (RefPtr player = m_player.get())
            player->repaint();
    }

#if ENABLE(MEDIA_SOURCE)
    void registerSourceBuffer(uint32_t trackId, MonelIpcSourceBufferPrivate* sb);
    void unregisterSourceBuffer(uint32_t trackId);
    void handleAppendAck(const Ipc::MsgMediaAppendAck& ack);
#endif

    void handleStateUpdate(const Ipc::MsgMediaStateUpdate& update)
    {
        RefPtr player = m_player.get();
        if (!player)
            return;

        // A replaced seek can still have a reply queued on the IPC thread.
        if (update.completedSeekId && (!m_seek || update.completedSeekId != m_seekId))
            return;
        bool sizeChanged = false;
        bool durationChanged = false;
        bool readyStateChanged = false;
        bool networkStateChanged = false;
        bool timeDiscontinuity = false;
        bool characteristicChanged = false;
        bool videoBindingChanged = false;

        if (!update.errorMessage.empty()) {
            m_errorMessage = String::fromUTF8(std::span<const char> { update.errorMessage.data(), update.errorMessage.size() });
            if (m_networkState != WebCore::MediaPlayer::NetworkState::DecodeError) {
                m_networkState = WebCore::MediaPlayer::NetworkState::DecodeError;
                networkStateChanged = true;
            }
        }

        if (update.hasVideo != m_hasVideo || update.hasAudio != m_hasAudio) {
            m_hasVideo = update.hasVideo;
            m_hasAudio = update.hasAudio;
            characteristicChanged = true;
        }

        if (update.width > 0 && update.height > 0) {
            WebCore::FloatSize newSize(static_cast<float>(update.width), static_cast<float>(update.height));
            if (newSize != m_naturalSize) {
                m_naturalSize = newSize;
                sizeChanged = true;
            }
        }

        if (std::isfinite(update.durationSeconds) && update.durationSeconds > 0.0) {
            MediaTime newDur = MediaTime::createWithDouble(update.durationSeconds);
            if (!m_duration.isValid() || std::abs(m_duration.toDouble() - newDur.toDouble()) > 0.001) {
                m_duration = newDur;
                durationChanged = true;
            }
        }

        MediaTime newTime = MediaTime::createWithDouble(std::max(0.0, update.currentTimeSeconds));
        if (std::abs(m_currentTime.toDouble() - newTime.toDouble()) > 0.001) {
            // HTMLMediaElement schedules periodic timeupdate events while playing.
            // Calling timeChanged for each picture would also dispatch an
            // unthrottled discontinuity event and invalidate the paused position.
            timeDiscontinuity = update.paused || update.completedSeekId || newTime < m_currentTime;
            m_currentTime = newTime;
        }

        auto newReady = toReadyState(update.readyState);
        if (newReady != m_readyState) {
            m_readyState = newReady;
            readyStateChanged = true;
            if (m_readyState >= WebCore::MediaPlayer::ReadyState::HaveMetadata
                && m_networkState == WebCore::MediaPlayer::NetworkState::Empty) {
                m_networkState = WebCore::MediaPlayer::NetworkState::Loading;
                networkStateChanged = true;
            }
        }

        // HTMLMediaElement owns play/pause intent; do not let an in-flight MediaStateUpdate
        // from before play() arrived clobber m_paused back to true and abort play().
        bool becameEnded = update.ended && !m_ended;
        m_ended = update.ended;
        if (becameEnded)
            m_paused = true;
        m_buffered = toPlatformTimeRanges(update.buffered);

        bool acceleratedChanged = false;
        if (update.videoImageId != 0 && update.width > 0 && update.height > 0) {
            const bool wasAccelerated = supportsAcceleratedRendering();
            if (update.videoImageId != m_videoImageId
                || update.width != m_videoWidth
                || update.height != m_videoHeight) {
                videoBindingChanged = true;
            }
            m_videoImageId = update.videoImageId;
            m_videoWidth = update.width;
            m_videoHeight = update.height;
            m_lastFrameSequence = update.frameSequence;
            syncVideoSlotRegistry();
            if (!wasAccelerated || videoBindingChanged)
                acceleratedChanged = true;
        }

        if (characteristicChanged)
            player->characteristicChanged();
        if (sizeChanged)
            player->sizeChanged();
        if (durationChanged)
            player->durationChanged();
        if (networkStateChanged)
            player->networkStateChanged();
        if (readyStateChanged)
            player->readyStateChanged();
        if (timeDiscontinuity || becameEnded)
            player->timeChanged();
        if (acceleratedChanged)
            player->renderingModeChanged();
        if (videoBindingChanged || sizeChanged || readyStateChanged || update.completedSeekId)
            player->repaint();

        // Player notifications can reenter seekToTarget or cancelLoad.
        if (update.completedSeekId && m_seek && update.completedSeekId == m_seekId) {
            if (update.errorMessage.empty())
                std::exchange(m_seek, std::nullopt)->resolve(m_currentTime);
            else
                rejectSeek(update.hasVideo ? WebCore::PlatformMediaError::VideoDecodingError : WebCore::PlatformMediaError::AudioDecodingError);
        }
    }

private:
    class ProgressiveResourceClient final : public WebCore::PlatformMediaResourceClient {
    public:
        static Ref<ProgressiveResourceClient> create(MonelIpcMediaPlayerPrivate& owner)
        {
            return adoptRef(*new ProgressiveResourceClient(owner));
        }

        void clearOwner() { m_owner = nullptr; }

    private:
        explicit ProgressiveResourceClient(MonelIpcMediaPlayerPrivate& owner)
            : m_owner(owner)
        {
        }

        void responseReceived(WebCore::PlatformMediaResource&, const WebCore::ResourceResponse& response, CompletionHandler<void(WebCore::ShouldContinuePolicyCheck)>&& completionHandler) final
        {
            if (RefPtr owner = m_owner.get()) {
                long long expected = response.expectedContentLength();
                owner->handleProgressiveResponse(
                    response.type() != WebCore::ResourceResponse::Type::Opaque,
                    expected > 0 ? static_cast<unsigned long long>(expected) : 0);
            }
            completionHandler(WebCore::ShouldContinuePolicyCheck::Yes);
        }

        void dataReceived(WebCore::PlatformMediaResource&, const WebCore::SharedBuffer& buffer) final
        {
            if (buffer.isEmpty())
                return;
            m_receivedData = true;
            if (RefPtr owner = m_owner.get())
                owner->handleProgressiveData(buffer);
        }

        void loadFailed(WebCore::PlatformMediaResource&, const WebCore::ResourceError& error) final
        {
            if (RefPtr owner = m_owner.get())
                owner->handleProgressiveFailed(error.localizedDescription());
        }

        void loadFinished(WebCore::PlatformMediaResource&, const WebCore::NetworkLoadMetrics&) final
        {
            if (RefPtr owner = m_owner.get()) {
                if (!m_receivedData) {
                    owner->handleProgressiveFailed("Media resource contained no data"_s);
                    return;
                }
                owner->handleProgressiveFinished();
            }
        }

        ThreadSafeWeakPtr<MonelIpcMediaPlayerPrivate> m_owner;
        bool m_receivedData { false };
    };

    MonelIpcMediaPlayerPrivate(WebCore::MediaPlayer& player, bool isMediaSource)
        : m_player(player)
        , m_isMediaSource(isMediaSource)
        , m_playerId(registryState().nextPlayerId.fetch_add(1))
#if !RELEASE_LOG_DISABLED
        , m_logger(player.mediaPlayerLogger())
        , m_logIdentifier(player.mediaPlayerLogIdentifier())
#endif
    {
        registryState().players.emplace(m_playerId, ThreadSafeWeakPtr { *this });
    }

    void ensureCreatedInHost()
    {
        if (m_createdInHost)
            return;
        auto& st = registryState();
        if (!st.writer)
            return;
        if (m_pageId == 0 && st.activePageIdProvider)
            m_pageId = st.activePageIdProvider();
        if (m_pageId == 0)
            m_pageId = 1;
        if (st.writer->sendMediaCreate(m_playerId, m_pageId, m_isMediaSource))
            m_createdInHost = true;
    }

    void load(const URL& url, const WebCore::MediaPlayerLoadOptions&) final
    {
        cancelLoad();
        ensureCreatedInHost();
        if (auto* writer = registryState().writer)
            writer->sendMediaControlSimple(m_playerId, "Reset");

        m_networkState = WebCore::MediaPlayer::NetworkState::Loading;
        m_readyState = WebCore::MediaPlayer::ReadyState::HaveNothing;
        m_duration = MediaTime::invalidTime();
        m_currentTime = MediaTime::zeroTime();
        m_buffered = WebCore::PlatformTimeRanges();
        m_naturalSize = { };
        m_hasVideo = false;
        m_hasAudio = false;
        m_ended = false;
        m_errorMessage = { };
        m_videoImageId = 0;
        m_videoWidth = 0;
        m_videoHeight = 0;
        m_lastFrameSequence = 0;
        syncVideoSlotRegistry();

        RefPtr player = m_player.get();
        if (!player)
            return;

        player->networkStateChanged();
        player->readyStateChanged();

        Ref loader = player->mediaResourceLoader();
        WebCore::ResourceRequest request { URL { url } };
        request.setAllowCookies(true);
        RefPtr resource = loader->requestResource(
            WTF::move(request),
            WebCore::PlatformMediaResourceLoader::BufferData);
        if (!resource) {
            handleProgressiveFailed("Failed to start media resource load"_s);
            return;
        }
        m_resource = WTF::move(resource);
        m_resourceClient = ProgressiveResourceClient::create(*this);
        m_resource->setClient(RefPtr<WebCore::PlatformMediaResourceClient> { m_resourceClient });
    }

#if ENABLE(MEDIA_SOURCE)
    void load(const URL&, const WebCore::MediaPlayerLoadOptions&, WebCore::MediaSourcePrivateClient& client) final;
#endif
#if ENABLE(MEDIA_STREAM)
    void load(WebCore::MediaStreamPrivate&) final { }
#endif

    void cancelLoad() final;

    void play() final
    {
        ensureCreatedInHost();
        m_paused = false;
        m_ended = false;
        if (auto* writer = registryState().writer)
            writer->sendMediaControlSimple(m_playerId, "Play");
    }

    void pause() final
    {
        m_paused = true;
        if (m_createdInHost) {
            if (auto* writer = registryState().writer)
                writer->sendMediaControlSimple(m_playerId, "Pause");
        }
    }

    WebCore::FloatSize naturalSize() const final { return m_naturalSize; }
    bool hasVideo() const final { return m_hasVideo; }
    bool hasAudio() const final { return m_hasAudio; }
    void setPageIsVisible(bool visible) final { m_pageVisible = visible; }

    MediaTime duration() const final { return m_duration; }
    MediaTime currentTime() const final { return m_currentTime; }

    Ref<WebCore::MediaTimePromise> seekToTarget(const WebCore::SeekTarget& target) final
    {
        rejectSeek(WebCore::PlatformMediaError::Cancelled);
        if (!target.time.isValid() || !std::isfinite(target.time.toDouble()))
            return WebCore::MediaTimePromise::createAndReject(WebCore::PlatformMediaError::InvalidState);
        ensureCreatedInHost();
        auto* writer = registryState().writer;
        if (!m_createdInHost || !writer || !writer->sendMediaControlSeek(m_playerId, ++m_seekId, std::max(0.0, target.time.toDouble())))
            return WebCore::MediaTimePromise::createAndReject(WebCore::PlatformMediaError::IPCError);
        m_ended = false;
        return m_seek.emplace().promise();
    }

    void rejectSeek(WebCore::PlatformMediaError error)
    {
        if (auto producer = std::exchange(m_seek, std::nullopt))
            producer->reject(error);
    }

    void setRate(float rate) final
    {
        m_rate = static_cast<double>(rate);
        if (m_createdInHost) {
            if (auto* writer = registryState().writer)
                writer->sendMediaControlRate(m_playerId, m_rate);
        }
    }

    double rate() const final { return m_rate; }
    bool paused() const final { return m_paused; }
    bool ended() const final { return m_ended; }

    void setVolume(float volume) final
    {
        if (m_createdInHost) {
            if (auto* writer = registryState().writer)
                writer->sendMediaControlVolume(m_playerId, static_cast<double>(volume));
        }
    }

    void setMuted(bool muted) final
    {
        if (m_createdInHost) {
            if (auto* writer = registryState().writer)
                writer->sendMediaControlMuted(m_playerId, muted);
        }
    }

    WebCore::MediaPlayer::NetworkState networkState() const final { return m_networkState; }
    WebCore::MediaPlayer::ReadyState readyState() const final { return m_readyState; }

    MediaTime maxTimeSeekable() const final
    {
        if (m_duration.isValid() && m_duration.isFinite())
            return m_duration;
        if (m_buffered.length())
            return m_buffered.maximumBufferedTime();
        return MediaTime::zeroTime();
    }

    const WebCore::PlatformTimeRanges& buffered() const final { return m_buffered; }
    unsigned long long totalBytes() const final { return m_totalBytes; }

    bool didLoadingProgress() const final
    {
        bool progressed = m_didLoadingProgress;
        m_didLoadingProgress = false;
        return progressed;
    }

    bool didPassCORSAccessCheck() const final { return m_didPassCORSAccessCheck; }

    void paint(WebCore::GraphicsContext& context, const WebCore::FloatRect& rect) final
    {
        if (rect.isEmpty() || context.paintingDisabled())
            return;

        if (m_videoImageId != 0 && m_videoWidth > 0 && m_videoHeight > 0) {
            auto* ipcCtx = activeMonelIpcGraphicsContext();
            if (&context != ipcCtx)
                ipcCtx = MonelRemoteCanvasRegistry::drawingContext(m_pageId, context);
            if (ipcCtx) {
                ipcCtx->drawExternalImage(m_videoImageId, m_videoWidth, m_videoHeight, rect);
                return;
            }
            if (mediaDebugEnabled()) {
                if ((m_nonIpcPaintCount % 60) == 0) {
                    std::fprintf(stderr, "[MonelMedia] paint non-IPC GraphicsContext fallback pid=%llu img=%llu %ux%u rect=(%.1f,%.1f %.1fx%.1f) count=%llu\n",
                        static_cast<unsigned long long>(m_playerId),
                        static_cast<unsigned long long>(m_videoImageId),
                        m_videoWidth,
                        m_videoHeight,
                        rect.x(),
                        rect.y(),
                        rect.width(),
                        rect.height(),
                        static_cast<unsigned long long>(m_nonIpcPaintCount + 1));
                }
                ++m_nonIpcPaintCount;
            }
        } else if (m_hasVideo && mediaDebugEnabled()) {
            if ((m_unboundPaintCount % 60) == 0) {
                std::fprintf(stderr, "[MonelMedia] paint before video frame bound pid=%llu rs=%d nat=%.0fx%.0f rect=(%.1f,%.1f %.1fx%.1f) count=%llu\n",
                    static_cast<unsigned long long>(m_playerId),
                    static_cast<int>(m_readyState),
                    m_naturalSize.width(),
                    m_naturalSize.height(),
                    rect.x(),
                    rect.y(),
                    rect.width(),
                    rect.height(),
                    static_cast<unsigned long long>(m_unboundPaintCount + 1));
            }
            ++m_unboundPaintCount;
        }

        context.fillRect(rect, WebCore::Color::black);
    }

    bool supportsAcceleratedRendering() const final
    {
        return m_videoImageId != 0 && m_videoWidth > 0 && m_videoHeight > 0;
    }

    PlatformLayer* platformLayer() const final
    {
        if (!supportsAcceleratedRendering())
            return nullptr;
        return reinterpret_cast<PlatformLayer*>(const_cast<uint8_t*>(&m_platformLayerToken));
    }

    std::optional<WebCore::VideoPlaybackQualityMetrics> videoPlaybackQualityMetrics() final
    {
        if (!m_hasVideo && m_lastFrameSequence == 0)
            return std::nullopt;
        WebCore::VideoPlaybackQualityMetrics metrics;
        metrics.totalVideoFrames = static_cast<uint32_t>(
            std::min<uint64_t>(m_lastFrameSequence, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));
        metrics.droppedVideoFrames = 0;
        metrics.corruptedVideoFrames = 0;
        metrics.displayCompositedVideoFrames = metrics.totalVideoFrames;
        return metrics;
    }

    void syncVideoSlotRegistry()
    {
        auto& slots = registryState().videoSlots;
        if (m_videoImageId != 0 && m_videoWidth > 0 && m_videoHeight > 0)
            slots[&m_platformLayerToken] = MonelVideoSlotInfo { m_videoImageId, m_videoWidth, m_videoHeight };
        else
            slots.erase(&m_platformLayerToken);
    }

    WebCore::DestinationColorSpace colorSpace() final { return WebCore::DestinationColorSpace::SRGB(); }
    Ref<HostingContextPromise> requestHostingContext() final { return HostingContextPromise::createAndReject(); }
    RefPtr<WebCore::VideoFrame> videoFrameForCurrentTime() final { return nullptr; }
#if ENABLE(WIRELESS_PLAYBACK_TARGET)
    OptionSet<WebCore::MediaPlaybackTargetType> supportedPlaybackTargetTypes() const final { return { }; }
#endif
    std::optional<WebCore::VideoFrameMetadata> videoFrameMetadata() final { return std::nullopt; }
    String engineDescription() const final
    {
        return m_isMediaSource ? "Monel Dual-Process WaterKit MSE"_s : "Monel Dual-Process WaterKit"_s;
    }
    String errorMessage() const final { return m_errorMessage; }

    void handleProgressiveResponse(bool passedCORS, unsigned long long expectedLength)
    {
        m_didPassCORSAccessCheck = passedCORS;
        m_totalBytes = expectedLength;
    }

    void handleProgressiveData(const WebCore::SharedBuffer& buffer)
    {
        m_didLoadingProgress = true;
        auto contiguous = buffer.makeContiguous();
        sendAppendChunked(0, contiguous->span(), 0);
    }

    void handleProgressiveFinished()
    {
        if (m_createdInHost) {
            if (auto* writer = registryState().writer)
                writer->sendMediaEndOfStream(m_playerId);
        }
        if (m_networkState == WebCore::MediaPlayer::NetworkState::Loading)
            m_networkState = WebCore::MediaPlayer::NetworkState::Loaded;
        if (RefPtr player = m_player.get())
            player->networkStateChanged();
    }

    void handleProgressiveFailed(const String& errorDescription)
    {
        rejectSeek(WebCore::PlatformMediaError::NetworkError);
        m_errorMessage = errorDescription;
        m_networkState = WebCore::MediaPlayer::NetworkState::NetworkError;
        if (RefPtr player = m_player.get())
            player->networkStateChanged();
    }

    ThreadSafeWeakPtr<WebCore::MediaPlayer> m_player;
    bool m_isMediaSource { false };
    uint64_t m_playerId { 0 };
    uint64_t m_pageId { 0 };
    bool m_createdInHost { false };
    uint64_t m_seekId { 0 };
    std::optional<WebCore::MediaTimePromise::Producer> m_seek;

    RefPtr<WebCore::PlatformMediaResource> m_resource;
    RefPtr<ProgressiveResourceClient> m_resourceClient;
#if ENABLE(MEDIA_SOURCE)
    RefPtr<MonelIpcMediaSourcePrivate> m_mediaSource;
    std::unordered_map<uint32_t, MonelIpcSourceBufferPrivate*> m_sourceBuffers;
#endif

    WebCore::MediaPlayer::NetworkState m_networkState { WebCore::MediaPlayer::NetworkState::Empty };
    WebCore::MediaPlayer::ReadyState m_readyState { WebCore::MediaPlayer::ReadyState::HaveNothing };
    MediaTime m_duration { MediaTime::invalidTime() };
    MediaTime m_currentTime { MediaTime::zeroTime() };
    WebCore::PlatformTimeRanges m_buffered;
    WebCore::FloatSize m_naturalSize;
    double m_rate { 1.0 };
    bool m_paused { true };
    bool m_ended { false };
    bool m_hasVideo { false };
    bool m_hasAudio { false };
    bool m_pageVisible { true };
    bool m_didPassCORSAccessCheck { true };
    mutable bool m_didLoadingProgress { false };
    unsigned long long m_totalBytes { 0 };
    uint64_t m_videoImageId { 0 };
    uint32_t m_videoWidth { 0 };
    uint32_t m_videoHeight { 0 };
    uint64_t m_lastFrameSequence { 0 };
    uint64_t m_nonIpcPaintCount { 0 };
    uint64_t m_unboundPaintCount { 0 };
    uint8_t m_platformLayerToken { 0 };
    String m_errorMessage;

#if !RELEASE_LOG_DISABLED
    const Ref<const Logger> m_logger;
    const uint64_t m_logIdentifier;
#endif
};

#if ENABLE(MEDIA_SOURCE)

class MonelIpcSourceBufferPrivate final : public WebCore::SourceBufferPrivate {
public:
    static Ref<MonelIpcSourceBufferPrivate> create(MonelIpcMediaSourcePrivate& parent, MonelIpcMediaPlayerPrivate& player, uint32_t trackId, const WebCore::ContentType& contentType);
    ~MonelIpcSourceBufferPrivate() final;

    constexpr WebCore::MediaPlatformType platformType() const final { return WebCore::MediaPlatformType::Monel; }
    void removedFromMediaSource() final;
    void resetParserState() final { resetParserStateInternal(); }
    void startChangingType() final { }

    void handleAppendAck(const Ipc::MsgMediaAppendAck& ack)
    {
        auto it = m_pendingAppends.find(ack.requestId);
        if (mediaDebugEnabled()) {
            std::fprintf(stderr, "[MonelMedia] appendAck pid=%llu tid=%u rid=%llu ok=%d init=%d v=%d a=%d %ux%u rs=%u buf=%zu err=%s\n",
                static_cast<unsigned long long>(ack.playerId), ack.trackId, static_cast<unsigned long long>(ack.requestId),
                ack.ok ? 1 : 0, ack.initialized ? 1 : 0, ack.hasVideo ? 1 : 0, ack.hasAudio ? 1 : 0,
                ack.width, ack.height, ack.readyState, ack.buffered.size(), ack.errorMessage.c_str());
        }
        if (it == m_pendingAppends.end())
            return;
        auto pending = std::move(it->second);
        m_pendingAppends.erase(it);

        if (!ack.ok) {
            pending.producer.reject(ack.quotaExceeded
                ? WebCore::PlatformMediaError::MemoryError
                : WebCore::PlatformMediaError::ParsingError);
            return;
        }

        if (ack.width > 0 && ack.height > 0)
            m_videoSize = WebCore::FloatSize(static_cast<float>(ack.width), static_cast<float>(ack.height));

        if (ack.initialized && !m_emittedInitSegment) {
            const bool isAudioContainer = m_contentType.containerType().startsWithIgnoringASCIICase("audio/"_s);
            const bool isVideoContainer = m_contentType.containerType().startsWithIgnoringASCIICase("video/"_s);

            bool codecDeclaresVideo = false;
            bool codecDeclaresAudio = false;
            String codecsParam = m_contentType.parameter(WebCore::ContentType::codecsParameter());
            if (!codecsParam.isEmpty()) {
                for (auto rawCodec : codecsParam.split(',')) {
                    String token = rawCodec.trim(isASCIIWhitespace).convertToASCIILowercase();
                    if (token.startsWith('"') || token.startsWith('\''))
                        token = token.substring(1);
                    if (token.endsWith('"') || token.endsWith('\''))
                        token = token.left(token.length() - 1);
                    token = token.trim(isASCIIWhitespace);
                    if (isValidAv1Codec(token) || isValidAvcCodec(token) || isValidHevcCodec(token))
                        codecDeclaresVideo = true;
                    else if (isValidAacCodec(token) || token == "opus"_s)
                        codecDeclaresAudio = true;
                }
            }

            const bool expectVideoOnly = isVideoContainer && codecDeclaresVideo && !codecDeclaresAudio;
            const bool expectAudioOnly = isAudioContainer || (codecDeclaresAudio && !codecDeclaresVideo);

            bool emitVideo = ack.hasVideo;
            bool emitAudio = ack.hasAudio;
            if (expectAudioOnly)
                emitVideo = false;
            else if (expectVideoOnly)
                emitAudio = false;

            if ((expectVideoOnly && !emitVideo) || (expectAudioOnly && !emitAudio)) {
                if (mediaDebugEnabled()) {
                    std::fprintf(stderr, "[MonelMedia] deferring init segment pid=%llu tid=%u mime=%s ack(v=%d,a=%d)\n",
                        static_cast<unsigned long long>(ack.playerId),
                        ack.trackId,
                        m_contentType.raw().utf8().data(),
                        ack.hasVideo ? 1 : 0,
                        ack.hasAudio ? 1 : 0);
                }
            } else {
                m_emittedInitSegment = true;
                m_hasVideoTrack = emitVideo;
                m_hasAudioTrack = emitAudio;
                if (!m_hasVideoTrack && !m_hasAudioTrack) {
                    if (isAudioContainer)
                        m_hasAudioTrack = true;
                    else
                        m_hasVideoTrack = true;
                }

                InitializationSegment segment;
                segment.duration = (std::isfinite(ack.durationSeconds) && ack.durationSeconds > 0.0)
                    ? MediaTime::createWithDouble(ack.durationSeconds)
                    : MediaTime::positiveInfiniteTime();

                String codec = codecsParam;
                if (codec.isEmpty())
                    codec = m_contentType.containerType();

                WebCore::TrackID baseTrackId = static_cast<WebCore::TrackID>(m_trackId) * 2;
                if (m_hasVideoTrack) {
                    InitializationSegment::VideoTrackInformation info;
                    auto track = MonelVideoTrackPrivate::create(baseTrackId);
#if !RELEASE_LOG_DISABLED
                    track->setLogger(m_logger.get(), m_logIdentifier);
#endif
                    info.track = WTF::move(track);
                    info.description = MonelMediaDescription::create(String { codec }, true, false);
                    segment.videoTracks.append(WTF::move(info));
                }
                if (m_hasAudioTrack) {
                    InitializationSegment::AudioTrackInformation info;
                    auto track = MonelAudioTrackPrivate::create(baseTrackId + 1);
#if !RELEASE_LOG_DISABLED
                    track->setLogger(m_logger.get(), m_logIdentifier);
#endif
                    info.track = WTF::move(track);
                    info.description = MonelMediaDescription::create(String { codec }, false, true);
                    segment.audioTracks.append(WTF::move(info));
                }
                didReceiveInitializationSegment(WTF::move(segment));
            }
        }

        if (m_emittedInitSegment) {
            auto currentBuffered = toPlatformTimeRanges(ack.buffered);
            auto newRanges = currentBuffered;
            if (m_reportedRanges.length() > 0) {
                auto missingMask = m_reportedRanges;
                missingMask.invert();
                newRanges.intersectWith(missingMask);
            }
            WebCore::TrackID baseTrackId = static_cast<WebCore::TrackID>(m_trackId) * 2;
            const unsigned newCount = newRanges.length();
            for (unsigned i = 0; i < newCount; ++i) {
                MediaTime rangeStart = newRanges.start(i);
                MediaTime rangeEnd = newRanges.end(i);
                if (rangeEnd <= rangeStart)
                    continue;
                MediaTime dur = rangeEnd - rangeStart;
                size_t sampleSize = std::max<size_t>(1, pending.byteCount / std::max<unsigned>(1, newCount));
                if (m_hasVideoTrack)
                    didReceiveSample(MonelMediaSample::create(baseTrackId, rangeStart, dur, sampleSize, m_videoSize));
                if (m_hasAudioTrack)
                    didReceiveSample(MonelMediaSample::create(baseTrackId + 1, rangeStart, dur, sampleSize, { }));
            }
            m_reportedRanges = WTF::move(currentBuffered);
        }

        if (RefPtr player = m_player.get())
            player->notifyMediaSourceStateUpdated();
        pending.producer.resolve();
    }

#if !RELEASE_LOG_DISABLED
    const Logger& logger() const final { return m_logger.get(); }
    uint64_t logIdentifier() const final { return m_logIdentifier; }
    ASCIILiteral logClassName() const final { return "MonelIpcSourceBufferPrivate"_s; }
    WTFLogChannel& logChannel() const final { return WebCore::LogMediaSource; }
    const Logger& sourceBufferLogger() const final { return m_logger.get(); }
    uint64_t sourceBufferLogIdentifier() final { return m_logIdentifier; }
#endif

private:
    struct PendingAppend {
        WebCore::MediaPromise::Producer producer;
        size_t byteCount { 0 };
    };

    MonelIpcSourceBufferPrivate(MonelIpcMediaSourcePrivate& parent, MonelIpcMediaPlayerPrivate& player, uint32_t trackId, const WebCore::ContentType& contentType);

    Ref<WebCore::MediaPromise> appendInternal(Ref<WebCore::SharedBuffer>&& data) final
    {
        RefPtr player = m_player.get();
        if (!player)
            return WebCore::MediaPromise::createAndReject(WebCore::PlatformMediaError::BufferRemoved);

        player->setTimestampOffsetForTrack(m_trackId, timestampOffset().toDouble());

        auto contiguous = data->makeContiguous();
        auto span = contiguous->span();
        uint64_t requestId = registryState().nextAppendRequestId.fetch_add(1);
        WebCore::MediaPromise::Producer producer;
        Ref promise = producer.promise();
        m_pendingAppends.emplace(requestId, PendingAppend { WTF::move(producer), span.size() });
        player->sendAppendChunked(m_trackId, span, requestId);
        return promise;
    }

    void resetParserStateInternal() final
    {
        if (RefPtr player = m_player.get())
            player->abortBufferForTrack(m_trackId);
    }

    bool canSwitchToType(const WebCore::ContentType& contentType) final
    {
        WebCore::MediaEngineSupportParameters params {
            .platformType = WebCore::PlatformMediaDecodingType::MediaSource,
            .type = contentType
        };
        return evaluateTypeSupport(params) != WebCore::MediaPlayer::SupportsType::IsNotSupported;
    }

    void platformDidRemoveCodedFrames(const MediaTime& start, const MediaTime& end) final
    {
        if (start < end && m_reportedRanges.length() > 0) {
            WebCore::PlatformTimeRanges removed(start, end);
            removed.invert();
            m_reportedRanges.intersectWith(removed);
        }
        if (RefPtr player = m_player.get()) {
            player->removeRangeForTrack(m_trackId, start.toDouble(), end.toDouble());
            player->notifyMediaSourceStateUpdated();
        }
    }

    ThreadSafeWeakPtr<MonelIpcMediaPlayerPrivate> m_player;
    uint32_t m_trackId { 0 };
    WebCore::ContentType m_contentType;
    bool m_emittedInitSegment { false };
    bool m_hasVideoTrack { false };
    bool m_hasAudioTrack { false };
    WebCore::FloatSize m_videoSize;
    WebCore::PlatformTimeRanges m_reportedRanges;
    std::unordered_map<uint64_t, PendingAppend> m_pendingAppends;
#if !RELEASE_LOG_DISABLED
    const Ref<const Logger> m_logger;
    const uint64_t m_logIdentifier;
#endif
};

class MonelIpcMediaSourcePrivate final
    : public WebCore::MediaSourcePrivate
#if !RELEASE_LOG_DISABLED
    , public LoggerHelper
#endif
{
public:
    static Ref<MonelIpcMediaSourcePrivate> create(MonelIpcMediaPlayerPrivate& player, WebCore::MediaSourcePrivateClient& client)
    {
        Ref source = adoptRef(*new MonelIpcMediaSourcePrivate(player, client));
        client.setPrivateAndOpen(source.copyRef());
        return source;
    }

    ~MonelIpcMediaSourcePrivate() final = default;

    constexpr WebCore::MediaPlatformType platformType() const final { return WebCore::MediaPlatformType::Monel; }
    RefPtr<WebCore::MediaPlayerPrivateInterface> player() const final { return m_player.get(); }
    void setPlayer(WebCore::MediaPlayerPrivateInterface* player) final
    {
        if (!player) {
            m_player = nullptr;
            return;
        }
        if (player->mediaPlayerType() == WebCore::MediaPlayerType::Monel
            || player->mediaPlayerType() == WebCore::MediaPlayerType::MonelMSE) {
            m_player = static_cast<MonelIpcMediaPlayerPrivate*>(player);
        }
    }

    AddStatus addSourceBuffer(const WebCore::ContentType& contentType, const WebCore::MediaSourceConfiguration&, RefPtr<WebCore::SourceBufferPrivate>& outPrivate) final
    {
        WebCore::MediaEngineSupportParameters params {
            .platformType = WebCore::PlatformMediaDecodingType::MediaSource,
            .type = contentType
        };
        auto support = evaluateTypeSupport(params);
        if (mediaDebugEnabled()) {
            auto raw = contentType.raw().utf8();
            std::fprintf(stderr, "[MonelMedia] addSourceBuffer type=%s support=%d\n", raw.data(), static_cast<int>(support));
        }
        if (support == WebCore::MediaPlayer::SupportsType::IsNotSupported)
            return AddStatus::NotSupported;

        RefPtr player = m_player.get();
        if (!player)
            return AddStatus::NotSupported;

        uint32_t trackId = m_nextTrackId.fetch_add(1);
        auto sourceBuffer = MonelIpcSourceBufferPrivate::create(*this, *player, trackId, contentType);
        {
            Locker locker { m_lock };
            m_sourceBuffers.append(sourceBuffer.copyRef());
        }
        outPrivate = WTF::move(sourceBuffer);
        return AddStatus::Ok;
    }

    void removeSourceBuffer(WebCore::SourceBufferPrivate& sourceBuffer) final
    {
        WebCore::MediaSourcePrivate::removeSourceBuffer(sourceBuffer);
    }

    void notifyActiveSourceBuffersChanged() final
    {
        if (RefPtr player = m_player.get())
            player->notifyMediaSourceStateUpdated();
    }

    void durationChanged(const MediaTime& duration) final
    {
        WebCore::MediaSourcePrivate::durationChanged(duration);
        if (RefPtr player = m_player.get())
            player->setMediaSourceDuration(duration);
    }

    void markEndOfStream(EndOfStreamStatus status) final
    {
        WebCore::MediaSourcePrivate::markEndOfStream(status);
        if (RefPtr player = m_player.get())
            player->markEndOfStreamFromMediaSource(status != EndOfStreamStatus::NoError);
    }

    void unmarkEndOfStream() final
    {
        WebCore::MediaSourcePrivate::unmarkEndOfStream();
        if (RefPtr player = m_player.get())
            player->unmarkEndOfStreamFromMediaSource();
    }

#if !RELEASE_LOG_DISABLED
    const Logger& logger() const final { return m_logger.get(); }
    uint64_t logIdentifier() const final { return m_logIdentifier; }
    ASCIILiteral logClassName() const final { return "MonelIpcMediaSourcePrivate"_s; }
    WTFLogChannel& logChannel() const final { return WebCore::LogMediaSource; }
    uint64_t nextSourceBufferLogIdentifier() { return ++m_nextSourceBufferLogId; }
#endif

private:
    MonelIpcMediaSourcePrivate(MonelIpcMediaPlayerPrivate& player, WebCore::MediaSourcePrivateClient& client)
        : WebCore::MediaSourcePrivate(client)
        , m_player(player)
#if !RELEASE_LOG_DISABLED
        , m_logger(player.logger())
        , m_logIdentifier(player.logIdentifier())
#endif
    {
#if !RELEASE_LOG_DISABLED
        client.setLogIdentifier(player.logIdentifier());
#endif
    }

    ThreadSafeWeakPtr<MonelIpcMediaPlayerPrivate> m_player;
    std::atomic<uint32_t> m_nextTrackId { 1 };
#if !RELEASE_LOG_DISABLED
    const Ref<const Logger> m_logger;
    const uint64_t m_logIdentifier;
    std::atomic<uint64_t> m_nextSourceBufferLogId { 1 };
#endif
};

Ref<MonelIpcSourceBufferPrivate> MonelIpcSourceBufferPrivate::create(
    MonelIpcMediaSourcePrivate& parent,
    MonelIpcMediaPlayerPrivate& player,
    uint32_t trackId,
    const WebCore::ContentType& contentType)
{
    return adoptRef(*new MonelIpcSourceBufferPrivate(parent, player, trackId, contentType));
}

MonelIpcSourceBufferPrivate::MonelIpcSourceBufferPrivate(
    MonelIpcMediaSourcePrivate& parent,
    MonelIpcMediaPlayerPrivate& player,
    uint32_t trackId,
    const WebCore::ContentType& contentType)
    : WebCore::SourceBufferPrivate(parent)
    , m_player(player)
    , m_trackId(trackId)
    , m_contentType(contentType)
#if !RELEASE_LOG_DISABLED
    , m_logger(parent.logger())
    , m_logIdentifier(parent.nextSourceBufferLogIdentifier())
#endif
{
    player.registerSourceBuffer(m_trackId, this);
}

MonelIpcSourceBufferPrivate::~MonelIpcSourceBufferPrivate()
{
    for (auto& [_, pending] : m_pendingAppends)
        pending.producer.reject(WebCore::PlatformMediaError::BufferRemoved);
    m_pendingAppends.clear();
    if (RefPtr player = m_player.get())
        player->unregisterSourceBuffer(m_trackId);
}

void MonelIpcSourceBufferPrivate::removedFromMediaSource()
{
    for (auto& [_, pending] : m_pendingAppends)
        pending.producer.reject(WebCore::PlatformMediaError::BufferRemoved);
    m_pendingAppends.clear();
    if (RefPtr player = m_player.get())
        player->abortBufferForTrack(m_trackId);
    if (RefPtr mediaSource = std::exchange(m_mediaSource, nullptr).get())
        mediaSource->removeSourceBuffer(*this);
}

void MonelIpcMediaPlayerPrivate::registerSourceBuffer(uint32_t trackId, MonelIpcSourceBufferPrivate* sb)
{
    m_sourceBuffers[trackId] = sb;
}

void MonelIpcMediaPlayerPrivate::unregisterSourceBuffer(uint32_t trackId)
{
    m_sourceBuffers.erase(trackId);
}

void MonelIpcMediaPlayerPrivate::handleAppendAck(const Ipc::MsgMediaAppendAck& ack)
{
    auto it = m_sourceBuffers.find(ack.trackId);
    if (it != m_sourceBuffers.end() && it->second)
        it->second->handleAppendAck(ack);
}

void MonelIpcMediaPlayerPrivate::load(const URL&, const WebCore::MediaPlayerLoadOptions&, WebCore::MediaSourcePrivateClient& client)
{
    cancelLoad();
    ensureCreatedInHost();
    if (auto* writer = registryState().writer)
        writer->sendMediaControlSimple(m_playerId, "Reset");

    m_networkState = WebCore::MediaPlayer::NetworkState::Loading;
    m_readyState = WebCore::MediaPlayer::ReadyState::HaveNothing;
    m_duration = MediaTime::invalidTime();
    m_currentTime = MediaTime::zeroTime();
    m_buffered = WebCore::PlatformTimeRanges();
    m_naturalSize = { };
    m_hasVideo = false;
    m_hasAudio = false;
    m_ended = false;
    m_errorMessage = { };
    m_videoImageId = 0;
    m_videoWidth = 0;
    m_videoHeight = 0;
    m_lastFrameSequence = 0;

    m_mediaSource = MonelIpcMediaSourcePrivate::create(*this, client);
    if (RefPtr player = m_player.get()) {
        player->networkStateChanged();
        player->readyStateChanged();
    }
}

#endif // ENABLE(MEDIA_SOURCE)

void MonelIpcMediaPlayerPrivate::cancelLoad()
{
    rejectSeek(WebCore::PlatformMediaError::Cancelled);
    if (m_resourceClient) {
        m_resourceClient->clearOwner();
        m_resourceClient = nullptr;
    }
    if (m_resource) {
        m_resource->setClient(nullptr);
        m_resource->shutdown();
        m_resource = nullptr;
    }
#if ENABLE(MEDIA_SOURCE)
    if (m_mediaSource) {
        m_mediaSource->setPlayer(nullptr);
        m_mediaSource = nullptr;
    }
#endif
}

class MonelIpcMediaPlayerFactory final : public WebCore::MediaPlayerFactory {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelIpcMediaPlayerFactory);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(MonelIpcMediaPlayerFactory);
public:
    explicit MonelIpcMediaPlayerFactory(bool isMediaSource)
        : m_isMediaSource(isMediaSource)
    {
    }

private:
    WebCore::MediaPlayerEnums::MediaEngineIdentifier identifier() const final
    {
        return m_isMediaSource
            ? WebCore::MediaPlayerEnums::MediaEngineIdentifier::MonelMSE
            : WebCore::MediaPlayerEnums::MediaEngineIdentifier::Monel;
    }

    Ref<WebCore::MediaPlayerPrivateInterface> createMediaEnginePlayer(WebCore::MediaPlayer& player) const final
    {
        return MonelIpcMediaPlayerPrivate::create(player, m_isMediaSource);
    }

    void getSupportedTypes(HashSet<String>& types) const final
    {
        types.add("video/mp4"_s);
        types.add("video/quicktime"_s);
        types.add("application/mp4"_s);
        types.add("audio/mp4"_s);
    }

    WebCore::MediaPlayer::SupportsType supportsTypeAndCodecs(const WebCore::MediaEngineSupportParameters& parameters) const final
    {
        bool wantsMSE = parameters.platformType == WebCore::PlatformMediaDecodingType::MediaSource;
        if (m_isMediaSource != wantsMSE)
            return WebCore::MediaPlayer::SupportsType::IsNotSupported;
        return evaluateTypeSupport(parameters);
    }

    bool m_isMediaSource { false };
};

void registerProgressiveMediaEngine(WebCore::MediaEngineRegistrar registrar)
{
    registrar(makeUnique<MonelIpcMediaPlayerFactory>(false));
}

#if ENABLE(MEDIA_SOURCE)
void registerMediaSourceEngine(WebCore::MediaEngineRegistrar registrar)
{
    registrar(makeUnique<MonelIpcMediaPlayerFactory>(true));
}
#endif

} // namespace

ActiveMonelIpcGraphicsContextScope::ActiveMonelIpcGraphicsContextScope(MonelIpcGraphicsContext* context)
    : m_previous(g_activeIpcContext)
{
    g_activeIpcContext = context;
}

ActiveMonelIpcGraphicsContextScope::~ActiveMonelIpcGraphicsContextScope()
{
    g_activeIpcContext = m_previous;
}

MonelIpcGraphicsContext* activeMonelIpcGraphicsContext()
{
    return g_activeIpcContext;
}

void MonelMediaRegistry::install(Ipc::IpcWriter& writer, std::function<uint64_t()> activePageIdProvider)
{
    auto& st = registryState();
    st.writer = &writer;
    st.activePageIdProvider = std::move(activePageIdProvider);

    if (!st.enginesRegistered) {
        st.enginesRegistered = true;
        // Install a sandbox-safe null AudioHardwareListener so MediaSessionManagerCocoa never
        // constructs AudioHardwareListenerMac / spins on com.apple.audio.audiohald inside heel.
        WebCore::AudioHardwareListener::setCreationFunction([](WebCore::AudioHardwareListener::Client& client) -> Ref<WebCore::AudioHardwareListener> {
            return MonelNullAudioHardwareListener::create(client);
        });
#if USE(AUDIO_SESSION)
        // Enable media playback and install a sandbox-safe null AudioSession so
        // AudioSession::singleton() returns it instead of constructing AudioSessionMac
        // or failing tryToSetActive inside heel on macOS.
        WebCore::AudioSession::enableMediaPlayback();
        WebCore::AudioSession::setSharedSession(MonelNullAudioSession::create());
#endif

        // Disable in-process AVFoundation/GStreamer before WebCore builds its media engine
        // vector so sandboxed MonelWebCore never touches CoreMedia/VideoToolbox/AudioHAL XPC.
#if USE(AVFOUNDATION)
        WebCore::DeprecatedGlobalSettings::setAVFoundationEnabled(false);
#endif
#if USE(GSTREAMER)
        WebCore::DeprecatedGlobalSettings::setGStreamerEnabled(false);
#endif
        WebCore::MediaPlayerFactorySupport::callRegisterMediaEngine(&registerProgressiveMediaEngine);
#if ENABLE(MEDIA_SOURCE)
        WebCore::MediaPlayerFactorySupport::callRegisterMediaEngine(&registerMediaSourceEngine);
#endif
        WebCore::PlatformMediaEngineConfigurationFactory::clearFactories();
        WebCore::PlatformMediaEngineConfigurationFactory::installFactory({
            [](WebCore::PlatformMediaDecodingConfiguration&& configuration, WebCore::PlatformMediaEngineConfigurationFactory::DecodingConfigurationCallback&& callback) {
                bool supported = true;
                bool powerEfficient = true;
                const auto& caps = registryState().caps;
                if (configuration.video) {
                    WebCore::MediaEngineSupportParameters params;
                    params.platformType = configuration.type;
                    params.type = WebCore::ContentType { configuration.video->contentType };
                    auto s = evaluateTypeSupport(params);
                    if (s == WebCore::MediaPlayer::SupportsType::IsNotSupported)
                        supported = false;
                    else {
                        String lower = configuration.video->contentType.convertToASCIILowercase();
                        if (lower.contains("av01"_s) || lower.contains("av1"_s))
                            powerEfficient = false;
                        else if (lower.contains("avc"_s) || lower.contains("h264"_s))
                            powerEfficient = caps.h264Hw;
                        else if (lower.contains("hvc"_s) || lower.contains("hev"_s) || lower.contains("h265"_s))
                            powerEfficient = caps.h265Hw;
                    }
                }
                if (supported && configuration.audio) {
                    WebCore::MediaEngineSupportParameters params;
                    params.platformType = configuration.type;
                    params.type = WebCore::ContentType { configuration.audio->contentType };
                    if (evaluateTypeSupport(params) == WebCore::MediaPlayer::SupportsType::IsNotSupported)
                        supported = false;
                }
                WebCore::PlatformMediaCapabilitiesDecodingInfo info;
                info.supported = supported;
                info.smooth = supported;
                info.powerEfficient = supported && powerEfficient;
                info.configuration = WTF::move(configuration);
                callback(WTF::move(info));
            },
            nullptr
        });
    }
}

void MonelMediaRegistry::uninstall()
{
    auto& st = registryState();
    st.players.clear();
    st.writer = nullptr;
    st.activePageIdProvider = { };
}

void MonelMediaRegistry::setCapabilities(bool h264Hw, bool h265Hw, bool av1, bool aac)
{
    auto& st = registryState();
    st.caps.h264Hw = h264Hw;
    st.caps.h265Hw = h265Hw;
    st.caps.av1 = av1;
    st.caps.aac = aac;
}

void MonelMediaRegistry::handleAppendAck(const Ipc::MsgMediaAppendAck& ack)
{
#if ENABLE(MEDIA_SOURCE)
    auto& st = registryState();
    auto it = st.players.find(ack.playerId);
    if (it == st.players.end())
        return;
    if (RefPtr player = it->second.get())
        player->handleAppendAck(ack);
#else
    (void)ack;
#endif
}

void MonelMediaRegistry::handleStateUpdate(const Ipc::MsgMediaStateUpdate& update)
{
    auto& st = registryState();
    auto it = st.players.find(update.playerId);
    if (it == st.players.end())
        return;
    if (RefPtr player = it->second.get())
        player->handleStateUpdate(update);
}

void MonelMediaRegistry::revokePage(uint64_t pageId)
{
    auto& st = registryState();
    std::vector<uint64_t> toRemove;
    for (const auto& [playerId, weakPlayer] : st.players) {
        RefPtr player = weakPlayer.get();
        if (!player || player->pageId() == pageId)
            toRemove.push_back(playerId);
    }
    for (uint64_t playerId : toRemove) {
        if (st.writer)
            st.writer->sendMediaDestroy(playerId);
        st.players.erase(playerId);
    }
}

bool lookupMonelVideoSlot(const void* platformLayerToken, MonelVideoSlotInfo& outInfo)
{
    if (!platformLayerToken)
        return false;
    auto& slots = registryState().videoSlots;
    auto it = slots.find(platformLayerToken);
    if (it == slots.end())
        return false;
    outInfo = it->second;
    return true;
}

} // namespace Monel

#else // !ENABLE(VIDEO)

namespace Monel {

bool lookupMonelVideoSlot(const void*, MonelVideoSlotInfo&) { return false; }

ActiveMonelIpcGraphicsContextScope::ActiveMonelIpcGraphicsContextScope(MonelIpcGraphicsContext*) { }
ActiveMonelIpcGraphicsContextScope::~ActiveMonelIpcGraphicsContextScope() = default;
MonelIpcGraphicsContext* activeMonelIpcGraphicsContext() { return nullptr; }
void MonelMediaRegistry::install(Ipc::IpcWriter&, std::function<uint64_t()>) { }
void MonelMediaRegistry::uninstall() { }
void MonelMediaRegistry::setCapabilities(bool, bool, bool, bool) { }
void MonelMediaRegistry::handleAppendAck(const Ipc::MsgMediaAppendAck&) { }
void MonelMediaRegistry::handleStateUpdate(const Ipc::MsgMediaStateUpdate&) { }
void MonelMediaRegistry::revokePage(uint64_t) { }

} // namespace Monel

#endif // ENABLE(VIDEO)
