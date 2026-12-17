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
 * PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL APPLE INC. OR ITS CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "config.h"
#include "MediaPlayerPrivateMonel.h"

#if ENABLE(VIDEO) && PLATFORM(MONEL) && OS(LINUX)

#include "ContentType.h"
#include "DestinationColorSpace.h"
#include "GraphicsContext.h"
#include "Logging.h"
#include "MediaSourcePrivateMonel.h"
#include "NativeImage.h"
#include "PlatformImageMonel.h"
#include "ResourceError.h"
#include "ResourceRequest.h"
#include "ResourceResponse.h"
#include "SharedBuffer.h"
#include <cmath>
#include <wtf/MainThread.h>
#include <wtf/NeverDestroyed.h>
#include <wtf/TZoneMallocInlines.h>
#include <wtf/text/CString.h>

namespace WebCore {

WTF_MAKE_TZONE_ALLOCATED_IMPL(MediaPlayerPrivateMonel);

namespace {

MediaPlayer::SupportsType toSupportsType(uint8_t value)
{
    switch (value) {
    case 2:
        return MediaPlayer::SupportsType::IsSupported;
    case 1:
        return MediaPlayer::SupportsType::MayBeSupported;
    default:
        return MediaPlayer::SupportsType::IsNotSupported;
    }
}

MediaPlayer::ReadyState toReadyState(uint8_t value)
{
    switch (value) {
    case 1:
        return MediaPlayer::ReadyState::HaveMetadata;
    case 2:
        return MediaPlayer::ReadyState::HaveCurrentData;
    case 3:
        return MediaPlayer::ReadyState::HaveFutureData;
    case 4:
        return MediaPlayer::ReadyState::HaveEnoughData;
    default:
        return MediaPlayer::ReadyState::HaveNothing;
    }
}

PlatformTimeRanges toPlatformTimeRanges(const rust::Vec<monel::MediaTimeRange>& ranges)
{
    PlatformTimeRanges result;
    for (const auto& range : ranges) {
        if (std::isfinite(range.start_s) && std::isfinite(range.end_s) && range.end_s > range.start_s)
            result.add(MediaTime::createWithDouble(range.start_s), MediaTime::createWithDouble(range.end_s));
    }
    return result;
}

class MediaPlayerFactoryMonel final : public MediaPlayerFactory {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MediaPlayerFactoryMonel);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(MediaPlayerFactoryMonel);
public:
    explicit MediaPlayerFactoryMonel(bool isMediaSource)
        : m_isMediaSource(isMediaSource)
    {
    }

private:
    MediaPlayerEnums::MediaEngineIdentifier identifier() const final
    {
        return m_isMediaSource
            ? MediaPlayerEnums::MediaEngineIdentifier::MonelMSE
            : MediaPlayerEnums::MediaEngineIdentifier::Monel;
    }

    Ref<MediaPlayerPrivateInterface> createMediaEnginePlayer(MediaPlayer& player) const final
    {
        return MediaPlayerPrivateMonel::create(player, m_isMediaSource);
    }

    void getSupportedTypes(HashSet<String>& types) const final
    {
        MediaPlayerPrivateMonel::getSupportedTypes(types);
    }

    MediaPlayer::SupportsType supportsTypeAndCodecs(const MediaEngineSupportParameters& parameters) const final
    {
        bool wantsMSE = parameters.platformType == PlatformMediaDecodingType::MediaSource;
        if (m_isMediaSource != wantsMSE)
            return MediaPlayer::SupportsType::IsNotSupported;
        return MediaPlayerPrivateMonel::supportsType(parameters);
    }

    bool m_isMediaSource { false };
};

} // namespace

class MediaPlayerPrivateMonel::ProgressiveResourceClient final : public PlatformMediaResourceClient {
public:
    static Ref<ProgressiveResourceClient> create(MediaPlayerPrivateMonel& owner)
    {
        return adoptRef(*new ProgressiveResourceClient(owner));
    }

    void clearOwner() { m_owner = nullptr; }

private:
    explicit ProgressiveResourceClient(MediaPlayerPrivateMonel& owner)
        : m_owner(owner)
    {
    }

    void responseReceived(PlatformMediaResource& resource, const ResourceResponse& response, CompletionHandler<void(ShouldContinuePolicyCheck)>&& completionHandler) final
    {
        if (RefPtr owner = m_owner.get()) {
            long long expected = response.expectedContentLength();
            owner->handleProgressiveResponse(resource.didPassAccessControlCheck(), expected > 0 ? static_cast<unsigned long long>(expected) : 0);
        }
        completionHandler(ShouldContinuePolicyCheck::Yes);
    }

    void dataReceived(PlatformMediaResource&, const SharedBuffer& buffer) final
    {
        if (RefPtr owner = m_owner.get())
            owner->handleProgressiveData(buffer);
    }

    void accessControlCheckFailed(PlatformMediaResource&, const ResourceError& error) final
    {
        if (RefPtr owner = m_owner.get())
            owner->handleProgressiveFailed(error.localizedDescription());
    }

    void loadFailed(PlatformMediaResource&, const ResourceError& error) final
    {
        if (RefPtr owner = m_owner.get())
            owner->handleProgressiveFailed(error.localizedDescription());
    }

    void loadFinished(PlatformMediaResource&, const NetworkLoadMetrics&) final
    {
        if (RefPtr owner = m_owner.get())
            owner->handleProgressiveFinished();
    }

    ThreadSafeWeakPtr<MediaPlayerPrivateMonel> m_owner;
};

void MediaPlayerPrivateMonel::registerMediaEngine(MediaEngineRegistrar registrar)
{
    registrar(makeUnique<MediaPlayerFactoryMonel>(false));
}

#if ENABLE(MEDIA_SOURCE)
void MediaPlayerPrivateMonel::registerMediaSourceEngine(MediaEngineRegistrar registrar)
{
    registrar(makeUnique<MediaPlayerFactoryMonel>(true));
}
#endif

void MediaPlayerPrivateMonel::getSupportedTypes(HashSet<String>& types)
{
    static const ASCIILiteral candidates[] = {
        "video/mp4"_s,
        "audio/mp4"_s,
        "application/mp4"_s,
        "video/x-m4v"_s,
        "audio/x-m4a"_s,
        "video/webm"_s,
        "audio/webm"_s,
    };
    for (auto mime : candidates) {
        if (monel::media_supports_type(rust::Str(mime.characters(), mime.length()), rust::Str()) != 0)
            types.add(String(mime));
    }
}

MediaPlayer::SupportsType MediaPlayerPrivateMonel::supportsType(const MediaEngineSupportParameters& parameters)
{
    if (parameters.type.isEmpty())
        return MediaPlayer::SupportsType::IsNotSupported;

    String container = parameters.type.containerType();
    String codecsParam = parameters.type.parameter(ContentType::codecsParameter());
    auto containerUtf8 = container.utf8();
    auto codecsUtf8 = codecsParam.utf8();
    uint8_t supported = monel::media_supports_type(
        rust::Str(containerUtf8.data(), containerUtf8.length()),
        rust::Str(codecsUtf8.data(), codecsUtf8.length()));
    return toSupportsType(supported);
}

Ref<MediaPlayerPrivateMonel> MediaPlayerPrivateMonel::create(MediaPlayer& player, bool isMediaSource)
{
    return adoptRef(*new MediaPlayerPrivateMonel(player, isMediaSource));
}

MediaPlayerPrivateMonel::MediaPlayerPrivateMonel(MediaPlayer& player, bool isMediaSource)
    : m_player(player)
    , m_isMediaSource(isMediaSource)
    , m_bridge(monel::new_media_player_bridge())
    , m_playbackTimer(RunLoop::mainSingleton(), "MediaPlayerPrivateMonel::PlaybackTimer"_s, [this] { playbackTimerFired(); })
#if !RELEASE_LOG_DISABLED
    , m_logger(player.mediaPlayerLogger())
    , m_logIdentifier(player.mediaPlayerLogIdentifier())
#endif
{
}

MediaPlayerPrivateMonel::~MediaPlayerPrivateMonel()
{
    stopPlaybackTimer();
    cancelLoad();
}

#if !RELEASE_LOG_DISABLED
WTFLogChannel& MediaPlayerPrivateMonel::logChannel() const
{
    return LogMedia;
}
#endif

void MediaPlayerPrivateMonel::load(const URL& url, const LoadOptions&)
{
    cancelLoad();

    RefPtr player = m_player.get();
    if (!player)
        return;

    {
        Locker locker { m_bridgeLock };
        m_bridge->reset();
    }

    m_networkState = MediaPlayer::NetworkState::Loading;
    m_readyState = MediaPlayer::ReadyState::HaveNothing;
    m_duration = MediaTime::invalidTime();
    m_currentTime = MediaTime::zeroTime();
    m_naturalSize = { };
    m_hasVideo = false;
    m_hasAudio = false;
    m_ended = false;
    m_bytesReceived = 0;
    m_totalBytes = 0;
    m_cachedFrameSequence = 0;
    m_cachedFrameImage = nullptr;
    m_errorMessage = emptyString();
    player->networkStateChanged();
    player->readyStateChanged();

    Ref loader = player->mediaResourceLoader();
    ResourceRequest request { URL { url } };
    request.setAllowCookies(true);
    RefPtr resource = loader->requestResource(WTF::move(request), PlatformMediaResourceLoader::BufferData);
    if (!resource) {
        m_networkState = MediaPlayer::NetworkState::NetworkError;
        m_errorMessage = "Monel MediaPlayer failed to request media resource"_s;
        player->networkStateChanged();
        return;
    }

    m_resource = WTF::move(resource);
    m_resourceClient = ProgressiveResourceClient::create(*this);
    m_resource->setClient(RefPtr<PlatformMediaResourceClient> { m_resourceClient });
}

#if ENABLE(MEDIA_SOURCE)
void MediaPlayerPrivateMonel::load(const URL&, const LoadOptions&, MediaSourcePrivateClient& client)
{
    cancelLoad();

    {
        Locker locker { m_bridgeLock };
        m_bridge->reset();
    }

    m_isMediaSource = true;
    m_networkState = MediaPlayer::NetworkState::Loading;
    m_readyState = MediaPlayer::ReadyState::HaveNothing;
    m_duration = MediaTime::invalidTime();
    m_currentTime = MediaTime::zeroTime();
    m_naturalSize = { };
    m_hasVideo = false;
    m_hasAudio = false;
    m_ended = false;
    m_cachedFrameSequence = 0;
    m_cachedFrameImage = nullptr;
    m_errorMessage = emptyString();

    m_mediaSource = MediaSourcePrivateMonel::create(*this, client);
    if (RefPtr player = m_player.get()) {
        player->networkStateChanged();
        player->readyStateChanged();
    }
}
#endif

void MediaPlayerPrivateMonel::cancelLoad()
{
    stopPlaybackTimer();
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

void MediaPlayerPrivateMonel::play()
{
    {
        Locker locker { m_bridgeLock };
        m_bridge->play();
    }
    m_paused = false;
    m_ended = false;
    refreshStateFromBridge(true);
    startPlaybackTimerIfNeeded();
}

void MediaPlayerPrivateMonel::pause()
{
    {
        Locker locker { m_bridgeLock };
        m_bridge->pause();
    }
    m_paused = true;
    stopPlaybackTimer();
    refreshStateFromBridge(true);
}

FloatSize MediaPlayerPrivateMonel::naturalSize() const
{
    return m_naturalSize;
}

bool MediaPlayerPrivateMonel::hasVideo() const
{
    return m_hasVideo;
}

bool MediaPlayerPrivateMonel::hasAudio() const
{
    return m_hasAudio;
}

void MediaPlayerPrivateMonel::setPageIsVisible(bool visible)
{
    m_pageVisible = visible;
}

MediaTime MediaPlayerPrivateMonel::duration() const
{
    return m_duration;
}

MediaTime MediaPlayerPrivateMonel::currentTime() const
{
    return m_currentTime;
}

Ref<MediaTimePromise> MediaPlayerPrivateMonel::seekToTarget(const SeekTarget& target)
{
    double targetSeconds = target.time.isValid() ? std::max(0.0, target.time.toDouble()) : 0.0;
    {
        Locker locker { m_bridgeLock };
        m_bridge->seek(targetSeconds);
    }
    m_ended = false;
    refreshStateFromBridge(true);
    if (RefPtr player = m_player.get()) {
        player->timeChanged();
        player->repaint();
    }
    return MediaTimePromise::createAndResolve(m_currentTime);
}

void MediaPlayerPrivateMonel::setRate(float rate)
{
    m_rate = static_cast<double>(rate);
    {
        Locker locker { m_bridgeLock };
        m_bridge->set_rate(m_rate);
    }
}

void MediaPlayerPrivateMonel::setVolume(float volume)
{
    Locker locker { m_bridgeLock };
    m_bridge->set_volume(static_cast<double>(volume));
}

void MediaPlayerPrivateMonel::setMuted(bool muted)
{
    Locker locker { m_bridgeLock };
    m_bridge->set_muted(muted);
}

MediaTime MediaPlayerPrivateMonel::maxTimeSeekable() const
{
    if (m_duration.isValid() && m_duration.isFinite())
        return m_duration;
    if (m_buffered.length())
        return m_buffered.maximumBufferedTime();
    return MediaTime::zeroTime();
}

const PlatformTimeRanges& MediaPlayerPrivateMonel::buffered() const
{
    return m_buffered;
}

bool MediaPlayerPrivateMonel::didLoadingProgress() const
{
    bool progressed = m_didLoadingProgress;
    m_didLoadingProgress = false;
    return progressed;
}

RefPtr<NativeImage> MediaPlayerPrivateMonel::nativeImageForCurrentTime()
{
    if (!m_hasVideo)
        return nullptr;

    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t currentSequence = 0;
    {
        Locker locker { m_bridgeLock };
        auto state = m_bridge->tick_and_state();
        width = state.width;
        height = state.height;
        currentSequence = state.frame_sequence;
        if (currentSequence && currentSequence == m_cachedFrameSequence && m_cachedFrameImage)
            return m_cachedFrameImage;
        if (!width || !height)
            return m_cachedFrameImage;

        size_t byteCount = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
        Vector<uint8_t> bgra(byteCount);
        auto copied = m_bridge->copy_current_frame_bgra(rust::Slice<uint8_t> { bgra.mutableSpan().data(), bgra.size() });
        if (!copied.copied || !copied.width || !copied.height)
            return m_cachedFrameImage;

        IntSize frameSize(static_cast<int>(copied.width), static_cast<int>(copied.height));
        unsigned rowBytes = copied.width * 4;
        size_t actualBytes = static_cast<size_t>(rowBytes) * static_cast<size_t>(copied.height);
        if (actualBytes < bgra.size())
            bgra.shrink(actualBytes);

        auto platformImage = MonelPlatformImage::createFromBytes(
            WTF::move(bgra),
            frameSize,
            rowBytes,
            PixelFormat::BGRA8,
            DestinationColorSpace::SRGB(),
            false,
            true);
        m_cachedFrameImage = NativeImage::create(RefPtr<MonelPlatformImage> { WTF::move(platformImage) });
        m_cachedFrameSequence = copied.frame_sequence;
        return m_cachedFrameImage;
    }
}

void MediaPlayerPrivateMonel::paint(GraphicsContext& context, const FloatRect& rect)
{
    if (rect.isEmpty() || context.paintingDisabled())
        return;

    RefPtr image = nativeImageForCurrentTime();
    if (!image)
        return;

    FloatRect srcRect(FloatPoint(), image->size());
    context.drawNativeImage(*image, rect, srcRect);
}

DestinationColorSpace MediaPlayerPrivateMonel::colorSpace()
{
    return DestinationColorSpace::SRGB();
}

String MediaPlayerPrivateMonel::engineDescription() const
{
    return m_isMediaSource ? "Monel WaterKit MSE"_s : "Monel WaterKit"_s;
}

void MediaPlayerPrivateMonel::handleProgressiveResponse(bool passedCORS, unsigned long long expectedLength)
{
    m_didPassCORSAccessCheck = passedCORS;
    m_totalBytes = expectedLength;
}

void MediaPlayerPrivateMonel::handleProgressiveData(const SharedBuffer& buffer)
{
    if (buffer.isEmpty())
        return;

    m_bytesReceived += buffer.size();
    m_didLoadingProgress = true;

    auto contiguous = buffer.makeContiguous();
    auto span = contiguous->span();
    monel::MediaAppendResult appendResult;
    {
        Locker locker { m_bridgeLock };
        appendResult = m_bridge->append_bytes(0, rust::Slice<const uint8_t> { span.data(), span.size() });
    }

    if (!appendResult.ok) {
        m_errorMessage = String::fromUTF8(std::span<const char> { appendResult.error_message.data(), appendResult.error_message.size() });
        m_networkState = MediaPlayer::NetworkState::DecodeError;
        if (RefPtr player = m_player.get())
            player->networkStateChanged();
        return;
    }

    refreshStateFromBridge(true);
}

void MediaPlayerPrivateMonel::handleProgressiveFinished()
{
    {
        Locker locker { m_bridgeLock };
        m_bridge->end_of_stream();
    }
    if (m_networkState == MediaPlayer::NetworkState::Loading)
        m_networkState = MediaPlayer::NetworkState::Loaded;
    refreshStateFromBridge(true);
    if (RefPtr player = m_player.get())
        player->networkStateChanged();
}

void MediaPlayerPrivateMonel::handleProgressiveFailed(const String& errorDescription)
{
    m_errorMessage = errorDescription;
    m_networkState = MediaPlayer::NetworkState::NetworkError;
    if (RefPtr player = m_player.get())
        player->networkStateChanged();
}

monel::MediaAppendResult MediaPlayerPrivateMonel::appendBytesForTrack(uint32_t trackId, std::span<const uint8_t> data)
{
    Locker locker { m_bridgeLock };
    return m_bridge->append_bytes(trackId, rust::Slice<const uint8_t> { data.data(), data.size() });
}

void MediaPlayerPrivateMonel::setTimestampOffsetForTrack(uint32_t trackId, double offsetSeconds)
{
    Locker locker { m_bridgeLock };
    m_bridge->set_timestamp_offset(trackId, offsetSeconds);
}

void MediaPlayerPrivateMonel::removeRangeForTrack(uint32_t trackId, double startSeconds, double endSeconds)
{
    Locker locker { m_bridgeLock };
    m_bridge->remove_range(trackId, startSeconds, endSeconds);
}

void MediaPlayerPrivateMonel::abortBufferForTrack(uint32_t trackId)
{
    Locker locker { m_bridgeLock };
    m_bridge->abort_buffer(trackId);
}

PlatformTimeRanges MediaPlayerPrivateMonel::bufferedRangesForTrack(uint32_t trackId) const
{
    Locker locker { m_bridgeLock };
    return toPlatformTimeRanges(m_bridge->buffered_ranges_for_track(trackId));
}

void MediaPlayerPrivateMonel::setMediaSourceDuration(const MediaTime& duration)
{
    if (!duration.isValid())
        return;
    {
        Locker locker { m_bridgeLock };
        m_bridge->set_duration(duration.toDouble());
    }
    callOnMainThread([weakThis = ThreadSafeWeakPtr { *this }, duration] {
        RefPtr protectedThis = weakThis.get();
        if (!protectedThis)
            return;
        if (protectedThis->m_duration != duration) {
            protectedThis->m_duration = duration;
            if (RefPtr player = protectedThis->m_player.get())
                player->durationChanged();
        }
    });
}

void MediaPlayerPrivateMonel::markEndOfStreamFromMediaSource(bool hadError)
{
    {
        Locker locker { m_bridgeLock };
        m_bridge->end_of_stream();
    }
    callOnMainThread([weakThis = ThreadSafeWeakPtr { *this }, hadError] {
        RefPtr protectedThis = weakThis.get();
        if (!protectedThis)
            return;
        protectedThis->m_networkState = hadError ? MediaPlayer::NetworkState::DecodeError : MediaPlayer::NetworkState::Idle;
        protectedThis->refreshStateFromBridge(true);
        if (RefPtr player = protectedThis->m_player.get())
            player->networkStateChanged();
    });
}

void MediaPlayerPrivateMonel::unmarkEndOfStreamFromMediaSource()
{
    callOnMainThread([weakThis = ThreadSafeWeakPtr { *this }] {
        RefPtr protectedThis = weakThis.get();
        if (!protectedThis)
            return;
        protectedThis->m_ended = false;
        protectedThis->m_networkState = MediaPlayer::NetworkState::Loading;
        if (RefPtr player = protectedThis->m_player.get())
            player->networkStateChanged();
    });
}

void MediaPlayerPrivateMonel::notifyMediaSourceStateUpdated()
{
    callOnMainThread([weakThis = ThreadSafeWeakPtr { *this }] {
        if (RefPtr protectedThis = weakThis.get()) {
            protectedThis->m_didLoadingProgress = true;
            protectedThis->refreshStateFromBridge(true);
        }
    });
}

void MediaPlayerPrivateMonel::playbackTimerFired()
{
    refreshStateFromBridge(true);
    if (m_paused || m_ended)
        stopPlaybackTimer();
}

void MediaPlayerPrivateMonel::startPlaybackTimerIfNeeded()
{
    if (!m_paused && !m_ended && !m_playbackTimer.isActive())
        m_playbackTimer.startRepeating(16_ms);
}

void MediaPlayerPrivateMonel::stopPlaybackTimer()
{
    if (m_playbackTimer.isActive())
        m_playbackTimer.stop();
}

void MediaPlayerPrivateMonel::refreshStateFromBridge(bool notifyPlayer)
{
    ASSERT(isMainThread());
    monel::MediaPlayerSnapshot snap;
    rust::Vec<monel::MediaTimeRange> bufferedRanges;
    {
        Locker locker { m_bridgeLock };
        snap = m_bridge->tick_and_state();
        bufferedRanges = m_bridge->buffered_ranges();
    }
    m_buffered = toPlatformTimeRanges(bufferedRanges);

    FloatSize newSize(static_cast<float>(snap.width), static_cast<float>(snap.height));
    MediaTime newDuration = (std::isfinite(snap.duration_s) && snap.duration_s > 0.0)
        ? MediaTime::createWithDouble(snap.duration_s)
        : m_duration;
    MediaTime newCurrentTime = std::isfinite(snap.current_time_s)
        ? MediaTime::createWithDouble(std::max(0.0, snap.current_time_s))
        : MediaTime::zeroTime();
    auto newReadyState = toReadyState(snap.ready_state);

    bool sizeChanged = newSize != m_naturalSize && !newSize.isEmpty();
    bool durationChanged = newDuration != m_duration && newDuration.isValid();
    bool readyStateChanged = newReadyState != m_readyState;
    bool playbackChanged = (snap.paused != m_paused) || (snap.ended != m_ended);
    bool frameChanged = snap.frame_sequence != m_frameSequence;
    bool timeChanged = newCurrentTime != m_currentTime;

    m_naturalSize = newSize;
    m_duration = newDuration;
    m_currentTime = newCurrentTime;
    m_readyState = newReadyState;
    m_paused = snap.paused;
    m_ended = snap.ended;
    m_hasVideo = snap.has_video;
    m_hasAudio = snap.has_audio;
    m_frameSequence = snap.frame_sequence;
    if (!snap.error_message.empty())
        m_errorMessage = String::fromUTF8(std::span<const char> { snap.error_message.data(), snap.error_message.size() });

    if (!notifyPlayer)
        return;

    RefPtr player = m_player.get();
    if (!player)
        return;

    if (sizeChanged)
        player->sizeChanged();
    if (durationChanged)
        player->durationChanged();
    if (readyStateChanged)
        player->readyStateChanged();
    if (timeChanged)
        player->timeChanged();
    if (playbackChanged)
        player->playbackStateChanged();
    if (frameChanged)
        player->repaint();
}

} // namespace WebCore

#endif // ENABLE(VIDEO) && PLATFORM(MONEL) && OS(LINUX)
