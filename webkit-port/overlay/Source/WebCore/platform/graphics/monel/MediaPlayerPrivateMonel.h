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

#pragma once

#if ENABLE(VIDEO) && PLATFORM(MONEL) && OS(LINUX)

#include "MediaPlayerPrivate.h"
#include "MonelCxxBridge/lib.h"
#include "PlatformMediaResourceLoader.h"
#include <wtf/Lock.h>
#include <wtf/LoggerHelper.h>
#include <wtf/RunLoop.h>
#include <wtf/TZoneMalloc.h>
#include <wtf/ThreadSafeRefCounted.h>
#include <wtf/ThreadSafeWeakPtr.h>

namespace WebCore {

class MediaSourcePrivateMonel;
class NativeImage;

class MediaPlayerPrivateMonel final
    : public MediaPlayerPrivateInterface
    , public ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr<MediaPlayerPrivateMonel, WTF::DestructionThread::Main>
#if !RELEASE_LOG_DISABLED
    , public LoggerHelper
#endif
{
    WTF_MAKE_TZONE_ALLOCATED(MediaPlayerPrivateMonel);
public:
    static void registerMediaEngine(MediaEngineRegistrar);
#if ENABLE(MEDIA_SOURCE)
    static void registerMediaSourceEngine(MediaEngineRegistrar);
#endif
    static MediaPlayer::SupportsType supportsType(const MediaEngineSupportParameters&);
    static void getSupportedTypes(HashSet<String>&);

    static Ref<MediaPlayerPrivateMonel> create(MediaPlayer&, bool isMediaSource);
    ~MediaPlayerPrivateMonel() final;

    void ref() const final { ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr::ref(); }
    void deref() const final { ThreadSafeRefCountedAndCanMakeThreadSafeWeakPtr::deref(); }

    constexpr MediaPlayerType mediaPlayerType() const final
    {
        return m_isMediaSource ? MediaPlayerType::MonelMSE : MediaPlayerType::Monel;
    }

    // Thread-safe bridge operations invoked from MediaSourcePrivateMonel / SourceBufferPrivateMonel.
    monel::MediaAppendResult appendBytesForTrack(uint32_t trackId, std::span<const uint8_t>);
    void setTimestampOffsetForTrack(uint32_t trackId, double offsetSeconds);
    void removeRangeForTrack(uint32_t trackId, double startSeconds, double endSeconds);
    void abortBufferForTrack(uint32_t trackId);
    PlatformTimeRanges bufferedRangesForTrack(uint32_t trackId) const;
    void setMediaSourceDuration(const MediaTime&);
    void markEndOfStreamFromMediaSource(bool hadError);
    void unmarkEndOfStreamFromMediaSource();
    void notifyMediaSourceStateUpdated();

#if !RELEASE_LOG_DISABLED
    const Logger& logger() const final { return m_logger.get(); }
    uint64_t logIdentifier() const final { return m_logIdentifier; }
    ASCIILiteral logClassName() const final { return "MediaPlayerPrivateMonel"_s; }
    WTFLogChannel& logChannel() const final;
#endif

private:
    MediaPlayerPrivateMonel(MediaPlayer&, bool isMediaSource);

    void load(const URL&, const LoadOptions&) final;
#if ENABLE(MEDIA_SOURCE)
    void load(const URL&, const LoadOptions&, MediaSourcePrivateClient&) final;
#endif
    void cancelLoad() final;

    void play() final;
    void pause() final;

    FloatSize naturalSize() const final;
    bool hasVideo() const final;
    bool hasAudio() const final;
    void setPageIsVisible(bool) final;

    MediaTime duration() const final;
    MediaTime currentTime() const final;
    Ref<MediaTimePromise> seekToTarget(const SeekTarget&) final;
    void setRate(float) final;
    double rate() const final { return m_rate; }
    bool paused() const final { return m_paused; }
    bool ended() const final { return m_ended; }
    void setVolume(float) final;
    void setMuted(bool) final;

    MediaPlayer::NetworkState networkState() const final { return m_networkState; }
    MediaPlayer::ReadyState readyState() const final { return m_readyState; }
    MediaTime maxTimeSeekable() const final;
    const PlatformTimeRanges& buffered() const final;
    unsigned long long totalBytes() const final { return m_totalBytes; }
    bool didLoadingProgress() const final;
    bool didPassCORSAccessCheck() const final { return m_didPassCORSAccessCheck; }

    void paint(GraphicsContext&, const FloatRect&) final;
    RefPtr<NativeImage> nativeImageForCurrentTime() final;
    DestinationColorSpace colorSpace() final;
    String engineDescription() const final;
    String errorMessage() const final { return m_errorMessage; }

    void handleProgressiveResponse(bool passedCORS, unsigned long long expectedLength);
    void handleProgressiveData(const SharedBuffer&);
    void handleProgressiveFinished();
    void handleProgressiveFailed(const String& errorDescription);

    void playbackTimerFired();
    void refreshStateFromBridge(bool notifyPlayer);
    void startPlaybackTimerIfNeeded();
    void stopPlaybackTimer();

    class ProgressiveResourceClient;

    ThreadSafeWeakPtr<MediaPlayer> m_player;
    bool m_isMediaSource { false };
    mutable Lock m_bridgeLock;
    rust::Box<monel::MediaPlayerBridge> m_bridge WTF_GUARDED_BY_LOCK(m_bridgeLock);

    RefPtr<PlatformMediaResource> m_resource;
    RefPtr<ProgressiveResourceClient> m_resourceClient;
#if ENABLE(MEDIA_SOURCE)
    RefPtr<MediaSourcePrivateMonel> m_mediaSource;
#endif

    RunLoop::Timer m_playbackTimer;
    FloatSize m_naturalSize;
    MediaTime m_duration { MediaTime::invalidTime() };
    MediaTime m_currentTime { MediaTime::zeroTime() };
    mutable PlatformTimeRanges m_buffered;
    MediaPlayer::NetworkState m_networkState { MediaPlayer::NetworkState::Empty };
    MediaPlayer::ReadyState m_readyState { MediaPlayer::ReadyState::HaveNothing };
    double m_rate { 1.0 };
    bool m_paused { true };
    bool m_ended { false };
    bool m_hasVideo { false };
    bool m_hasAudio { false };
    bool m_pageVisible { true };
    bool m_didPassCORSAccessCheck { false };
    mutable bool m_didLoadingProgress { false };
    unsigned long long m_bytesReceived { 0 };
    unsigned long long m_totalBytes { 0 };
    uint64_t m_frameSequence { 0 };
    uint64_t m_cachedFrameSequence { 0 };
    RefPtr<NativeImage> m_cachedFrameImage;
    String m_errorMessage;

#if !RELEASE_LOG_DISABLED
    const Ref<const Logger> m_logger;
    const uint64_t m_logIdentifier;
#endif
};

} // namespace WebCore

SPECIALIZE_TYPE_TRAITS_BEGIN(WebCore::MediaPlayerPrivateMonel)
static bool isType(const WebCore::MediaPlayerPrivateInterface& player)
{
    return player.mediaPlayerType() == WebCore::MediaPlayerType::Monel
        || player.mediaPlayerType() == WebCore::MediaPlayerType::MonelMSE;
}
SPECIALIZE_TYPE_TRAITS_END()

#endif // ENABLE(VIDEO) && PLATFORM(MONEL) && OS(LINUX)
