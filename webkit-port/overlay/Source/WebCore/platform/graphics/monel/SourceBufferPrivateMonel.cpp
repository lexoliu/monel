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
#include "SourceBufferPrivateMonel.h"

#if ENABLE(MEDIA_SOURCE) && PLATFORM(MONEL) && OS(LINUX)

#include "AudioTrackPrivate.h"
#include "Logging.h"
#include "MediaDescription.h"
#include "MediaPlayerPrivateMonel.h"
#include "MediaSample.h"
#include "MediaSourcePrivateMonel.h"
#include "SharedBuffer.h"
#include "VideoTrackPrivate.h"
#include <cmath>
#include <wtf/StringPrintStream.h>
#include <wtf/TZoneMallocInlines.h>

namespace WebCore {

namespace {

class MonelVideoTrackPrivate final : public VideoTrackPrivate {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelVideoTrackPrivate);
public:
    static Ref<MonelVideoTrackPrivate> create(TrackID trackId)
    {
        return adoptRef(*new MonelVideoTrackPrivate(trackId));
    }

    TrackID id() const final { return m_trackId; }
    int trackIndex() const final { return static_cast<int>(m_trackId); }
    Kind kind() const final { return Kind::Main; }

private:
    explicit MonelVideoTrackPrivate(TrackID trackId)
        : m_trackId(trackId)
    {
    }

    TrackID m_trackId;
};

class MonelAudioTrackPrivate final : public AudioTrackPrivate {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelAudioTrackPrivate);
public:
    static Ref<MonelAudioTrackPrivate> create(TrackID trackId)
    {
        return adoptRef(*new MonelAudioTrackPrivate(trackId));
    }

    TrackID id() const final { return m_trackId; }
    int trackIndex() const final { return static_cast<int>(m_trackId); }
    Kind kind() const final { return Kind::Main; }

private:
    explicit MonelAudioTrackPrivate(TrackID trackId)
        : m_trackId(trackId)
    {
    }

    TrackID m_trackId;
};

class MonelMediaDescription final : public MediaDescription {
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

class MonelMediaSample final : public MediaSample {
public:
    static Ref<MonelMediaSample> create(TrackID trackId, MediaTime pts, MediaTime duration, size_t sizeBytes, FloatSize videoSize, SampleFlags flags = IsSync)
    {
        return adoptRef(*new MonelMediaSample(trackId, pts, duration, sizeBytes, videoSize, flags));
    }

private:
    MonelMediaSample(TrackID trackId, MediaTime pts, MediaTime duration, size_t sizeBytes, FloatSize videoSize, SampleFlags flags)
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
    TrackID trackID() const final { return m_trackId; }
    size_t sizeInBytes() const final { return m_sizeBytes; }
    FloatSize presentationSize() const final { return m_videoSize; }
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
    Ref<MediaSample> createNonDisplayingCopy() const final
    {
        return MonelMediaSample::create(m_trackId, m_pts, m_duration, m_sizeBytes, m_videoSize, static_cast<SampleFlags>(m_flags | IsNonDisplaying));
    }
    Ref<MediaSample> createCopyWithAdjustedStartTime(const MediaTime& offset) const final
    {
        MediaTime clamped = std::max(MediaTime::zeroTime(), std::min(offset, m_duration));
        return MonelMediaSample::create(m_trackId, m_pts + clamped, m_duration - clamped, m_sizeBytes, m_videoSize, m_flags);
    }
    SampleFlags flags() const final { return m_flags; }
    PlatformSample platformSample() const final { return PlatformSample { static_cast<const MockSampleBox*>(nullptr) }; }
    Type type() const final { return Type::None; }
    void dump(PrintStream& out) const final
    {
        out.print("{MonelSample track=", m_trackId, " PTS=", m_pts, " DUR=", m_duration, "}");
    }

    TrackID m_trackId;
    MediaTime m_pts;
    MediaTime m_dts;
    MediaTime m_duration;
    size_t m_sizeBytes;
    FloatSize m_videoSize;
    SampleFlags m_flags;
};

} // namespace

Ref<SourceBufferPrivateMonel> SourceBufferPrivateMonel::create(MediaSourcePrivateMonel& parent, uint32_t trackId, const ContentType& contentType)
{
    return adoptRef(*new SourceBufferPrivateMonel(parent, trackId, contentType));
}

SourceBufferPrivateMonel::SourceBufferPrivateMonel(MediaSourcePrivateMonel& parent, uint32_t trackId, const ContentType& contentType)
    : SourceBufferPrivate(parent)
    , m_trackId(trackId)
    , m_contentType(contentType)
#if !RELEASE_LOG_DISABLED
    , m_logger(parent.logger())
    , m_logIdentifier(parent.nextSourceBufferLogIdentifier())
#endif
{
}

SourceBufferPrivateMonel::~SourceBufferPrivateMonel() = default;

RefPtr<MediaSourcePrivateMonel> SourceBufferPrivateMonel::monelMediaSource() const
{
    return dynamicDowncast<MediaSourcePrivateMonel>(m_mediaSource.get());
}

void SourceBufferPrivateMonel::removedFromMediaSource()
{
    if (RefPtr mediaSource = monelMediaSource()) {
        if (RefPtr player = mediaSource->monelPlayer())
            player->abortBufferForTrack(m_trackId);
    }
    SourceBufferPrivate::removedFromMediaSource();
}

Ref<MediaPromise> SourceBufferPrivateMonel::appendInternal(Ref<SharedBuffer>&& data)
{
    RefPtr mediaSource = monelMediaSource();
    RefPtr player = mediaSource ? mediaSource->monelPlayer() : nullptr;
    if (!player)
        return MediaPromise::createAndReject(PlatformMediaError::BufferRemoved);

    player->setTimestampOffsetForTrack(m_trackId, timestampOffset().toDouble());

    auto contiguous = data->makeContiguous();
    auto span = contiguous->span();
    auto result = player->appendBytesForTrack(m_trackId, span);
    if (!result.ok) {
        if (result.quota_exceeded)
            return MediaPromise::createAndReject(PlatformMediaError::MemoryError);
        return MediaPromise::createAndReject(PlatformMediaError::ParsingError);
    }

    if (result.width && result.height)
        m_videoSize = FloatSize(static_cast<float>(result.width), static_cast<float>(result.height));

    if (result.initialized && !m_emittedInitSegment) {
        m_emittedInitSegment = true;
        m_hasVideoTrack = result.has_video;
        m_hasAudioTrack = result.has_audio;
        if (!m_hasVideoTrack && !m_hasAudioTrack) {
            if (m_contentType.containerType().startsWithIgnoringASCIICase("audio/"_s))
                m_hasAudioTrack = true;
            else
                m_hasVideoTrack = true;
        }

        InitializationSegment segment;
        segment.duration = (std::isfinite(result.duration_s) && result.duration_s > 0.0)
            ? MediaTime::createWithDouble(result.duration_s)
            : MediaTime::positiveInfiniteTime();

        String codec = m_contentType.parameter(ContentType::codecsParameter());
        if (codec.isEmpty())
            codec = m_contentType.containerType();

        TrackID baseTrackId = static_cast<TrackID>(m_trackId) * 2;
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

    if (m_emittedInitSegment) {
        auto currentBuffered = player->bufferedRangesForTrack(m_trackId);
        // Report any range present in currentBuffered that extends past m_reportedRanges.
        TrackID baseTrackId = static_cast<TrackID>(m_trackId) * 2;
        for (unsigned i = 0; i < currentBuffered.length(); ++i) {
            MediaTime rangeStart = currentBuffered.start(i);
            MediaTime rangeEnd = currentBuffered.end(i);
            if (rangeEnd <= rangeStart)
                continue;
            if (m_reportedRanges.contain(rangeStart) && m_reportedRanges.contain(rangeEnd))
                continue;
            MediaTime dur = rangeEnd - rangeStart;
            size_t sampleSize = std::max<size_t>(1, span.size() / std::max<unsigned>(1, currentBuffered.length()));
            if (m_hasVideoTrack)
                didReceiveSample(MonelMediaSample::create(baseTrackId, rangeStart, dur, sampleSize, m_videoSize));
            if (m_hasAudioTrack)
                didReceiveSample(MonelMediaSample::create(baseTrackId + 1, rangeStart, dur, sampleSize, { }));
        }
        m_reportedRanges = WTF::move(currentBuffered);
    }

    player->notifyMediaSourceStateUpdated();
    return MediaPromise::createAndResolve();
}

void SourceBufferPrivateMonel::resetParserStateInternal()
{
    if (RefPtr mediaSource = monelMediaSource()) {
        if (RefPtr player = mediaSource->monelPlayer())
            player->abortBufferForTrack(m_trackId);
    }
}

bool SourceBufferPrivateMonel::canSwitchToType(const ContentType& contentType)
{
    MediaEngineSupportParameters parameters {
        .platformType = PlatformMediaDecodingType::MediaSource,
        .type = contentType
    };
    return MediaPlayerPrivateMonel::supportsType(parameters) != MediaPlayer::SupportsType::IsNotSupported;
}

void SourceBufferPrivateMonel::platformDidRemoveCodedFrames(const MediaTime& start, const MediaTime& end)
{
    if (RefPtr mediaSource = monelMediaSource()) {
        if (RefPtr player = mediaSource->monelPlayer()) {
            player->removeRangeForTrack(m_trackId, start.toDouble(), end.toDouble());
            m_reportedRanges = player->bufferedRangesForTrack(m_trackId);
            player->notifyMediaSourceStateUpdated();
        }
    }
}

#if !RELEASE_LOG_DISABLED
WTFLogChannel& SourceBufferPrivateMonel::logChannel() const
{
    return LogMediaSource;
}
#endif

} // namespace WebCore

#endif // ENABLE(MEDIA_SOURCE) && PLATFORM(MONEL) && OS(LINUX)
