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

#if ENABLE(MEDIA_SOURCE) && PLATFORM(MONEL) && OS(LINUX)

#include "ContentType.h"
#include "SourceBufferPrivate.h"

namespace WebCore {

class MediaSourcePrivateMonel;

class SourceBufferPrivateMonel final : public SourceBufferPrivate {
public:
    static Ref<SourceBufferPrivateMonel> create(MediaSourcePrivateMonel&, uint32_t trackId, const ContentType&);
    ~SourceBufferPrivateMonel() final;

    constexpr MediaPlatformType platformType() const final { return MediaPlatformType::Monel; }
    void removedFromMediaSource() final;

#if !RELEASE_LOG_DISABLED
    const Logger& logger() const final { return m_logger.get(); }
    uint64_t logIdentifier() const final { return m_logIdentifier; }
    ASCIILiteral logClassName() const final { return "SourceBufferPrivateMonel"_s; }
    WTFLogChannel& logChannel() const final;
    const Logger& sourceBufferLogger() const final { return m_logger.get(); }
    uint64_t sourceBufferLogIdentifier() final { return m_logIdentifier; }
#endif

private:
    SourceBufferPrivateMonel(MediaSourcePrivateMonel&, uint32_t trackId, const ContentType&);

    Ref<MediaPromise> appendInternal(Ref<SharedBuffer>&&) final;
    void resetParserStateInternal() final;
    bool canSwitchToType(const ContentType&) final;
    void platformDidRemoveCodedFrames(const MediaTime& start, const MediaTime& end) final;

    RefPtr<MediaSourcePrivateMonel> monelMediaSource() const;

    uint32_t m_trackId { 0 };
    ContentType m_contentType;
    bool m_emittedInitSegment { false };
    bool m_hasVideoTrack { false };
    bool m_hasAudioTrack { false };
    FloatSize m_videoSize;
    PlatformTimeRanges m_reportedRanges;
#if !RELEASE_LOG_DISABLED
    const Ref<const Logger> m_logger;
    const uint64_t m_logIdentifier;
#endif
};

} // namespace WebCore

SPECIALIZE_TYPE_TRAITS_BEGIN(WebCore::SourceBufferPrivateMonel)
static bool isType(const WebCore::SourceBufferPrivate& sourceBuffer)
{
    return sourceBuffer.platformType() == WebCore::MediaPlatformType::Monel;
}
SPECIALIZE_TYPE_TRAITS_END()

#endif // ENABLE(MEDIA_SOURCE) && PLATFORM(MONEL) && OS(LINUX)
