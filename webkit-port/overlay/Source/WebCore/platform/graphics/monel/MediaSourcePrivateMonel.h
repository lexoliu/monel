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

#include "MediaSourcePrivate.h"
#include <atomic>
#include <wtf/LoggerHelper.h>
#include <wtf/ThreadSafeWeakPtr.h>

namespace WebCore {

class MediaPlayerPrivateMonel;
class SourceBufferPrivateMonel;

class MediaSourcePrivateMonel final
    : public MediaSourcePrivate
#if !RELEASE_LOG_DISABLED
    , public LoggerHelper
#endif
{
public:
    static Ref<MediaSourcePrivateMonel> create(MediaPlayerPrivateMonel&, MediaSourcePrivateClient&);
    ~MediaSourcePrivateMonel() final;

    constexpr MediaPlatformType platformType() const final { return MediaPlatformType::Monel; }
    RefPtr<MediaPlayerPrivateInterface> player() const final;
    void setPlayer(MediaPlayerPrivateInterface*) final;

    AddStatus addSourceBuffer(const ContentType&, const MediaSourceConfiguration&, RefPtr<SourceBufferPrivate>&) final;
    void removeSourceBuffer(SourceBufferPrivate&) final;
    void notifyActiveSourceBuffersChanged() final;
    void durationChanged(const MediaTime&) final;
    void markEndOfStream(EndOfStreamStatus) final;
    void unmarkEndOfStream() final;

    RefPtr<MediaPlayerPrivateMonel> monelPlayer() const;

#if !RELEASE_LOG_DISABLED
    const Logger& logger() const final { return m_logger.get(); }
    uint64_t logIdentifier() const final { return m_logIdentifier; }
    ASCIILiteral logClassName() const final { return "MediaSourcePrivateMonel"_s; }
    WTFLogChannel& logChannel() const final;
    uint64_t nextSourceBufferLogIdentifier() { return ++m_nextSourceBufferLogId; }
#endif

private:
    MediaSourcePrivateMonel(MediaPlayerPrivateMonel&, MediaSourcePrivateClient&);

    ThreadSafeWeakPtr<MediaPlayerPrivateMonel> m_player;
    std::atomic<uint32_t> m_nextTrackId { 1 };
#if !RELEASE_LOG_DISABLED
    const Ref<const Logger> m_logger;
    const uint64_t m_logIdentifier;
    std::atomic<uint64_t> m_nextSourceBufferLogId { 1 };
#endif
};

} // namespace WebCore

SPECIALIZE_TYPE_TRAITS_BEGIN(WebCore::MediaSourcePrivateMonel)
static bool isType(const WebCore::MediaSourcePrivate& mediaSource)
{
    return mediaSource.platformType() == WebCore::MediaPlatformType::Monel;
}
SPECIALIZE_TYPE_TRAITS_END()

#endif // ENABLE(MEDIA_SOURCE) && PLATFORM(MONEL) && OS(LINUX)
