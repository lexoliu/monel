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
#include "MediaSourcePrivateMonel.h"

#if ENABLE(MEDIA_SOURCE) && PLATFORM(MONEL) && OS(LINUX)

#include "ContentType.h"
#include "Logging.h"
#include "MediaPlayerPrivateMonel.h"
#include "MediaSourcePrivateClient.h"
#include "SourceBufferPrivateMonel.h"

namespace WebCore {

Ref<MediaSourcePrivateMonel> MediaSourcePrivateMonel::create(MediaPlayerPrivateMonel& player, MediaSourcePrivateClient& client)
{
    Ref source = adoptRef(*new MediaSourcePrivateMonel(player, client));
    client.setPrivateAndOpen(source.copyRef());
    return source;
}

MediaSourcePrivateMonel::MediaSourcePrivateMonel(MediaPlayerPrivateMonel& player, MediaSourcePrivateClient& client)
    : MediaSourcePrivate(client)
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

MediaSourcePrivateMonel::~MediaSourcePrivateMonel() = default;

RefPtr<MediaPlayerPrivateInterface> MediaSourcePrivateMonel::player() const
{
    return m_player.get();
}

RefPtr<MediaPlayerPrivateMonel> MediaSourcePrivateMonel::monelPlayer() const
{
    return m_player.get();
}

void MediaSourcePrivateMonel::setPlayer(MediaPlayerPrivateInterface* player)
{
    m_player = dynamicDowncast<MediaPlayerPrivateMonel>(player);
}

MediaSourcePrivate::AddStatus MediaSourcePrivateMonel::addSourceBuffer(const ContentType& contentType, const MediaSourceConfiguration&, RefPtr<SourceBufferPrivate>& outPrivate)
{
    MediaEngineSupportParameters parameters {
        .platformType = PlatformMediaDecodingType::MediaSource,
        .type = contentType
    };
    if (MediaPlayerPrivateMonel::supportsType(parameters) == MediaPlayer::SupportsType::IsNotSupported)
        return AddStatus::NotSupported;

    uint32_t trackId = m_nextTrackId.fetch_add(1);
    auto sourceBuffer = SourceBufferPrivateMonel::create(*this, trackId, contentType);
    {
        Locker locker { m_lock };
        m_sourceBuffers.append(sourceBuffer.copyRef());
    }
    sourceBuffer->setMediaSourceDuration(duration());
    outPrivate = WTF::move(sourceBuffer);
    return AddStatus::Ok;
}

void MediaSourcePrivateMonel::removeSourceBuffer(SourceBufferPrivate& sourceBuffer)
{
    MediaSourcePrivate::removeSourceBuffer(sourceBuffer);
}

void MediaSourcePrivateMonel::notifyActiveSourceBuffersChanged()
{
    if (RefPtr player = m_player.get())
        player->notifyMediaSourceStateUpdated();
}

void MediaSourcePrivateMonel::durationChanged(const MediaTime& duration)
{
    MediaSourcePrivate::durationChanged(duration);
    if (RefPtr player = m_player.get())
        player->setMediaSourceDuration(duration);
}

void MediaSourcePrivateMonel::markEndOfStream(EndOfStreamStatus status)
{
    MediaSourcePrivate::markEndOfStream(status);
    if (RefPtr player = m_player.get())
        player->markEndOfStreamFromMediaSource(status != EndOfStreamStatus::NoError);
}

void MediaSourcePrivateMonel::unmarkEndOfStream()
{
    MediaSourcePrivate::unmarkEndOfStream();
    if (RefPtr player = m_player.get())
        player->unmarkEndOfStreamFromMediaSource();
}

#if !RELEASE_LOG_DISABLED
WTFLogChannel& MediaSourcePrivateMonel::logChannel() const
{
    return LogMediaSource;
}
#endif

} // namespace WebCore

#endif // ENABLE(MEDIA_SOURCE) && PLATFORM(MONEL) && OS(LINUX)
