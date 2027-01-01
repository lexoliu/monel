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
#include "MonelNetworkProxy.h"

#include "MonelCookieJar.h"

#include <WebCore/BlobData.h>
#include <WebCore/BlobDataFileReference.h>
#include <WebCore/CachedResource.h>
#include <WebCore/Color.h>
#include <WebCore/DataURLDecoder.h>
#if ENABLE(WEB_AUDIO)
#include <WebCore/AudioDestination.h>
#endif
#include <WebCore/DocumentPage.h>
#include <WebCore/FormData.h>
#include <WebCore/FrameInlines.h>
#include <WebCore/FrameLoader.h>
#include <WebCore/HTTPHeaderMap.h>
#include <WebCore/HTTPParsers.h>
#include <WebCore/LocalFrame.h>
#include <WebCore/NetworkLoadMetrics.h>
#include <WebCore/Page.h>
#include <WebCore/PasteboardItemInfo.h>
#include <WebCore/PolicyContainer.h>
#include <WebCore/ResourceError.h>
#include <WebCore/ResourceRequest.h>
#include <WebCore/ResourceResponse.h>
#include <WebCore/SharedBuffer.h>
#include <WebCore/SubresourceLoader.h>
#include <chrono>
#include <wtf/MainThread.h>
#include <wtf/RunLoop.h>
#include <wtf/TZoneMallocInlines.h>

namespace Monel {

class MonelPasteboardStrategy final : public WebCore::PasteboardStrategy {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelPasteboardStrategy);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(MonelPasteboardStrategy);
public:
    MonelPasteboardStrategy() = default;
    ~MonelPasteboardStrategy() final = default;

#if PLATFORM(COCOA)
    void getTypes(Vector<String>&, const String&, const WebCore::PasteboardContext*) final { }
    RefPtr<WebCore::SharedBuffer> bufferForType(const String&, const String&, const WebCore::PasteboardContext*) final { return nullptr; }
    void getPathnamesForType(Vector<String>&, const String&, const String&, const WebCore::PasteboardContext*) final { }
    String stringForType(const String&, const String&, const WebCore::PasteboardContext*) final { return emptyString(); }
    Vector<String> allStringsForType(const String&, const String&, const WebCore::PasteboardContext*) final { return {}; }
    int64_t changeCount(const String&, const WebCore::PasteboardContext*) final { return 0; }
    WebCore::Color color(const String&, const WebCore::PasteboardContext*) final { return {}; }
    WTF::URL url(const String&, const WebCore::PasteboardContext*) final { return {}; }
    int getNumberOfFiles(const String&, const WebCore::PasteboardContext*) final { return 0; }

    int64_t addTypes(const Vector<String>&, const String&, const WebCore::PasteboardContext*) final { return 0; }
    int64_t setTypes(const Vector<String>&, const String&, const WebCore::PasteboardContext*) final { return 0; }
    int64_t setTypesForImageCopy(const Vector<String>& types, WebCore::SharedBuffer* data, const String& type, const String& name, const WebCore::PasteboardContext* context) final
    {
        auto count = setTypes(types, name, context);
        if (!data || type.isEmpty())
            return count;
        return setBufferForType(data, type, name, context);
    }
    int64_t setBufferForType(WebCore::SharedBuffer*, const String&, const String&, const WebCore::PasteboardContext*) final { return 0; }
    int64_t setURL(const WebCore::PasteboardURL&, const String&, const WebCore::PasteboardContext*) final { return 0; }
    int64_t setColor(const WebCore::Color&, const String&, const WebCore::PasteboardContext*) final { return 0; }
    int64_t setStringForType(const String&, const String&, const String&, const WebCore::PasteboardContext*) final { return 0; }
    int64_t writeWebArchive(WebCore::LegacyWebArchive&, const String&) final { return 0; }

    bool containsURLStringSuitableForLoading(const String&, const WebCore::PasteboardContext*) final { return false; }
    String urlStringSuitableForLoading(const String&, String&, const WebCore::PasteboardContext*) final { return emptyString(); }
#endif

    String readStringFromPasteboard(size_t, const String&, const String&, const WebCore::PasteboardContext*) final { return emptyString(); }
    RefPtr<WebCore::SharedBuffer> readBufferFromPasteboard(std::optional<size_t>, const String&, const String&, const WebCore::PasteboardContext*) final { return nullptr; }
    WTF::URL readURLFromPasteboard(size_t, const String&, String&, const WebCore::PasteboardContext*) final { return {}; }
    std::optional<WebCore::PasteboardItemInfo> informationForItemAtIndex(size_t, const String&, int64_t, const WebCore::PasteboardContext*) final { return std::nullopt; }
    std::optional<Vector<WebCore::PasteboardItemInfo>> allPasteboardItemInfo(const String&, int64_t, const WebCore::PasteboardContext*) final { return std::nullopt; }
    int getPasteboardItemsCount(const String&, const WebCore::PasteboardContext*) final { return 0; }
    Vector<String> typesSafeForDOMToReadAndWrite(const String&, const String&, const WebCore::PasteboardContext*) final { return {}; }
    int64_t writeCustomData(const Vector<WebCore::PasteboardCustomData>&, const String&, const WebCore::PasteboardContext*) final { return 0; }
    bool containsStringSafeForDOMToReadForType(const String&, const String&, const WebCore::PasteboardContext*) final { return false; }
};

#if ENABLE(WEB_AUDIO)
class MonelNullAudioDestination final
    : public WebCore::AudioDestination
    , public ThreadSafeRefCounted<MonelNullAudioDestination> {
public:
    static Ref<MonelNullAudioDestination> create(const CreationOptions& options)
    {
        return adoptRef(*new MonelNullAudioDestination(options));
    }

    void ref() const final { ThreadSafeRefCounted::ref(); }
    void deref() const final { ThreadSafeRefCounted::deref(); }

    void start(Function<void(Function<void()>&&)>&&, CompletionHandler<void(bool)>&& completionHandler) final
    {
        m_isPlaying = true;
        completionHandler(true);
    }

    void stop(CompletionHandler<void(bool)>&& completionHandler) final
    {
        m_isPlaying = false;
        completionHandler(true);
    }

    bool isPlaying() final { return m_isPlaying; }
    unsigned framesPerBuffer() const final { return 128; }

private:
    explicit MonelNullAudioDestination(const CreationOptions& options)
        : AudioDestination(options)
    {
    }

    bool m_isPlaying { false };
};
#endif

class MonelMediaStrategy final : public WebCore::MediaStrategy {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelMediaStrategy);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(MonelMediaStrategy);
public:
    MonelMediaStrategy() = default;
    ~MonelMediaStrategy() final = default;

#if ENABLE(WEB_AUDIO)
    Ref<WebCore::AudioDestination> createAudioDestination(const WebCore::AudioDestinationCreationOptions& options) final
    {
        // Never invoke platform AudioDestinationMac/AudioHAL inside the heel sandbox.
        return MonelNullAudioDestination::create(options);
    }
#endif
    bool enableWebMMediaPlayer() const final { return false; }
};

class MonelBlobRegistry final : public WebCore::BlobRegistry {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelBlobRegistry);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(MonelBlobRegistry);
public:
    MonelBlobRegistry() = default;
    ~MonelBlobRegistry() final = default;

    void registerInternalFileBlobURL(const WTF::URL& url, Ref<WebCore::BlobDataFileReference>&& ref, const String&, const String& contentType) final
    {
        m_impl.registerInternalFileBlobURL(url, WTF::move(ref), contentType);
    }

    void registerInternalBlobURL(const WTF::URL& url, Vector<WebCore::BlobPart>&& parts, const String& contentType) final
    {
        m_impl.registerInternalBlobURL(url, WTF::move(parts), contentType);
    }

    void registerBlobURL(const WTF::URL& url, const WTF::URL& srcURL, const WebCore::PolicyContainer& policyContainer, const std::optional<WebCore::SecurityOriginData>& topOrigin) final
    {
        m_impl.registerBlobURL(url, srcURL, policyContainer, topOrigin);
    }

    void registerInternalBlobURLOptionallyFileBacked(const WTF::URL& url, const WTF::URL& srcURL, RefPtr<WebCore::BlobDataFileReference>&& ref, const String& contentType) final
    {
        m_impl.registerInternalBlobURLOptionallyFileBacked(url, srcURL, WTF::move(ref), contentType, {});
    }

    void registerInternalBlobURLForSlice(const WTF::URL& url, const WTF::URL& srcURL, long long start, long long end, const String& contentType) final
    {
        m_impl.registerInternalBlobURLForSlice(url, srcURL, start, end, contentType);
    }

    void unregisterBlobURL(const WTF::URL& url, const std::optional<WebCore::SecurityOriginData>& topOrigin) final
    {
        m_impl.unregisterBlobURL(url, topOrigin);
    }

    void registerBlobURLHandle(const WTF::URL& url, const std::optional<WebCore::SecurityOriginData>& topOrigin) final
    {
        m_impl.registerBlobURLHandle(url, topOrigin);
    }

    void unregisterBlobURLHandle(const WTF::URL& url, const std::optional<WebCore::SecurityOriginData>& topOrigin) final
    {
        m_impl.unregisterBlobURLHandle(url, topOrigin);
    }

    String blobType(const WTF::URL& url) final
    {
        return m_impl.blobType(url);
    }

    unsigned long long blobSize(const WTF::URL& url) final
    {
        return m_impl.blobSize(url);
    }

    void writeBlobsToTemporaryFilesForIndexedDB(const Vector<String>& urls, CompletionHandler<void(Vector<String>&&)>&& handler) final
    {
        m_impl.writeBlobsToTemporaryFilesForIndexedDB(urls, WTF::move(handler));
    }

    WebCore::BlobRegistryImpl* blobRegistryImpl() final
    {
        return &m_impl;
    }

private:
    WebCore::BlobRegistryImpl m_impl;
};

MonelLoaderStrategy::MonelLoaderStrategy(Ipc::IpcWriter& writer, PageIdLookup pageIdLookup)
    : m_writer(writer)
    , m_pageIdLookup(std::move(pageIdLookup))
{
}

MonelLoaderStrategy::~MonelLoaderStrategy()
{
    cancelAllSyncFetches();
}

void MonelLoaderStrategy::loadResource(
    WebCore::LocalFrame& frame,
    WebCore::CachedResource& resource,
    WebCore::ResourceRequest&& request,
    const WebCore::ResourceLoaderOptions& options,
    CompletionHandler<void(RefPtr<WebCore::SubresourceLoader>&&)>&& completionHandler)
{
    uint64_t pageId = m_pageIdLookup ? m_pageIdLookup(frame.page()) : 0;
    WebCore::SubresourceLoader::create(
        frame,
        resource,
        WTF::move(request),
        options,
        [this, pageId, completionHandler = WTF::move(completionHandler)](RefPtr<WebCore::SubresourceLoader>&& loader) mutable {
            if (loader)
                scheduleLoad(*loader, pageId);
            completionHandler(WTF::move(loader));
        });
}

void MonelLoaderStrategy::scheduleLoad(WebCore::ResourceLoader& loader, uint64_t pageId)
{
    const auto& req = loader.request();
    const auto& url = req.url();

    if (url.protocolIsData()) {
        deliverDataUrl(Ref { loader });
        return;
    }

    if (url.protocolIsBlob()) {
        deliverBlobUrl(Ref { loader });
        return;
    }

    if (url.protocolIs("about"_s)) {
        deliverAboutBlank(Ref { loader });
        return;
    }

    const uint64_t requestId = m_nextRequestId.fetch_add(1, std::memory_order_relaxed);
    std::string method = req.httpMethod().isEmpty() ? "GET" : makeUTF8CString(req.httpMethod()).toStdString();
    auto urlStr = makeUTF8CString(url.string()).toStdString();

    auto failAsync = [&](ASCIILiteral reason) {
        WTF::RunLoop::mainSingleton().dispatch([loader = Ref { loader }, url = WTF::URL { url }, reason]() mutable {
            if (!loader->reachedTerminalState())
                loader->didFail(WebCore::ResourceError("MonelNetwork"_s, -1, url, reason));
        });
    };

    if (urlStr.empty() || urlStr.size() > Ipc::kMaxUrlBytes) {
        failAsync("URL exceeds IPC limit"_s);
        return;
    }
    if (method.empty() || method.size() > Ipc::kMaxMethodBytes) {
        failAsync("HTTP method exceeds IPC limit"_s);
        return;
    }

    std::vector<std::pair<std::string, std::string>> headers;
    bool hasCookieHeader = false;
    auto tryPushHeader = [&](std::string&& name, std::string&& value) {
        if (headers.size() >= Ipc::kMaxHeaders)
            return;
        if (name.empty() || name.size() > Ipc::kMaxHeaderNameBytes || value.size() > Ipc::kMaxHeaderValueBytes)
            return;
        headers.emplace_back(std::move(name), std::move(value));
    };
    for (const auto& header : req.httpHeaderFields()) {
        if (equalLettersIgnoringASCIICase(header.key, "cookie"_s))
            hasCookieHeader = true;
        tryPushHeader(makeUTF8CString(header.key).toStdString(), makeUTF8CString(header.value).toStdString());
    }
    if (m_cookieJar && !hasCookieHeader && req.allowCookies() && url.protocolIsInHTTPFamily()) {
        auto includeSecure = url.protocolIs("https"_s) ? WebCore::IncludeSecureCookies::Yes : WebCore::IncludeSecureCookies::No;
        auto [cookieHeader, _] = m_cookieJar->cookieRequestHeaderFieldValue(
            req.firstPartyForCookies(),
            WebCore::SameSiteInfo {},
            url,
            includeSecure);
        if (!cookieHeader.isEmpty()) {
            tryPushHeader("Cookie", makeUTF8CString(cookieHeader).toStdString());
        }
    }

    std::vector<uint8_t> body;
    if (auto* formData = req.httpBody()) {
        auto flattened = formData->flatten();
        body.assign(flattened.begin(), flattened.end());
    }

    m_loaderToId.emplace(&loader, requestId);
    m_inFlightById.emplace(requestId, InFlightRequest {
        requestId,
        pageId,
        Ref { loader },
        false,
        false,
        false,
        std::nullopt,
        {}
    });

    if (!m_writer.sendFetchRequest(requestId, pageId, method, urlStr, headers, body)) {
        m_loaderToId.erase(&loader);
        m_inFlightById.erase(requestId);
        failAsync("Fetch request exceeds IPC limit"_s);
    }
}

void MonelLoaderStrategy::deliverDataUrl(Ref<WebCore::ResourceLoader>&& loader)
{
    WTF::RunLoop::mainSingleton().dispatch([loader = WTF::move(loader)]() mutable {
        if (loader->reachedTerminalState())
            return;
        auto url = loader->url();
        auto decoded = WebCore::DataURLDecoder::decode(url);
        if (!decoded) {
            loader->didFail(WebCore::ResourceError("MonelNetwork"_s, -1, url, "Failed to decode data URL"_s));
            return;
        }
        String mime = decoded->mimeType.isEmpty() ? "text/plain"_s : decoded->mimeType;
        String charset = decoded->charset;
        auto dataSize = static_cast<long long>(decoded->data.size());
        WebCore::ResourceResponse response(WTF::move(url), WTF::move(mime), dataSize, WTF::move(charset));
        response.setHTTPStatusCode(200);
        auto payload = WTF::move(decoded->data);
        loader->didReceiveResponse(WTF::move(response), [loader = Ref { loader }, payload = WTF::move(payload)]() mutable {
            if (loader->reachedTerminalState())
                return;
            if (!payload.isEmpty()) {
                auto buffer = WebCore::SharedBuffer::create(WTF::move(payload));
                loader->didReceiveBuffer(buffer, static_cast<long long>(buffer->size()), WebCore::DataPayloadBytes);
            }
            if (!loader->reachedTerminalState())
                loader->didFinishLoading(WebCore::NetworkLoadMetrics {});
        });
    });
}

void MonelLoaderStrategy::deliverBlobUrl(Ref<WebCore::ResourceLoader>&& loader)
{
    WTF::RunLoop::mainSingleton().dispatch([loader = WTF::move(loader)]() mutable {
        if (loader->reachedTerminalState())
            return;
        auto url = loader->url();
        auto* strategies = WebCore::platformStrategies();
        auto* impl = strategies ? strategies->blobRegistry()->blobRegistryImpl() : nullptr;
        auto* blobData = impl ? impl->blobDataFromURL(url) : nullptr;
        if (!blobData) {
            loader->didFail(WebCore::ResourceError("MonelNetwork"_s, -1, url, "Blob URL not found"_s));
            return;
        }
        Vector<uint8_t> bytes;
        for (const auto& item : blobData->items()) {
            item.switchOn(
                [&](const WebCore::DataSegment& segment) {
                    auto span = segment.span();
                    size_t offset = item.offset() > 0 ? static_cast<size_t>(item.offset()) : 0;
                    if (offset >= span.size())
                        return;
                    size_t avail = span.size() - offset;
                    size_t len = item.length() == WebCore::BlobDataItem::toEndOfFile
                        ? avail
                        : std::min(avail, static_cast<size_t>(std::max<long long>(0, item.length())));
                    bytes.append(span.subspan(offset, len));
                },
                [&](const WebCore::BlobDataFileReference&) { }
            );
        }
        String mime = blobData->contentType().isEmpty() ? "application/octet-stream"_s : blobData->contentType();
        auto dataSize = static_cast<long long>(bytes.size());
        WebCore::ResourceResponse response(WTF::move(url), WTF::move(mime), dataSize, String());
        response.setHTTPStatusCode(200);
        loader->didReceiveResponse(WTF::move(response), [loader = Ref { loader }, payload = WTF::move(bytes)]() mutable {
            if (loader->reachedTerminalState())
                return;
            if (!payload.isEmpty()) {
                auto buffer = WebCore::SharedBuffer::create(WTF::move(payload));
                loader->didReceiveBuffer(buffer, static_cast<long long>(buffer->size()), WebCore::DataPayloadBytes);
            }
            if (!loader->reachedTerminalState())
                loader->didFinishLoading(WebCore::NetworkLoadMetrics {});
        });
    });
}

void MonelLoaderStrategy::deliverAboutBlank(Ref<WebCore::ResourceLoader>&& loader)
{
    WTF::RunLoop::mainSingleton().dispatch([loader = WTF::move(loader)]() mutable {
        if (loader->reachedTerminalState())
            return;
        auto url = loader->url();
        WebCore::ResourceResponse response(WTF::move(url), "text/html"_s, 0, "UTF-8"_s);
        response.setHTTPStatusCode(200);
        loader->didReceiveResponse(WTF::move(response), [loader = Ref { loader }]() mutable {
            if (!loader->reachedTerminalState())
                loader->didFinishLoading(WebCore::NetworkLoadMetrics {});
        });
    });
}

void MonelLoaderStrategy::handleFetchResponseHead(const Ipc::MsgFetchResponseHead& msg)
{
    auto it = m_inFlightById.find(msg.requestId);
    if (it == m_inFlightById.end())
        return;

    auto& req = it->second;
    if (req.receivedHead)
        return;
    req.receivedHead = true;

    WTF::URL originalUrl = req.loader->url();
    WTF::URL finalUrl(String::fromUTF8(msg.finalUrl).releaseImpl());
    if (!finalUrl.isValid())
        finalUrl = originalUrl;
    if (finalUrl.fragmentIdentifier().isNull() && !originalUrl.fragmentIdentifier().isNull())
        finalUrl.setFragmentIdentifier(originalUrl.fragmentIdentifier());

    const bool wasRedirected = originalUrl.isValid()
        && !equalIgnoringFragmentIdentifier(finalUrl, originalUrl);

    String rawContentType;
    for (const auto& [name, value] : msg.headers) {
        if (equalLettersIgnoringASCIICase(String::fromUTF8(name), "content-type"_s)) {
            rawContentType = String::fromUTF8(value);
            break;
        }
    }

    String mimeType = !msg.mimeType.empty()
        ? String::fromUTF8(msg.mimeType)
        : WebCore::extractMIMETypeFromMediaType(rawContentType);
    if (mimeType.isEmpty())
        mimeType = "application/octet-stream"_s;

    String charset = WebCore::extractCharsetFromMediaType(rawContentType).toString();
    if (charset.isEmpty() && equalLettersIgnoringASCIICase(mimeType, "text/html"_s))
        charset = "UTF-8"_s;

    WebCore::ResourceResponse response(WTF::URL { finalUrl }, WTF::move(mimeType), -1, WTF::move(charset));
    response.setHTTPStatusCode(msg.status);
    response.setSource(WebCore::ResourceResponse::Source::Network);
    for (const auto& [name, value] : msg.headers) {
        String key = String::fromUTF8(name);
        if (m_cookieJar && equalLettersIgnoringASCIICase(key, "set-cookie"_s))
            m_cookieJar->setCookieFromHttp(finalUrl, value);
        response.addHTTPHeaderField(WTF::move(key), String::fromUTF8(value));
    }

    Ref loader = req.loader;
    uint64_t requestId = msg.requestId;

    auto deliverResponse = [this, requestId, loader](WebCore::ResourceResponse&& finalResponse) mutable {
        if (m_inFlightById.find(requestId) == m_inFlightById.end() || loader->reachedTerminalState())
            return;
        loader->didReceiveResponse(WTF::move(finalResponse), [this, requestId]() {
            auto found = m_inFlightById.find(requestId);
            if (found == m_inFlightById.end())
                return;
            found->second.policyComplete = true;
            drainPendingEvents(requestId);
        });
    };

    if (wasRedirected) {
        WebCore::ResourceResponse redirectResponse(WTF::URL { originalUrl }, "text/html"_s, 0, String());
        redirectResponse.setHTTPStatusCode(302);
        redirectResponse.addHTTPHeaderField("Location"_s, finalUrl.string());
        for (const auto& [name, value] : msg.headers) {
            String key = String::fromUTF8(name);
            if (key.startsWithIgnoringASCIICase("access-control-"_s))
                redirectResponse.addHTTPHeaderField(key, String::fromUTF8(value));
        }
        redirectResponse.setSource(WebCore::ResourceResponse::Source::Network);

        WebCore::ResourceRequest redirectRequest = loader->request();
        redirectRequest.setURL(WTF::URL { finalUrl });
        if (equalLettersIgnoringASCIICase(redirectRequest.httpMethod(), "POST"_s)) {
            redirectRequest.setHTTPMethod("GET"_s);
            redirectRequest.setHTTPBody(nullptr);
            redirectRequest.clearHTTPContentType();
        }
        loader->willSendRequest(
            WTF::move(redirectRequest),
            redirectResponse,
            [deliverResponse = WTF::move(deliverResponse), response = WTF::move(response)](WebCore::ResourceRequest&& updatedRequest) mutable {
                if (updatedRequest.isNull())
                    return;
                deliverResponse(WTF::move(response));
            });
        return;
    }

    deliverResponse(WTF::move(response));
}

namespace {

// The decoder owns a std::vector. Keep that allocation alive for as long
// as WebCore retains the segment, including across subsequent IPC reads.
class ResponseDataSegment final : public WebCore::DataSegment {
public:
    explicit ResponseDataSegment(std::vector<uint8_t>&& data)
        : m_data(std::move(data))
    {
    }

    std::span<const uint8_t> span() const LIFETIME_BOUND final { return m_data; }

private:
    const std::vector<uint8_t> m_data;
};

void deliverResponseChunk(WebCore::ResourceLoader& loader, std::vector<uint8_t>&& data)
{
    if (data.empty())
        return;
    auto buffer = WebCore::SharedBuffer::create(adoptRef(*new ResponseDataSegment(std::move(data))));
    loader.didReceiveBuffer(buffer, static_cast<long long>(buffer->size()), WebCore::DataPayloadBytes);
}

} // namespace

void MonelLoaderStrategy::handleFetchResponseChunk(Ipc::MsgFetchResponseChunk&& msg)
{
    auto it = m_inFlightById.find(msg.requestId);
    if (it == m_inFlightById.end())
        return;
    auto& req = it->second;
    if (!req.policyComplete) {
        req.pendingChunks.push_back(std::move(msg.data));
        return;
    }
    Ref loader = req.loader;
    if (!loader->reachedTerminalState())
        deliverResponseChunk(loader.get(), std::move(msg.data));
}

void MonelLoaderStrategy::handleFetchResponseComplete(const Ipc::MsgFetchResponseComplete& msg)
{
    auto it = m_inFlightById.find(msg.requestId);
    if (it == m_inFlightById.end())
        return;
    it->second.completed = true;
    if (it->second.policyComplete)
        drainPendingEvents(msg.requestId);
}

void MonelLoaderStrategy::handleFetchResponseFailed(const Ipc::MsgFetchResponseFailed& msg)
{
    auto it = m_inFlightById.find(msg.requestId);
    if (it == m_inFlightById.end())
        return;
    it->second.failedError = msg.error;
    if (!it->second.receivedHead || it->second.policyComplete)
        drainPendingEvents(msg.requestId);
}

void MonelLoaderStrategy::drainPendingEvents(uint64_t requestId)
{
    auto it = m_inFlightById.find(requestId);
    if (it == m_inFlightById.end())
        return;

    Ref loader = it->second.loader;
    auto chunks = std::move(it->second.pendingChunks);
    it->second.pendingChunks.clear();
    bool completed = it->second.completed;
    auto failedError = it->second.failedError;

    for (auto& chunk : chunks) {
        if (loader->reachedTerminalState())
            break;
        deliverResponseChunk(loader.get(), std::move(chunk));
    }

    if (failedError) {
        m_loaderToId.erase(loader.ptr());
        m_inFlightById.erase(requestId);
        if (!loader->reachedTerminalState())
            loader->didFail(WebCore::ResourceError("MonelNetwork"_s, -1, loader->url(), String::fromUTF8(*failedError)));
        return;
    }

    if (completed) {
        m_loaderToId.erase(loader.ptr());
        m_inFlightById.erase(requestId);
        if (!loader->reachedTerminalState())
            loader->didFinishLoading(WebCore::NetworkLoadMetrics {});
    }
}

void MonelLoaderStrategy::cancelAllForPage(uint64_t pageId)
{
    std::vector<uint64_t> toCancel;
    for (const auto& [id, req] : m_inFlightById) {
        if (req.pageId == pageId)
            toCancel.push_back(id);
    }
    for (uint64_t id : toCancel) {
        auto it = m_inFlightById.find(id);
        if (it == m_inFlightById.end())
            continue;
        m_loaderToId.erase(it->second.loader.ptr());
        m_inFlightById.erase(it);
        m_writer.sendFetchCancel(id);
    }
}

bool MonelLoaderStrategy::tryHandleSyncFetch(const Ipc::HostMessage& message)
{
    uint64_t requestId = 0;
    if (const auto* head = std::get_if<Ipc::MsgFetchResponseHead>(&message))
        requestId = head->requestId;
    else if (const auto* chunk = std::get_if<Ipc::MsgFetchResponseChunk>(&message))
        requestId = chunk->requestId;
    else if (const auto* complete = std::get_if<Ipc::MsgFetchResponseComplete>(&message))
        requestId = complete->requestId;
    else if (const auto* failed = std::get_if<Ipc::MsgFetchResponseFailed>(&message))
        requestId = failed->requestId;
    else
        return false;

    std::shared_ptr<SyncFetchWaiter> waiter;
    {
        std::lock_guard<std::mutex> lock(m_syncMutex);
        auto it = m_syncWaiters.find(requestId);
        if (it == m_syncWaiters.end())
            return false;
        waiter = it->second;
    }

    if (const auto* head = std::get_if<Ipc::MsgFetchResponseHead>(&message)) {
        std::lock_guard<std::mutex> wlock(waiter->mutex);
        if (!waiter->receivedHead) {
            waiter->receivedHead = true;
            waiter->status = head->status;
            waiter->finalUrl = head->finalUrl;
            waiter->headers = head->headers;
            waiter->mimeType = head->mimeType;
        }
        return true;
    }
    if (const auto* chunk = std::get_if<Ipc::MsgFetchResponseChunk>(&message)) {
        std::lock_guard<std::mutex> wlock(waiter->mutex);
        if (!chunk->data.empty())
            waiter->body.insert(waiter->body.end(), chunk->data.begin(), chunk->data.end());
        return true;
    }
    if (std::holds_alternative<Ipc::MsgFetchResponseComplete>(message)) {
        {
            std::lock_guard<std::mutex> lock(m_syncMutex);
            m_syncWaiters.erase(requestId);
        }
        {
            std::lock_guard<std::mutex> wlock(waiter->mutex);
            waiter->done = true;
        }
        waiter->cv.notify_all();
        return true;
    }
    if (const auto* failed = std::get_if<Ipc::MsgFetchResponseFailed>(&message)) {
        {
            std::lock_guard<std::mutex> lock(m_syncMutex);
            m_syncWaiters.erase(requestId);
        }
        {
            std::lock_guard<std::mutex> wlock(waiter->mutex);
            waiter->error = failed->error;
            waiter->done = true;
        }
        waiter->cv.notify_all();
        return true;
    }
    return false;
}

void MonelLoaderStrategy::cancelAllSyncFetches()
{
    std::vector<std::shared_ptr<SyncFetchWaiter>> waiters;
    {
        std::lock_guard<std::mutex> lock(m_syncMutex);
        m_syncShutdown = true;
        waiters.reserve(m_syncWaiters.size());
        for (auto& [_, waiter] : m_syncWaiters)
            waiters.push_back(std::move(waiter));
        m_syncWaiters.clear();
    }
    for (auto& waiter : waiters) {
        {
            std::lock_guard<std::mutex> wlock(waiter->mutex);
            if (!waiter->done) {
                waiter->error = "IPC connection closed during synchronous fetch";
                waiter->done = true;
            }
        }
        waiter->cv.notify_all();
    }
}

void MonelLoaderStrategy::loadResourceSynchronously(
    WebCore::FrameLoader& frameLoader,
    WebCore::ResourceLoaderIdentifier,
    const WebCore::ResourceRequest& request,
    WebCore::ClientCredentialPolicy,
    const WebCore::FetchOptions&,
    const WebCore::HTTPHeaderMap& extraHeaders,
    WebCore::ResourceError& error,
    WebCore::ResourceResponse& response,
    Vector<uint8_t>& data)
{
    const auto& url = request.url();

    if (url.protocolIsData()) {
        if (auto decoded = WebCore::DataURLDecoder::decode(url)) {
            String mime = decoded->mimeType.isEmpty() ? "text/plain"_s : decoded->mimeType;
            response = WebCore::ResourceResponse(WTF::URL(url), WTF::move(mime), static_cast<long long>(decoded->data.size()), WTF::move(decoded->charset));
            response.setHTTPStatusCode(200);
            response.setSource(WebCore::ResourceResponse::Source::Network);
            data = WTF::move(decoded->data);
            return;
        }
        error = WebCore::ResourceError("MonelNetwork"_s, -1, url, "Failed to decode data URL"_s);
        return;
    }

    if (url.protocolIsBlob()) {
        auto* strategies = WebCore::platformStrategies();
        auto* impl = strategies ? strategies->blobRegistry()->blobRegistryImpl() : nullptr;
        auto* blobData = impl ? impl->blobDataFromURL(url) : nullptr;
        if (!blobData) {
            error = WebCore::ResourceError("MonelNetwork"_s, -1, url, "Blob URL not found"_s);
            return;
        }
        Vector<uint8_t> bytes;
        for (const auto& item : blobData->items()) {
            item.switchOn(
                [&](const WebCore::DataSegment& segment) {
                    auto span = segment.span();
                    size_t offset = item.offset() > 0 ? static_cast<size_t>(item.offset()) : 0;
                    if (offset >= span.size())
                        return;
                    size_t avail = span.size() - offset;
                    size_t len = item.length() == WebCore::BlobDataItem::toEndOfFile
                        ? avail
                        : std::min(avail, static_cast<size_t>(std::max<long long>(0, item.length())));
                    bytes.append(span.subspan(offset, len));
                },
                [&](const WebCore::BlobDataFileReference&) { }
            );
        }
        String mime = blobData->contentType().isEmpty() ? "application/octet-stream"_s : blobData->contentType();
        response = WebCore::ResourceResponse(WTF::URL(url), WTF::move(mime), static_cast<long long>(bytes.size()), String());
        response.setHTTPStatusCode(200);
        response.setSource(WebCore::ResourceResponse::Source::Network);
        data = WTF::move(bytes);
        return;
    }

    if (url.protocolIs("about"_s)) {
        response = WebCore::ResourceResponse(WTF::URL(url), "text/html"_s, 0, "UTF-8"_s);
        response.setHTTPStatusCode(200);
        return;
    }

    if (url.protocolIsInHTTPFamily()) {
        uint64_t pageId = m_pageIdLookup ? m_pageIdLookup(frameLoader.frame().page()) : 0;
        if (pageId == 0) {
            error = WebCore::ResourceError("MonelNetwork"_s, -2, url, "Synchronous fetch has no active host page_id"_s);
            return;
        }

        const uint64_t requestId = m_nextRequestId.fetch_add(1, std::memory_order_relaxed);
        std::string method = request.httpMethod().isEmpty() ? "GET" : makeUTF8CString(request.httpMethod()).toStdString();
        auto urlStr = makeUTF8CString(url.string()).toStdString();

        if (urlStr.empty() || urlStr.size() > Ipc::kMaxUrlBytes) {
            error = WebCore::ResourceError("MonelNetwork"_s, -1, url, "URL exceeds IPC limit"_s);
            return;
        }
        if (method.empty() || method.size() > Ipc::kMaxMethodBytes) {
            error = WebCore::ResourceError("MonelNetwork"_s, -1, url, "HTTP method exceeds IPC limit"_s);
            return;
        }

        std::vector<std::pair<std::string, std::string>> headers;
        bool hasCookieHeader = false;
        auto tryPushHeader = [&](std::string&& name, std::string&& value) {
            if (headers.size() >= Ipc::kMaxHeaders)
                return;
            if (name.empty() || name.size() > Ipc::kMaxHeaderNameBytes || value.size() > Ipc::kMaxHeaderValueBytes)
                return;
            headers.emplace_back(std::move(name), std::move(value));
        };
        for (const auto& header : request.httpHeaderFields()) {
            if (equalLettersIgnoringASCIICase(header.key, "cookie"_s))
                hasCookieHeader = true;
            tryPushHeader(makeUTF8CString(header.key).toStdString(), makeUTF8CString(header.value).toStdString());
        }
        for (const auto& header : extraHeaders) {
            if (equalLettersIgnoringASCIICase(header.key, "cookie"_s))
                hasCookieHeader = true;
            tryPushHeader(makeUTF8CString(header.key).toStdString(), makeUTF8CString(header.value).toStdString());
        }
        if (m_cookieJar && WTF::isMainThread() && !hasCookieHeader && request.allowCookies()) {
            auto includeSecure = url.protocolIs("https"_s) ? WebCore::IncludeSecureCookies::Yes : WebCore::IncludeSecureCookies::No;
            auto [cookieHeader, _] = m_cookieJar->cookieRequestHeaderFieldValue(
                request.firstPartyForCookies(),
                WebCore::SameSiteInfo {},
                url,
                includeSecure);
            if (!cookieHeader.isEmpty()) {
                tryPushHeader("Cookie", makeUTF8CString(cookieHeader).toStdString());
            }
        }

        std::vector<uint8_t> body;
        if (auto* formData = request.httpBody()) {
            auto flattened = formData->flatten();
            body.assign(flattened.begin(), flattened.end());
        }

        auto waiter = std::make_shared<SyncFetchWaiter>();
        {
            std::lock_guard<std::mutex> lock(m_syncMutex);
            if (m_syncShutdown) {
                error = WebCore::ResourceError("MonelNetwork"_s, -2, url, "Engine is shutting down"_s);
                return;
            }
            m_syncWaiters.emplace(requestId, waiter);
        }

        if (!m_writer.sendFetchRequest(requestId, pageId, method, urlStr, headers, body)) {
            std::lock_guard<std::mutex> lock(m_syncMutex);
            m_syncWaiters.erase(requestId);
            error = WebCore::ResourceError("MonelNetwork"_s, -2, url, "Failed to send synchronous FetchRequest"_s);
            return;
        }

        bool completed = false;
        {
            std::unique_lock<std::mutex> wlock(waiter->mutex);
            completed = waiter->cv.wait_for(wlock, std::chrono::seconds(15), [&]() {
                return waiter->done;
            });
        }

        if (!completed) {
            {
                std::lock_guard<std::mutex> lock(m_syncMutex);
                m_syncWaiters.erase(requestId);
            }
            m_writer.sendFetchCancel(requestId);
            error = WebCore::ResourceError("MonelNetwork"_s, -3, url, "Synchronous network XHR timed out"_s);
            return;
        }

        std::lock_guard<std::mutex> wlock(waiter->mutex);
        if (waiter->error) {
            error = WebCore::ResourceError("MonelNetwork"_s, -1, url, String::fromUTF8(*waiter->error));
            return;
        }

        WTF::URL finalUrl(String::fromUTF8(waiter->finalUrl).releaseImpl());
        if (!finalUrl.isValid())
            finalUrl = url;

        String rawContentType;
        for (const auto& [name, value] : waiter->headers) {
            if (equalLettersIgnoringASCIICase(String::fromUTF8(name), "content-type"_s)) {
                rawContentType = String::fromUTF8(value);
                break;
            }
        }
        String mimeType = !waiter->mimeType.empty()
            ? String::fromUTF8(waiter->mimeType)
            : WebCore::extractMIMETypeFromMediaType(rawContentType);
        if (mimeType.isEmpty())
            mimeType = "application/octet-stream"_s;
        String charset = WebCore::extractCharsetFromMediaType(rawContentType).toString();

        response = WebCore::ResourceResponse(WTF::URL { finalUrl }, WTF::move(mimeType), static_cast<long long>(waiter->body.size()), WTF::move(charset));
        response.setHTTPStatusCode(waiter->status);
        response.setSource(WebCore::ResourceResponse::Source::Network);
        for (const auto& [name, value] : waiter->headers) {
            String key = String::fromUTF8(name);
            if (m_cookieJar && WTF::isMainThread() && equalLettersIgnoringASCIICase(key, "set-cookie"_s))
                m_cookieJar->setCookieFromHttp(finalUrl, value);
            response.addHTTPHeaderField(WTF::move(key), String::fromUTF8(value));
        }

        data.clear();
        if (!waiter->body.empty()) {
            data.reserveInitialCapacity(waiter->body.size());
            data.append(std::span<const uint8_t>(waiter->body.data(), waiter->body.size()));
        }
        return;
    }

    error = WebCore::ResourceError("MonelNetwork"_s, -2, url, "Unsupported URL scheme for synchronous XHR"_s);
}

void MonelLoaderStrategy::pageLoadCompleted(WebCore::Page&) { }
void MonelLoaderStrategy::browsingContextRemoved(WebCore::LocalFrame&) { }

void MonelLoaderStrategy::remove(WebCore::ResourceLoader* loader)
{
    auto it = m_loaderToId.find(loader);
    if (it == m_loaderToId.end())
        return;
    uint64_t requestId = it->second;
    m_loaderToId.erase(it);
    if (m_inFlightById.erase(requestId) > 0)
        m_writer.sendFetchCancel(requestId);
}

void MonelLoaderStrategy::setDefersLoading(WebCore::ResourceLoader&, bool) { }
void MonelLoaderStrategy::crossOriginRedirectReceived(WebCore::ResourceLoader*, const WTF::URL&) { }
void MonelLoaderStrategy::servePendingRequests(WebCore::ResourceLoadPriority) { }
void MonelLoaderStrategy::suspendPendingRequests() { }
void MonelLoaderStrategy::resumePendingRequests() { }

void MonelLoaderStrategy::preconnectTo(WebCore::FrameLoader&, WebCore::ResourceRequest&&, WebCore::StoredCredentialsPolicy, ShouldPreconnectAsFirstParty, PreconnectCompletionHandler&& handler)
{
    if (handler)
        handler({});
}

void MonelLoaderStrategy::setCaptureExtraNetworkLoadMetricsEnabled(bool) { }

void MonelLoaderStrategy::isResourceLoadFinished(WebCore::CachedResource& resource, CompletionHandler<void(bool)>&& callback)
{
    callback(!resource.isLoading());
}

WebCore::ResourceError MonelLoaderStrategy::cancelledError(const WebCore::ResourceRequest& req) const
{
    return WebCore::ResourceError("MonelNetwork"_s, -999, req.url(), "Cancelled"_s, WebCore::ResourceError::Type::Cancellation);
}

WebCore::ResourceError MonelLoaderStrategy::blockedError(const WebCore::ResourceRequest& req) const
{
    return WebCore::ResourceError("MonelNetwork"_s, -100, req.url(), "Blocked"_s, WebCore::ResourceError::Type::AccessControl);
}

bool MonelLoaderStrategy::isBlockedError(const WebCore::ResourceError& err) const
{
    return err.type() == WebCore::ResourceError::Type::AccessControl;
}

WebCore::ResourceError MonelLoaderStrategy::blockedByContentBlockerError(const WebCore::ResourceRequest& req) const
{
    return blockedError(req);
}

WebCore::ResourceError MonelLoaderStrategy::cannotShowURLError(const WebCore::ResourceRequest& req) const
{
    return WebCore::ResourceError("MonelNetwork"_s, -101, req.url(), "Cannot show URL"_s);
}

WebCore::ResourceError MonelLoaderStrategy::interruptedForPolicyChangeError(const WebCore::ResourceRequest& req) const
{
    return WebCore::ResourceError("MonelNetwork"_s, -102, req.url(), "Interrupted for policy change"_s, WebCore::ResourceError::Type::Cancellation);
}

#if ENABLE(CONTENT_FILTERING)
WebCore::ResourceError MonelLoaderStrategy::blockedByContentFilterError(const WebCore::ResourceRequest& req) const
{
    return blockedError(req);
}
#endif

WebCore::ResourceError MonelLoaderStrategy::cannotShowMIMETypeError(const WebCore::ResourceResponse& resp) const
{
    return WebCore::ResourceError("MonelNetwork"_s, -103, resp.url(), "Cannot show MIME type"_s);
}

WebCore::ResourceError MonelLoaderStrategy::fileDoesNotExistError(const WebCore::ResourceResponse& resp) const
{
    return WebCore::ResourceError("MonelNetwork"_s, -104, resp.url(), "File does not exist"_s);
}

WebCore::ResourceError MonelLoaderStrategy::httpsUpgradeRedirectLoopError(const WebCore::ResourceRequest& req) const
{
    return WebCore::ResourceError("MonelNetwork"_s, -105, req.url(), "HTTPS upgrade redirect loop"_s);
}

WebCore::ResourceError MonelLoaderStrategy::httpNavigationWithHTTPSOnlyError(const WebCore::ResourceRequest& req) const
{
    return WebCore::ResourceError("MonelNetwork"_s, -106, req.url(), "HTTP navigation blocked by HTTPS-Only"_s);
}

bool MonelLoaderStrategy::isHttpNavigationWithHTTPSOnlyError(const WebCore::ResourceError& err) const
{
    return err.domain() == "MonelNetwork"_s && err.errorCode() == -106;
}

WebCore::ResourceError MonelLoaderStrategy::pluginWillHandleLoadError(const WebCore::ResourceResponse& resp) const
{
    return WebCore::ResourceError("MonelNetwork"_s, -107, resp.url(), "Plugin will handle load"_s);
}

MonelOwnedStrategies::MonelOwnedStrategies(Ipc::IpcWriter& writer, MonelLoaderStrategy::PageIdLookup pageIdLookup)
    : ownedLoader(std::make_unique<MonelLoaderStrategy>(writer, std::move(pageIdLookup)))
    , ownedPasteboard(std::make_unique<MonelPasteboardStrategy>())
    , ownedMedia(std::make_unique<MonelMediaStrategy>())
    , ownedBlobRegistry(std::make_unique<MonelBlobRegistry>())
{
}

MonelOwnedStrategies::~MonelOwnedStrategies() = default;

MonelPlatformStrategies::MonelPlatformStrategies(Ipc::IpcWriter& writer, MonelLoaderStrategy::PageIdLookup pageIdLookup)
    : MonelOwnedStrategies(writer, std::move(pageIdLookup))
{
}

MonelPlatformStrategies::~MonelPlatformStrategies() = default;

WebCore::LoaderStrategy* MonelPlatformStrategies::createLoaderStrategy()
{
    return ownedLoader.get();
}

WebCore::PasteboardStrategy* MonelPlatformStrategies::createPasteboardStrategy()
{
    return ownedPasteboard.get();
}

WebCore::MediaStrategy* MonelPlatformStrategies::createMediaStrategy()
{
    return ownedMedia.get();
}

WebCore::BlobRegistry* MonelPlatformStrategies::createBlobRegistry()
{
    return ownedBlobRegistry.get();
}

} // namespace Monel
