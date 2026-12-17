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

#include "IpcProtocol.h"

#include <WebCore/BlobRegistry.h>
#include <WebCore/BlobRegistryImpl.h>
#include <WebCore/LoaderStrategy.h>
#include <WebCore/MediaStrategy.h>
#include <WebCore/PasteboardStrategy.h>
#include <WebCore/PlatformStrategies.h>
#include <WebCore/ResourceLoader.h>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace Monel {

class MonelCookieJar;

class MonelLoaderStrategy final : public WebCore::LoaderStrategy {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelLoaderStrategy);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(MonelLoaderStrategy);
public:
    using PageIdLookup = std::function<uint64_t(WebCore::Page*)>;

    MonelLoaderStrategy(Ipc::IpcWriter& writer, PageIdLookup pageIdLookup);
    ~MonelLoaderStrategy() final;

    void setCookieJar(MonelCookieJar* cookieJar) { m_cookieJar = cookieJar; }

    void handleFetchResponseHead(const Ipc::MsgFetchResponseHead& msg);
    void handleFetchResponseChunk(const Ipc::MsgFetchResponseChunk& msg);
    void handleFetchResponseComplete(const Ipc::MsgFetchResponseComplete& msg);
    void handleFetchResponseFailed(const Ipc::MsgFetchResponseFailed& msg);
    bool tryHandleSyncFetch(const Ipc::HostMessage& message);
    void cancelAllSyncFetches();
    void cancelAllForPage(uint64_t pageId);

    // WebCore::LoaderStrategy
    void loadResource(WebCore::LocalFrame&, WebCore::CachedResource&, WebCore::ResourceRequest&&, const WebCore::ResourceLoaderOptions&, CompletionHandler<void(RefPtr<WebCore::SubresourceLoader>&&)>&&) final;
    void loadResourceSynchronously(WebCore::FrameLoader&, WebCore::ResourceLoaderIdentifier, const WebCore::ResourceRequest&, WebCore::ClientCredentialPolicy, const WebCore::FetchOptions&, const WebCore::HTTPHeaderMap&, WebCore::ResourceError&, WebCore::ResourceResponse&, Vector<uint8_t>& data) final;
    void pageLoadCompleted(WebCore::Page&) final;
    void browsingContextRemoved(WebCore::LocalFrame&) final;
    void remove(WebCore::ResourceLoader*) final;
    void setDefersLoading(WebCore::ResourceLoader&, bool) final;
    void crossOriginRedirectReceived(WebCore::ResourceLoader*, const WTF::URL& redirectURL) final;
    void servePendingRequests(WebCore::ResourceLoadPriority minimumPriority) final;
    void suspendPendingRequests() final;
    void resumePendingRequests() final;
    void startPingLoad(WebCore::LocalFrame&, WebCore::ResourceRequest&, const WebCore::HTTPHeaderMap&, const WebCore::FetchOptions&, WebCore::ContentSecurityPolicyImposition, PingLoadCompletionHandler&&) final;
    void preconnectTo(WebCore::FrameLoader&, WebCore::ResourceRequest&&, WebCore::StoredCredentialsPolicy, ShouldPreconnectAsFirstParty, PreconnectCompletionHandler&&) final;
    void setCaptureExtraNetworkLoadMetricsEnabled(bool) final;
    bool isOnLine() const final { return true; }
    void addOnlineStateChangeListener(Function<void(bool)>&&) final { }
    void isResourceLoadFinished(WebCore::CachedResource&, CompletionHandler<void(bool)>&& callback) final;

    WebCore::ResourceError cancelledError(const WebCore::ResourceRequest&) const final;
    WebCore::ResourceError blockedError(const WebCore::ResourceRequest&) const final;
    bool isBlockedError(const WebCore::ResourceError&) const final;
    WebCore::ResourceError blockedByContentBlockerError(const WebCore::ResourceRequest&) const final;
    WebCore::ResourceError cannotShowURLError(const WebCore::ResourceRequest&) const final;
    WebCore::ResourceError interruptedForPolicyChangeError(const WebCore::ResourceRequest&) const final;
#if ENABLE(CONTENT_FILTERING)
    WebCore::ResourceError blockedByContentFilterError(const WebCore::ResourceRequest&) const final;
#endif
    WebCore::ResourceError cannotShowMIMETypeError(const WebCore::ResourceResponse&) const final;
    WebCore::ResourceError fileDoesNotExistError(const WebCore::ResourceResponse&) const final;
    WebCore::ResourceError httpsUpgradeRedirectLoopError(const WebCore::ResourceRequest&) const final;
    WebCore::ResourceError httpNavigationWithHTTPSOnlyError(const WebCore::ResourceRequest&) const final;
    bool isHttpNavigationWithHTTPSOnlyError(const WebCore::ResourceError&) const final;
    WebCore::ResourceError pluginWillHandleLoadError(const WebCore::ResourceResponse&) const final;

private:
    struct InFlightRequest {
        uint64_t requestId { 0 };
        uint64_t pageId { 0 };
        Ref<WebCore::ResourceLoader> loader;
        bool receivedHead { false };
        bool policyComplete { false };
        bool completed { false };
        std::optional<std::string> failedError;
        std::vector<std::vector<uint8_t>> pendingChunks;
    };

    struct SyncFetchWaiter {
        std::mutex mutex;
        std::condition_variable cv;
        bool receivedHead { false };
        uint16_t status { 200 };
        std::string finalUrl;
        std::vector<std::pair<std::string, std::string>> headers;
        std::string mimeType;
        std::vector<uint8_t> body;
        std::optional<std::string> error;
        bool done { false };
    };

    void scheduleLoad(WebCore::ResourceLoader& loader, uint64_t pageId);
    void deliverDataUrl(Ref<WebCore::ResourceLoader>&& loader);
    void deliverBlobUrl(Ref<WebCore::ResourceLoader>&& loader);
    void deliverAboutBlank(Ref<WebCore::ResourceLoader>&& loader);
    void drainPendingEvents(uint64_t requestId);

    Ipc::IpcWriter& m_writer;
    PageIdLookup m_pageIdLookup;
    MonelCookieJar* m_cookieJar { nullptr };
    std::atomic<uint64_t> m_nextRequestId { 1 };
    std::unordered_map<uint64_t, InFlightRequest> m_inFlightById;
    std::unordered_map<WebCore::ResourceLoader*, uint64_t> m_loaderToId;
    std::mutex m_syncMutex;
    std::unordered_map<uint64_t, std::shared_ptr<SyncFetchWaiter>> m_syncWaiters;
    bool m_syncShutdown { false };
};

class MonelPasteboardStrategy;
class MonelMediaStrategy;
class MonelBlobRegistry;

struct MonelOwnedStrategies {
    MonelOwnedStrategies(Ipc::IpcWriter& writer, MonelLoaderStrategy::PageIdLookup pageIdLookup);
    ~MonelOwnedStrategies();

    std::unique_ptr<MonelLoaderStrategy> ownedLoader;
    std::unique_ptr<MonelPasteboardStrategy> ownedPasteboard;
    std::unique_ptr<MonelMediaStrategy> ownedMedia;
    std::unique_ptr<MonelBlobRegistry> ownedBlobRegistry;
};

// Inherit MonelOwnedStrategies before WebCore::PlatformStrategies so
// ~PlatformStrategies() releases its CheckedPtr members before the owned
// strategy instances are destroyed.
class MonelPlatformStrategies final : private MonelOwnedStrategies, public WebCore::PlatformStrategies {
public:
    MonelPlatformStrategies(Ipc::IpcWriter& writer, MonelLoaderStrategy::PageIdLookup pageIdLookup);
    ~MonelPlatformStrategies() final;

    MonelLoaderStrategy& monelLoaderStrategy() { return *ownedLoader; }

private:
    WebCore::LoaderStrategy* createLoaderStrategy() final;
    WebCore::PasteboardStrategy* createPasteboardStrategy() final;
    WebCore::MediaStrategy* createMediaStrategy() final;
    WebCore::BlobRegistry* createBlobRegistry() final;
#if ENABLE(DECLARATIVE_WEB_PUSH)
    WebCore::PushStrategy* createPushStrategy() final { return nullptr; }
#endif
};

} // namespace Monel
