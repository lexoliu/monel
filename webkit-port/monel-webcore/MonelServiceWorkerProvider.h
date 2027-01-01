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

#include <WebCore/ClientOrigin.h>
#include <WebCore/CookieChangeSubscription.h>
#include <WebCore/FetchOptions.h>
#include <WebCore/NavigationPreloadState.h>
#include <WebCore/ResourceRequest.h>
#include <WebCore/SWClientConnection.h>
#include <WebCore/SecurityOriginData.h>
#include <WebCore/ServiceWorkerClientData.h>
#include <WebCore/ServiceWorkerData.h>
#include <WebCore/ServiceWorkerProvider.h>
#include <WebCore/ServiceWorkerRegistrationData.h>
#include <WebCore/ServiceWorkerRegistrationKey.h>
#include <WebCore/ServiceWorkerRoute.h>
#include <WebCore/ServiceWorkerTypes.h>
#include <WebCore/ServiceWorkerUpdateViaCache.h>
#include <WebCore/WorkerType.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <wtf/HashMap.h>
#include <wtf/HashSet.h>
#include <wtf/Ref.h>
#include <wtf/RefPtr.h>
#include <wtf/URL.h>
#include <wtf/WallTime.h>

namespace Monel {

enum class MonelSwFetchAction : uint8_t {
    FetchEvent,
    Network,
    Cache,
    RaceNetworkAndFetchHandler,
};

struct MonelSwRegistrationRecord {
    uint64_t registrationId { 0 };
    uint64_t workerId { 0 };
    std::string topOrigin;
    std::string scopeUrl;
    std::string scriptUrl;
    WebCore::ServiceWorkerState state { WebCore::ServiceWorkerState::Parsed };
    WebCore::WorkerType workerType { WebCore::WorkerType::Classic };
    WebCore::ServiceWorkerUpdateViaCache updateViaCache { WebCore::ServiceWorkerUpdateViaCache::Imports };
};

struct MonelSwPostMessagePayload {
    uint64_t destinationWorkerId { 0 };
    uint64_t registrationId { 0 };
    std::string sourceOrigin;
    std::string scriptUrl;
    std::vector<uint8_t> wireBytes;
    uint32_t transferredPortCount { 0 };
};

struct MonelSwFetchMatch {
    uint64_t registrationId { 0 };
    uint64_t workerId { 0 };
    std::string scopeUrl;
    std::string scriptUrl;
    MonelSwFetchAction action { MonelSwFetchAction::FetchEvent };
    std::string cacheName;
    bool navigationPreloadEnabled { false };
    std::string navigationPreloadHeader;
};

struct MonelSwFetchRequest {
    uint64_t interceptId { 0 };
    uint64_t pageId { 0 };
    uint64_t registrationId { 0 };
    uint64_t workerId { 0 };
    std::string topOrigin;
    std::string clientOrigin;
    std::string url;
    std::string method;
    std::vector<std::pair<std::string, std::string>> headers;
    std::vector<uint8_t> body;
    WebCore::FetchOptions::Mode mode { WebCore::FetchOptions::Mode::NoCors };
    WebCore::FetchOptions::Destination destination { WebCore::FetchOptions::Destination::EmptyString };
    bool isNavigation { false };
};

struct MonelSwFetchResponse {
    // When false, MonelLoaderStrategy falls through to the standard Process-1 Zenwave fetch.
    bool handled { false };
    uint16_t statusCode { 200 };
    std::string statusText;
    std::string mimeType;
    std::vector<std::pair<std::string, std::string>> headers;
    std::vector<uint8_t> body;
    std::string errorMessage;
};

using MonelSwFetchCompletion = std::function<void(MonelSwFetchResponse&&)>;

struct MonelServiceWorkerCallbacks {
    static constexpr size_t kMaxScriptBytes = 8 * 1024 * 1024;
    static constexpr size_t kMaxPostMessageBytes = 16 * 1024 * 1024;
    static constexpr size_t kMaxRoutesPerRegistration = 64;

    // Host IPC hooks (invoked on main thread). All network I/O stays in Process 1
    // so Process 2 preserves its heel::DenyAll network sandbox.
    std::function<void(const MonelSwRegistrationRecord&, const std::string& scriptSource)> onRegister;
    std::function<void(uint64_t registrationId, const std::string& scopeUrl)> onUnregister;
    std::function<void(uint64_t registrationId, uint64_t workerId, WebCore::ServiceWorkerState)> onStateChanged;
    std::function<void(const MonelSwPostMessagePayload&)> onPostMessage;

    // Fetch interception hook: return true if the host took ownership of the request
    // and will invoke `complete` (either synchronously or asynchronously via IPC reply);
    // return false to fall through immediately to normal Process-1 Zenwave fetch.
    std::function<bool(const MonelSwFetchRequest&, MonelSwFetchCompletion&& complete)> onFetchIntercept;
};

// Self-contained SWClientConnection implementing registration, longest-scope lookup,
// spec lifecycle transitions (Parsed -> Installing -> Installed -> Activating -> Activated
// -> Redundant), static routing, NavigationPreload, postMessage, and host-IPC fetch
// interception using only WEBCORE_EXPORT and inline WebCore symbols.
class MonelSWClientConnection final : public WebCore::SWClientConnection {
public:
    static Ref<MonelSWClientConnection> create(MonelServiceWorkerCallbacks&& callbacks = { });
    ~MonelSWClientConnection() final;

    void setCallbacks(MonelServiceWorkerCallbacks&& callbacks);
    void shutdown();

    // Host-side registration hydration & remote sync (e.g. from Process-1 Phase2Broker).
    uint64_t hydrateRegistration(const MonelSwRegistrationRecord& record);
    bool applyRemoteWorkerState(uint64_t workerId, WebCore::ServiceWorkerState state);
    bool deliverMessageToClient(
        WebCore::ScriptExecutionContextIdentifier destinationContextIdentifier,
        uint64_t sourceWorkerId,
        std::vector<uint8_t>&& wireBytes,
        const WebCore::SecurityOriginData& sourceOrigin);

    // Fetch interception API for MonelLoaderStrategy hookup.
    std::optional<MonelSwFetchMatch> matchFetchIntercept(
        const WebCore::SecurityOriginData& topOrigin,
        const WebCore::ResourceRequest& request,
        const WebCore::FetchOptions& options) const;

    bool dispatchFetchIntercept(MonelSwFetchRequest request, MonelSwFetchCompletion&& completion);
    bool resolveFetchIntercept(uint64_t interceptId, MonelSwFetchResponse&& response);
    void cancelPendingInterceptsForPage(uint64_t pageId);
    void cancelPendingInterceptsForRegistration(uint64_t registrationId);

    // Inspection helpers.
    std::vector<MonelSwRegistrationRecord> listRegistrations() const;
    void terminateWorker(WebCore::ServiceWorkerIdentifier, CompletionHandler<void()>&&);

    // WebCore::SWClientConnection
    void matchRegistration(WebCore::SecurityOriginData&& topOrigin, const URL& clientURL, RegistrationCallback&&) final;
    void getRegistrations(WebCore::SecurityOriginData&& topOrigin, const URL& clientURL, GetRegistrationsCallback&&) final;
    void whenRegistrationReady(const WebCore::SecurityOriginData& topOrigin, const URL& clientURL, WhenRegistrationReadyCallback&&) final;

    void addServiceWorkerRegistrationInServer(WebCore::ServiceWorkerRegistrationIdentifier) final;
    void removeServiceWorkerRegistrationInServer(WebCore::ServiceWorkerRegistrationIdentifier) final;
    void scheduleUnregisterJobInServer(WebCore::ServiceWorkerRegistrationIdentifier, WebCore::ServiceWorkerOrClientIdentifier, CompletionHandler<void(WebCore::ExceptionOr<bool>&&)>&&) final;

    void registerServiceWorkerInServer(WebCore::ServiceWorkerIdentifier) final;
    void unregisterServiceWorkerInServer(WebCore::ServiceWorkerIdentifier) final;

    void didResolveRegistrationPromise(const WebCore::ServiceWorkerRegistrationKey&) final;
    void postMessageToServiceWorker(WebCore::ServiceWorkerIdentifier destination, WebCore::MessageWithMessagePorts&&, const WebCore::ServiceWorkerOrClientIdentifier& source) final;

    WebCore::SWServerConnectionIdentifier serverConnectionIdentifier() const final;
    bool mayHaveServiceWorkerRegisteredForOrigin(const WebCore::SecurityOriginData&) const final;

    void registerServiceWorkerClient(const WebCore::ClientOrigin&, WebCore::ServiceWorkerClientData&&, const std::optional<WebCore::ServiceWorkerRegistrationIdentifier>&, String&& userAgent) final;
    void unregisterServiceWorkerClient(WebCore::ScriptExecutionContextIdentifier) final;

    void finishFetchingScriptInServer(const WebCore::ServiceWorkerJobDataIdentifier&, WebCore::ServiceWorkerRegistrationKey&&, WebCore::WorkerFetchResult&&) final;

    void subscribeToPushService(WebCore::ServiceWorkerRegistrationIdentifier, const Vector<uint8_t>& applicationServerKey, SubscribeToPushServiceCallback&&) final;
    void unsubscribeFromPushService(WebCore::ServiceWorkerRegistrationIdentifier, WebCore::PushSubscriptionIdentifier, UnsubscribeFromPushServiceCallback&&) final;
    void getPushSubscription(WebCore::ServiceWorkerRegistrationIdentifier, GetPushSubscriptionCallback&&) final;
    void getPushPermissionState(WebCore::ServiceWorkerRegistrationIdentifier, GetPushPermissionStateCallback&&) final;

#if ENABLE(NOTIFICATION_EVENT)
    void getNotifications(const URL&, const String&, GetNotificationsCallback&&) final;
#endif

    void enableNavigationPreload(WebCore::ServiceWorkerRegistrationIdentifier, ExceptionOrVoidCallback&&) final;
    void disableNavigationPreload(WebCore::ServiceWorkerRegistrationIdentifier, ExceptionOrVoidCallback&&) final;
    void setNavigationPreloadHeaderValue(WebCore::ServiceWorkerRegistrationIdentifier, String&&, ExceptionOrVoidCallback&&) final;
    void getNavigationPreloadState(WebCore::ServiceWorkerRegistrationIdentifier, ExceptionOrNavigationPreloadStateCallback&&) final;

    void startBackgroundFetch(WebCore::ServiceWorkerRegistrationIdentifier, const String&, Vector<WebCore::BackgroundFetchRequest>&&, WebCore::BackgroundFetchOptions&&, ExceptionOrBackgroundFetchInformationCallback&&) final;
    void backgroundFetchInformation(WebCore::ServiceWorkerRegistrationIdentifier, const String&, ExceptionOrBackgroundFetchInformationCallback&&) final;
    void backgroundFetchIdentifiers(WebCore::ServiceWorkerRegistrationIdentifier, BackgroundFetchIdentifiersCallback&&) final;
    void abortBackgroundFetch(WebCore::ServiceWorkerRegistrationIdentifier, const String&, AbortBackgroundFetchCallback&&) final;
    void matchBackgroundFetch(WebCore::ServiceWorkerRegistrationIdentifier, const String&, WebCore::RetrieveRecordsOptions&&, MatchBackgroundFetchCallback&&) final;
    void retrieveRecordResponse(WebCore::BackgroundFetchRecordIdentifier, RetrieveRecordResponseCallback&&) final;
    void retrieveRecordResponseBody(WebCore::BackgroundFetchRecordIdentifier, RetrieveRecordResponseBodyCallback&&) final;

    void addCookieChangeSubscriptions(WebCore::ServiceWorkerRegistrationIdentifier, Vector<WebCore::CookieChangeSubscription>&&, ExceptionOrVoidCallback&&) final;
    void removeCookieChangeSubscriptions(WebCore::ServiceWorkerRegistrationIdentifier, Vector<WebCore::CookieChangeSubscription>&&, ExceptionOrVoidCallback&&) final;
    void cookieChangeSubscriptions(WebCore::ServiceWorkerRegistrationIdentifier, ExceptionOrCookieChangeSubscriptionsCallback&&) final;

    Ref<AddRoutePromise> addRoutes(WebCore::ServiceWorkerRegistrationIdentifier, Vector<WebCore::ServiceWorkerRoute>&&) final;

private:
    struct PendingJob {
        WTF_DEPRECATED_MAKE_STRUCT_FAST_ALLOCATED(PendingJob);
        WebCore::ServiceWorkerJobIdentifier jobIdentifier;
        WebCore::ServiceWorkerRegistrationKey key;
        URL scriptURL;
        URL scopeURL;
        WebCore::SecurityOriginData topOrigin;
        WebCore::ServiceWorkerOrClientIdentifier sourceContext;
        WebCore::WorkerType workerType { WebCore::WorkerType::Classic };
        WebCore::ServiceWorkerJobType type { WebCore::ServiceWorkerJobType::Register };
        WebCore::ServiceWorkerUpdateViaCache updateViaCache { WebCore::ServiceWorkerUpdateViaCache::Imports };
    };

    struct StoredRoute {
        std::optional<std::string> pathnamePrefix;
        std::string requestMethod;
        std::optional<WebCore::FetchRequestMode> requestMode;
        std::optional<WebCore::FetchRequestDestination> requestDestination;
        MonelSwFetchAction action { MonelSwFetchAction::FetchEvent };
        std::string cacheName;
    };

    struct StoredWorker {
        WebCore::ServiceWorkerIdentifier identifier;
        WebCore::ServiceWorkerRegistrationIdentifier registrationIdentifier;
        URL scriptURL;
        WebCore::ServiceWorkerState state { WebCore::ServiceWorkerState::Parsed };
        WebCore::WorkerType type { WebCore::WorkerType::Classic };
        std::string scriptSource;
    };

    struct StoredRegistration {
        WTF_DEPRECATED_MAKE_STRUCT_FAST_ALLOCATED(StoredRegistration);
        StoredRegistration(
            WebCore::ServiceWorkerRegistrationIdentifier id,
            WebCore::ServiceWorkerRegistrationKey regKey,
            URL scope,
            WebCore::ServiceWorkerUpdateViaCache cacheMode,
            WallTime updateTime)
            : identifier(id)
            , key(WTF::move(regKey))
            , scopeURL(WTF::move(scope))
            , updateViaCache(cacheMode)
            , lastUpdateTime(updateTime)
        {
        }

        WebCore::ServiceWorkerRegistrationIdentifier identifier;
        WebCore::ServiceWorkerRegistrationKey key;
        URL scopeURL;
        WebCore::ServiceWorkerUpdateViaCache updateViaCache { WebCore::ServiceWorkerUpdateViaCache::Imports };
        WallTime lastUpdateTime;
        WebCore::NavigationPreloadState navigationPreloadState { WebCore::NavigationPreloadState::defaultValue() };
        std::optional<StoredWorker> installingWorker;
        std::optional<StoredWorker> waitingWorker;
        std::optional<StoredWorker> activeWorker;
        std::vector<StoredRoute> routes;
        std::vector<WebCore::CookieChangeSubscription> cookieSubscriptions;
        uint32_t clientRegistrationRefs { 0 };
    };

    struct RegisteredClient {
        WTF_DEPRECATED_MAKE_STRUCT_FAST_ALLOCATED(RegisteredClient);
        WebCore::ClientOrigin origin;
        URL url;
        std::optional<WebCore::ServiceWorkerRegistrationIdentifier> controllerRegistrationId;
    };

    struct ReadyWaiter {
        WebCore::SecurityOriginData topOrigin;
        URL clientURL;
        WhenRegistrationReadyCallback callback;
    };

    struct PendingIntercept {
        uint64_t interceptId { 0 };
        uint64_t pageId { 0 };
        uint64_t registrationId { 0 };
        MonelSwFetchCompletion completion;
    };

    explicit MonelSWClientConnection(MonelServiceWorkerCallbacks&& callbacks);

    void scheduleJobInServer(const WebCore::ServiceWorkerJobData&) final;

    static WebCore::ServiceWorkerData toWorkerData(const StoredWorker&);
    static WebCore::ServiceWorkerRegistrationData toRegistrationData(const StoredRegistration&);
    static MonelSwRegistrationRecord toHostRecord(const StoredRegistration&, const StoredWorker&);

    StoredRegistration* findBestMatchingRegistration(const WebCore::SecurityOriginData& topOrigin, const URL& clientURL);
    const StoredRegistration* findBestMatchingRegistration(const WebCore::SecurityOriginData& topOrigin, const URL& clientURL) const;
    StoredRegistration* findRegistrationById(WebCore::ServiceWorkerRegistrationIdentifier);
    const StoredRegistration* findRegistrationById(WebCore::ServiceWorkerRegistrationIdentifier) const;
    StoredRegistration* findRegistrationByWorkerId(WebCore::ServiceWorkerIdentifier, StoredWorker** outWorker = nullptr);

    void driveWorkerLifecycleToActivated(WebCore::ServiceWorkerRegistrationIdentifier, WebCore::ServiceWorkerIdentifier);
    void transitionWorkerState(StoredRegistration&, StoredWorker&, WebCore::ServiceWorkerState);
    void resolveReadyWaitersForRegistration(const StoredRegistration&);
    HashSet<WebCore::ScriptExecutionContextIdentifier> collectMatchingClientIds(const StoredRegistration&) const;
    bool unregisterRegistrationById(WebCore::ServiceWorkerRegistrationIdentifier);
    void rebuildOriginIndex();

    MonelServiceWorkerCallbacks m_callbacks;
    WebCore::SWServerConnectionIdentifier m_serverConnectionIdentifier;
    HashMap<WebCore::ServiceWorkerJobIdentifier, std::unique_ptr<PendingJob>> m_pendingJobs;
    HashMap<WebCore::ServiceWorkerRegistrationIdentifier, std::unique_ptr<StoredRegistration>> m_registrationsById;
    HashMap<WebCore::ServiceWorkerRegistrationKey, WebCore::ServiceWorkerRegistrationIdentifier> m_registrationIdByKey;
    HashMap<WebCore::ServiceWorkerIdentifier, WebCore::ServiceWorkerRegistrationIdentifier> m_registrationIdByWorkerId;
    HashSet<WebCore::SecurityOriginData> m_originsWithRegistrations;
    HashMap<WebCore::ScriptExecutionContextIdentifier, std::unique_ptr<RegisteredClient>> m_clients;
    Vector<ReadyWaiter> m_readyWaiters;
    std::unordered_map<uint64_t, PendingIntercept> m_pendingIntercepts;
    uint64_t m_nextInterceptId { 1 };
    bool m_shutdown { false };
};

// Shared WebCore::ServiceWorkerProvider installed via ServiceWorkerProvider::setSharedProvider().
class MonelServiceWorkerProvider final : public WebCore::ServiceWorkerProvider {
public:
    static MonelServiceWorkerProvider& installSharedProvider(MonelServiceWorkerCallbacks&& callbacks = { });
    static MonelServiceWorkerProvider* sharedProvider();

    explicit MonelServiceWorkerProvider(MonelServiceWorkerCallbacks&& callbacks = { });
    ~MonelServiceWorkerProvider() final;

    void setCallbacks(MonelServiceWorkerCallbacks&& callbacks);
    void shutdown();

    MonelSWClientConnection& monelConnection();

    // WebCore::ServiceWorkerProvider
    Ref<WebCore::SWClientConnection> serviceWorkerConnection() final;
    RefPtr<WebCore::SWClientConnection> existingServiceWorkerConnection() final;
    void terminateWorkerForTesting(WebCore::ServiceWorkerIdentifier, CompletionHandler<void()>&&) final;

private:
    MonelServiceWorkerCallbacks m_initialCallbacks;
    RefPtr<MonelSWClientConnection> m_connection;
};

} // namespace Monel
