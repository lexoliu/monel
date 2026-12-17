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
#include "MonelServiceWorkerProvider.h"

#include <WebCore/BackgroundFetchInformation.h>
#include <WebCore/BackgroundFetchOptions.h>
#include <WebCore/BackgroundFetchRecordInformation.h>
#include <WebCore/BackgroundFetchRequest.h>
#include <WebCore/CookieChangeSubscription.h>
#include <WebCore/Exception.h>
#include <WebCore/ExceptionCode.h>
#include <WebCore/ExceptionData.h>
#include <WebCore/ExceptionOr.h>
#include <WebCore/HTTPHeaderMap.h>
#include <WebCore/MessageWithMessagePorts.h>
#include <WebCore/ProcessIdentifier.h>
#include <WebCore/PushPermissionState.h>
#include <WebCore/PushSubscriptionData.h>
#include <WebCore/ResourceError.h>
#include <WebCore/ResourceResponse.h>
#include <WebCore/RetrieveRecordsOptions.h>
#include <WebCore/SerializedScriptValue.h>
#include <WebCore/ServiceWorkerJobData.h>
#include <WebCore/ServiceWorkerJobType.h>
#include <WebCore/ServiceWorkerRegistrationOptions.h>
#include <WebCore/SharedBuffer.h>
#include <WebCore/WorkerFetchResult.h>
#include <algorithm>
#include <wtf/MainThread.h>
#include <wtf/RunLoop.h>

namespace Monel {

namespace {

std::string toStdString(const String& value)
{
    if (value.isEmpty())
        return { };
    auto utf8 = value.utf8();
    return std::string(utf8.data(), utf8.length());
}

String fromStdString(const std::string& value)
{
    if (value.empty())
        return emptyString();
    return String::fromUTF8(std::span<const char>(value.data(), value.size()));
}

std::string extractScriptSource(const WebCore::ScriptBuffer& scriptBuffer, size_t maxBytes)
{
    const auto* fragmented = scriptBuffer.buffer();
    if (!fragmented || fragmented->isEmpty())
        return { };

    std::string out;
    size_t reserveBytes = std::min(fragmented->size(), maxBytes);
    out.reserve(reserveBytes);
    for (const auto& segment : *fragmented) {
        auto span = segment.segment->span();
        size_t remaining = maxBytes - out.size();
        size_t take = std::min(span.size(), remaining);
        if (take > 0)
            out.append(reinterpret_cast<const char*>(span.data()), take);
        if (out.size() >= maxBytes)
            break;
    }
    return out;
}

bool isSupportedServiceWorkerScheme(const URL& url)
{
    if (!url.isValid())
        return false;
    return url.protocolIsInHTTPFamily();
}

WebCore::FetchOptions::Cache cachePolicyForUpdateViaCache(WebCore::ServiceWorkerUpdateViaCache mode)
{
    switch (mode) {
    case WebCore::ServiceWorkerUpdateViaCache::All:
        return WebCore::FetchOptions::Cache::Default;
    case WebCore::ServiceWorkerUpdateViaCache::Imports:
    case WebCore::ServiceWorkerUpdateViaCache::None:
        return WebCore::FetchOptions::Cache::NoCache;
    }
    return WebCore::FetchOptions::Cache::NoCache;
}

bool matchStaticRouteCondition(const std::optional<std::string>& pathnamePrefix, const std::string& requestMethod, std::optional<WebCore::FetchRequestMode> requestMode, std::optional<WebCore::FetchRequestDestination> requestDestination, const WebCore::ResourceRequest& request, const WebCore::FetchOptions& options)
{
    if (!requestMethod.empty() && toStdString(request.httpMethod()) != requestMethod)
        return false;
    if (requestMode && options.mode != *requestMode)
        return false;
    if (requestDestination && options.destination != *requestDestination)
        return false;
    if (pathnamePrefix) {
        auto path = toStdString(request.url().path().toString());
        if (path.rfind(*pathnamePrefix, 0) != 0)
            return false;
    }
    return true;
}

MonelServiceWorkerProvider* g_sharedServiceWorkerProvider = nullptr;

} // namespace

// ============================================================================
// MonelSWClientConnection
// ============================================================================

Ref<MonelSWClientConnection> MonelSWClientConnection::create(MonelServiceWorkerCallbacks&& callbacks)
{
    return adoptRef(*new MonelSWClientConnection(WTF::move(callbacks)));
}

MonelSWClientConnection::MonelSWClientConnection(MonelServiceWorkerCallbacks&& callbacks)
    : m_callbacks(WTF::move(callbacks))
    , m_serverConnectionIdentifier(WebCore::Process::identifier())
{
}

MonelSWClientConnection::~MonelSWClientConnection()
{
    shutdown();
}

void MonelSWClientConnection::setCallbacks(MonelServiceWorkerCallbacks&& callbacks)
{
    m_callbacks = WTF::move(callbacks);
}

void MonelSWClientConnection::shutdown()
{
    if (m_shutdown)
        return;
    m_shutdown = true;
    setIsClosed();

    auto pendingIntercepts = std::exchange(m_pendingIntercepts, { });
    for (auto& [id, pending] : pendingIntercepts) {
        if (pending.completion) {
            MonelSwFetchResponse fallback;
            fallback.handled = false;
            pending.completion(WTF::move(fallback));
        }
    }

    m_pendingJobs.clear();
    m_readyWaiters.clear();
    m_clients.clear();
    m_registrationsById.clear();
    m_registrationIdByKey.clear();
    m_registrationIdByWorkerId.clear();
    m_originsWithRegistrations.clear();
    clearPendingJobs();
}

WebCore::ServiceWorkerData MonelSWClientConnection::toWorkerData(const StoredWorker& worker)
{
    return WebCore::ServiceWorkerData {
        worker.identifier,
        worker.registrationIdentifier,
        worker.scriptURL.isolatedCopy(),
        worker.state,
        worker.type
    };
}

WebCore::ServiceWorkerRegistrationData MonelSWClientConnection::toRegistrationData(const StoredRegistration& registration)
{
    std::optional<WebCore::ServiceWorkerData> installing;
    std::optional<WebCore::ServiceWorkerData> waiting;
    std::optional<WebCore::ServiceWorkerData> active;
    if (registration.installingWorker)
        installing = toWorkerData(*registration.installingWorker);
    if (registration.waitingWorker)
        waiting = toWorkerData(*registration.waitingWorker);
    if (registration.activeWorker)
        active = toWorkerData(*registration.activeWorker);
    return WebCore::ServiceWorkerRegistrationData {
        registration.key.isolatedCopy(),
        registration.identifier,
        registration.scopeURL.isolatedCopy(),
        registration.updateViaCache,
        registration.lastUpdateTime,
        WTF::move(installing),
        WTF::move(waiting),
        WTF::move(active)
    };
}

MonelSwRegistrationRecord MonelSWClientConnection::toHostRecord(const StoredRegistration& registration, const StoredWorker& worker)
{
    MonelSwRegistrationRecord record;
    record.registrationId = registration.identifier.toUInt64();
    record.workerId = worker.identifier.toUInt64();
    record.topOrigin = toStdString(registration.key.topOrigin().toString());
    record.scopeUrl = toStdString(registration.scopeURL.string());
    record.scriptUrl = toStdString(worker.scriptURL.string());
    record.state = worker.state;
    record.workerType = worker.type;
    record.updateViaCache = registration.updateViaCache;
    return record;
}

MonelSWClientConnection::StoredRegistration* MonelSWClientConnection::findBestMatchingRegistration(const WebCore::SecurityOriginData& topOrigin, const URL& clientURL)
{
    return const_cast<StoredRegistration*>(static_cast<const MonelSWClientConnection*>(this)->findBestMatchingRegistration(topOrigin, clientURL));
}

const MonelSWClientConnection::StoredRegistration* MonelSWClientConnection::findBestMatchingRegistration(const WebCore::SecurityOriginData& topOrigin, const URL& clientURL) const
{
    const StoredRegistration* bestMatch = nullptr;
    size_t bestScopeLength = 0;
    for (const auto& registration : m_registrationsById.values()) {
        if (!registration->key.isMatching(topOrigin, clientURL))
            continue;
        size_t len = registration->key.scopeLength();
        if (!bestMatch || len > bestScopeLength) {
            bestMatch = registration.get();
            bestScopeLength = len;
        }
    }
    return bestMatch;
}

MonelSWClientConnection::StoredRegistration* MonelSWClientConnection::findRegistrationById(WebCore::ServiceWorkerRegistrationIdentifier identifier)
{
    auto it = m_registrationsById.find(identifier);
    return it == m_registrationsById.end() ? nullptr : it->value.get();
}

const MonelSWClientConnection::StoredRegistration* MonelSWClientConnection::findRegistrationById(WebCore::ServiceWorkerRegistrationIdentifier identifier) const
{
    auto it = m_registrationsById.find(identifier);
    return it == m_registrationsById.end() ? nullptr : it->value.get();
}

MonelSWClientConnection::StoredRegistration* MonelSWClientConnection::findRegistrationByWorkerId(WebCore::ServiceWorkerIdentifier workerId, StoredWorker** outWorker)
{
    auto idIt = m_registrationIdByWorkerId.find(workerId);
    if (idIt == m_registrationIdByWorkerId.end())
        return nullptr;
    auto* registration = findRegistrationById(idIt->value);
    if (!registration)
        return nullptr;

    if (outWorker) {
        if (registration->activeWorker && registration->activeWorker->identifier == workerId)
            *outWorker = &*registration->activeWorker;
        else if (registration->waitingWorker && registration->waitingWorker->identifier == workerId)
            *outWorker = &*registration->waitingWorker;
        else if (registration->installingWorker && registration->installingWorker->identifier == workerId)
            *outWorker = &*registration->installingWorker;
        else
            *outWorker = nullptr;
    }
    return registration;
}

void MonelSWClientConnection::rebuildOriginIndex()
{
    m_originsWithRegistrations.clear();
    for (const auto& registration : m_registrationsById.values()) {
        m_originsWithRegistrations.add(registration->key.topOrigin());
        m_originsWithRegistrations.add(WebCore::SecurityOriginData::fromURL(registration->scopeURL));
    }
}

void MonelSWClientConnection::transitionWorkerState(StoredRegistration& registration, StoredWorker& worker, WebCore::ServiceWorkerState nextState)
{
    if (worker.state == nextState)
        return;
    worker.state = nextState;
    updateWorkerState(worker.identifier, nextState);
    if (m_callbacks.onStateChanged)
        m_callbacks.onStateChanged(registration.identifier.toUInt64(), worker.identifier.toUInt64(), nextState);
}

HashSet<WebCore::ScriptExecutionContextIdentifier> MonelSWClientConnection::collectMatchingClientIds(const StoredRegistration& registration) const
{
    HashSet<WebCore::ScriptExecutionContextIdentifier> matching;
    for (const auto& [clientId, client] : m_clients) {
        if (client && registration.key.isMatching(client->origin.topOrigin, client->url))
            matching.add(clientId);
    }
    return matching;
}

void MonelSWClientConnection::resolveReadyWaitersForRegistration(const StoredRegistration& registration)
{
    if (!registration.activeWorker)
        return;

    Vector<ReadyWaiter> remaining;
    Vector<WhenRegistrationReadyCallback> toInvoke;
    for (auto& waiter : m_readyWaiters) {
        if (registration.key.isMatching(waiter.topOrigin, waiter.clientURL))
            toInvoke.append(WTF::move(waiter.callback));
        else
            remaining.append(WTF::move(waiter));
    }
    m_readyWaiters = WTF::move(remaining);

    for (auto& callback : toInvoke) {
        if (callback)
            callback(toRegistrationData(registration));
    }
}

void MonelSWClientConnection::driveWorkerLifecycleToActivated(WebCore::ServiceWorkerRegistrationIdentifier registrationId, WebCore::ServiceWorkerIdentifier workerId)
{
    WTF::RunLoop::mainSingleton().dispatch([this, protectedThis = Ref { *this }, registrationId, workerId] {
        if (m_shutdown)
            return;

        auto* registration = findRegistrationById(registrationId);
        if (!registration || !registration->installingWorker || registration->installingWorker->identifier != workerId)
            return;

        // 1. Installing -> Installed (Waiting)
        auto worker = WTF::move(*registration->installingWorker);
        registration->installingWorker = std::nullopt;
        updateRegistrationState(registrationId, WebCore::ServiceWorkerRegistrationState::Installing, std::nullopt);

        if (registration->waitingWorker) {
            auto oldWaiting = WTF::move(*registration->waitingWorker);
            transitionWorkerState(*registration, oldWaiting, WebCore::ServiceWorkerState::Redundant);
            m_registrationIdByWorkerId.remove(oldWaiting.identifier);
        }

        transitionWorkerState(*registration, worker, WebCore::ServiceWorkerState::Installed);
        registration->waitingWorker = WTF::move(worker);
        updateRegistrationState(registrationId, WebCore::ServiceWorkerRegistrationState::Waiting, toWorkerData(*registration->waitingWorker));

        // 2. Waiting -> Activating -> Activated
        WTF::RunLoop::mainSingleton().dispatch([this, protectedThis = Ref { *this }, registrationId, workerId] {
            if (m_shutdown)
                return;

            auto* reg = findRegistrationById(registrationId);
            if (!reg || !reg->waitingWorker || reg->waitingWorker->identifier != workerId)
                return;

            auto activatingWorker = WTF::move(*reg->waitingWorker);
            reg->waitingWorker = std::nullopt;
            updateRegistrationState(registrationId, WebCore::ServiceWorkerRegistrationState::Waiting, std::nullopt);

            if (reg->activeWorker) {
                auto oldActive = WTF::move(*reg->activeWorker);
                transitionWorkerState(*reg, oldActive, WebCore::ServiceWorkerState::Redundant);
                m_registrationIdByWorkerId.remove(oldActive.identifier);
            }

            transitionWorkerState(*reg, activatingWorker, WebCore::ServiceWorkerState::Activating);
            reg->activeWorker = WTF::move(activatingWorker);
            updateRegistrationState(registrationId, WebCore::ServiceWorkerRegistrationState::Active, toWorkerData(*reg->activeWorker));

            transitionWorkerState(*reg, *reg->activeWorker, WebCore::ServiceWorkerState::Activated);

            auto clientIds = collectMatchingClientIds(*reg);
            if (!clientIds.isEmpty()) {
                for (const auto& clientId : clientIds) {
                    if (auto it = m_clients.find(clientId); it != m_clients.end() && it->value)
                        it->value->controllerRegistrationId = registrationId;
                }
                notifyClientsOfControllerChange(clientIds, toWorkerData(*reg->activeWorker));
            }

            resolveReadyWaitersForRegistration(*reg);
        });
    });
}

bool MonelSWClientConnection::unregisterRegistrationById(WebCore::ServiceWorkerRegistrationIdentifier registrationId)
{
    auto it = m_registrationsById.find(registrationId);
    if (it == m_registrationsById.end())
        return false;

    auto registration = WTF::move(it->value);
    m_registrationsById.remove(it);
    m_registrationIdByKey.remove(registration->key);

    std::string scopeStr = toStdString(registration->scopeURL.string());
    auto affectedClients = collectMatchingClientIds(*registration);

    auto retireWorker = [&](std::optional<StoredWorker>& slot, WebCore::ServiceWorkerRegistrationState regState) {
        if (!slot)
            return;
        auto worker = WTF::move(*slot);
        slot = std::nullopt;
        m_registrationIdByWorkerId.remove(worker.identifier);
        updateRegistrationState(registrationId, regState, std::nullopt);
        transitionWorkerState(*registration, worker, WebCore::ServiceWorkerState::Redundant);
    };

    retireWorker(registration->installingWorker, WebCore::ServiceWorkerRegistrationState::Installing);
    retireWorker(registration->waitingWorker, WebCore::ServiceWorkerRegistrationState::Waiting);
    retireWorker(registration->activeWorker, WebCore::ServiceWorkerRegistrationState::Active);

    rebuildOriginIndex();
    cancelPendingInterceptsForRegistration(registrationId.toUInt64());

    if (!affectedClients.isEmpty()) {
        for (const auto& clientId : affectedClients) {
            if (auto clientIt = m_clients.find(clientId); clientIt != m_clients.end() && clientIt->value && clientIt->value->controllerRegistrationId == registrationId)
                clientIt->value->controllerRegistrationId = std::nullopt;
        }
        notifyClientsOfControllerChange(affectedClients, std::nullopt);
    }

    if (m_callbacks.onUnregister)
        m_callbacks.onUnregister(registrationId.toUInt64(), scopeStr);

    return true;
}

// --- Host hydration & remote sync ---

uint64_t MonelSWClientConnection::hydrateRegistration(const MonelSwRegistrationRecord& record)
{
    URL scopeURL { fromStdString(record.scopeUrl) };
    URL scriptURL { fromStdString(record.scriptUrl) };
    if (!isSupportedServiceWorkerScheme(scopeURL) || !isSupportedServiceWorkerScheme(scriptURL))
        return 0;

    URL topOriginURL { fromStdString(record.topOrigin) };
    auto topOrigin = topOriginURL.isValid()
        ? WebCore::SecurityOriginData::fromURL(topOriginURL)
        : WebCore::SecurityOriginData::fromURL(scopeURL);
    WebCore::ServiceWorkerRegistrationKey key { WTF::move(topOrigin), URL { scopeURL } };

    auto registrationId = WebCore::ServiceWorkerRegistrationIdentifier::generate();
    auto workerId = WebCore::ServiceWorkerIdentifier::generate();

    auto registration = makeUnique<StoredRegistration>(
        registrationId,
        key.isolatedCopy(),
        scopeURL.isolatedCopy(),
        record.updateViaCache,
        WallTime::now());

    StoredWorker worker {
        workerId,
        registrationId,
        scriptURL.isolatedCopy(),
        WebCore::ServiceWorkerState::Activated,
        record.workerType,
        { }
    };
    registration->activeWorker = WTF::move(worker);

    if (auto existingIt = m_registrationIdByKey.find(key); existingIt != m_registrationIdByKey.end())
        unregisterRegistrationById(existingIt->value);

    m_registrationIdByKey.set(key.isolatedCopy(), registrationId);
    m_registrationIdByWorkerId.set(workerId, registrationId);
    m_registrationsById.set(registrationId, WTF::move(registration));
    rebuildOriginIndex();
    return registrationId.toUInt64();
}

bool MonelSWClientConnection::applyRemoteWorkerState(uint64_t rawWorkerId, WebCore::ServiceWorkerState state)
{
    if (!rawWorkerId)
        return false;
    for (const auto& [workerId, regId] : m_registrationIdByWorkerId) {
        if (workerId.toUInt64() != rawWorkerId)
            continue;
        StoredWorker* worker = nullptr;
        auto* registration = findRegistrationByWorkerId(workerId, &worker);
        if (!registration || !worker)
            return false;
        transitionWorkerState(*registration, *worker, state);
        return true;
    }
    return false;
}

bool MonelSWClientConnection::deliverMessageToClient(
    WebCore::ScriptExecutionContextIdentifier destinationContextIdentifier,
    uint64_t rawSourceWorkerId,
    std::vector<uint8_t>&& wireBytes,
    const WebCore::SecurityOriginData& sourceOrigin)
{
    if (m_shutdown || wireBytes.size() > MonelServiceWorkerCallbacks::kMaxPostMessageBytes)
        return false;

    std::optional<WebCore::ServiceWorkerData> sourceData;
    for (const auto& [workerId, regId] : m_registrationIdByWorkerId) {
        if (workerId.toUInt64() != rawSourceWorkerId)
            continue;
        StoredWorker* worker = nullptr;
        if (findRegistrationByWorkerId(workerId, &worker) && worker)
            sourceData = toWorkerData(*worker);
        break;
    }
    if (!sourceData)
        return false;

    Vector<uint8_t> wtfBytes;
    wtfBytes.reserveInitialCapacity(wireBytes.size());
    if (!wireBytes.empty())
        wtfBytes.append(std::span<const uint8_t>(wireBytes.data(), wireBytes.size()));

    WebCore::MessageWithMessagePorts message;
    message.message = WebCore::SerializedScriptValue::createFromWireBytes(WTF::move(wtfBytes));
    postMessageToServiceWorkerClient(destinationContextIdentifier, WTF::move(message), WTF::move(*sourceData), sourceOrigin);
    return true;
}

// --- Fetch interception API ---

std::optional<MonelSwFetchMatch> MonelSWClientConnection::matchFetchIntercept(
    const WebCore::SecurityOriginData& topOrigin,
    const WebCore::ResourceRequest& request,
    const WebCore::FetchOptions& options) const
{
    if (m_shutdown)
        return std::nullopt;

    const auto& url = request.url();
    if (!isSupportedServiceWorkerScheme(url))
        return std::nullopt;

    const auto* registration = findBestMatchingRegistration(topOrigin, url);
    if (!registration || !registration->activeWorker)
        return std::nullopt;
    if (registration->activeWorker->state != WebCore::ServiceWorkerState::Activated
        && registration->activeWorker->state != WebCore::ServiceWorkerState::Activating) {
        return std::nullopt;
    }

    MonelSwFetchMatch match;
    match.registrationId = registration->identifier.toUInt64();
    match.workerId = registration->activeWorker->identifier.toUInt64();
    match.scopeUrl = toStdString(registration->scopeURL.string());
    match.scriptUrl = toStdString(registration->activeWorker->scriptURL.string());
    match.action = MonelSwFetchAction::FetchEvent;
    match.navigationPreloadEnabled = registration->navigationPreloadState.enabled;
    match.navigationPreloadHeader = toStdString(registration->navigationPreloadState.headerValue);

    for (const auto& route : registration->routes) {
        if (matchStaticRouteCondition(route.pathnamePrefix, route.requestMethod, route.requestMode, route.requestDestination, request, options)) {
            match.action = route.action;
            match.cacheName = route.cacheName;
            break;
        }
    }
    return match;
}

bool MonelSWClientConnection::dispatchFetchIntercept(MonelSwFetchRequest request, MonelSwFetchCompletion&& completion)
{
    if (m_shutdown || !m_callbacks.onFetchIntercept)
        return false;

    uint64_t interceptId = m_nextInterceptId++;
    request.interceptId = interceptId;

    PendingIntercept pending;
    pending.interceptId = interceptId;
    pending.pageId = request.pageId;
    pending.registrationId = request.registrationId;
    pending.completion = WTF::move(completion);
    m_pendingIntercepts.emplace(interceptId, std::move(pending));

    bool accepted = m_callbacks.onFetchIntercept(request, [this, protectedThis = Ref { *this }, interceptId](MonelSwFetchResponse&& response) {
        resolveFetchIntercept(interceptId, WTF::move(response));
    });

    if (!accepted) {
        m_pendingIntercepts.erase(interceptId);
        return false;
    }
    return true;
}

bool MonelSWClientConnection::resolveFetchIntercept(uint64_t interceptId, MonelSwFetchResponse&& response)
{
    auto it = m_pendingIntercepts.find(interceptId);
    if (it == m_pendingIntercepts.end())
        return false;
    auto completion = std::move(it->second.completion);
    m_pendingIntercepts.erase(it);
    if (completion)
        completion(WTF::move(response));
    return true;
}

void MonelSWClientConnection::cancelPendingInterceptsForPage(uint64_t pageId)
{
    std::vector<MonelSwFetchCompletion> cancelled;
    for (auto it = m_pendingIntercepts.begin(); it != m_pendingIntercepts.end(); ) {
        if (it->second.pageId == pageId) {
            cancelled.push_back(std::move(it->second.completion));
            it = m_pendingIntercepts.erase(it);
        } else
            ++it;
    }
    for (auto& cb : cancelled) {
        if (cb)
            cb(MonelSwFetchResponse { });
    }
}

void MonelSWClientConnection::cancelPendingInterceptsForRegistration(uint64_t registrationId)
{
    std::vector<MonelSwFetchCompletion> cancelled;
    for (auto it = m_pendingIntercepts.begin(); it != m_pendingIntercepts.end(); ) {
        if (it->second.registrationId == registrationId) {
            cancelled.push_back(std::move(it->second.completion));
            it = m_pendingIntercepts.erase(it);
        } else
            ++it;
    }
    for (auto& cb : cancelled) {
        if (cb)
            cb(MonelSwFetchResponse { });
    }
}

std::vector<MonelSwRegistrationRecord> MonelSWClientConnection::listRegistrations() const
{
    std::vector<MonelSwRegistrationRecord> out;
    out.reserve(m_registrationsById.size());
    for (const auto& registration : m_registrationsById.values()) {
        if (registration->activeWorker)
            out.push_back(toHostRecord(*registration, *registration->activeWorker));
        else if (registration->waitingWorker)
            out.push_back(toHostRecord(*registration, *registration->waitingWorker));
        else if (registration->installingWorker)
            out.push_back(toHostRecord(*registration, *registration->installingWorker));
    }
    return out;
}

void MonelSWClientConnection::terminateWorker(WebCore::ServiceWorkerIdentifier workerId, CompletionHandler<void()>&& completionHandler)
{
    StoredWorker* worker = nullptr;
    if (auto* registration = findRegistrationByWorkerId(workerId, &worker); registration && worker)
        transitionWorkerState(*registration, *worker, WebCore::ServiceWorkerState::Redundant);
    completionHandler();
}

// --- WebCore::SWClientConnection overrides ---

void MonelSWClientConnection::scheduleJobInServer(const WebCore::ServiceWorkerJobData& jobData)
{
    if (m_shutdown) {
        jobRejectedInServer(jobData.identifier().jobIdentifier, WebCore::ExceptionData { WebCore::ExceptionCode::InvalidStateError, "ServiceWorker connection is closed"_s });
        return;
    }

    auto jobId = jobData.identifier().jobIdentifier;
    auto regKey = jobData.registrationKey();
    auto updateViaCache = jobData.registrationOptions
        ? jobData.registrationOptions->updateViaCache
        : WebCore::ServiceWorkerUpdateViaCache::Imports;

    auto pending = makeUnique<PendingJob>(PendingJob {
        jobId,
        regKey.isolatedCopy(),
        jobData.scriptURL.isolatedCopy(),
        jobData.scopeURL.isolatedCopy(),
        jobData.topOrigin.isolatedCopy(),
        jobData.sourceContext,
        jobData.workerType,
        jobData.type,
        updateViaCache
    });

    auto keyCopy = regKey.isolatedCopy();
    auto jobType = pending->type;
    auto scriptURL = pending->scriptURL.isolatedCopy();
    auto scopeURL = pending->scopeURL.isolatedCopy();

    m_pendingJobs.set(jobId, WTF::move(pending));

    // Defer onto next RunLoop turn so ServiceWorkerContainer has finished inserting
    // the ServiceWorkerJob into its job map before callbacks execute.
    WTF::RunLoop::mainSingleton().dispatch([this, protectedThis = Ref { *this }, jobId, key = WTF::move(keyCopy), jobType, updateViaCache, scriptURL = WTF::move(scriptURL), scopeURL = WTF::move(scopeURL)]() mutable {
        if (m_shutdown || !m_pendingJobs.contains(jobId))
            return;

        if (jobType == WebCore::ServiceWorkerJobType::Unregister) {
            m_pendingJobs.remove(jobId);
            if (auto it = m_registrationIdByKey.find(key); it != m_registrationIdByKey.end())
                unregisterRegistrationById(it->value);
            return;
        }

        if (!isSupportedServiceWorkerScheme(scriptURL) || !isSupportedServiceWorkerScheme(scopeURL)) {
            m_pendingJobs.remove(jobId);
            jobRejectedInServer(jobId, WebCore::ExceptionData { WebCore::ExceptionCode::SecurityError, "ServiceWorker requires an HTTP(S) script and scope URL"_s });
            return;
        }

        // Delegate script fetch back to WebCore's ServiceWorkerJob, which loads the
        // script through MonelLoaderStrategy -> Process-1 Zenwave (preserving heel::DenyAll).
        startScriptFetchForServer(jobId, WTF::move(key), cachePolicyForUpdateViaCache(updateViaCache));
    });
}

void MonelSWClientConnection::finishFetchingScriptInServer(
    const WebCore::ServiceWorkerJobDataIdentifier& jobDataIdentifier,
    WebCore::ServiceWorkerRegistrationKey&& registrationKey,
    WebCore::WorkerFetchResult&& fetchResult)
{
    auto jobId = jobDataIdentifier.jobIdentifier;
    auto jobIt = m_pendingJobs.find(jobId);
    if (jobIt == m_pendingJobs.end() || !jobIt->value)
        return;

    auto jobPtr = WTF::move(jobIt->value);
    m_pendingJobs.remove(jobIt);
    PendingJob& job = *jobPtr;

    if (m_shutdown) {
        jobRejectedInServer(jobId, WebCore::ExceptionData { WebCore::ExceptionCode::InvalidStateError, "ServiceWorker connection is closed"_s });
        return;
    }

    if (!fetchResult.error.isNull()) {
        auto code = fetchResult.error.isAccessControl() ? WebCore::ExceptionCode::SecurityError : WebCore::ExceptionCode::TypeError;
        String message = fetchResult.error.localizedDescription();
        if (message.isEmpty())
            message = "Failed to fetch ServiceWorker script"_s;
        jobRejectedInServer(jobId, WebCore::ExceptionData { code, WTF::move(message) });
        return;
    }

    if (fetchResult.script.size() > MonelServiceWorkerCallbacks::kMaxScriptBytes) {
        jobRejectedInServer(jobId, WebCore::ExceptionData { WebCore::ExceptionCode::TypeError, "ServiceWorker script exceeds maximum size limit"_s });
        return;
    }

    std::string scriptSource = extractScriptSource(fetchResult.script, MonelServiceWorkerCallbacks::kMaxScriptBytes);
    WallTime now = WallTime::now();

    StoredRegistration* registration = nullptr;
    if (auto existingIt = m_registrationIdByKey.find(registrationKey); existingIt != m_registrationIdByKey.end())
        registration = findRegistrationById(existingIt->value);

    // For Update jobs where the script source is byte-identical to the active worker,
    // simply refresh lastUpdateTime and resolve with the existing registration.
    if (registration && job.type == WebCore::ServiceWorkerJobType::Update && registration->activeWorker
        && registration->activeWorker->scriptURL == job.scriptURL
        && registration->activeWorker->scriptSource == scriptSource) {
        registration->lastUpdateTime = now;
        setRegistrationLastUpdateTime(registration->identifier, now);
        registrationJobResolvedInServer(jobId, toRegistrationData(*registration), WebCore::ShouldNotifyWhenResolved::No);
        return;
    }

    if (!registration) {
        auto regId = WebCore::ServiceWorkerRegistrationIdentifier::generate();
        auto newReg = makeUnique<StoredRegistration>(
            regId,
            registrationKey.isolatedCopy(),
            job.scopeURL.isolatedCopy(),
            job.updateViaCache,
            now);
        registration = newReg.get();
        m_registrationIdByKey.set(registrationKey.isolatedCopy(), regId);
        m_registrationsById.set(regId, WTF::move(newReg));
        rebuildOriginIndex();
    } else {
        registration->lastUpdateTime = now;
        if (registration->updateViaCache != job.updateViaCache) {
            registration->updateViaCache = job.updateViaCache;
            setRegistrationUpdateViaCache(registration->identifier, job.updateViaCache);
        }
        setRegistrationLastUpdateTime(registration->identifier, now);
    }

    if (registration->installingWorker) {
        auto oldInstalling = WTF::move(*registration->installingWorker);
        registration->installingWorker = std::nullopt;
        m_registrationIdByWorkerId.remove(oldInstalling.identifier);
        transitionWorkerState(*registration, oldInstalling, WebCore::ServiceWorkerState::Redundant);
    }

    auto workerId = WebCore::ServiceWorkerIdentifier::generate();
    StoredWorker worker {
        workerId,
        registration->identifier,
        job.scriptURL.isolatedCopy(),
        WebCore::ServiceWorkerState::Installing,
        job.workerType,
        scriptSource
    };

    m_registrationIdByWorkerId.set(workerId, registration->identifier);
    registration->installingWorker = WTF::move(worker);

    if (m_callbacks.onRegister)
        m_callbacks.onRegister(toHostRecord(*registration, *registration->installingWorker), scriptSource);
    if (m_callbacks.onStateChanged)
        m_callbacks.onStateChanged(registration->identifier.toUInt64(), workerId.toUInt64(), WebCore::ServiceWorkerState::Installing);

    auto registrationData = toRegistrationData(*registration);
    auto regId = registration->identifier;
    auto installingData = toWorkerData(*registration->installingWorker);

    registrationJobResolvedInServer(jobId, WTF::move(registrationData), WebCore::ShouldNotifyWhenResolved::Yes);
    updateRegistrationState(regId, WebCore::ServiceWorkerRegistrationState::Installing, installingData);
    updateWorkerState(workerId, WebCore::ServiceWorkerState::Installing);
    fireUpdateFoundEvent(regId);

    driveWorkerLifecycleToActivated(regId, workerId);
}

void MonelSWClientConnection::matchRegistration(WebCore::SecurityOriginData&& topOrigin, const URL& clientURL, RegistrationCallback&& callback)
{
    if (m_shutdown) {
        callback(std::nullopt);
        return;
    }
    if (auto* registration = findBestMatchingRegistration(topOrigin, clientURL))
        callback(toRegistrationData(*registration));
    else
        callback(std::nullopt);
}

void MonelSWClientConnection::getRegistrations(WebCore::SecurityOriginData&& topOrigin, const URL& clientURL, GetRegistrationsCallback&& callback)
{
    Vector<WebCore::ServiceWorkerRegistrationData> results;
    if (!m_shutdown) {
        auto clientOrigin = WebCore::SecurityOriginData::fromURL(clientURL);
        for (const auto& registration : m_registrationsById.values()) {
            if (registration->key.topOrigin() == topOrigin && WebCore::SecurityOriginData::fromURL(registration->scopeURL) == clientOrigin)
                results.append(toRegistrationData(*registration));
        }
    }
    callback(WTF::move(results));
}

void MonelSWClientConnection::whenRegistrationReady(const WebCore::SecurityOriginData& topOrigin, const URL& clientURL, WhenRegistrationReadyCallback&& callback)
{
    if (m_shutdown || !callback)
        return;

    if (auto* registration = findBestMatchingRegistration(topOrigin, clientURL); registration && registration->activeWorker) {
        auto data = toRegistrationData(*registration);
        WTF::RunLoop::mainSingleton().dispatch([callback = WTF::move(callback), data = WTF::move(data)]() mutable {
            callback(WTF::move(data));
        });
        return;
    }

    m_readyWaiters.append(ReadyWaiter { topOrigin.isolatedCopy(), clientURL.isolatedCopy(), WTF::move(callback) });
}

void MonelSWClientConnection::addServiceWorkerRegistrationInServer(WebCore::ServiceWorkerRegistrationIdentifier registrationId)
{
    if (auto* registration = findRegistrationById(registrationId))
        ++registration->clientRegistrationRefs;
}

void MonelSWClientConnection::removeServiceWorkerRegistrationInServer(WebCore::ServiceWorkerRegistrationIdentifier registrationId)
{
    if (auto* registration = findRegistrationById(registrationId); registration && registration->clientRegistrationRefs > 0)
        --registration->clientRegistrationRefs;
}

void MonelSWClientConnection::scheduleUnregisterJobInServer(
    WebCore::ServiceWorkerRegistrationIdentifier registrationId,
    WebCore::ServiceWorkerOrClientIdentifier,
    CompletionHandler<void(WebCore::ExceptionOr<bool>&&)>&& completionHandler)
{
    if (m_shutdown) {
        completionHandler(false);
        return;
    }
    bool unregistered = unregisterRegistrationById(registrationId);
    completionHandler(unregistered);
}

void MonelSWClientConnection::registerServiceWorkerInServer(WebCore::ServiceWorkerIdentifier)
{
}

void MonelSWClientConnection::unregisterServiceWorkerInServer(WebCore::ServiceWorkerIdentifier)
{
}

void MonelSWClientConnection::didResolveRegistrationPromise(const WebCore::ServiceWorkerRegistrationKey&)
{
}

void MonelSWClientConnection::postMessageToServiceWorker(
    WebCore::ServiceWorkerIdentifier destination,
    WebCore::MessageWithMessagePorts&& message,
    const WebCore::ServiceWorkerOrClientIdentifier& source)
{
    if (m_shutdown || !m_callbacks.onPostMessage)
        return;

    StoredWorker* worker = nullptr;
    auto* registration = findRegistrationByWorkerId(destination, &worker);
    if (!registration || !worker)
        return;

    MonelSwPostMessagePayload payload;
    payload.destinationWorkerId = destination.toUInt64();
    payload.registrationId = registration->identifier.toUInt64();
    payload.scriptUrl = toStdString(worker->scriptURL.string());
    payload.transferredPortCount = static_cast<uint32_t>(message.transferredPorts.size());

    WTF::switchOn(source, [&](WebCore::ScriptExecutionContextIdentifier clientId) {
        if (auto it = m_clients.find(clientId); it != m_clients.end() && it->value)
            payload.sourceOrigin = toStdString(it->value->origin.clientOrigin.toString());
    }, [&](WebCore::ServiceWorkerIdentifier sourceWorkerId) {
        StoredWorker* srcWorker = nullptr;
        if (findRegistrationByWorkerId(sourceWorkerId, &srcWorker) && srcWorker)
            payload.sourceOrigin = toStdString(WebCore::SecurityOriginData::fromURL(srcWorker->scriptURL).toString());
    });

    if (message.message) {
        const auto& wireBytes = message.message->wireBytes();
        if (wireBytes.size() > MonelServiceWorkerCallbacks::kMaxPostMessageBytes)
            return;
        payload.wireBytes.assign(wireBytes.begin(), wireBytes.end());
    }

    m_callbacks.onPostMessage(payload);
}

WebCore::SWServerConnectionIdentifier MonelSWClientConnection::serverConnectionIdentifier() const
{
    return m_serverConnectionIdentifier;
}

bool MonelSWClientConnection::mayHaveServiceWorkerRegisteredForOrigin(const WebCore::SecurityOriginData& origin) const
{
    return m_originsWithRegistrations.contains(origin);
}

void MonelSWClientConnection::registerServiceWorkerClient(
    const WebCore::ClientOrigin& clientOrigin,
    WebCore::ServiceWorkerClientData&& clientData,
    const std::optional<WebCore::ServiceWorkerRegistrationIdentifier>& controllingRegistration,
    String&&)
{
    if (m_shutdown)
        return;
    auto client = makeUnique<RegisteredClient>(RegisteredClient {
        clientOrigin.isolatedCopy(),
        clientData.url.isolatedCopy(),
        controllingRegistration
    });
    m_clients.set(clientData.identifier, WTF::move(client));
}

void MonelSWClientConnection::unregisterServiceWorkerClient(WebCore::ScriptExecutionContextIdentifier clientId)
{
    m_clients.remove(clientId);
}

void MonelSWClientConnection::subscribeToPushService(WebCore::ServiceWorkerRegistrationIdentifier, const Vector<uint8_t>&, SubscribeToPushServiceCallback&& callback)
{
    callback(WebCore::Exception { WebCore::ExceptionCode::NotSupportedError, "Web Push is not enabled in Monel"_s });
}

void MonelSWClientConnection::unsubscribeFromPushService(WebCore::ServiceWorkerRegistrationIdentifier, WebCore::PushSubscriptionIdentifier, UnsubscribeFromPushServiceCallback&& callback)
{
    callback(false);
}

void MonelSWClientConnection::getPushSubscription(WebCore::ServiceWorkerRegistrationIdentifier, GetPushSubscriptionCallback&& callback)
{
    callback(std::optional<WebCore::PushSubscriptionData> { std::nullopt });
}

void MonelSWClientConnection::getPushPermissionState(WebCore::ServiceWorkerRegistrationIdentifier, GetPushPermissionStateCallback&& callback)
{
    callback(WebCore::PushPermissionState::Denied);
}

#if ENABLE(NOTIFICATION_EVENT)
void MonelSWClientConnection::getNotifications(const URL&, const String&, GetNotificationsCallback&& callback)
{
    callback(Vector<WebCore::NotificationData> { });
}
#endif

void MonelSWClientConnection::enableNavigationPreload(WebCore::ServiceWorkerRegistrationIdentifier registrationId, ExceptionOrVoidCallback&& callback)
{
    auto* registration = findRegistrationById(registrationId);
    if (!registration) {
        callback(WebCore::Exception { WebCore::ExceptionCode::InvalidStateError, "ServiceWorker registration not found"_s });
        return;
    }
    registration->navigationPreloadState.enabled = true;
    callback({ });
}

void MonelSWClientConnection::disableNavigationPreload(WebCore::ServiceWorkerRegistrationIdentifier registrationId, ExceptionOrVoidCallback&& callback)
{
    auto* registration = findRegistrationById(registrationId);
    if (!registration) {
        callback(WebCore::Exception { WebCore::ExceptionCode::InvalidStateError, "ServiceWorker registration not found"_s });
        return;
    }
    registration->navigationPreloadState.enabled = false;
    callback({ });
}

void MonelSWClientConnection::setNavigationPreloadHeaderValue(WebCore::ServiceWorkerRegistrationIdentifier registrationId, String&& headerValue, ExceptionOrVoidCallback&& callback)
{
    auto* registration = findRegistrationById(registrationId);
    if (!registration) {
        callback(WebCore::Exception { WebCore::ExceptionCode::InvalidStateError, "ServiceWorker registration not found"_s });
        return;
    }
    registration->navigationPreloadState.headerValue = WTF::move(headerValue);
    callback({ });
}

void MonelSWClientConnection::getNavigationPreloadState(WebCore::ServiceWorkerRegistrationIdentifier registrationId, ExceptionOrNavigationPreloadStateCallback&& callback)
{
    auto* registration = findRegistrationById(registrationId);
    if (!registration) {
        callback(WebCore::Exception { WebCore::ExceptionCode::InvalidStateError, "ServiceWorker registration not found"_s });
        return;
    }
    callback(registration->navigationPreloadState.isolatedCopy());
}

void MonelSWClientConnection::startBackgroundFetch(WebCore::ServiceWorkerRegistrationIdentifier, const String&, Vector<WebCore::BackgroundFetchRequest>&&, WebCore::BackgroundFetchOptions&&, ExceptionOrBackgroundFetchInformationCallback&& callback)
{
    callback(WebCore::Exception { WebCore::ExceptionCode::NotSupportedError, "Background Fetch is not enabled in Monel"_s });
}

void MonelSWClientConnection::backgroundFetchInformation(WebCore::ServiceWorkerRegistrationIdentifier, const String&, ExceptionOrBackgroundFetchInformationCallback&& callback)
{
    callback(std::optional<WebCore::BackgroundFetchInformation> { std::nullopt });
}

void MonelSWClientConnection::backgroundFetchIdentifiers(WebCore::ServiceWorkerRegistrationIdentifier, BackgroundFetchIdentifiersCallback&& callback)
{
    callback(Vector<String> { });
}

void MonelSWClientConnection::abortBackgroundFetch(WebCore::ServiceWorkerRegistrationIdentifier, const String&, AbortBackgroundFetchCallback&& callback)
{
    callback(false);
}

void MonelSWClientConnection::matchBackgroundFetch(WebCore::ServiceWorkerRegistrationIdentifier, const String&, WebCore::RetrieveRecordsOptions&&, MatchBackgroundFetchCallback&& callback)
{
    callback(Vector<WebCore::BackgroundFetchRecordInformation> { });
}

void MonelSWClientConnection::retrieveRecordResponse(WebCore::BackgroundFetchRecordIdentifier, RetrieveRecordResponseCallback&& callback)
{
    callback(WebCore::Exception { WebCore::ExceptionCode::NotSupportedError, "Background Fetch is not enabled in Monel"_s });
}

void MonelSWClientConnection::retrieveRecordResponseBody(WebCore::BackgroundFetchRecordIdentifier, RetrieveRecordResponseBodyCallback&& callback)
{
    callback(makeUnexpected(WebCore::ResourceError { WebCore::errorDomainWebKitInternal, 0, { }, "Background Fetch is not enabled in Monel"_s }));
}

void MonelSWClientConnection::addCookieChangeSubscriptions(WebCore::ServiceWorkerRegistrationIdentifier registrationId, Vector<WebCore::CookieChangeSubscription>&& subscriptions, ExceptionOrVoidCallback&& callback)
{
    auto* registration = findRegistrationById(registrationId);
    if (!registration) {
        callback(WebCore::Exception { WebCore::ExceptionCode::InvalidStateError, "ServiceWorker registration not found"_s });
        return;
    }
    for (auto& sub : subscriptions)
        registration->cookieSubscriptions.push_back(WTF::move(sub));
    callback({ });
}

void MonelSWClientConnection::removeCookieChangeSubscriptions(WebCore::ServiceWorkerRegistrationIdentifier registrationId, Vector<WebCore::CookieChangeSubscription>&& subscriptions, ExceptionOrVoidCallback&& callback)
{
    auto* registration = findRegistrationById(registrationId);
    if (!registration) {
        callback(WebCore::Exception { WebCore::ExceptionCode::InvalidStateError, "ServiceWorker registration not found"_s });
        return;
    }
    for (const auto& target : subscriptions) {
        auto& list = registration->cookieSubscriptions;
        list.erase(std::remove_if(list.begin(), list.end(), [&](const WebCore::CookieChangeSubscription& existing) {
            return existing.name == target.name && existing.url == target.url;
        }), list.end());
    }
    callback({ });
}

void MonelSWClientConnection::cookieChangeSubscriptions(WebCore::ServiceWorkerRegistrationIdentifier registrationId, ExceptionOrCookieChangeSubscriptionsCallback&& callback)
{
    auto* registration = findRegistrationById(registrationId);
    if (!registration) {
        callback(WebCore::Exception { WebCore::ExceptionCode::InvalidStateError, "ServiceWorker registration not found"_s });
        return;
    }
    Vector<WebCore::CookieChangeSubscription> result;
    result.reserveInitialCapacity(registration->cookieSubscriptions.size());
    for (const auto& sub : registration->cookieSubscriptions)
        result.append(sub.isolatedCopy());
    callback(WTF::move(result));
}

Ref<MonelSWClientConnection::AddRoutePromise> MonelSWClientConnection::addRoutes(WebCore::ServiceWorkerRegistrationIdentifier registrationId, Vector<WebCore::ServiceWorkerRoute>&& routes)
{
    auto* registration = findRegistrationById(registrationId);
    if (!registration)
        return AddRoutePromise::createAndReject(WebCore::ExceptionData { WebCore::ExceptionCode::InvalidStateError, "ServiceWorker registration not found"_s });

    if (registration->routes.size() + routes.size() > MonelServiceWorkerCallbacks::kMaxRoutesPerRegistration)
        return AddRoutePromise::createAndReject(WebCore::ExceptionData { WebCore::ExceptionCode::TypeError, "ServiceWorker route count exceeds maximum limit"_s });

    for (const auto& route : routes) {
        StoredRoute stored;
        if (route.condition.urlPattern && !route.condition.urlPattern->pathname.isEmpty())
            stored.pathnamePrefix = toStdString(route.condition.urlPattern->pathname);
        if (!route.condition.requestMethod.isEmpty())
            stored.requestMethod = toStdString(route.condition.requestMethod);
        stored.requestMode = route.condition.requestMode;
        stored.requestDestination = route.condition.requestDestination;

        WTF::switchOn(route.source, [&](const WebCore::RouterSourceDict& dict) {
            stored.action = MonelSwFetchAction::Cache;
            stored.cacheName = toStdString(dict.cacheName);
        }, [&](WebCore::RouterSourceEnum sourceEnum) {
            switch (sourceEnum) {
            case WebCore::RouterSourceEnum::Cache:
                stored.action = MonelSwFetchAction::Cache;
                break;
            case WebCore::RouterSourceEnum::FetchEvent:
                stored.action = MonelSwFetchAction::FetchEvent;
                break;
            case WebCore::RouterSourceEnum::Network:
                stored.action = MonelSwFetchAction::Network;
                break;
            case WebCore::RouterSourceEnum::RaceNetworkAndFetchHandler:
                stored.action = MonelSwFetchAction::RaceNetworkAndFetchHandler;
                break;
            }
        });

        registration->routes.push_back(std::move(stored));
    }

    return AddRoutePromise::createAndResolve();
}

// ============================================================================
// MonelServiceWorkerProvider
// ============================================================================

MonelServiceWorkerProvider& MonelServiceWorkerProvider::installSharedProvider(MonelServiceWorkerCallbacks&& callbacks)
{
    if (!g_sharedServiceWorkerProvider) {
        static std::unique_ptr<MonelServiceWorkerProvider> instance;
        instance = std::make_unique<MonelServiceWorkerProvider>(WTF::move(callbacks));
        g_sharedServiceWorkerProvider = instance.get();
        WebCore::ServiceWorkerProvider::setSharedProvider(*g_sharedServiceWorkerProvider);
    } else
        g_sharedServiceWorkerProvider->setCallbacks(WTF::move(callbacks));
    return *g_sharedServiceWorkerProvider;
}

MonelServiceWorkerProvider* MonelServiceWorkerProvider::sharedProvider()
{
    return g_sharedServiceWorkerProvider;
}

MonelServiceWorkerProvider::MonelServiceWorkerProvider(MonelServiceWorkerCallbacks&& callbacks)
    : m_initialCallbacks(WTF::move(callbacks))
{
}

MonelServiceWorkerProvider::~MonelServiceWorkerProvider()
{
    shutdown();
}

void MonelServiceWorkerProvider::setCallbacks(MonelServiceWorkerCallbacks&& callbacks)
{
    if (m_connection)
        m_connection->setCallbacks(WTF::move(callbacks));
    else
        m_initialCallbacks = WTF::move(callbacks);
}

void MonelServiceWorkerProvider::shutdown()
{
    if (m_connection)
        m_connection->shutdown();
}

MonelSWClientConnection& MonelServiceWorkerProvider::monelConnection()
{
    if (!m_connection)
        m_connection = MonelSWClientConnection::create(WTF::move(m_initialCallbacks));
    return *m_connection;
}

WebCore::SWClientConnection& MonelServiceWorkerProvider::serviceWorkerConnection()
{
    return monelConnection();
}

WebCore::SWClientConnection* MonelServiceWorkerProvider::existingServiceWorkerConnection()
{
    return m_connection.get();
}

void MonelServiceWorkerProvider::terminateWorkerForTesting(WebCore::ServiceWorkerIdentifier workerId, CompletionHandler<void()>&& completionHandler)
{
    if (m_connection)
        m_connection->terminateWorker(workerId, WTF::move(completionHandler));
    else
        completionHandler();
}

} // namespace Monel
