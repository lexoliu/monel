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

#include <WebCore/DOMCacheEngine.h>
#include <wtf/CrossThreadCopier.h>

namespace WTF {
template<> struct CrossThreadCopier<WebCore::DOMCacheEngine::CacheIdentifierOperationResult> {
    using Type = WebCore::DOMCacheEngine::CacheIdentifierOperationResult;
    static constexpr bool IsNeeded = true;
    static Type copy(const Type& value) { return value; }
};
} // namespace WTF

#include "MonelStorageProvider.h"

#include <WebCore/CacheQueryOptions.h>
#include <WebCore/DOMCacheEngine.h>
#include <WebCore/Document.h>
#include <WebCore/DocumentPage.h>
#include <WebCore/Exception.h>
#include <WebCore/ExceptionCode.h>
#include <WebCore/ExceptionOr.h>
#include <WebCore/IDBCursorInfo.h>
#include <WebCore/IDBDatabaseNameAndVersion.h>
#include <WebCore/IDBError.h>
#include <WebCore/IDBGetAllRecordsData.h>
#include <WebCore/IDBGetRecordData.h>
#include <WebCore/IDBIndexInfo.h>
#include <WebCore/IDBIterateCursorData.h>
#include <WebCore/IDBKeyData.h>
#include <WebCore/IDBKeyRangeData.h>
#include <WebCore/IDBObjectStoreInfo.h>
#include <WebCore/IDBOpenRequestData.h>
#include <WebCore/IDBRequestData.h>
#include <WebCore/IDBResultData.h>
#include <WebCore/IDBTransactionInfo.h>
#include <WebCore/IDBValue.h>
#include <WebCore/LocalFrame.h>
#include <WebCore/LocalFrameInlines.h>
#include <WebCore/Page.h>
#include <WebCore/PageConfiguration.h>
#include <WebCore/ProcessIdentifier.h>
#include <WebCore/RetrieveRecordsOptions.h>
#include <WebCore/SecurityOrigin.h>
#include <WebCore/Storage.h>
#include <WebCore/StorageEventDispatcher.h>
#include <WebCore/StorageMap.h>
#include <WebCore/StorageType.h>
#include <WebCore/UniqueIDBDatabaseConnection.h>
#include <algorithm>
#include <limits>
#include <wtf/CrossThreadCopier.h>
#include <wtf/MainThread.h>
#include <wtf/threads/BinarySemaphore.h>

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

unsigned clampQuotaToUnsigned(uint64_t quotaBytes)
{
    constexpr uint64_t maxUnsigned = std::numeric_limits<unsigned>::max();
    return static_cast<unsigned>(std::min<uint64_t>(quotaBytes, maxUnsigned));
}

uint64_t estimateStorageMapBytes(const WebCore::StorageMap& map)
{
    uint64_t total = 0;
    for (const auto& [key, value] : map.items())
        total += (static_cast<uint64_t>(key.length()) + static_cast<uint64_t>(value.length())) * sizeof(char16_t);
    return total;
}

uint64_t estimateCacheRecordBytes(const WebCore::DOMCacheEngine::Record& record)
{
    uint64_t total = record.responseBodySize;
    total += record.request.url().string().length();
    total += record.response.url().string().length();
    return total;
}

// ============================================================================
// MonelStorageArea + MonelStorageNamespace (localStorage & sessionStorage)
// ============================================================================

class MonelStorageArea final : public WebCore::StorageArea {
public:
    static Ref<MonelStorageArea> create(
        WebCore::StorageType storageType,
        Ref<WebCore::SecurityOrigin>&& origin,
        unsigned quotaBytes,
        std::shared_ptr<MonelStorageCallbacks> callbacks)
    {
        return adoptRef(*new MonelStorageArea(storageType, WTF::move(origin), quotaBytes, WTF::move(callbacks)));
    }

    ~MonelStorageArea() final = default;

    Ref<MonelStorageArea> cloneForSession() const
    {
        auto copy = create(m_storageType, m_origin->isolatedCopy(), m_storageMap.quota(), m_callbacks);
        HashMap<String, String> clonedItems;
        for (const auto& [key, value] : m_storageMap.items())
            clonedItems.set(key, value);
        copy->m_storageMap.importItems(WTF::move(clonedItems));
        copy->m_hydrated = true;
        return copy;
    }

    void hydrateFromHost(const std::vector<std::pair<std::string, std::string>>& entries)
    {
        HashMap<String, String> items;
        for (const auto& [key, value] : entries)
            items.set(fromStdString(key), fromStdString(value));
        m_storageMap.importItems(WTF::move(items));
        m_hydrated = true;
    }

    void applyRemoteSet(const String& key, const String& value)
    {
        ensureHydrated();
        String oldValue;
        bool quotaException = false;
        m_storageMap.setItem(key, value, oldValue, quotaException);
        if (!quotaException && oldValue != value && m_storageType == WebCore::StorageType::Local) {
            WebCore::StorageEventDispatcher::dispatchLocalStorageEvents(
                key,
                oldValue,
                value,
                nullptr,
                m_origin.get(),
                emptyString(),
                [](WebCore::Storage&) { return false; });
        }
    }

    void applyRemoteRemove(const String& key)
    {
        ensureHydrated();
        String oldValue;
        m_storageMap.removeItem(key, oldValue);
        if (!oldValue.isNull() && m_storageType == WebCore::StorageType::Local) {
            WebCore::StorageEventDispatcher::dispatchLocalStorageEvents(
                key,
                oldValue,
                String(),
                nullptr,
                m_origin.get(),
                emptyString(),
                [](WebCore::Storage&) { return false; });
        }
    }

    void applyRemoteClear()
    {
        ensureHydrated();
        if (!m_storageMap.length())
            return;
        m_storageMap.clear();
        if (m_storageType == WebCore::StorageType::Local) {
            WebCore::StorageEventDispatcher::dispatchLocalStorageEvents(
                String(),
                String(),
                String(),
                nullptr,
                m_origin.get(),
                emptyString(),
                [](WebCore::Storage&) { return false; });
        }
    }

    // WebCore::StorageArea
    unsigned length() final
    {
        ensureHydrated();
        return m_storageMap.length();
    }

    String key(unsigned index) final
    {
        ensureHydrated();
        return m_storageMap.key(index);
    }

    String item(const String& key) final
    {
        ensureHydrated();
        return m_storageMap.getItem(key);
    }

    void setItem(WebCore::LocalFrame& sourceFrame, const String& key, const String& value, bool& quotaException) final
    {
        ensureHydrated();
        String oldValue;
        m_storageMap.setItem(key, value, oldValue, quotaException);
        if (quotaException || oldValue == value)
            return;

        dispatchStorageEvent(sourceFrame, key, oldValue, value);

        if (m_storageType == WebCore::StorageType::Local && m_callbacks && m_callbacks->onLocalStorageSet)
            m_callbacks->onLocalStorageSet(toStdString(m_origin->toString()), toStdString(key), toStdString(value));
    }

    void removeItem(WebCore::LocalFrame& sourceFrame, const String& key) final
    {
        ensureHydrated();
        String oldValue;
        m_storageMap.removeItem(key, oldValue);
        if (oldValue.isNull())
            return;

        dispatchStorageEvent(sourceFrame, key, oldValue, String());

        if (m_storageType == WebCore::StorageType::Local && m_callbacks && m_callbacks->onLocalStorageRemove)
            m_callbacks->onLocalStorageRemove(toStdString(m_origin->toString()), toStdString(key));
    }

    void clear(WebCore::LocalFrame& sourceFrame) final
    {
        ensureHydrated();
        if (!m_storageMap.length())
            return;

        m_storageMap.clear();
        dispatchStorageEvent(sourceFrame, String(), String(), String());

        if (m_storageType == WebCore::StorageType::Local && m_callbacks && m_callbacks->onLocalStorageClear)
            m_callbacks->onLocalStorageClear(toStdString(m_origin->toString()));
    }

    bool contains(const String& key) final
    {
        ensureHydrated();
        return m_storageMap.contains(key);
    }

    WebCore::StorageType storageType() const final { return m_storageType; }

    size_t memoryBytesUsedByCache() final
    {
        return static_cast<size_t>(estimateStorageMapBytes(m_storageMap));
    }

    uint64_t estimatedUsageBytes() const
    {
        return estimateStorageMapBytes(m_storageMap);
    }

private:
    MonelStorageArea(
        WebCore::StorageType storageType,
        Ref<WebCore::SecurityOrigin>&& origin,
        unsigned quotaBytes,
        std::shared_ptr<MonelStorageCallbacks> callbacks)
        : m_storageType(storageType)
        , m_origin(WTF::move(origin))
        , m_storageMap(quotaBytes)
        , m_callbacks(WTF::move(callbacks))
    {
    }

    void ensureHydrated()
    {
        if (m_hydrated)
            return;
        m_hydrated = true;
        if (m_storageType != WebCore::StorageType::Local || !m_callbacks || !m_callbacks->onLocalStorageLoad)
            return;
        auto entries = m_callbacks->onLocalStorageLoad(toStdString(m_origin->toString()));
        if (entries.empty())
            return;
        HashMap<String, String> items;
        for (const auto& [key, value] : entries)
            items.set(fromStdString(key), fromStdString(value));
        m_storageMap.importItems(WTF::move(items));
    }

    void dispatchStorageEvent(WebCore::LocalFrame& sourceFrame, const String& key, const String& oldValue, const String& newValue)
    {
        String url;
        if (auto* document = sourceFrame.document())
            url = document->url().string();

        if (WebCore::isLocalStorage(m_storageType)) {
            WebCore::StorageEventDispatcher::dispatchLocalStorageEvents(
                key, oldValue, newValue, nullptr, m_origin.get(), url, [&sourceFrame](WebCore::Storage& storage) {
                    return storage.frame() == &sourceFrame;
                });
            return;
        }

        if (auto* page = sourceFrame.page()) {
            WebCore::StorageEventDispatcher::dispatchSessionStorageEvents(
                key, oldValue, newValue, *page, m_origin.get(), url, [&sourceFrame](WebCore::Storage& storage) {
                    return storage.frame() == &sourceFrame;
                });
        }
    }

    WebCore::StorageType m_storageType;
    Ref<WebCore::SecurityOrigin> m_origin;
    WebCore::StorageMap m_storageMap;
    std::shared_ptr<MonelStorageCallbacks> m_callbacks;
    bool m_hydrated { false };
};

class MonelStorageNamespace final : public WebCore::StorageNamespace {
public:
    static Ref<MonelStorageNamespace> create(
        WebCore::StorageType storageType,
        unsigned quotaBytes,
        PAL::SessionID sessionID,
        std::shared_ptr<MonelStorageCallbacks> callbacks,
        RefPtr<WebCore::SecurityOrigin> topLevelOrigin = nullptr)
    {
        return adoptRef(*new MonelStorageNamespace(storageType, quotaBytes, sessionID, WTF::move(callbacks), WTF::move(topLevelOrigin)));
    }

    ~MonelStorageNamespace() final = default;

    Ref<WebCore::StorageArea> storageArea(const WebCore::SecurityOrigin& origin) final
    {
        return ensureArea(origin.data());
    }

    const WebCore::SecurityOrigin* topLevelOrigin() const final
    {
        return m_topLevelOrigin.get();
    }

    Ref<WebCore::StorageNamespace> copy(WebCore::Page& newPage) final
    {
        auto cloned = create(m_storageType, m_quotaBytes, newPage.sessionID(), m_callbacks, m_topLevelOrigin);
        for (const auto& [originData, area] : m_areas)
            cloned->m_areas.set(originData, area->cloneForSession());
        return cloned;
    }

    PAL::SessionID sessionID() const final { return m_sessionID; }
    void setSessionIDForTesting(PAL::SessionID sessionID) final { m_sessionID = sessionID; }
    uint64_t storageAreaMapCountForTesting() const final { return m_areas.size(); }

    Ref<MonelStorageArea> ensureArea(const WebCore::SecurityOriginData& originData)
    {
        auto addResult = m_areas.ensure(originData, [&] {
            return MonelStorageArea::create(m_storageType, originData.securityOrigin(), m_quotaBytes, m_callbacks);
        });
        return addResult.iterator->value.copyRef();
    }

    MonelStorageArea* findArea(const WebCore::SecurityOriginData& originData) const
    {
        auto it = m_areas.find(originData);
        return it == m_areas.end() ? nullptr : it->value.ptr();
    }

    uint64_t estimatedUsageBytes(const WebCore::SecurityOriginData& originData) const
    {
        if (auto* area = findArea(originData))
            return area->estimatedUsageBytes();
        return 0;
    }

private:
    MonelStorageNamespace(
        WebCore::StorageType storageType,
        unsigned quotaBytes,
        PAL::SessionID sessionID,
        std::shared_ptr<MonelStorageCallbacks> callbacks,
        RefPtr<WebCore::SecurityOrigin> topLevelOrigin)
        : m_storageType(storageType)
        , m_quotaBytes(quotaBytes)
        , m_sessionID(sessionID)
        , m_callbacks(WTF::move(callbacks))
        , m_topLevelOrigin(WTF::move(topLevelOrigin))
    {
    }

    WebCore::StorageType m_storageType;
    unsigned m_quotaBytes;
    PAL::SessionID m_sessionID;
    std::shared_ptr<MonelStorageCallbacks> m_callbacks;
    RefPtr<WebCore::SecurityOrigin> m_topLevelOrigin;
    HashMap<WebCore::SecurityOriginData, Ref<MonelStorageArea>> m_areas;
};

} // namespace

// ============================================================================
// MonelInProcessIDBServer
// ============================================================================

Ref<MonelInProcessIDBServer> MonelInProcessIDBServer::create(
    PAL::SessionID sessionID,
    const String& databaseDirectoryPath,
    SpaceRequestCallback&& spaceRequestCallback,
    MutationCallback&& mutationCallback)
{
    return adoptRef(*new MonelInProcessIDBServer(
        sessionID,
        databaseDirectoryPath,
        WTF::move(spaceRequestCallback),
        WTF::move(mutationCallback)));
}

MonelInProcessIDBServer::MonelInProcessIDBServer(
    PAL::SessionID sessionID,
    const String& databaseDirectoryPath,
    SpaceRequestCallback&& spaceRequestCallback,
    MutationCallback&& mutationCallback)
    : m_databaseDirectoryPath(sessionID.isEphemeral() ? emptyString() : databaseDirectoryPath.isolatedCopy())
    , m_spaceRequestCallback(WTF::move(spaceRequestCallback))
    , m_mutationCallback(WTF::move(mutationCallback))
    , m_queue(WTF::WorkQueue::create("org.monel.IndexedDBServer"_s))
{
    m_connectionToServer = WebCore::IDBClient::IDBConnectionToServer::create(*this, sessionID);
    auto directory = m_databaseDirectoryPath.isolatedCopy();
    dispatchTask([this, protectedThis = Ref { *this }, directory = WTF::move(directory)]() mutable {
        if (m_isClosed.load(std::memory_order_acquire))
            return;

        Ref connectionToClient = WebCore::IDBServer::IDBConnectionToClient::create(*this);
        m_connectionToClient = connectionToClient.copyRef();

        auto spaceRequester = [this](const WebCore::ClientOrigin& origin, uint64_t spaceRequested) -> bool {
            if (m_isClosed.load(std::memory_order_acquire))
                return false;
            if (m_spaceRequestCallback)
                return m_spaceRequestCallback(toStdString(origin.topOrigin.toString()), toStdString(origin.clientOrigin.toString()), spaceRequested);
            return true;
        };

        m_server = makeUnique<WebCore::IDBServer::IDBServer>(directory, WTF::move(spaceRequester));
        m_server->registerConnection(connectionToClient);
    });
}

MonelInProcessIDBServer::~MonelInProcessIDBServer()
{
    shutdown();
}

void MonelInProcessIDBServer::shutdown()
{
    if (m_isClosed.exchange(true, std::memory_order_acq_rel))
        return;

    BinarySemaphore semaphore;
    m_queue->dispatch([this, &semaphore] {
        if (m_server && m_connectionToClient) {
            m_server->unregisterConnection(*m_connectionToClient);
            m_connectionToClient->clearDelegate();
        }
        m_server = nullptr;
        m_connectionToClient = nullptr;
        semaphore.signal();
    });
    semaphore.wait();
    m_connectionToServer = nullptr;
}

void MonelInProcessIDBServer::closeAndDeleteDatabasesModifiedSince(WallTime modificationTime)
{
    if (m_isClosed.load(std::memory_order_acquire))
        return;
    dispatchTask([this, protectedThis = Ref { *this }, modificationTime] {
        if (m_server)
            m_server->closeAndDeleteDatabasesModifiedSince(modificationTime);
    });
}

void MonelInProcessIDBServer::closeAndDeleteDatabasesForOrigins(const Vector<WebCore::SecurityOriginData>& origins)
{
    if (m_isClosed.load(std::memory_order_acquire))
        return;
    dispatchTask([this, protectedThis = Ref { *this }, origins = crossThreadCopy(origins)] {
        if (!m_server)
            return;
        m_server->closeAndDeleteDatabasesForOrigins(origins);
        for (const auto& origin : origins)
            notifyMutationOnMainThread(toStdString(origin.toString()), { }, MonelIdbMutationKind::ClearOrigin);
    });
}

uint64_t MonelInProcessIDBServer::diskUsageForOrigin(const WebCore::ClientOrigin& origin) const
{
    if (m_databaseDirectoryPath.isEmpty())
        return 0;
    return WebCore::IDBServer::IDBServer::diskUsage(m_databaseDirectoryPath, origin);
}

std::optional<WebCore::IDBConnectionIdentifier> MonelInProcessIDBServer::identifier() const
{
    return WebCore::Process::identifier();
}

void MonelInProcessIDBServer::dispatchTask(Function<void()>&& function)
{
    if (m_isClosed.load(std::memory_order_acquire))
        return;
    m_queue->dispatch([this, protectedThis = Ref { *this }, function = WTF::move(function)]() mutable {
        if (m_isClosed.load(std::memory_order_acquire))
            return;
        function();
    });
}

void MonelInProcessIDBServer::dispatchTaskReply(Function<void()>&& function)
{
    if (m_isClosed.load(std::memory_order_acquire))
        return;
    callOnMainThread([this, protectedThis = Ref { *this }, function = WTF::move(function)]() mutable {
        if (m_isClosed.load(std::memory_order_acquire) || !m_connectionToServer)
            return;
        function();
    });
}

void MonelInProcessIDBServer::notifyMutationOnMainThread(std::string&& origin, std::string&& databaseName, MonelIdbMutationKind kind)
{
    if (!m_mutationCallback || m_isClosed.load(std::memory_order_acquire))
        return;
    callOnMainThread([this, protectedThis = Ref { *this }, origin = WTF::move(origin), databaseName = WTF::move(databaseName), kind] {
        if (!m_isClosed.load(std::memory_order_acquire) && m_mutationCallback)
            m_mutationCallback(origin, databaseName, kind);
    });
}

// --- Client -> Server ---

void MonelInProcessIDBServer::deleteDatabase(const WebCore::IDBOpenRequestData& requestData)
{
    auto originStr = toStdString(requestData.databaseIdentifier().origin().clientOrigin.toString());
    auto dbNameStr = toStdString(requestData.databaseIdentifier().databaseName());
    dispatchTask([this, requestData = requestData.isolatedCopy(), originStr = WTF::move(originStr), dbNameStr = WTF::move(dbNameStr)]() mutable {
        if (!m_server)
            return;
        m_server->deleteDatabase(requestData);
        notifyMutationOnMainThread(WTF::move(originStr), WTF::move(dbNameStr), MonelIdbMutationKind::DeleteDatabase);
    });
}

void MonelInProcessIDBServer::openDatabase(const WebCore::IDBOpenRequestData& requestData)
{
    auto originStr = toStdString(requestData.databaseIdentifier().origin().clientOrigin.toString());
    auto dbNameStr = toStdString(requestData.databaseIdentifier().databaseName());
    dispatchTask([this, requestData = requestData.isolatedCopy(), originStr = WTF::move(originStr), dbNameStr = WTF::move(dbNameStr)]() mutable {
        if (!m_server)
            return;
        m_server->openDatabase(requestData);
        notifyMutationOnMainThread(WTF::move(originStr), WTF::move(dbNameStr), MonelIdbMutationKind::OpenDatabase);
    });
}

void MonelInProcessIDBServer::abortTransaction(const WebCore::IDBResourceIdentifier& resourceIdentifier)
{
    dispatchTask([this, resourceIdentifier = resourceIdentifier.isolatedCopy()] {
        if (m_server)
            m_server->abortTransaction(resourceIdentifier);
    });
}

void MonelInProcessIDBServer::commitTransaction(const WebCore::IDBResourceIdentifier& resourceIdentifier, uint64_t pendingCountRequest)
{
    dispatchTask([this, resourceIdentifier = resourceIdentifier.isolatedCopy(), pendingCountRequest] {
        if (m_server)
            m_server->commitTransaction(resourceIdentifier, pendingCountRequest);
    });
}

void MonelInProcessIDBServer::didFinishHandlingVersionChangeTransaction(WebCore::IDBDatabaseConnectionIdentifier databaseConnectionIdentifier, const WebCore::IDBResourceIdentifier& transactionIdentifier)
{
    dispatchTask([this, databaseConnectionIdentifier, transactionIdentifier = transactionIdentifier.isolatedCopy()] {
        if (m_server)
            m_server->didFinishHandlingVersionChangeTransaction(databaseConnectionIdentifier, transactionIdentifier);
    });
}

void MonelInProcessIDBServer::createObjectStore(const WebCore::IDBRequestData& requestData, const WebCore::IDBObjectStoreInfo& info)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), info = info.isolatedCopy()] {
        if (m_server)
            m_server->createObjectStore(requestData, info);
    });
}

void MonelInProcessIDBServer::deleteObjectStore(const WebCore::IDBRequestData& requestData, const String& objectStoreName)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), objectStoreName = objectStoreName.isolatedCopy()] {
        if (m_server)
            m_server->deleteObjectStore(requestData, objectStoreName);
    });
}

void MonelInProcessIDBServer::renameObjectStore(const WebCore::IDBRequestData& requestData, WebCore::IDBObjectStoreIdentifier objectStoreIdentifier, const String& newName)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), objectStoreIdentifier, newName = newName.isolatedCopy()] {
        if (m_server)
            m_server->renameObjectStore(requestData, objectStoreIdentifier, newName);
    });
}

void MonelInProcessIDBServer::clearObjectStore(const WebCore::IDBRequestData& requestData, WebCore::IDBObjectStoreIdentifier objectStoreIdentifier)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), objectStoreIdentifier] {
        if (m_server)
            m_server->clearObjectStore(requestData, objectStoreIdentifier);
    });
}

void MonelInProcessIDBServer::createIndex(const WebCore::IDBRequestData& requestData, const WebCore::IDBIndexInfo& info)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), info = info.isolatedCopy()] {
        if (m_server)
            m_server->createIndex(requestData, info);
    });
}

void MonelInProcessIDBServer::deleteIndex(const WebCore::IDBRequestData& requestData, WebCore::IDBObjectStoreIdentifier objectStoreIdentifier, const String& indexName)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), objectStoreIdentifier, indexName = indexName.isolatedCopy()] {
        if (m_server)
            m_server->deleteIndex(requestData, objectStoreIdentifier, indexName);
    });
}

void MonelInProcessIDBServer::renameIndex(const WebCore::IDBRequestData& requestData, WebCore::IDBObjectStoreIdentifier objectStoreIdentifier, WebCore::IDBIndexIdentifier indexIdentifier, const String& newName)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), objectStoreIdentifier, indexIdentifier, newName = newName.isolatedCopy()] {
        if (m_server)
            m_server->renameIndex(requestData, objectStoreIdentifier, indexIdentifier, newName);
    });
}

void MonelInProcessIDBServer::putOrAdd(const WebCore::IDBRequestData& requestData, const WebCore::IDBKeyData& keyData, const WebCore::IDBValue& value, const WebCore::IndexIDToIndexKeyMap& indexKeys, const WebCore::IndexedDB::ObjectStoreOverwriteMode overwriteMode)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), keyData = keyData.isolatedCopy(), value = value.isolatedCopy(), indexKeys = crossThreadCopy(indexKeys), overwriteMode] {
        if (m_server)
            m_server->putOrAdd(requestData, keyData, value, indexKeys, overwriteMode);
    });
}

void MonelInProcessIDBServer::getRecord(const WebCore::IDBRequestData& requestData, const WebCore::IDBGetRecordData& getRecordData)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), getRecordData = getRecordData.isolatedCopy()] {
        if (m_server)
            m_server->getRecord(requestData, getRecordData);
    });
}

void MonelInProcessIDBServer::getAllRecords(const WebCore::IDBRequestData& requestData, const WebCore::IDBGetAllRecordsData& getAllRecordsData)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), getAllRecordsData = getAllRecordsData.isolatedCopy()] {
        if (m_server)
            m_server->getAllRecords(requestData, getAllRecordsData);
    });
}

void MonelInProcessIDBServer::getCount(const WebCore::IDBRequestData& requestData, const WebCore::IDBKeyRangeData& keyRangeData)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), keyRangeData = keyRangeData.isolatedCopy()] {
        if (m_server)
            m_server->getCount(requestData, keyRangeData);
    });
}

void MonelInProcessIDBServer::deleteRecord(const WebCore::IDBRequestData& requestData, const WebCore::IDBKeyRangeData& keyRangeData)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), keyRangeData = keyRangeData.isolatedCopy()] {
        if (m_server)
            m_server->deleteRecord(requestData, keyRangeData);
    });
}

void MonelInProcessIDBServer::openCursor(const WebCore::IDBRequestData& requestData, const WebCore::IDBCursorInfo& info)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), info = info.isolatedCopy()] {
        if (m_server)
            m_server->openCursor(requestData, info);
    });
}

void MonelInProcessIDBServer::iterateCursor(const WebCore::IDBRequestData& requestData, const WebCore::IDBIterateCursorData& data)
{
    dispatchTask([this, requestData = requestData.isolatedCopy(), data = data.isolatedCopy()] {
        if (m_server)
            m_server->iterateCursor(requestData, data);
    });
}

void MonelInProcessIDBServer::establishTransaction(WebCore::IDBDatabaseConnectionIdentifier databaseConnectionIdentifier, const WebCore::IDBTransactionInfo& info)
{
    dispatchTask([this, databaseConnectionIdentifier, info = info.isolatedCopy()] {
        if (m_server)
            m_server->establishTransaction(databaseConnectionIdentifier, info);
    });
}

void MonelInProcessIDBServer::databaseConnectionPendingClose(WebCore::IDBDatabaseConnectionIdentifier databaseConnectionIdentifier)
{
    dispatchTask([this, databaseConnectionIdentifier] {
        if (m_server)
            m_server->databaseConnectionPendingClose(databaseConnectionIdentifier);
    });
}

void MonelInProcessIDBServer::databaseConnectionClosed(WebCore::IDBDatabaseConnectionIdentifier databaseConnectionIdentifier)
{
    dispatchTask([this, databaseConnectionIdentifier] {
        if (m_server)
            m_server->databaseConnectionClosed(databaseConnectionIdentifier);
    });
}

void MonelInProcessIDBServer::abortOpenAndUpgradeNeeded(WebCore::IDBDatabaseConnectionIdentifier databaseConnectionIdentifier, const std::optional<WebCore::IDBResourceIdentifier>& transactionIdentifier)
{
    std::optional<WebCore::IDBResourceIdentifier> transactionIdentifierCopy;
    if (transactionIdentifier)
        transactionIdentifierCopy = transactionIdentifier->isolatedCopy();
    dispatchTask([this, databaseConnectionIdentifier, transactionIdentifier = WTF::move(transactionIdentifierCopy)] {
        if (m_server)
            m_server->abortOpenAndUpgradeNeeded(databaseConnectionIdentifier, transactionIdentifier);
    });
}

void MonelInProcessIDBServer::didFireVersionChangeEvent(WebCore::IDBDatabaseConnectionIdentifier databaseConnectionIdentifier, const WebCore::IDBResourceIdentifier& requestIdentifier, const WebCore::IndexedDB::ConnectionClosedOnBehalfOfServer connectionClosed)
{
    dispatchTask([this, databaseConnectionIdentifier, requestIdentifier = requestIdentifier.isolatedCopy(), connectionClosed] {
        if (m_server)
            m_server->didFireVersionChangeEvent(databaseConnectionIdentifier, requestIdentifier, connectionClosed);
    });
}

void MonelInProcessIDBServer::didGenerateIndexKeyForRecord(const WebCore::IDBResourceIdentifier& transactionIdentifier, const WebCore::IDBResourceIdentifier& requestIdentifier, const WebCore::IDBIndexInfo& indexInfo, const WebCore::IDBKeyData& key, const WebCore::IndexKey& indexKey, std::optional<int64_t> recordID)
{
    dispatchTask([this, transactionIdentifier = transactionIdentifier.isolatedCopy(), requestIdentifier = requestIdentifier.isolatedCopy(), indexInfo = indexInfo.isolatedCopy(), key = key.isolatedCopy(), indexKey = crossThreadCopy(indexKey), recordID] {
        if (m_server)
            m_server->didGenerateIndexKeyForRecord(transactionIdentifier, requestIdentifier, indexInfo, key, indexKey, recordID);
    });
}

void MonelInProcessIDBServer::openDBRequestCancelled(const WebCore::IDBOpenRequestData& requestData)
{
    dispatchTask([this, requestData = requestData.isolatedCopy()] {
        if (m_server)
            m_server->openDBRequestCancelled(requestData);
    });
}

void MonelInProcessIDBServer::getAllDatabaseNamesAndVersions(const WebCore::IDBResourceIdentifier& requestIdentifier, const WebCore::ClientOrigin& origin)
{
    if (!m_connectionToServer)
        return;
    dispatchTask([this, identifier = m_connectionToServer->identifier(), requestIdentifier = requestIdentifier.isolatedCopy(), origin = origin.isolatedCopy()] {
        if (m_server)
            m_server->getAllDatabaseNamesAndVersions(identifier, requestIdentifier, origin);
    });
}

// --- Server -> Client ---

void MonelInProcessIDBServer::didDeleteDatabase(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didDeleteDatabase(resultData);
    });
}

void MonelInProcessIDBServer::didOpenDatabase(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didOpenDatabase(resultData);
    });
}

void MonelInProcessIDBServer::didAbortTransaction(const WebCore::IDBResourceIdentifier& transactionIdentifier, const WebCore::IDBError& error)
{
    dispatchTaskReply([this, transactionIdentifier = transactionIdentifier.isolatedCopy(), error = error.isolatedCopy()] {
        m_connectionToServer->didAbortTransaction(transactionIdentifier, error);
    });
}

void MonelInProcessIDBServer::didCommitTransaction(const WebCore::IDBResourceIdentifier& transactionIdentifier, const WebCore::IDBError& error)
{
    bool succeeded = error.isNull();
    dispatchTaskReply([this, transactionIdentifier = transactionIdentifier.isolatedCopy(), error = error.isolatedCopy(), succeeded] {
        m_connectionToServer->didCommitTransaction(transactionIdentifier, error);
        if (succeeded && m_mutationCallback)
            m_mutationCallback({ }, { }, MonelIdbMutationKind::CommitTransaction);
    });
}

void MonelInProcessIDBServer::didCreateObjectStore(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didCreateObjectStore(resultData);
    });
}

void MonelInProcessIDBServer::didDeleteObjectStore(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didDeleteObjectStore(resultData);
    });
}

void MonelInProcessIDBServer::didRenameObjectStore(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didRenameObjectStore(resultData);
    });
}

void MonelInProcessIDBServer::didClearObjectStore(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didClearObjectStore(resultData);
    });
}

void MonelInProcessIDBServer::didCreateIndex(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didCreateIndex(resultData);
    });
}

void MonelInProcessIDBServer::didDeleteIndex(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didDeleteIndex(resultData);
    });
}

void MonelInProcessIDBServer::didRenameIndex(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didRenameIndex(resultData);
    });
}

void MonelInProcessIDBServer::didPutOrAdd(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didPutOrAdd(resultData);
    });
}

void MonelInProcessIDBServer::didGetRecord(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didGetRecord(resultData);
    });
}

void MonelInProcessIDBServer::didGetAllRecords(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didGetAllRecords(resultData);
    });
}

void MonelInProcessIDBServer::didGetCount(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didGetCount(resultData);
    });
}

void MonelInProcessIDBServer::didDeleteRecord(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didDeleteRecord(resultData);
    });
}

void MonelInProcessIDBServer::didOpenCursor(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didOpenCursor(resultData);
    });
}

void MonelInProcessIDBServer::didIterateCursor(const WebCore::IDBResultData& resultData)
{
    dispatchTaskReply([this, resultData = resultData.isolatedCopy()] {
        m_connectionToServer->didIterateCursor(resultData);
    });
}

void MonelInProcessIDBServer::fireVersionChangeEvent(WebCore::IDBServer::UniqueIDBDatabaseConnection& connection, const WebCore::IDBResourceIdentifier& requestIdentifier, uint64_t requestedVersion)
{
    dispatchTaskReply([this, databaseConnectionIdentifier = connection.identifier(), requestIdentifier = requestIdentifier.isolatedCopy(), requestedVersion] {
        m_connectionToServer->fireVersionChangeEvent(databaseConnectionIdentifier, requestIdentifier, requestedVersion);
    });
}

void MonelInProcessIDBServer::generateIndexKeyForRecord(const WebCore::IDBResourceIdentifier& requestIdentifier, const WebCore::IDBIndexInfo& indexInfo, const std::optional<WebCore::IDBKeyPath>& keyPath, const WebCore::IDBKeyData& key, const WebCore::IDBValue& value, std::optional<int64_t> recordID)
{
    dispatchTaskReply([this, requestIdentifier = requestIdentifier.isolatedCopy(), indexInfo = indexInfo.isolatedCopy(), keyPath = crossThreadCopy(keyPath), key = key.isolatedCopy(), value = value.isolatedCopy(), recordID] {
        m_connectionToServer->generateIndexKeyForRecord(requestIdentifier, indexInfo, keyPath, key, value, recordID);
    });
}

void MonelInProcessIDBServer::didStartTransaction(const WebCore::IDBResourceIdentifier& transactionIdentifier, const WebCore::IDBError& error)
{
    dispatchTaskReply([this, transactionIdentifier = transactionIdentifier.isolatedCopy(), error = error.isolatedCopy()] {
        m_connectionToServer->didStartTransaction(transactionIdentifier, error);
    });
}

void MonelInProcessIDBServer::didCloseFromServer(WebCore::IDBServer::UniqueIDBDatabaseConnection& connection, const WebCore::IDBError& error)
{
    dispatchTaskReply([this, databaseConnectionIdentifier = connection.identifier(), error = error.isolatedCopy()] {
        m_connectionToServer->didCloseFromServer(databaseConnectionIdentifier, error);
    });
}

void MonelInProcessIDBServer::notifyOpenDBRequestBlocked(const WebCore::IDBResourceIdentifier& requestIdentifier, uint64_t oldVersion, uint64_t newVersion)
{
    dispatchTaskReply([this, requestIdentifier = requestIdentifier.isolatedCopy(), oldVersion, newVersion] {
        m_connectionToServer->notifyOpenDBRequestBlocked(requestIdentifier, oldVersion, newVersion);
    });
}

void MonelInProcessIDBServer::didGetAllDatabaseNamesAndVersions(const WebCore::IDBResourceIdentifier& requestIdentifier, Vector<WebCore::IDBDatabaseNameAndVersion>&& databases)
{
    dispatchTaskReply([this, requestIdentifier = requestIdentifier.isolatedCopy(), databases = crossThreadCopy(WTF::move(databases))]() mutable {
        m_connectionToServer->didGetAllDatabaseNamesAndVersions(requestIdentifier, WTF::move(databases));
    });
}

// ============================================================================
// MonelDatabaseProvider
// ============================================================================

Ref<MonelDatabaseProvider> MonelDatabaseProvider::create(std::shared_ptr<MonelStorageCallbacks> callbacks)
{
    return adoptRef(*new MonelDatabaseProvider(WTF::move(callbacks)));
}

MonelDatabaseProvider::MonelDatabaseProvider(std::shared_ptr<MonelStorageCallbacks> callbacks)
    : m_callbacks(WTF::move(callbacks))
{
}

MonelDatabaseProvider::~MonelDatabaseProvider()
{
    shutdown();
}

WebCore::IDBClient::IDBConnectionToServer& MonelDatabaseProvider::idbConnectionToServerForSession(PAL::SessionID sessionID)
{
    Locker locker { m_lock };
    auto addResult = m_servers.ensure(sessionID, [&] {
        String idbDir = (!sessionID.isEphemeral() && m_callbacks && !m_callbacks->idbDirectoryPath.empty())
            ? fromStdString(m_callbacks->idbDirectoryPath)
            : emptyString();
        auto spaceCb = m_callbacks ? m_callbacks->onIdbSpaceRequest : MonelInProcessIDBServer::SpaceRequestCallback { };
        auto mutCb = m_callbacks ? m_callbacks->onIdbMutation : MonelInProcessIDBServer::MutationCallback { };
        return MonelInProcessIDBServer::create(sessionID, idbDir, WTF::move(spaceCb), WTF::move(mutCb));
    });
    return addResult.iterator->value->connectionToServer();
}

void MonelDatabaseProvider::shutdown()
{
    Vector<Ref<MonelInProcessIDBServer>> servers;
    {
        Locker locker { m_lock };
        for (auto& server : m_servers.values())
            servers.append(server.copyRef());
        m_servers.clear();
    }
    for (auto& server : servers)
        server->shutdown();
}

void MonelDatabaseProvider::clearOrigin(const WebCore::SecurityOriginData& origin)
{
    Vector<Ref<MonelInProcessIDBServer>> servers;
    {
        Locker locker { m_lock };
        for (auto& server : m_servers.values())
            servers.append(server.copyRef());
    }
    Vector<WebCore::SecurityOriginData> origins;
    origins.append(origin);
    for (auto& server : servers)
        server->closeAndDeleteDatabasesForOrigins(origins);
}

uint64_t MonelDatabaseProvider::estimatedUsageBytes(const WebCore::ClientOrigin& origin) const
{
    Locker locker { m_lock };
    uint64_t total = 0;
    for (const auto& server : m_servers.values())
        total += server->diskUsageForOrigin(origin);
    return total;
}

// ============================================================================
// MonelStorageNamespaceProvider
// ============================================================================

Ref<MonelStorageNamespaceProvider> MonelStorageNamespaceProvider::create(std::shared_ptr<MonelStorageCallbacks> callbacks)
{
    return adoptRef(*new MonelStorageNamespaceProvider(WTF::move(callbacks)));
}

MonelStorageNamespaceProvider::MonelStorageNamespaceProvider(std::shared_ptr<MonelStorageCallbacks> callbacks)
    : m_callbacks(WTF::move(callbacks))
{
    setSessionStorageQuota(clampQuotaToUnsigned(m_callbacks ? m_callbacks->sessionStorageQuotaBytes : (5ULL * 1024 * 1024)));
}

MonelStorageNamespaceProvider::~MonelStorageNamespaceProvider() = default;

Ref<WebCore::StorageNamespace> MonelStorageNamespaceProvider::createLocalStorageNamespace(unsigned quota, PAL::SessionID sessionID)
{
    unsigned effectiveQuota = m_callbacks ? clampQuotaToUnsigned(m_callbacks->localStorageQuotaBytes) : quota;
    return MonelStorageNamespace::create(WebCore::StorageType::Local, effectiveQuota, sessionID, m_callbacks);
}

Ref<WebCore::StorageNamespace> MonelStorageNamespaceProvider::createTransientLocalStorageNamespace(WebCore::SecurityOrigin& topLevelOrigin, unsigned quota, PAL::SessionID sessionID)
{
    unsigned effectiveQuota = m_callbacks ? clampQuotaToUnsigned(m_callbacks->localStorageQuotaBytes) : quota;
    return MonelStorageNamespace::create(WebCore::StorageType::TransientLocal, effectiveQuota, sessionID, m_callbacks, RefPtr { &topLevelOrigin });
}

RefPtr<WebCore::StorageNamespace> MonelStorageNamespaceProvider::sessionStorageNamespace(const WebCore::SecurityOrigin& topLevelOrigin, WebCore::Page& page, ShouldCreateNamespace shouldCreate)
{
    auto it = m_sessionNamespaces.find(&page);
    if (it != m_sessionNamespaces.end())
        return it->value.copyRef();
    if (shouldCreate == ShouldCreateNamespace::No)
        return nullptr;

    auto ns = MonelStorageNamespace::create(
        WebCore::StorageType::Session,
        sessionStorageQuota(),
        page.sessionID(),
        m_callbacks,
        topLevelOrigin.isolatedCopy());
    m_sessionNamespaces.set(&page, ns.copyRef());
    return ns;
}

void MonelStorageNamespaceProvider::cloneSessionStorageNamespaceForPage(WebCore::Page& sourcePage, WebCore::Page& targetPage)
{
    auto it = m_sessionNamespaces.find(&sourcePage);
    if (it == m_sessionNamespaces.end())
        return;
    m_sessionNamespaces.set(&targetPage, it->value->copy(targetPage));
}

void MonelStorageNamespaceProvider::hydrateLocalStorage(const WebCore::SecurityOriginData& origin, const std::vector<std::pair<std::string, std::string>>& entries)
{
    auto* ns = static_cast<MonelStorageNamespace*>(optionalLocalStorageNamespace());
    if (!ns)
        return;
    ns->ensureArea(origin)->hydrateFromHost(entries);
}

void MonelStorageNamespaceProvider::applyRemoteLocalStorageSet(const WebCore::SecurityOriginData& origin, const std::string& key, const std::string& value)
{
    auto* ns = static_cast<MonelStorageNamespace*>(optionalLocalStorageNamespace());
    if (!ns)
        return;
    ns->ensureArea(origin)->applyRemoteSet(fromStdString(key), fromStdString(value));
}

void MonelStorageNamespaceProvider::applyRemoteLocalStorageRemove(const WebCore::SecurityOriginData& origin, const std::string& key)
{
    auto* ns = static_cast<MonelStorageNamespace*>(optionalLocalStorageNamespace());
    if (!ns)
        return;
    if (auto* area = ns->findArea(origin))
        area->applyRemoteRemove(fromStdString(key));
}

void MonelStorageNamespaceProvider::applyRemoteLocalStorageClear(const WebCore::SecurityOriginData& origin)
{
    auto* ns = static_cast<MonelStorageNamespace*>(optionalLocalStorageNamespace());
    if (!ns)
        return;
    if (auto* area = ns->findArea(origin))
        area->applyRemoteClear();
}

void MonelStorageNamespaceProvider::releasePageSessionStorage(WebCore::Page& page)
{
    m_sessionNamespaces.remove(&page);
}

uint64_t MonelStorageNamespaceProvider::estimatedUsageBytes(const WebCore::ClientOrigin& origin) const
{
    uint64_t total = 0;
    // StorageNamespaceProvider::optionalLocalStorageNamespace() is non-const in WebCore.
    if (auto* ns = static_cast<MonelStorageNamespace*>(const_cast<MonelStorageNamespaceProvider*>(this)->optionalLocalStorageNamespace()))
        total += ns->estimatedUsageBytes(origin.clientOrigin);
    for (const auto& sessionNs : m_sessionNamespaces.values())
        total += static_cast<const MonelStorageNamespace*>(sessionNs.ptr())->estimatedUsageBytes(origin.clientOrigin);
    return total;
}

// ============================================================================
// MonelCacheStorageConnection + MonelCacheStorageProvider
// ============================================================================

struct MonelCacheStorageConnection::CacheEntry {
    WTF_DEPRECATED_MAKE_STRUCT_FAST_ALLOCATED(CacheEntry);
    CacheEntry(WebCore::DOMCacheIdentifier id, WebCore::ClientOrigin&& orig, String&& cacheName)
        : identifier(id)
        , origin(WTF::move(orig))
        , name(WTF::move(cacheName))
    {
    }

    WebCore::DOMCacheIdentifier identifier;
    WebCore::ClientOrigin origin;
    String name;
    Vector<WebCore::DOMCacheEngine::Record> records;
    uint32_t refCount { 0 };
    bool removed { false };
};

struct MonelCacheStorageConnection::OriginCaches {
    WTF_DEPRECATED_MAKE_STRUCT_FAST_ALLOCATED(OriginCaches);
    Vector<WebCore::DOMCacheIdentifier> activeCacheIds;
    uint64_t updateCounter { 1 };
    uint64_t totalBytes { 0 };
};

Ref<MonelCacheStorageConnection> MonelCacheStorageConnection::create(std::shared_ptr<MonelStorageCallbacks> callbacks)
{
    return adoptRef(*new MonelCacheStorageConnection(WTF::move(callbacks)));
}

MonelCacheStorageConnection::MonelCacheStorageConnection(std::shared_ptr<MonelStorageCallbacks> callbacks)
    : m_callbacks(WTF::move(callbacks))
{
}

MonelCacheStorageConnection::~MonelCacheStorageConnection() = default;

Ref<MonelCacheStorageConnection::OpenPromise> MonelCacheStorageConnection::open(const WebCore::ClientOrigin& origin, const String& cacheName)
{
    WebCore::DOMCacheIdentifier cacheId { WTF::AtomicObjectIdentifier<WebCore::DOMCacheIdentifierType>::generate(), WebCore::Process::identifier() };
    bool created = false;
    {
        Locker locker { m_lock };
        auto& originEntry = m_origins.ensure(origin, [] {
            return makeUnique<OriginCaches>();
        }).iterator->value;

        for (const auto& existingId : originEntry->activeCacheIds) {
            auto it = m_cachesById.find(existingId);
            if (it != m_cachesById.end() && it->value->name == cacheName)
                return OpenPromise::createAndResolve(WebCore::DOMCacheEngine::CacheIdentifierOperationResult { existingId, false });
        }

        auto entry = makeUnique<CacheEntry>(cacheId, origin.isolatedCopy(), cacheName.isolatedCopy());
        m_cachesById.set(cacheId, WTF::move(entry));
        originEntry->activeCacheIds.append(cacheId);
        ++originEntry->updateCounter;
        created = true;
    }

    if (created && m_callbacks && m_callbacks->onCacheMutation)
        m_callbacks->onCacheMutation(toStdString(origin.clientOrigin.toString()), toStdString(cacheName), MonelCacheMutationKind::OpenCache, 0);

    return OpenPromise::createAndResolve(WebCore::DOMCacheEngine::CacheIdentifierOperationResult { cacheId, false });
}

Ref<MonelCacheStorageConnection::RemovePromise> MonelCacheStorageConnection::remove(WebCore::DOMCacheIdentifier cacheId)
{
    bool removed = false;
    std::string originStr;
    std::string nameStr;
    int64_t freedBytes = 0;

    {
        Locker locker { m_lock };
        auto it = m_cachesById.find(cacheId);
        if (it != m_cachesById.end() && !it->value->removed) {
            auto& entry = *it->value;
            entry.removed = true;
            removed = true;
            originStr = toStdString(entry.origin.clientOrigin.toString());
            nameStr = toStdString(entry.name);

            if (auto originIt = m_origins.find(entry.origin); originIt != m_origins.end()) {
                originIt->value->activeCacheIds.removeAll(cacheId);
                ++originIt->value->updateCounter;
                for (const auto& record : entry.records) {
                    uint64_t recBytes = estimateCacheRecordBytes(record);
                    originIt->value->totalBytes = originIt->value->totalBytes > recBytes ? (originIt->value->totalBytes - recBytes) : 0;
                    freedBytes += static_cast<int64_t>(recBytes);
                }
            }
            maybePruneRemovedCacheLocked(cacheId);
        }
    }

    if (removed && m_callbacks && m_callbacks->onCacheMutation)
        m_callbacks->onCacheMutation(originStr, nameStr, MonelCacheMutationKind::RemoveCache, -freedBytes);

    return RemovePromise::createAndResolve(removed);
}

Ref<MonelCacheStorageConnection::RetrieveCachesPromise> MonelCacheStorageConnection::retrieveCaches(const WebCore::ClientOrigin& origin, uint64_t updateCounter)
{
    Locker locker { m_lock };
    auto originIt = m_origins.find(origin);
    if (originIt == m_origins.end()) {
        // Use updateCounter=1 for an empty origin so DOMCacheStorage (which starts at 0)
        // updates once and does not spin.
        constexpr uint64_t emptyCounter = 1;
        return RetrieveCachesPromise::createAndResolve(WebCore::DOMCacheEngine::CacheInfos { { }, emptyCounter });
    }

    auto& originEntry = *originIt->value;
    if (originEntry.updateCounter == updateCounter)
        return RetrieveCachesPromise::createAndResolve(WebCore::DOMCacheEngine::CacheInfos { { }, updateCounter });

    Vector<WebCore::DOMCacheEngine::CacheInfo> infos;
    infos.reserveInitialCapacity(originEntry.activeCacheIds.size());
    for (const auto& cacheId : originEntry.activeCacheIds) {
        auto it = m_cachesById.find(cacheId);
        if (it != m_cachesById.end() && !it->value->removed)
            infos.append(WebCore::DOMCacheEngine::CacheInfo { cacheId, it->value->name.isolatedCopy() });
    }
    return RetrieveCachesPromise::createAndResolve(WebCore::DOMCacheEngine::CacheInfos { WTF::move(infos), originEntry.updateCounter });
}

Ref<MonelCacheStorageConnection::RetrieveRecordsPromise> MonelCacheStorageConnection::retrieveRecords(WebCore::DOMCacheIdentifier cacheId, WebCore::RetrieveRecordsOptions&& options)
{
    Locker locker { m_lock };
    auto it = m_cachesById.find(cacheId);
    if (it == m_cachesById.end())
        return RetrieveRecordsPromise::createAndResolve(Vector<WebCore::DOMCacheEngine::CrossThreadRecord> { });

    WebCore::CacheQueryOptions queryOptions { options.ignoreSearch, options.ignoreMethod, options.ignoreVary };
    bool matchAll = options.request.url().isEmpty();

    Vector<WebCore::DOMCacheEngine::CrossThreadRecord> matched;
    for (const auto& record : it->value->records) {
        if (!matchAll && !WebCore::DOMCacheEngine::queryCacheMatch(options.request, record.request, record.response, queryOptions))
            continue;

        auto copied = record.copy();
        if (!options.shouldProvideResponse)
            copied.responseBody = nullptr;
        matched.append(WebCore::DOMCacheEngine::toCrossThreadRecord(WTF::move(copied)).isolatedCopy());
    }
    return RetrieveRecordsPromise::createAndResolve(WTF::move(matched));
}

Ref<MonelCacheStorageConnection::BatchPromise> MonelCacheStorageConnection::batchDeleteOperation(WebCore::DOMCacheIdentifier cacheId, const WebCore::ResourceRequest& request, WebCore::CacheQueryOptions&& options)
{
    Vector<uint64_t> deletedIds;
    std::string originStr;
    std::string nameStr;
    int64_t freedBytes = 0;

    {
        Locker locker { m_lock };
        auto it = m_cachesById.find(cacheId);
        if (it == m_cachesById.end())
            return BatchPromise::createAndResolve(WTF::move(deletedIds));

        auto& entry = *it->value;
        originStr = toStdString(entry.origin.clientOrigin.toString());
        nameStr = toStdString(entry.name);

        Vector<WebCore::DOMCacheEngine::Record> remaining;
        remaining.reserveInitialCapacity(entry.records.size());
        for (auto& record : entry.records) {
            if (WebCore::DOMCacheEngine::queryCacheMatch(request, record.request, record.response, options)) {
                deletedIds.append(record.identifier);
                uint64_t recBytes = estimateCacheRecordBytes(record);
                freedBytes += static_cast<int64_t>(recBytes);
                if (!entry.removed) {
                    if (auto originIt = m_origins.find(entry.origin); originIt != m_origins.end())
                        originIt->value->totalBytes = originIt->value->totalBytes > recBytes ? (originIt->value->totalBytes - recBytes) : 0;
                }
            } else
                remaining.append(WTF::move(record));
        }
        entry.records = WTF::move(remaining);
    }

    if (!deletedIds.isEmpty() && m_callbacks && m_callbacks->onCacheMutation)
        m_callbacks->onCacheMutation(originStr, nameStr, MonelCacheMutationKind::DeleteRecords, -freedBytes);

    return BatchPromise::createAndResolve(WTF::move(deletedIds));
}

Ref<MonelCacheStorageConnection::BatchPromise> MonelCacheStorageConnection::batchPutOperation(WebCore::DOMCacheIdentifier cacheId, Vector<WebCore::DOMCacheEngine::CrossThreadRecord>&& incoming)
{
    Vector<uint64_t> recordIds;
    std::string originStr;
    std::string nameStr;
    int64_t deltaBytes = 0;

    {
        Locker locker { m_lock };
        auto it = m_cachesById.find(cacheId);
        if (it == m_cachesById.end())
            return BatchPromise::createAndReject(WebCore::DOMCacheEngine::Error::Stopped);

        auto& entry = *it->value;
        originStr = toStdString(entry.origin.clientOrigin.toString());
        nameStr = toStdString(entry.name);

        uint64_t quotaBytes = m_callbacks ? m_callbacks->cacheStorageQuotaBytes : (50ULL * 1024 * 1024);
        auto* originState = m_origins.get(entry.origin);
        uint64_t projectedBytes = originState ? originState->totalBytes : 0;

        Vector<WebCore::DOMCacheEngine::Record> converted;
        converted.reserveInitialCapacity(incoming.size());
        for (auto& crossThread : incoming)
            converted.append(WebCore::DOMCacheEngine::fromCrossThreadRecord(WTF::move(crossThread)));

        for (const auto& newRec : converted) {
            uint64_t added = estimateCacheRecordBytes(newRec);
            if (projectedBytes + added > quotaBytes)
                return BatchPromise::createAndReject(WebCore::DOMCacheEngine::Error::QuotaExceeded);
            projectedBytes += added;
        }

        WebCore::CacheQueryOptions exactOptions { false, false, false };
        recordIds.reserveInitialCapacity(converted.size());

        for (auto& newRec : converted) {
            // Per Cache Storage spec, overwrite any existing record matching this request.
            uint64_t replacedBytes = 0;
            entry.records.removeAllMatching([&](const WebCore::DOMCacheEngine::Record& existing) {
                if (WebCore::DOMCacheEngine::queryCacheMatch(newRec.request, existing.request, existing.response, exactOptions)) {
                    replacedBytes += estimateCacheRecordBytes(existing);
                    return true;
                }
                return false;
            });

            uint64_t addedBytes = estimateCacheRecordBytes(newRec);
            newRec.identifier = m_nextRecordId++;
            recordIds.append(newRec.identifier);
            entry.records.append(WTF::move(newRec));

            if (!entry.removed && originState) {
                originState->totalBytes = originState->totalBytes > replacedBytes ? (originState->totalBytes - replacedBytes) : 0;
                originState->totalBytes += addedBytes;
            }
            deltaBytes += static_cast<int64_t>(addedBytes) - static_cast<int64_t>(replacedBytes);
        }
    }

    if (!recordIds.isEmpty() && m_callbacks && m_callbacks->onCacheMutation)
        m_callbacks->onCacheMutation(originStr, nameStr, MonelCacheMutationKind::PutRecords, deltaBytes);

    return BatchPromise::createAndResolve(WTF::move(recordIds));
}

void MonelCacheStorageConnection::reference(WebCore::DOMCacheIdentifier cacheId)
{
    Locker locker { m_lock };
    if (auto it = m_cachesById.find(cacheId); it != m_cachesById.end())
        ++it->value->refCount;
}

void MonelCacheStorageConnection::dereference(WebCore::DOMCacheIdentifier cacheId)
{
    Locker locker { m_lock };
    auto it = m_cachesById.find(cacheId);
    if (it == m_cachesById.end())
        return;
    if (it->value->refCount > 0)
        --it->value->refCount;
    maybePruneRemovedCacheLocked(cacheId);
}

void MonelCacheStorageConnection::maybePruneRemovedCacheLocked(WebCore::DOMCacheIdentifier cacheId)
{
    auto it = m_cachesById.find(cacheId);
    if (it != m_cachesById.end() && it->value->removed && it->value->refCount == 0)
        m_cachesById.remove(it);
}

void MonelCacheStorageConnection::lockStorage(const WebCore::ClientOrigin& origin)
{
    Locker locker { m_lock };
    auto addResult = m_storageLocks.add(origin, 1);
    if (!addResult.isNewEntry)
        ++addResult.iterator->value;
}

void MonelCacheStorageConnection::unlockStorage(const WebCore::ClientOrigin& origin)
{
    Locker locker { m_lock };
    auto it = m_storageLocks.find(origin);
    if (it == m_storageLocks.end())
        return;
    if (it->value <= 1)
        m_storageLocks.remove(it);
    else
        --it->value;
}

Ref<MonelCacheStorageConnection::CompletionPromise> MonelCacheStorageConnection::clearMemoryRepresentation(const WebCore::ClientOrigin& origin)
{
    clearOrigin(origin);
    return CompletionPromise::createAndResolve();
}

uint64_t MonelCacheStorageConnection::estimatedUsageBytes(const WebCore::ClientOrigin& origin) const
{
    Locker locker { m_lock };
    auto it = m_origins.find(origin);
    return it == m_origins.end() ? 0 : it->value->totalBytes;
}

void MonelCacheStorageConnection::clearOrigin(const WebCore::ClientOrigin& origin)
{
    Locker locker { m_lock };
    auto originIt = m_origins.find(origin);
    if (originIt == m_origins.end())
        return;

    auto cacheIds = std::exchange(originIt->value->activeCacheIds, { });
    originIt->value->totalBytes = 0;
    ++originIt->value->updateCounter;
    for (const auto& cacheId : cacheIds) {
        if (auto it = m_cachesById.find(cacheId); it != m_cachesById.end()) {
            it->value->removed = true;
            maybePruneRemovedCacheLocked(cacheId);
        }
    }
}

Ref<MonelCacheStorageProvider> MonelCacheStorageProvider::create(std::shared_ptr<MonelStorageCallbacks> callbacks)
{
    return adoptRef(*new MonelCacheStorageProvider(WTF::move(callbacks)));
}

MonelCacheStorageProvider::MonelCacheStorageProvider(std::shared_ptr<MonelStorageCallbacks> callbacks)
    : m_connection(MonelCacheStorageConnection::create(WTF::move(callbacks)))
{
}

MonelCacheStorageProvider::~MonelCacheStorageProvider() = default;

Ref<WebCore::CacheStorageConnection> MonelCacheStorageProvider::createCacheStorageConnection()
{
    return m_connection.copyRef();
}

// ============================================================================
// MonelStorageConnection + MonelStorageProvider (navigator.storage)
// ============================================================================

Ref<MonelStorageConnection> MonelStorageConnection::create(
    std::shared_ptr<MonelStorageCallbacks> callbacks,
    Ref<MonelDatabaseProvider> databaseProvider,
    Ref<MonelStorageNamespaceProvider> storageNamespaceProvider,
    Ref<MonelCacheStorageProvider> cacheStorageProvider)
{
    return adoptRef(*new MonelStorageConnection(
        WTF::move(callbacks),
        WTF::move(databaseProvider),
        WTF::move(storageNamespaceProvider),
        WTF::move(cacheStorageProvider)));
}

MonelStorageConnection::MonelStorageConnection(
    std::shared_ptr<MonelStorageCallbacks> callbacks,
    Ref<MonelDatabaseProvider> databaseProvider,
    Ref<MonelStorageNamespaceProvider> storageNamespaceProvider,
    Ref<MonelCacheStorageProvider> cacheStorageProvider)
    : m_callbacks(WTF::move(callbacks))
    , m_databaseProvider(WTF::move(databaseProvider))
    , m_storageNamespaceProvider(WTF::move(storageNamespaceProvider))
    , m_cacheStorageProvider(WTF::move(cacheStorageProvider))
{
}

MonelStorageConnection::~MonelStorageConnection() = default;

void MonelStorageConnection::getPersisted(WebCore::ClientOrigin&& origin, PersistCallback&& completionHandler)
{
    bool persisted = false;
    {
        Locker locker { m_lock };
        persisted = m_persistedOrigins.contains(origin);
    }
    completionHandler(persisted);
}

void MonelStorageConnection::persist(const WebCore::ClientOrigin& origin, PersistCallback&& completionHandler)
{
    bool granted = true;
    if (m_callbacks && m_callbacks->onPersistRequest)
        granted = m_callbacks->onPersistRequest(toStdString(origin.topOrigin.toString()), toStdString(origin.clientOrigin.toString()));

    if (granted) {
        Locker locker { m_lock };
        m_persistedOrigins.add(origin.isolatedCopy());
    }
    completionHandler(granted);
}

void MonelStorageConnection::fileSystemGetDirectory(WebCore::ClientOrigin&&, GetDirectoryCallback&& completionHandler)
{
    completionHandler(WebCore::Exception { WebCore::ExceptionCode::NotSupportedError, "Origin Private File System is not enabled in sandboxed MonelWebCore"_s });
}

void MonelStorageConnection::getEstimate(WebCore::ClientOrigin&& origin, GetEstimateCallback&& completionHandler)
{
    uint64_t usage = 0;
    usage += m_storageNamespaceProvider->estimatedUsageBytes(origin);
    usage += m_cacheStorageProvider->connection().estimatedUsageBytes(origin);
    usage += m_databaseProvider->estimatedUsageBytes(origin);
    uint64_t quota = m_callbacks ? m_callbacks->totalOriginQuotaBytes : (100ULL * 1024 * 1024);
    completionHandler(WebCore::StorageEstimate { usage, quota });
}

MonelStorageProvider::MonelStorageProvider(Ref<MonelStorageConnection> connection, std::string mediaKeysDirectoryPath)
    : m_connection(WTF::move(connection))
    , m_mediaKeysStorageDirectory(fromStdString(mediaKeysDirectoryPath))
{
}

MonelStorageProvider::~MonelStorageProvider() = default;

WebCore::StorageConnection& MonelStorageProvider::storageConnection()
{
    return m_connection.get();
}

String MonelStorageProvider::ensureMediaKeysStorageDirectoryForOrigin(const WebCore::SecurityOriginData&)
{
    // Respect Process-2 filesystem sandbox: return only the host-configured scoped
    // media-keys directory (or empty string when disabled).
    return m_mediaKeysStorageDirectory;
}

void MonelStorageProvider::setMediaKeysStorageDirectory(const String& directory)
{
    m_mediaKeysStorageDirectory = directory;
}

// ============================================================================
// MonelStorageBundle
// ============================================================================

std::unique_ptr<MonelStorageBundle> MonelStorageBundle::create(MonelStorageCallbacks&& callbacks)
{
    auto sharedCallbacks = std::make_shared<MonelStorageCallbacks>(WTF::move(callbacks));
    return std::unique_ptr<MonelStorageBundle>(new MonelStorageBundle(WTF::move(sharedCallbacks)));
}

MonelStorageBundle::MonelStorageBundle(std::shared_ptr<MonelStorageCallbacks> callbacks)
    : m_callbacks(WTF::move(callbacks))
    , m_databaseProvider(MonelDatabaseProvider::create(m_callbacks))
    , m_storageNamespaceProvider(MonelStorageNamespaceProvider::create(m_callbacks))
    , m_cacheStorageProvider(MonelCacheStorageProvider::create(m_callbacks))
    , m_storageConnection(MonelStorageConnection::create(
          m_callbacks,
          m_databaseProvider.copyRef(),
          m_storageNamespaceProvider.copyRef(),
          m_cacheStorageProvider.copyRef()))
{
}

MonelStorageBundle::~MonelStorageBundle()
{
    shutdown();
}

void MonelStorageBundle::attachToPageConfiguration(WebCore::PageConfiguration& config) const
{
    config.databaseProvider = m_databaseProvider.copyRef();
    config.storageNamespaceProvider = m_storageNamespaceProvider.copyRef();
    config.cacheStorageProvider = m_cacheStorageProvider.copyRef();
    config.storageProvider = makeUniqueRef<MonelStorageProvider>(
        m_storageConnection.copyRef(),
        m_callbacks ? m_callbacks->mediaKeysDirectoryPath : std::string { });
}

void MonelStorageBundle::releasePage(WebCore::Page& page)
{
    m_storageNamespaceProvider->releasePageSessionStorage(page);
}

void MonelStorageBundle::shutdown()
{
    m_databaseProvider->shutdown();
}

} // namespace Monel
