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

#include <WebCore/CacheStorageConnection.h>
#include <WebCore/CacheStorageProvider.h>
#include <WebCore/ClientOrigin.h>
#include <WebCore/DatabaseProvider.h>
#include <WebCore/IDBConnectionToClient.h>
#include <WebCore/IDBConnectionToClientDelegate.h>
#include <WebCore/IDBConnectionToServer.h>
#include <WebCore/IDBConnectionToServerDelegate.h>
#include <WebCore/IDBServer.h>
#include <WebCore/SecurityOriginData.h>
#include <WebCore/StorageArea.h>
#include <WebCore/StorageConnection.h>
#include <WebCore/StorageNamespace.h>
#include <WebCore/StorageNamespaceProvider.h>
#include <WebCore/StorageProvider.h>
#include <pal/SessionID.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <wtf/HashMap.h>
#include <wtf/Lock.h>
#include <wtf/Ref.h>
#include <wtf/RefPtr.h>
#include <wtf/ThreadSafeRefCounted.h>
#include <wtf/UniqueRef.h>
#include <wtf/WallTime.h>
#include <wtf/WorkQueue.h>

namespace WebCore {
class PageConfiguration;
}

namespace Monel {

enum class MonelIdbMutationKind : uint8_t {
    OpenDatabase,
    DeleteDatabase,
    CommitTransaction,
    ClearOrigin,
};

enum class MonelCacheMutationKind : uint8_t {
    OpenCache,
    RemoveCache,
    PutRecords,
    DeleteRecords,
};

struct MonelStorageCallbacks {
    // Scoped scratch or persistent directory path for WebCore::IDBServer.
    // Empty string forces WebCore::MemoryIDBBackingStore (ephemeral/sandbox-safe).
    // Non-empty path enables WebCore::SQLiteIDBBackingStore inside that directory.
    std::string idbDirectoryPath;

    // Optional scoped directory for EME media keys metadata. Empty disables disk writes.
    std::string mediaKeysDirectoryPath;

    // Storage quotas (bytes per origin).
    uint64_t localStorageQuotaBytes { 5ULL * 1024 * 1024 };
    uint64_t sessionStorageQuotaBytes { 5ULL * 1024 * 1024 };
    uint64_t cacheStorageQuotaBytes { 50ULL * 1024 * 1024 };
    uint64_t totalOriginQuotaBytes { 100ULL * 1024 * 1024 };

    // localStorage IPC persistence callbacks (invoked on main thread).
    std::function<std::vector<std::pair<std::string, std::string>>(const std::string& origin)> onLocalStorageLoad;
    std::function<void(const std::string& origin, const std::string& key, const std::string& value)> onLocalStorageSet;
    std::function<void(const std::string& origin, const std::string& key)> onLocalStorageRemove;
    std::function<void(const std::string& origin)> onLocalStorageClear;

    // IndexedDB IPC quota/persistence hooks.
    // Note: onIdbSpaceRequest is invoked on the IDB WorkQueue thread and must be thread-safe.
    std::function<bool(const std::string& topOrigin, const std::string& clientOrigin, uint64_t requestedBytes)> onIdbSpaceRequest;
    std::function<void(const std::string& origin, const std::string& databaseName, MonelIdbMutationKind)> onIdbMutation;

    // Cache API IPC hook (may be invoked on main thread or worker threads).
    std::function<void(const std::string& origin, const std::string& cacheName, MonelCacheMutationKind, int64_t deltaBytes)> onCacheMutation;

    // StorageManager persist() IPC hook (invoked on main thread).
    std::function<bool(const std::string& topOrigin, const std::string& clientOrigin)> onPersistRequest;
};

// Real in-process IndexedDB bridge connecting WebCore::IDBClient::IDBConnectionToServer
// to WebCore::IDBServer::IDBServer running on a dedicated WTF::WorkQueue.
// Uses only WEBCORE_EXPORT and inline WebCore symbols across Linux, macOS, and Windows.
class MonelInProcessIDBServer final
    : public WebCore::IDBClient::IDBConnectionToServerDelegate
    , public WebCore::IDBServer::IDBConnectionToClientDelegate
    , public ThreadSafeRefCounted<MonelInProcessIDBServer> {
    WTF_DEPRECATED_MAKE_FAST_ALLOCATED(MonelInProcessIDBServer);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(MonelInProcessIDBServer);
public:
    using SpaceRequestCallback = std::function<bool(const std::string& topOrigin, const std::string& clientOrigin, uint64_t requestedBytes)>;
    using MutationCallback = std::function<void(const std::string& origin, const std::string& databaseName, MonelIdbMutationKind)>;

    static Ref<MonelInProcessIDBServer> create(PAL::SessionID, const String& databaseDirectoryPath, SpaceRequestCallback&&, MutationCallback&&);
    ~MonelInProcessIDBServer() final;

    WebCore::IDBClient::IDBConnectionToServer& connectionToServer() const { return *m_connectionToServer; }
    void shutdown();

    void closeAndDeleteDatabasesModifiedSince(WallTime);
    void closeAndDeleteDatabasesForOrigins(const Vector<WebCore::SecurityOriginData>&);
    uint64_t diskUsageForOrigin(const WebCore::ClientOrigin&) const;

    void ref() const final { ThreadSafeRefCounted::ref(); }
    void deref() const final { ThreadSafeRefCounted::deref(); }

    // WebCore::IDBClient::IDBConnectionToServerDelegate
    std::optional<WebCore::IDBConnectionIdentifier> identifier() const final;
    void deleteDatabase(const WebCore::IDBOpenRequestData&) final;
    void openDatabase(const WebCore::IDBOpenRequestData&) final;
    void abortTransaction(const WebCore::IDBResourceIdentifier&) final;
    void commitTransaction(const WebCore::IDBResourceIdentifier&, uint64_t pendingCountRequest) final;
    void didFinishHandlingVersionChangeTransaction(WebCore::IDBDatabaseConnectionIdentifier, const WebCore::IDBResourceIdentifier&) final;
    void createObjectStore(const WebCore::IDBRequestData&, const WebCore::IDBObjectStoreInfo&) final;
    void deleteObjectStore(const WebCore::IDBRequestData&, const String& objectStoreName) final;
    void renameObjectStore(const WebCore::IDBRequestData&, WebCore::IDBObjectStoreIdentifier, const String& newName) final;
    void clearObjectStore(const WebCore::IDBRequestData&, WebCore::IDBObjectStoreIdentifier) final;
    void createIndex(const WebCore::IDBRequestData&, const WebCore::IDBIndexInfo&) final;
    void deleteIndex(const WebCore::IDBRequestData&, WebCore::IDBObjectStoreIdentifier, const String& indexName) final;
    void renameIndex(const WebCore::IDBRequestData&, WebCore::IDBObjectStoreIdentifier, WebCore::IDBIndexIdentifier, const String& newName) final;
    void putOrAdd(const WebCore::IDBRequestData&, const WebCore::IDBKeyData&, const WebCore::IDBValue&, const WebCore::IndexIDToIndexKeyMap&, const WebCore::IndexedDB::ObjectStoreOverwriteMode) final;
    void getRecord(const WebCore::IDBRequestData&, const WebCore::IDBGetRecordData&) final;
    void getAllRecords(const WebCore::IDBRequestData&, const WebCore::IDBGetAllRecordsData&) final;
    void getCount(const WebCore::IDBRequestData&, const WebCore::IDBKeyRangeData&) final;
    void deleteRecord(const WebCore::IDBRequestData&, const WebCore::IDBKeyRangeData&) final;
    void openCursor(const WebCore::IDBRequestData&, const WebCore::IDBCursorInfo&) final;
    void iterateCursor(const WebCore::IDBRequestData&, const WebCore::IDBIterateCursorData&) final;
    void establishTransaction(WebCore::IDBDatabaseConnectionIdentifier, const WebCore::IDBTransactionInfo&) final;
    void databaseConnectionPendingClose(WebCore::IDBDatabaseConnectionIdentifier) final;
    void databaseConnectionClosed(WebCore::IDBDatabaseConnectionIdentifier) final;
    void abortOpenAndUpgradeNeeded(WebCore::IDBDatabaseConnectionIdentifier, const std::optional<WebCore::IDBResourceIdentifier>& transactionIdentifier) final;
    void didFireVersionChangeEvent(WebCore::IDBDatabaseConnectionIdentifier, const WebCore::IDBResourceIdentifier& requestIdentifier, const WebCore::IndexedDB::ConnectionClosedOnBehalfOfServer) final;
    void didGenerateIndexKeyForRecord(const WebCore::IDBResourceIdentifier& transactionIdentifier, const WebCore::IDBResourceIdentifier& requestIdentifier, const WebCore::IDBIndexInfo&, const WebCore::IDBKeyData&, const WebCore::IndexKey&, std::optional<int64_t> recordID) final;
    void openDBRequestCancelled(const WebCore::IDBOpenRequestData&) final;
    void getAllDatabaseNamesAndVersions(const WebCore::IDBResourceIdentifier&, const WebCore::ClientOrigin&) final;

    // WebCore::IDBServer::IDBConnectionToClientDelegate
    void didDeleteDatabase(const WebCore::IDBResultData&) final;
    void didOpenDatabase(const WebCore::IDBResultData&) final;
    void didAbortTransaction(const WebCore::IDBResourceIdentifier& transactionIdentifier, const WebCore::IDBError&) final;
    void didCommitTransaction(const WebCore::IDBResourceIdentifier& transactionIdentifier, const WebCore::IDBError&) final;
    void didCreateObjectStore(const WebCore::IDBResultData&) final;
    void didDeleteObjectStore(const WebCore::IDBResultData&) final;
    void didRenameObjectStore(const WebCore::IDBResultData&) final;
    void didClearObjectStore(const WebCore::IDBResultData&) final;
    void didCreateIndex(const WebCore::IDBResultData&) final;
    void didDeleteIndex(const WebCore::IDBResultData&) final;
    void didRenameIndex(const WebCore::IDBResultData&) final;
    void didPutOrAdd(const WebCore::IDBResultData&) final;
    void didGetRecord(const WebCore::IDBResultData&) final;
    void didGetAllRecords(const WebCore::IDBResultData&) final;
    void didGetCount(const WebCore::IDBResultData&) final;
    void didDeleteRecord(const WebCore::IDBResultData&) final;
    void didOpenCursor(const WebCore::IDBResultData&) final;
    void didIterateCursor(const WebCore::IDBResultData&) final;
    void fireVersionChangeEvent(WebCore::IDBServer::UniqueIDBDatabaseConnection&, const WebCore::IDBResourceIdentifier& requestIdentifier, uint64_t requestedVersion) final;
    void generateIndexKeyForRecord(const WebCore::IDBResourceIdentifier& requestIdentifier, const WebCore::IDBIndexInfo&, const std::optional<WebCore::IDBKeyPath>&, const WebCore::IDBKeyData&, const WebCore::IDBValue&, std::optional<int64_t> recordID) final;
    void didStartTransaction(const WebCore::IDBResourceIdentifier& transactionIdentifier, const WebCore::IDBError&) final;
    void didCloseFromServer(WebCore::IDBServer::UniqueIDBDatabaseConnection&, const WebCore::IDBError&) final;
    void notifyOpenDBRequestBlocked(const WebCore::IDBResourceIdentifier& requestIdentifier, uint64_t oldVersion, uint64_t newVersion) final;
    void didGetAllDatabaseNamesAndVersions(const WebCore::IDBResourceIdentifier&, Vector<WebCore::IDBDatabaseNameAndVersion>&&) final;

private:
    MonelInProcessIDBServer(PAL::SessionID, const String& databaseDirectoryPath, SpaceRequestCallback&&, MutationCallback&&);

    void dispatchTask(Function<void()>&&);
    void dispatchTaskReply(Function<void()>&&);
    void notifyMutationOnMainThread(std::string&& origin, std::string&& databaseName, MonelIdbMutationKind);

    String m_databaseDirectoryPath;
    SpaceRequestCallback m_spaceRequestCallback;
    MutationCallback m_mutationCallback;
    std::atomic<bool> m_isClosed { false };
    std::unique_ptr<WebCore::IDBServer::IDBServer> m_server;
    RefPtr<WebCore::IDBClient::IDBConnectionToServer> m_connectionToServer;
    RefPtr<WebCore::IDBServer::IDBConnectionToClient> m_connectionToClient;
    const Ref<WTF::WorkQueue> m_queue;
};

// DatabaseProvider backed by MonelInProcessIDBServer per PAL::SessionID.
class MonelDatabaseProvider final : public WebCore::DatabaseProvider {
public:
    static Ref<MonelDatabaseProvider> create(std::shared_ptr<MonelStorageCallbacks> callbacks);
    ~MonelDatabaseProvider() final;

    Ref<WebCore::IDBClient::IDBConnectionToServer> idbConnectionToServerForSession(PAL::SessionID) final;

    void shutdown();
    void clearOrigin(const WebCore::SecurityOriginData&);
    uint64_t estimatedUsageBytes(const WebCore::ClientOrigin&) const;

private:
    explicit MonelDatabaseProvider(std::shared_ptr<MonelStorageCallbacks> callbacks);

    std::shared_ptr<MonelStorageCallbacks> m_callbacks;
    mutable Lock m_lock;
    HashMap<PAL::SessionID, Ref<MonelInProcessIDBServer>> m_servers WTF_GUARDED_BY_LOCK(m_lock);
};

// Working localStorage + sessionStorage provider with origin isolation, StorageEvent
// broadcast, quota enforcement, and IPC persistence callbacks.
class MonelStorageNamespaceProvider final : public WebCore::StorageNamespaceProvider {
public:
    static Ref<MonelStorageNamespaceProvider> create(std::shared_ptr<MonelStorageCallbacks> callbacks);
    ~MonelStorageNamespaceProvider() final;

    // WebCore::StorageNamespaceProvider
    RefPtr<WebCore::StorageNamespace> sessionStorageNamespace(const WebCore::SecurityOrigin& topLevelOrigin, WebCore::Page&, ShouldCreateNamespace = ShouldCreateNamespace::Yes) final;
    void cloneSessionStorageNamespaceForPage(WebCore::Page& sourcePage, WebCore::Page& targetPage) final;

    // External host IPC synchronization helpers.
    void hydrateLocalStorage(const WebCore::SecurityOriginData& origin, const std::vector<std::pair<std::string, std::string>>& entries);
    void applyRemoteLocalStorageSet(const WebCore::SecurityOriginData& origin, const std::string& key, const std::string& value);
    void applyRemoteLocalStorageRemove(const WebCore::SecurityOriginData& origin, const std::string& key);
    void applyRemoteLocalStorageClear(const WebCore::SecurityOriginData& origin);
    void releasePageSessionStorage(WebCore::Page&);
    uint64_t estimatedUsageBytes(const WebCore::ClientOrigin&) const;

private:
    explicit MonelStorageNamespaceProvider(std::shared_ptr<MonelStorageCallbacks> callbacks);

    Ref<WebCore::StorageNamespace> createLocalStorageNamespace(unsigned quota, PAL::SessionID) final;
    Ref<WebCore::StorageNamespace> createTransientLocalStorageNamespace(WebCore::SecurityOrigin&, unsigned quota, PAL::SessionID) final;

    std::shared_ptr<MonelStorageCallbacks> m_callbacks;
    HashMap<WebCore::Page*, Ref<WebCore::StorageNamespace>> m_sessionNamespaces;
};

// Working thread-safe Cache API provider (window.caches / self.caches) with origin
// isolation, spec-compliant queryCacheMatch, reference counting, and quota enforcement.
class MonelCacheStorageConnection final : public WebCore::CacheStorageConnection {
public:
    static Ref<MonelCacheStorageConnection> create(std::shared_ptr<MonelStorageCallbacks> callbacks);
    ~MonelCacheStorageConnection() final;

    // WebCore::CacheStorageConnection
    Ref<OpenPromise> open(const WebCore::ClientOrigin&, const String& cacheName) final;
    Ref<RemovePromise> remove(WebCore::DOMCacheIdentifier) final;
    Ref<RetrieveCachesPromise> retrieveCaches(const WebCore::ClientOrigin&, uint64_t updateCounter) final;
    Ref<RetrieveRecordsPromise> retrieveRecords(WebCore::DOMCacheIdentifier, WebCore::RetrieveRecordsOptions&&) final;
    Ref<BatchPromise> batchDeleteOperation(WebCore::DOMCacheIdentifier, const WebCore::ResourceRequest&, WebCore::CacheQueryOptions&&) final;
    Ref<BatchPromise> batchPutOperation(WebCore::DOMCacheIdentifier, Vector<WebCore::DOMCacheEngine::CrossThreadRecord>&&) final;

    void reference(WebCore::DOMCacheIdentifier) final;
    void dereference(WebCore::DOMCacheIdentifier) final;
    void lockStorage(const WebCore::ClientOrigin&) final;
    void unlockStorage(const WebCore::ClientOrigin&) final;
    Ref<CompletionPromise> clearMemoryRepresentation(const WebCore::ClientOrigin&) final;

    uint64_t estimatedUsageBytes(const WebCore::ClientOrigin&) const;
    void clearOrigin(const WebCore::ClientOrigin&);

private:
    struct CacheEntry;
    struct OriginCaches;

    explicit MonelCacheStorageConnection(std::shared_ptr<MonelStorageCallbacks> callbacks);
    void maybePruneRemovedCacheLocked(WebCore::DOMCacheIdentifier) WTF_REQUIRES_LOCK(m_lock);

    std::shared_ptr<MonelStorageCallbacks> m_callbacks;
    mutable Lock m_lock;
    HashMap<WebCore::ClientOrigin, std::unique_ptr<OriginCaches>> m_origins WTF_GUARDED_BY_LOCK(m_lock);
    HashMap<WebCore::DOMCacheIdentifier, std::unique_ptr<CacheEntry>> m_cachesById WTF_GUARDED_BY_LOCK(m_lock);
    HashMap<WebCore::ClientOrigin, uint32_t> m_storageLocks WTF_GUARDED_BY_LOCK(m_lock);
    uint64_t m_nextRecordId WTF_GUARDED_BY_LOCK(m_lock) { 1 };
};

class MonelCacheStorageProvider final : public WebCore::CacheStorageProvider {
public:
    static Ref<MonelCacheStorageProvider> create(std::shared_ptr<MonelStorageCallbacks> callbacks);
    ~MonelCacheStorageProvider() final;

    Ref<WebCore::CacheStorageConnection> createCacheStorageConnection() final;
    MonelCacheStorageConnection& connection() const { return m_connection.get(); }

private:
    explicit MonelCacheStorageProvider(std::shared_ptr<MonelStorageCallbacks> callbacks);

    Ref<MonelCacheStorageConnection> m_connection;
};

// Working navigator.storage StorageConnection & StorageProvider reporting combined
// usage/quota estimates across localStorage, Cache API, and IndexedDB.
class MonelStorageConnection final : public WebCore::StorageConnection {
public:
    static Ref<MonelStorageConnection> create(
        std::shared_ptr<MonelStorageCallbacks> callbacks,
        Ref<MonelDatabaseProvider> databaseProvider,
        Ref<MonelStorageNamespaceProvider> storageNamespaceProvider,
        Ref<MonelCacheStorageProvider> cacheStorageProvider);
    ~MonelStorageConnection() final;

    void getPersisted(WebCore::ClientOrigin&&, PersistCallback&&) final;
    void persist(const WebCore::ClientOrigin&, PersistCallback&&) final;
    void fileSystemGetDirectory(WebCore::ClientOrigin&&, GetDirectoryCallback&&) final;
    void getEstimate(WebCore::ClientOrigin&&, GetEstimateCallback&&) final;

private:
    MonelStorageConnection(
        std::shared_ptr<MonelStorageCallbacks> callbacks,
        Ref<MonelDatabaseProvider> databaseProvider,
        Ref<MonelStorageNamespaceProvider> storageNamespaceProvider,
        Ref<MonelCacheStorageProvider> cacheStorageProvider);

    std::shared_ptr<MonelStorageCallbacks> m_callbacks;
    Ref<MonelDatabaseProvider> m_databaseProvider;
    Ref<MonelStorageNamespaceProvider> m_storageNamespaceProvider;
    Ref<MonelCacheStorageProvider> m_cacheStorageProvider;
    mutable Lock m_lock;
    HashSet<WebCore::ClientOrigin> m_persistedOrigins WTF_GUARDED_BY_LOCK(m_lock);
};

class MonelStorageProvider final : public WebCore::StorageProvider {
    WTF_DEPRECATED_MAKE_FAST_ALLOCATED(MonelStorageProvider);
public:
    MonelStorageProvider(Ref<MonelStorageConnection> connection, std::string mediaKeysDirectoryPath);
    ~MonelStorageProvider() final;

    WebCore::StorageConnection& storageConnection() final;
    String ensureMediaKeysStorageDirectoryForOrigin(const WebCore::SecurityOriginData&) final;
    String ensureMediaKeysStorageDirectoryForOrigin(const WebCore::SecurityOriginData& origin, std::optional<WebCore::FrameIdentifier>) final { return ensureMediaKeysStorageDirectoryForOrigin(origin); }
    void setMediaKeysStorageDirectory(const String&) final;

private:
    Ref<MonelStorageConnection> m_connection;
    String m_mediaKeysStorageDirectory;
};

// Clean host-level bundle for 1-line PageConfiguration attachment in MonelWebCoreHost.
class MonelStorageBundle final {
public:
    static std::unique_ptr<MonelStorageBundle> create(MonelStorageCallbacks&& callbacks = { });
    ~MonelStorageBundle();

    MonelStorageBundle(const MonelStorageBundle&) = delete;
    MonelStorageBundle& operator=(const MonelStorageBundle&) = delete;

    // Wires databaseProvider, storageNamespaceProvider, cacheStorageProvider, and
    // storageProvider into a WebCore::PageConfiguration.
    void attachToPageConfiguration(WebCore::PageConfiguration& config) const;

    // Release page-scoped sessionStorage on page teardown.
    void releasePage(WebCore::Page& page);

    // Cleanly stop IDB background queue and detach host callbacks.
    void shutdown();

    MonelDatabaseProvider& databaseProvider() const { return m_databaseProvider.get(); }
    MonelStorageNamespaceProvider& storageNamespaceProvider() const { return m_storageNamespaceProvider.get(); }
    MonelCacheStorageProvider& cacheStorageProvider() const { return m_cacheStorageProvider.get(); }
    MonelStorageConnection& storageConnection() const { return m_storageConnection.get(); }

private:
    explicit MonelStorageBundle(std::shared_ptr<MonelStorageCallbacks> callbacks);

    std::shared_ptr<MonelStorageCallbacks> m_callbacks;
    Ref<MonelDatabaseProvider> m_databaseProvider;
    Ref<MonelStorageNamespaceProvider> m_storageNamespaceProvider;
    Ref<MonelCacheStorageProvider> m_cacheStorageProvider;
    Ref<MonelStorageConnection> m_storageConnection;
};

} // namespace Monel
