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

#include <WebCore/Cookie.h>
#include <WebCore/CookieJar.h>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <wtf/CompletionHandler.h>
#include <wtf/Ref.h>
#include <wtf/URL.h>
#include <wtf/Vector.h>
#include <wtf/text/WTFString.h>

namespace Monel {

// RFC 6265 in-memory cookie jar shared across all pages inside a MonelWebCore
// process. Implements document.cookie DOM access (blocking HttpOnly cookies),
// HTTP Set-Cookie / Cookie header integration, domain/path/secure/expiry
// matching, and __Secure- / __Host- cookie prefix enforcement.
class MonelCookieJar final : public WebCore::CookieJar {
public:
    static Ref<MonelCookieJar> create();
    ~MonelCookieJar() final;

    // HTTP Set-Cookie header ingestion (permits HttpOnly cookies).
    void setCookieFromHttp(const WTF::URL& url, std::string_view setCookieHeader);

    // WebCore::CookieJar
    String cookies(WebCore::Document&, const WTF::URL&) const final;
    void setCookies(WebCore::Document&, const WTF::URL&, const String& cookieString) final;
    bool cookiesEnabled(WebCore::Document&) final;
    void remoteCookiesEnabled(const WebCore::Document&, CompletionHandler<void(bool)>&&) const final;
    std::pair<String, WebCore::SecureCookiesAccessed> cookieRequestHeaderFieldValue(
        const WTF::URL& firstParty,
        const WebCore::SameSiteInfo&,
        const WTF::URL&,
        std::optional<WebCore::FrameIdentifier>,
        std::optional<WebCore::PageIdentifier>,
        WebCore::IncludeSecureCookies) const final;
    bool getRawCookies(WebCore::Document&, const WTF::URL&, Vector<WebCore::Cookie>&) const final;
    void setRawCookie(const WebCore::Document&, const WebCore::Cookie&, WebCore::ShouldPartitionCookie) final;
    void deleteCookie(const WebCore::Document&, const WTF::URL&, const String& cookieName, CompletionHandler<void()>&&) final;
    void getCookiesAsync(WebCore::Document&, const WTF::URL&, const WebCore::CookieStoreGetOptions&, CompletionHandler<void(std::optional<Vector<WebCore::Cookie>>&&)>&&) const final;
    void setCookieAsync(WebCore::Document&, const WTF::URL&, const WebCore::Cookie&, CompletionHandler<void(bool)>&&) const final;

private:
    struct StoredCookie {
        std::string name;
        std::string value;
        std::string domain;
        std::string path;
        bool hostOnly { true };
        bool secure { false };
        bool httpOnly { false };
        bool hasExpiry { false };
        double expiryEpochSeconds { 0.0 };
        double creationEpochSeconds { 0.0 };
        uint64_t creationSeq { 0 };
        WebCore::Cookie::SameSitePolicy sameSite { WebCore::Cookie::SameSitePolicy::Lax };
    };

    MonelCookieJar();

    bool parseAndStoreLocked(const WTF::URL& url, std::string_view rawCookie, bool fromDom);
    void pruneExpiredLocked(double nowSeconds) const;
    std::vector<const StoredCookie*> collectMatchingLocked(
        const WTF::URL& url,
        bool includeHttpOnly,
        bool includeSecure,
        bool& outAccessedSecure) const;

    mutable std::mutex m_mutex;
    mutable std::vector<StoredCookie> m_cookies;
    uint64_t m_nextSeq { 1 };
};

} // namespace Monel
