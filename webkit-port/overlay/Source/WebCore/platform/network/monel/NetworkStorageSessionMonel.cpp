/*
 * Copyright (C) 2026 Monel Project. All rights reserved.
 * Copyright (C) 2020 Sony Interactive Entertainment Inc.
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
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
 * THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "config.h"
#include "NetworkStorageSession.h"
#include "NetworkStorageSessionMonel.h"

#if PLATFORM(MONEL) && !PLATFORM(COCOA)

#include "Cookie.h"
#include "CookieJarDB.h"
#include "CookieRequestHeaderFieldProxy.h"
#include "CookieStoreGetOptions.h"
#include "HTTPCookieAcceptPolicy.h"
#include "NetworkingContext.h"
#include "NotImplemented.h"
#include <cstdlib>
#include <wtf/FileSystem.h>
#include <wtf/HashMap.h>
#include <wtf/NeverDestroyed.h>
#include <wtf/URL.h>
#include <wtf/Vector.h>
#include <wtf/text/MakeString.h>
#include <wtf/text/StringBuilder.h>

namespace WebCore {

static String defaultCookieJarPath(PAL::SessionID sessionID)
{
    if (sessionID.isEphemeral())
        return ":memory:"_s;

    if (const char* cookieJarPath = std::getenv("MONEL_COOKIE_JAR_PATH"))
        return String::fromUTF8(cookieJarPath);

    static constexpr auto defaultFileName = "monel-cookie.jar.db"_s;
    auto storageDir = FileSystem::userDataDirectory();
    if (!storageDir.isEmpty())
        return FileSystem::pathByAppendingComponent(FileSystem::pathByAppendingComponent(storageDir, "monel"_s), defaultFileName);

    return defaultFileName;
}

static HashMap<const NetworkStorageSession*, std::unique_ptr<CookieJarDB>>& cookieJarMap()
{
    static NeverDestroyed<HashMap<const NetworkStorageSession*, std::unique_ptr<CookieJarDB>>> map;
    return map;
}

static CookieJarDB& cookieDatabaseForSession(const NetworkStorageSession& session)
{
    auto* entry = cookieJarMap().get(&session);
    RELEASE_ASSERT(entry);
    entry->open();
    return *entry;
}

static std::pair<String, bool> cookiesForSession(const NetworkStorageSession& session, const URL& firstParty, const URL& url, bool forHTTPHeader, IncludeSecureCookies includeSecureCookies)
{
    StringBuilder cookies;
    bool didAccessSecureCookies = false;
    auto searchHTTPOnly = forHTTPHeader ? std::nullopt : std::optional<bool> { false };
    auto secure = includeSecureCookies == IncludeSecureCookies::Yes ? std::nullopt : std::optional<bool> { false };

    if (auto result = cookieDatabaseForSession(session).searchCookies(firstParty, url, searchHTTPOnly, secure, std::nullopt)) {
        for (const auto& cookie : *result) {
            if (!cookies.isEmpty())
                cookies.append("; "_s);
            if (!cookie.name.isEmpty())
                cookies.append(cookie.name, '=');
            if (cookie.secure)
                didAccessSecureCookies = true;
            cookies.append(cookie.value);
        }
    }

    return { cookies.toString(), didAccessSecureCookies };
}

NetworkStorageSession::NetworkStorageSession(PAL::SessionID sessionID, NetworkingContext* context)
    : m_sessionID(sessionID)
    , m_context(context)
{
    cookieJarMap().add(this, makeUnique<CookieJarDB>(defaultCookieJarPath(sessionID)));
}

NetworkStorageSession::~NetworkStorageSession()
{
    clearCookiesVersionChangeCallbacks();
    cookieJarMap().remove(this);
}

NetworkingContext* NetworkStorageSession::context() const
{
    return m_context.get();
}

void setMonelCookieAcceptPolicy(NetworkStorageSession& session, HTTPCookieAcceptPolicy policy)
{
    cookieDatabaseForSession(session).setAcceptPolicy(policy);
}

void setMonelCookiesFromHTTPResponse(const NetworkStorageSession& session, const URL& firstParty, const URL& url, const String& cookieString)
{
    cookieDatabaseForSession(session).setCookie(firstParty, url, cookieString, CookieJarDB::Source::Network);
}

HTTPCookieAcceptPolicy NetworkStorageSession::cookieAcceptPolicy() const
{
    return cookieDatabaseForSession(*this).acceptPolicy();
}

void NetworkStorageSession::setCookiesFromDOM(const URL& firstParty, const SameSiteInfo&, const URL& url, std::optional<FrameIdentifier>, std::optional<PageIdentifier> pageID, ApplyTrackingPrevention, RequiresScriptTrackingPrivacy requiresScriptTrackingPrivacy, const String& value, ShouldRelaxThirdPartyCookieBlocking, IsKnownCrossSiteTracker) const
{
    auto cappedLifetime = clientSideCookieCap(RegistrableDomain { firstParty }, requiresScriptTrackingPrivacy, pageID);
    cookieDatabaseForSession(*this).setCookie(firstParty, url, value, CookieJarDB::Source::Script, cappedLifetime);
}

bool NetworkStorageSession::setCookieFromDOM(const URL& firstParty, const SameSiteInfo&, const URL& url, std::optional<FrameIdentifier>, std::optional<PageIdentifier>, ApplyTrackingPrevention, RequiresScriptTrackingPrivacy, const Cookie& cookie, ShouldRelaxThirdPartyCookieBlocking, IsKnownCrossSiteTracker) const
{
    if (cookie.name.isEmpty() || !url.isValid() || !firstParty.isValid())
        return false;
    return cookieDatabaseForSession(*this).setCookie(cookie);
}

std::pair<String, bool> NetworkStorageSession::cookiesForDOM(const URL& firstParty, const SameSiteInfo&, const URL& url, std::optional<FrameIdentifier>, std::optional<PageIdentifier>, IncludeSecureCookies includeSecureCookies, ApplyTrackingPrevention, ShouldRelaxThirdPartyCookieBlocking, IsKnownCrossSiteTracker) const
{
    return cookiesForSession(*this, firstParty, url, false, includeSecureCookies);
}

std::optional<Vector<Cookie>> NetworkStorageSession::cookiesForDOMAsVector(const URL& firstParty, const SameSiteInfo&, const URL& url, std::optional<FrameIdentifier>, std::optional<PageIdentifier>, IncludeSecureCookies includeSecureCookies, ApplyTrackingPrevention, ShouldRelaxThirdPartyCookieBlocking, IsKnownCrossSiteTracker, CookieStoreGetOptions&& options) const
{
    auto secure = includeSecureCookies == IncludeSecureCookies::Yes ? std::nullopt : std::optional<bool> { false };
    auto cookies = cookieDatabaseForSession(*this).searchCookies(firstParty, url, std::optional<bool> { false }, secure, std::nullopt);
    if (!cookies)
        return std::nullopt;
    if (options.name.isEmpty())
        return cookies;
    Vector<Cookie> filtered;
    for (auto& cookie : *cookies) {
        if (cookie.name == options.name)
            filtered.append(WTF::move(cookie));
    }
    return filtered;
}

void NetworkStorageSession::setCookies(const Vector<Cookie>& cookies, const URL&, const URL&)
{
    auto& db = cookieDatabaseForSession(*this);
    for (const auto& cookie : cookies)
        db.setCookie(cookie);
}

void NetworkStorageSession::setCookie(const Cookie& cookie)
{
    cookieDatabaseForSession(*this).setCookie(cookie);
}

void NetworkStorageSession::setCookie(const Cookie& cookie, const URL&, const URL&)
{
    setCookie(cookie);
}

void NetworkStorageSession::deleteCookie(const Cookie& cookie, CompletionHandler<void()>&& completionHandler)
{
    String url = makeString(cookie.secure ? "https"_s : "http"_s, "://"_s, cookie.domain, cookie.path);
    cookieDatabaseForSession(*this).deleteCookie(url, cookie.name);
    completionHandler();
}

void NetworkStorageSession::deleteCookie(const URL&, const URL& url, const String& name, CompletionHandler<void()>&& completionHandler) const
{
    cookieDatabaseForSession(*this).deleteCookie(url.string(), name);
    completionHandler();
}

void NetworkStorageSession::deleteAllCookies(CompletionHandler<void()>&& completionHandler)
{
    cookieDatabaseForSession(*this).deleteAllCookies();
    completionHandler();
}

void NetworkStorageSession::deleteAllCookiesModifiedSince(WallTime, CompletionHandler<void()>&& completionHandler)
{
    notImplemented();
    completionHandler();
}

void NetworkStorageSession::deleteCookiesForHostnames(std::span<const String> cookieHostNames, IncludeHttpOnlyCookies includeHttpOnlyCookies, ScriptWrittenCookiesOnly, CompletionHandler<void()>&& completionHandler)
{
    auto& db = cookieDatabaseForSession(*this);
    for (const auto& hostname : cookieHostNames)
        db.deleteCookiesForHostname(hostname, includeHttpOnlyCookies);
    completionHandler();
}

Vector<Cookie> NetworkStorageSession::getAllCookies()
{
    return cookieDatabaseForSession(*this).getAllCookies();
}

void NetworkStorageSession::getHostnamesWithCookies(HashSet<String>& hostnames)
{
    hostnames = cookieDatabaseForSession(*this).allDomains();
}

Vector<Cookie> NetworkStorageSession::getCookies(const URL& url)
{
    return cookieDatabaseForSession(*this).searchCookies(url, url, std::nullopt, std::nullopt, std::nullopt).value_or(Vector<Cookie> { });
}

void NetworkStorageSession::hasCookies(const RegistrableDomain& domain, CompletionHandler<void(bool)>&& completionHandler) const
{
    auto all = cookieDatabaseForSession(*this).allDomains();
    for (const auto& cookieDomain : all) {
        String normalized = cookieDomain.startsWith('.') ? cookieDomain.substring(1) : cookieDomain;
        if (RegistrableDomain::uncheckedCreateFromHost(normalized) == domain) {
            completionHandler(true);
            return;
        }
    }
    completionHandler(false);
}

bool NetworkStorageSession::getRawCookies(const URL& firstParty, const SameSiteInfo&, const URL& url, std::optional<FrameIdentifier>, std::optional<PageIdentifier>, ApplyTrackingPrevention, ShouldRelaxThirdPartyCookieBlocking, Vector<Cookie>& rawCookies) const
{
    auto cookies = cookieDatabaseForSession(*this).searchCookies(firstParty, url, std::nullopt, std::nullopt, std::nullopt);
    if (!cookies)
        return false;

    rawCookies = WTF::move(*cookies);
    return true;
}

std::pair<String, bool> NetworkStorageSession::cookieRequestHeaderFieldValue(const URL& firstParty, const SameSiteInfo&, const URL& url, std::optional<FrameIdentifier>, std::optional<PageIdentifier>, IncludeSecureCookies includeSecureCookies, ApplyTrackingPrevention, ShouldRelaxThirdPartyCookieBlocking, IsKnownCrossSiteTracker) const
{
    return cookiesForSession(*this, firstParty, url, true, includeSecureCookies);
}

std::pair<String, bool> NetworkStorageSession::cookieRequestHeaderFieldValue(const CookieRequestHeaderFieldProxy& headerFieldProxy) const
{
    return cookieRequestHeaderFieldValue(headerFieldProxy.firstParty, headerFieldProxy.sameSiteInfo, headerFieldProxy.url, headerFieldProxy.frameID, headerFieldProxy.pageID, headerFieldProxy.includeSecureCookies, ApplyTrackingPrevention::Yes, ShouldRelaxThirdPartyCookieBlocking::No, IsKnownCrossSiteTracker::No);
}

} // namespace WebCore

#endif // PLATFORM(MONEL) && !PLATFORM(COCOA)
