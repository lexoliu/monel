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
#include "MonelCookieJar.h"

#include <WebCore/CookieStoreGetOptions.h>
#include <WebCore/Document.h>
#include <WebCore/Settings.h>
#include <WebCore/StorageSessionProvider.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <ctime>
#include <limits>
#include <wtf/WallTime.h>
#include <wtf/text/CString.h>

namespace Monel {

namespace {

constexpr size_t kMaxCookieNameValueBytes = 4096u;
constexpr size_t kMaxTotalCookies = 4096u;

class EmptyStorageSessionProvider final : public WebCore::StorageSessionProvider {
public:
    static Ref<EmptyStorageSessionProvider> create()
    {
        return adoptRef(*new EmptyStorageSessionProvider());
    }

    WebCore::NetworkStorageSession* storageSession() const final { return nullptr; }
};

std::string toStdUtf8(const String& s)
{
    auto utf8 = s.utf8();
    return std::string(utf8.data(), utf8.length());
}

std::string asciiLower(std::string_view sv)
{
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv)
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    return out;
}

std::string_view trimWsp(std::string_view sv)
{
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t'))
        sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t'))
        sv.remove_suffix(1);
    return sv;
}

bool containsDisallowedControlChar(std::string_view sv)
{
    for (unsigned char ch : sv) {
        if ((ch <= 0x08u) || (ch >= 0x0Au && ch <= 0x1Fu) || ch == 0x7Fu)
            return true;
    }
    return false;
}

bool isIpAddressHost(std::string_view host)
{
    if (host.empty())
        return false;
    if (host.front() == '[' || host.find(':') != std::string_view::npos)
        return true;

    int dots = 0;
    int partLen = 0;
    int partVal = 0;
    for (char ch : host) {
        if (ch == '.') {
            if (partLen == 0)
                return false;
            ++dots;
            partLen = 0;
            partVal = 0;
        } else if (ch >= '0' && ch <= '9') {
            partVal = partVal * 10 + (ch - '0');
            ++partLen;
            if (partLen > 3 || partVal > 255)
                return false;
        } else {
            return false;
        }
    }
    return dots == 3 && partLen > 0;
}

std::string canonicalHost(const WTF::URL& url)
{
    auto host = toStdUtf8(url.host().toString());
    while (!host.empty() && host.back() == '.')
        host.pop_back();
    return asciiLower(host);
}

bool domainMatches(std::string_view requestHost, std::string_view cookieDomain)
{
    if (requestHost.empty() || cookieDomain.empty())
        return false;
    if (requestHost == cookieDomain)
        return true;
    if (isIpAddressHost(requestHost))
        return false;
    if (requestHost.size() <= cookieDomain.size())
        return false;
    size_t dotPos = requestHost.size() - cookieDomain.size() - 1;
    return requestHost[dotPos] == '.' && requestHost.substr(dotPos + 1) == cookieDomain;
}

std::string defaultCookiePath(const WTF::URL& url)
{
    std::string path = toStdUtf8(url.path().toString());
    if (path.empty() || path.front() != '/')
        return "/";
    size_t lastSlash = path.rfind('/');
    if (lastSlash == 0 || lastSlash == std::string::npos)
        return "/";
    return path.substr(0, lastSlash);
}

bool pathMatches(std::string_view requestPath, std::string_view cookiePath)
{
    std::string_view req = requestPath.empty() ? std::string_view("/") : requestPath;
    if (req == cookiePath)
        return true;
    if (req.size() > cookiePath.size() && req.substr(0, cookiePath.size()) == cookiePath) {
        if (!cookiePath.empty() && cookiePath.back() == '/')
            return true;
        if (req[cookiePath.size()] == '/')
            return true;
    }
    return false;
}

bool isCookieDelimiter(unsigned char c)
{
    return c == 0x09u
        || (c >= 0x20u && c <= 0x2Fu)
        || (c >= 0x3Bu && c <= 0x40u)
        || (c >= 0x5Bu && c <= 0x60u)
        || (c >= 0x7Bu && c <= 0x7Eu);
}

// RFC 6265 Section 5.1.1 date parser returning Unix epoch seconds in UTC.
std::optional<double> parseRfc6265Date(std::string_view input)
{
    std::vector<std::string_view> tokens;
    size_t i = 0;
    while (i < input.size()) {
        while (i < input.size() && isCookieDelimiter(static_cast<unsigned char>(input[i])))
            ++i;
        size_t start = i;
        while (i < input.size() && !isCookieDelimiter(static_cast<unsigned char>(input[i])))
            ++i;
        if (i > start)
            tokens.push_back(input.substr(start, i - start));
    }

    bool foundTime = false;
    bool foundDay = false;
    bool foundMonth = false;
    bool foundYear = false;
    int hour = 0;
    int minute = 0;
    int second = 0;
    int day = 0;
    int month = 0;
    int year = 0;

    auto parseDigits = [](std::string_view tok, size_t minDigits, size_t maxDigits, int& outVal) -> bool {
        size_t n = 0;
        while (n < tok.size() && tok[n] >= '0' && tok[n] <= '9')
            ++n;
        if (n < minDigits || n > maxDigits)
            return false;
        if (n < tok.size() && std::isdigit(static_cast<unsigned char>(tok[n])))
            return false;
        int val = 0;
        for (size_t k = 0; k < n; ++k)
            val = val * 10 + (tok[k] - '0');
        outVal = val;
        return true;
    };

    static const char* kMonths[12] = {
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec"
    };

    for (std::string_view tok : tokens) {
        if (!foundTime) {
            size_t c1 = tok.find(':');
            size_t c2 = c1 != std::string_view::npos ? tok.find(':', c1 + 1) : std::string_view::npos;
            if (c1 != std::string_view::npos && c2 != std::string_view::npos) {
                int h = 0, m = 0, s = 0;
                std::string_view p1 = tok.substr(0, c1);
                std::string_view p2 = tok.substr(c1 + 1, c2 - c1 - 1);
                std::string_view p3 = tok.substr(c2 + 1);
                if (p1.size() >= 1 && p1.size() <= 2 && p2.size() >= 1 && p2.size() <= 2 && parseDigits(p1, 1, 2, h) && parseDigits(p2, 1, 2, m) && parseDigits(p3, 1, 2, s)) {
                    bool allDigits1 = std::all_of(p1.begin(), p1.end(), [](char c) { return c >= '0' && c <= '9'; });
                    bool allDigits2 = std::all_of(p2.begin(), p2.end(), [](char c) { return c >= '0' && c <= '9'; });
                    if (allDigits1 && allDigits2) {
                        hour = h;
                        minute = m;
                        second = s;
                        foundTime = true;
                        continue;
                    }
                }
            }
        }
        if (!foundDay) {
            int d = 0;
            if (parseDigits(tok, 1, 2, d)) {
                day = d;
                foundDay = true;
                continue;
            }
        }
        if (!foundMonth && tok.size() >= 3) {
            std::string prefix = asciiLower(tok.substr(0, 3));
            bool matched = false;
            for (int m = 0; m < 12; ++m) {
                if (prefix == kMonths[m]) {
                    month = m + 1;
                    foundMonth = true;
                    matched = true;
                    break;
                }
            }
            if (matched)
                continue;
        }
        if (!foundYear) {
            int y = 0;
            if (parseDigits(tok, 2, 4, y)) {
                year = y;
                foundYear = true;
                continue;
            }
        }
    }

    if (!foundTime || !foundDay || !foundMonth || !foundYear)
        return std::nullopt;

    if (year >= 70 && year <= 99)
        year += 1900;
    else if (year >= 0 && year <= 69)
        year += 2000;

    if (day < 1 || day > 31 || year < 1601 || hour > 23 || minute > 59 || second > 59)
        return std::nullopt;

    // Civil date to days since 1970-01-01 (Howard Hinnant's algorithm, handles 1601..9999 cleanly).
    int64_t yAdj = year - (month <= 2 ? 1 : 0);
    int64_t era = (yAdj >= 0 ? yAdj : yAdj - 399) / 400;
    int64_t yoe = yAdj - era * 400;
    int64_t mAdj = month + (month > 2 ? -3 : 9);
    int64_t doy = (153 * mAdj + 2) / 5 + day - 1;
    int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    int64_t daysSinceEpoch = era * 146097 + doe - 719468;

    double epochSeconds = static_cast<double>(daysSinceEpoch) * 86400.0
        + static_cast<double>(hour * 3600 + minute * 60 + second);
    return epochSeconds;
}

bool isSecureScheme(const WTF::URL& url)
{
    return url.protocolIs("https"_s) || url.protocolIs("wss"_s);
}

} // namespace

Ref<MonelCookieJar> MonelCookieJar::create()
{
    return adoptRef(*new MonelCookieJar());
}

MonelCookieJar::MonelCookieJar()
    : WebCore::CookieJar(EmptyStorageSessionProvider::create())
{
}

MonelCookieJar::~MonelCookieJar() = default;

void MonelCookieJar::setCookieFromHttp(const WTF::URL& url, std::string_view setCookieHeader)
{
    if (!url.isValid() || !url.protocolIsInHTTPFamily())
        return;
    std::lock_guard lock(m_mutex);
    parseAndStoreLocked(url, setCookieHeader, false);
}

bool MonelCookieJar::parseAndStoreLocked(const WTF::URL& url, std::string_view rawCookie, bool fromDom)
{
    if (rawCookie.empty() || containsDisallowedControlChar(rawCookie))
        return false;

    std::string reqHost = canonicalHost(url);
    if (reqHost.empty())
        return false;

    size_t firstSemi = rawCookie.find(';');
    std::string_view nameValuePair = firstSemi == std::string_view::npos
        ? rawCookie
        : rawCookie.substr(0, firstSemi);

    std::string_view nameView;
    std::string_view valueView;
    size_t eqPos = nameValuePair.find('=');
    if (eqPos == std::string_view::npos) {
        nameView = std::string_view();
        valueView = trimWsp(nameValuePair);
    } else {
        nameView = trimWsp(nameValuePair.substr(0, eqPos));
        valueView = trimWsp(nameValuePair.substr(eqPos + 1));
    }

    if (nameView.empty() && valueView.empty())
        return false;
    if (nameView.size() + valueView.size() > kMaxCookieNameValueBytes)
        return false;

    const double nowSeconds = WallTime::now().secondsSinceEpoch().value();

    bool hasMaxAge = false;
    double maxAgeExpiry = 0.0;
    bool hasExpires = false;
    double expiresValue = 0.0;
    std::string domainAttr;
    bool hasDomainAttr = false;
    std::string pathAttr;
    bool hasPathAttr = false;
    bool secure = false;
    bool httpOnly = false;
    WebCore::Cookie::SameSitePolicy sameSite = WebCore::Cookie::SameSitePolicy::Lax;

    size_t pos = firstSemi == std::string_view::npos ? rawCookie.size() : firstSemi + 1;
    while (pos < rawCookie.size()) {
        size_t nextSemi = rawCookie.find(';', pos);
        std::string_view av = nextSemi == std::string_view::npos
            ? rawCookie.substr(pos)
            : rawCookie.substr(pos, nextSemi - pos);
        pos = nextSemi == std::string_view::npos ? rawCookie.size() : nextSemi + 1;

        size_t avEq = av.find('=');
        std::string attrName = asciiLower(trimWsp(avEq == std::string_view::npos ? av : av.substr(0, avEq)));
        std::string_view attrValue = avEq == std::string_view::npos ? std::string_view() : trimWsp(av.substr(avEq + 1));

        if (attrName == "expires") {
            if (auto parsed = parseRfc6265Date(attrValue)) {
                hasExpires = true;
                expiresValue = *parsed;
            }
        } else if (attrName == "max-age") {
            if (!attrValue.empty()) {
                size_t idx = 0;
                bool negative = false;
                if (attrValue[0] == '-') {
                    negative = true;
                    idx = 1;
                }
                if (idx < attrValue.size()) {
                    bool allDigits = true;
                    int64_t delta = 0;
                    for (; idx < attrValue.size(); ++idx) {
                        char ch = attrValue[idx];
                        if (ch < '0' || ch > '9') {
                            allDigits = false;
                            break;
                        }
                        if (delta < (std::numeric_limits<int64_t>::max() - 10) / 10)
                            delta = delta * 10 + (ch - '0');
                    }
                    if (allDigits) {
                        hasMaxAge = true;
                        if (negative || delta <= 0)
                            maxAgeExpiry = 0.0;
                        else
                            maxAgeExpiry = nowSeconds + static_cast<double>(delta);
                    }
                }
            }
        } else if (attrName == "domain") {
            if (!attrValue.empty()) {
                std::string_view d = attrValue;
                if (d.front() == '.')
                    d.remove_prefix(1);
                if (!d.empty()) {
                    domainAttr = asciiLower(d);
                    hasDomainAttr = true;
                }
            }
        } else if (attrName == "path") {
            if (!attrValue.empty() && attrValue.front() == '/') {
                pathAttr = std::string(attrValue);
                hasPathAttr = true;
            }
        } else if (attrName == "secure") {
            secure = true;
        } else if (attrName == "httponly") {
            httpOnly = true;
        } else if (attrName == "samesite") {
            std::string ss = asciiLower(attrValue);
            if (ss == "strict")
                sameSite = WebCore::Cookie::SameSitePolicy::Strict;
            else if (ss == "none")
                sameSite = WebCore::Cookie::SameSitePolicy::None;
            else if (ss == "lax")
                sameSite = WebCore::Cookie::SameSitePolicy::Lax;
        }
    }

    // RFC 6265 Section 5.3 step 10: DOM API cannot set HttpOnly cookies.
    if (fromDom && httpOnly)
        return false;

    const bool urlSecure = isSecureScheme(url);

    // Non-secure origin cannot set Secure cookies.
    if (secure && !urlSecure)
        return false;

    // Validate domain attribute.
    bool hostOnly = true;
    std::string finalDomain = reqHost;
    if (hasDomainAttr) {
        if (domainAttr.empty() || domainAttr.back() == '.')
            return false;
        // Reject bare public suffixes like "com" unless exact match to request host (e.g. "localhost").
        if (domainAttr != reqHost && domainAttr.find('.') == std::string::npos)
            return false;
        if (!domainMatches(reqHost, domainAttr))
            return false;
        hostOnly = false;
        finalDomain = domainAttr;
    }

    std::string finalPath = hasPathAttr ? pathAttr : defaultCookiePath(url);

    // RFC 6265bis cookie prefixes: __Secure- and __Host-.
    std::string lowerName = asciiLower(nameView);
    if (lowerName.rfind("__secure-", 0) == 0) {
        if (!secure || !urlSecure)
            return false;
    }
    if (lowerName.rfind("__host-", 0) == 0) {
        if (!secure || !urlSecure || !hostOnly || finalPath != "/")
            return false;
    }

    bool hasExpiry = false;
    double expiryEpochSeconds = 0.0;
    if (hasMaxAge) {
        hasExpiry = true;
        expiryEpochSeconds = maxAgeExpiry;
    } else if (hasExpires) {
        hasExpiry = true;
        expiryEpochSeconds = expiresValue;
    }

    std::string nameStr(nameView);
    std::string valueStr(valueView);

    auto existing = std::find_if(m_cookies.begin(), m_cookies.end(), [&](const StoredCookie& c) {
        return c.name == nameStr && c.domain == finalDomain && c.path == finalPath;
    });

    if (existing != m_cookies.end()) {
        if (fromDom && existing->httpOnly)
            return false;
        if (hasExpiry && expiryEpochSeconds <= nowSeconds) {
            m_cookies.erase(existing);
            return true;
        }
        existing->value = std::move(valueStr);
        existing->hostOnly = hostOnly;
        existing->secure = secure;
        existing->httpOnly = httpOnly;
        existing->hasExpiry = hasExpiry;
        existing->expiryEpochSeconds = expiryEpochSeconds;
        existing->sameSite = sameSite;
        return true;
    }

    if (hasExpiry && expiryEpochSeconds <= nowSeconds)
        return true;

    pruneExpiredLocked(nowSeconds);
    if (m_cookies.size() >= kMaxTotalCookies)
        m_cookies.erase(m_cookies.begin());

    StoredCookie stored;
    stored.name = std::move(nameStr);
    stored.value = std::move(valueStr);
    stored.domain = std::move(finalDomain);
    stored.path = std::move(finalPath);
    stored.hostOnly = hostOnly;
    stored.secure = secure;
    stored.httpOnly = httpOnly;
    stored.hasExpiry = hasExpiry;
    stored.expiryEpochSeconds = expiryEpochSeconds;
    stored.creationEpochSeconds = nowSeconds;
    stored.creationSeq = m_nextSeq++;
    stored.sameSite = sameSite;
    m_cookies.push_back(std::move(stored));
    return true;
}

void MonelCookieJar::pruneExpiredLocked(double nowSeconds) const
{
    m_cookies.erase(
        std::remove_if(m_cookies.begin(), m_cookies.end(), [&](const StoredCookie& c) {
            return c.hasExpiry && c.expiryEpochSeconds <= nowSeconds;
        }),
        m_cookies.end());
}

std::vector<const MonelCookieJar::StoredCookie*> MonelCookieJar::collectMatchingLocked(
    const WTF::URL& url,
    bool includeHttpOnly,
    bool includeSecure,
    bool& outAccessedSecure) const
{
    outAccessedSecure = false;
    if (!url.isValid() || !url.protocolIsInHTTPFamily())
        return { };

    const double nowSeconds = WallTime::now().secondsSinceEpoch().value();
    pruneExpiredLocked(nowSeconds);

    const std::string reqHost = canonicalHost(url);
    const std::string reqPath = toStdUtf8(url.path().toString());
    if (reqHost.empty())
        return { };

    std::vector<const StoredCookie*> matches;
    for (const auto& c : m_cookies) {
        if (c.httpOnly && !includeHttpOnly)
            continue;
        if (c.secure && !includeSecure)
            continue;
        bool hostOk = c.hostOnly ? (reqHost == c.domain) : domainMatches(reqHost, c.domain);
        if (!hostOk)
            continue;
        if (!pathMatches(reqPath, c.path))
            continue;
        if (c.secure)
            outAccessedSecure = true;
        matches.push_back(&c);
    }

    std::sort(matches.begin(), matches.end(), [](const StoredCookie* a, const StoredCookie* b) {
        if (a->path.size() != b->path.size())
            return a->path.size() > b->path.size();
        return a->creationSeq < b->creationSeq;
    });
    return matches;
}

String MonelCookieJar::cookies(WebCore::Document& document, const WTF::URL& url) const
{
    if (!document.settings().cookieEnabled())
        return emptyString();
    std::lock_guard lock(m_mutex);
    bool accessedSecure = false;
    auto matches = collectMatchingLocked(url, false, isSecureScheme(url), accessedSecure);
    if (matches.empty())
        return emptyString();

    std::string out;
    for (size_t i = 0; i < matches.size(); ++i) {
        if (i > 0)
            out += "; ";
        if (!matches[i]->name.empty()) {
            out += matches[i]->name;
            out += '=';
        }
        out += matches[i]->value;
    }
    return String::fromUTF8(std::span<const char>(out.data(), out.size()));
}

void MonelCookieJar::setCookies(WebCore::Document& document, const WTF::URL& url, const String& cookieString)
{
    if (!document.settings().cookieEnabled())
        return;
    if (!url.isValid() || !url.protocolIsInHTTPFamily())
        return;
    std::string raw = toStdUtf8(cookieString);
    std::lock_guard lock(m_mutex);
    parseAndStoreLocked(url, raw, true);
}

bool MonelCookieJar::cookiesEnabled(WebCore::Document& document)
{
    return document.settings().cookieEnabled();
}

void MonelCookieJar::remoteCookiesEnabled(const WebCore::Document& document, CompletionHandler<void(bool)>&& completionHandler) const
{
    completionHandler(document.settings().cookieEnabled());
}

std::pair<String, WebCore::SecureCookiesAccessed> MonelCookieJar::cookieRequestHeaderFieldValue(
    const WTF::URL&,
    const WebCore::SameSiteInfo&,
    const WTF::URL& url,
    std::optional<WebCore::FrameIdentifier>,
    std::optional<WebCore::PageIdentifier>,
    WebCore::IncludeSecureCookies includeSecureCookies) const
{
    std::lock_guard lock(m_mutex);
    bool accessedSecure = false;
    bool allowSecure = includeSecureCookies == WebCore::IncludeSecureCookies::Yes || isSecureScheme(url);
    auto matches = collectMatchingLocked(url, true, allowSecure, accessedSecure);
    if (matches.empty())
        return { emptyString(), WebCore::SecureCookiesAccessed::No };

    std::string out;
    for (size_t i = 0; i < matches.size(); ++i) {
        if (i > 0)
            out += "; ";
        if (!matches[i]->name.empty()) {
            out += matches[i]->name;
            out += '=';
        }
        out += matches[i]->value;
    }
    return {
        String::fromUTF8(std::span<const char>(out.data(), out.size())),
        accessedSecure ? WebCore::SecureCookiesAccessed::Yes : WebCore::SecureCookiesAccessed::No
    };
}

bool MonelCookieJar::getRawCookies(WebCore::Document&, const WTF::URL& url, Vector<WebCore::Cookie>& outCookies) const
{
    std::lock_guard lock(m_mutex);
    bool accessedSecure = false;
    auto matches = collectMatchingLocked(url, true, isSecureScheme(url), accessedSecure);
    for (const auto* c : matches) {
        WebCore::Cookie wc;
        wc.name = String::fromUTF8(std::span<const char>(c->name.data(), c->name.size()));
        wc.value = String::fromUTF8(std::span<const char>(c->value.data(), c->value.size()));
        wc.domain = String::fromUTF8(std::span<const char>(c->domain.data(), c->domain.size()));
        wc.path = String::fromUTF8(std::span<const char>(c->path.data(), c->path.size()));
        wc.created = c->creationEpochSeconds * 1000.0;
        if (c->hasExpiry)
            wc.expires = c->expiryEpochSeconds * 1000.0;
        wc.session = !c->hasExpiry;
        wc.httpOnly = c->httpOnly;
        wc.secure = c->secure;
        wc.sameSite = c->sameSite;
        outCookies.append(WTF::move(wc));
    }
    return true;
}

void MonelCookieJar::setRawCookie(const WebCore::Document&, const WebCore::Cookie& cookie, WebCore::ShouldPartitionCookie)
{
    std::lock_guard lock(m_mutex);
    const double nowSeconds = WallTime::now().secondsSinceEpoch().value();
    std::string nameStr = toStdUtf8(cookie.name);
    std::string valueStr = toStdUtf8(cookie.value);
    std::string domainStr = asciiLower(toStdUtf8(cookie.domain));
    if (!domainStr.empty() && domainStr.front() == '.')
        domainStr.erase(domainStr.begin());
    std::string pathStr = toStdUtf8(cookie.path);
    if (pathStr.empty())
        pathStr = "/";

    auto existing = std::find_if(m_cookies.begin(), m_cookies.end(), [&](const StoredCookie& c) {
        return c.name == nameStr && c.domain == domainStr && c.path == pathStr;
    });
    if (cookie.expires && (*cookie.expires / 1000.0) <= nowSeconds) {
        if (existing != m_cookies.end())
            m_cookies.erase(existing);
        return;
    }

    if (existing != m_cookies.end()) {
        existing->value = std::move(valueStr);
        existing->secure = cookie.secure;
        existing->httpOnly = cookie.httpOnly;
        existing->hasExpiry = cookie.expires.has_value();
        existing->expiryEpochSeconds = cookie.expires ? (*cookie.expires / 1000.0) : 0.0;
        existing->sameSite = cookie.sameSite;
        return;
    }

    StoredCookie stored;
    stored.name = std::move(nameStr);
    stored.value = std::move(valueStr);
    stored.domain = std::move(domainStr);
    stored.path = std::move(pathStr);
    stored.hostOnly = cookie.domain.isEmpty() || !cookie.domain.startsWith('.');
    stored.secure = cookie.secure;
    stored.httpOnly = cookie.httpOnly;
    stored.hasExpiry = cookie.expires.has_value();
    stored.expiryEpochSeconds = cookie.expires ? (*cookie.expires / 1000.0) : 0.0;
    stored.creationEpochSeconds = nowSeconds;
    stored.creationSeq = m_nextSeq++;
    stored.sameSite = cookie.sameSite;
    m_cookies.push_back(std::move(stored));
}

void MonelCookieJar::deleteCookie(const WebCore::Document&, const WTF::URL& url, const String& cookieName, CompletionHandler<void()>&& completionHandler)
{
    {
        std::lock_guard lock(m_mutex);
        const std::string nameStr = toStdUtf8(cookieName);
        const std::string reqHost = canonicalHost(url);
        const std::string reqPath = toStdUtf8(url.path().toString());
        m_cookies.erase(
            std::remove_if(m_cookies.begin(), m_cookies.end(), [&](const StoredCookie& c) {
                if (c.name != nameStr)
                    return false;
                bool hostOk = c.hostOnly ? (reqHost == c.domain) : domainMatches(reqHost, c.domain);
                return hostOk && pathMatches(reqPath, c.path);
            }),
            m_cookies.end());
    }
    completionHandler();
}

void MonelCookieJar::getCookiesAsync(
    WebCore::Document& document,
    const WTF::URL& url,
    const WebCore::CookieStoreGetOptions& options,
    CompletionHandler<void(std::optional<Vector<WebCore::Cookie>>&&)>&& completionHandler) const
{
    Vector<WebCore::Cookie> all;
    getRawCookies(document, url, all);
    Vector<WebCore::Cookie> filtered;
    for (auto& c : all) {
        if (c.httpOnly)
            continue;
        if (!options.name.isNull() && c.name != options.name)
            continue;
        filtered.append(WTF::move(c));
    }
    completionHandler(WTF::move(filtered));
}

void MonelCookieJar::setCookieAsync(
    WebCore::Document& document,
    const WTF::URL& url,
    const WebCore::Cookie& cookie,
    CompletionHandler<void(bool)>&& completionHandler) const
{
    const_cast<MonelCookieJar*>(this)->setRawCookie(document, cookie, static_cast<WebCore::ShouldPartitionCookie>(false));
    (void)url;
    completionHandler(true);
}

} // namespace Monel
