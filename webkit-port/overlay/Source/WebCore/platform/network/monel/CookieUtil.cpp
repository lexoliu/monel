/*
 * Copyright (C) 2026 Monel Project. All rights reserved.
 * Copyright (C) 2018 Sony Interactive Entertainment Inc.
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
#include "CookieUtil.h"

#if PLATFORM(MONEL) && !PLATFORM(COCOA)

#include "Cookie.h"
#include <wtf/DateMath.h>
#include <wtf/WallTime.h>
#include <wtf/text/MakeString.h>
#include <wtf/text/StringToIntegerConversion.h>
#include <wtf/text/WTFString.h>

namespace WebCore {
namespace CookieUtil {

static constexpr size_t maxCookieLineLength = 5000;

bool isIPAddress(const String& hostname)
{
    return URL::hostIsIPAddress(hostname);
}

bool domainMatch(const String& cookieDomain, const String& host)
{
    if (cookieDomain.isEmpty() || host.isEmpty())
        return false;

    size_t index = host.find(cookieDomain);
    bool tailMatch = (index != notFound && index + cookieDomain.length() == host.length());

    if (tailMatch && !index)
        return true;

    if (tailMatch && index > 0 && host[index] == '.')
        return true;

    if (cookieDomain[0] == '.' && cookieDomain.find(host) == 1 && cookieDomain.length() == host.length() + 1)
        return true;

    return false;
}

static std::optional<double> parseExpiresMS(std::span<const Latin1Character> expires)
{
    double tmp = parseDate(expires);
    if (std::isnan(tmp))
        return std::nullopt;
    return tmp;
}

static void parseCookieAttributes(const String& attribute, bool& hasMaxAge, Cookie& result)
{
    size_t assignmentPosition = attribute.find('=');

    String attributeName;
    String attributeValue;

    if (assignmentPosition != notFound) {
        attributeName = attribute.left(assignmentPosition).trim(deprecatedIsSpaceOrNewline);
        attributeValue = attribute.substring(assignmentPosition + 1).trim(deprecatedIsSpaceOrNewline);
    } else
        attributeName = attribute.trim(deprecatedIsSpaceOrNewline);

    if (equalLettersIgnoringASCIICase(attributeName, "httponly"_s))
        result.httpOnly = true;
    else if (equalLettersIgnoringASCIICase(attributeName, "secure"_s))
        result.secure = true;
    else if (equalLettersIgnoringASCIICase(attributeName, "domain"_s)) {
        if (attributeValue.isEmpty())
            return;

        if (!isIPAddress(attributeValue) && !attributeValue.startsWith('.') && attributeValue.find('.') != notFound)
            attributeValue = makeString('.', attributeValue);

        result.domain = attributeValue.convertToASCIILowercase();
    } else if (equalLettersIgnoringASCIICase(attributeName, "max-age"_s)) {
        if (auto maxAgeSeconds = parseIntegerAllowingTrailingJunk<int64_t>(attributeValue)) {
            result.expires = (WallTime::now().secondsSinceEpoch().value() + *maxAgeSeconds) * msPerSecond;
            result.session = false;
            hasMaxAge = true;
        } else {
            result.session = true;
            result.expires = std::nullopt;
        }
    } else if (equalLettersIgnoringASCIICase(attributeName, "expires"_s) && !hasMaxAge) {
        if (auto expiryTime = parseExpiresMS(byteCast<Latin1Character>(attributeValue.utf8().span()))) {
            result.expires = expiryTime.value();
            result.session = false;
        } else {
            result.session = true;
            result.expires = std::nullopt;
        }
    } else if (equalLettersIgnoringASCIICase(attributeName, "path"_s)) {
        if (!attributeValue.isEmpty() && attributeValue.startsWith('/'))
            result.path = attributeValue;
        else
            result.path = emptyString();
    } else if (equalLettersIgnoringASCIICase(attributeName, "samesite"_s)) {
        if (equalLettersIgnoringASCIICase(attributeValue, "strict"_s))
            result.sameSite = Cookie::SameSitePolicy::Strict;
        else if (equalLettersIgnoringASCIICase(attributeValue, "lax"_s))
            result.sameSite = Cookie::SameSitePolicy::Lax;
        else
            result.sameSite = Cookie::SameSitePolicy::None;
    }
}

std::optional<Cookie> parseCookieHeader(const String& cookieLine)
{
    if (cookieLine.length() >= maxCookieLineLength)
        return std::nullopt;

    size_t separatorPosition = cookieLine.find(';');
    String cookiePair = separatorPosition == notFound ? cookieLine : cookieLine.left(separatorPosition);

    String cookieName;
    String cookieValue;
    size_t assignmentPosition = cookiePair.find('=');

    if (assignmentPosition == notFound)
        cookieValue = cookiePair;
    else {
        cookieName = cookiePair.left(assignmentPosition);
        cookieValue = cookiePair.substring(assignmentPosition + 1);
    }

    Cookie cookie;
    cookie.name = cookieName.trim(deprecatedIsSpaceOrNewline);
    cookie.value = cookieValue.trim(deprecatedIsSpaceOrNewline);
    cookie.session = true;
    cookie.sameSite = Cookie::SameSitePolicy::Lax;

    bool hasMaxAge = false;
    if (separatorPosition != notFound) {
        for (auto attribute : cookieLine.substring(separatorPosition + 1).splitAllowingEmptyEntries(';'))
            parseCookieAttributes(attribute, hasMaxAge, cookie);
    }

    return cookie;
}

} // namespace CookieUtil
} // namespace WebCore

#endif // PLATFORM(MONEL) && !PLATFORM(COCOA)
