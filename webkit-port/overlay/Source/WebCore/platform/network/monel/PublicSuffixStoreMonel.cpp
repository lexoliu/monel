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
#include "PublicSuffixStore.h"

#if PLATFORM(MONEL) && !PLATFORM(COCOA)

#include <array>
#include <wtf/URL.h>

namespace WebCore {

static bool isKnownTwoLabelPublicSuffix(StringView suffix)
{
    static constexpr auto twoLabelSuffixes = std::to_array<ASCIILiteral>({
        "ac.uk"_s,
        "co.jp"_s,
        "co.kr"_s,
        "co.nz"_s,
        "co.uk"_s,
        "co.za"_s,
        "com.au"_s,
        "com.br"_s,
        "com.cn"_s,
        "com.hk"_s,
        "com.mx"_s,
        "com.sg"_s,
        "com.tw"_s,
        "edu.au"_s,
        "edu.cn"_s,
        "gov.au"_s,
        "gov.cn"_s,
        "gov.uk"_s,
        "ne.jp"_s,
        "net.au"_s,
        "net.cn"_s,
        "or.jp"_s,
        "org.au"_s,
        "org.cn"_s,
        "org.uk"_s,
    });

    for (auto entry : twoLabelSuffixes) {
        if (equalIgnoringASCIICase(suffix, entry))
            return true;
    }
    return false;
}

static StringView stripLeadingDots(StringView domain)
{
    while (!domain.isEmpty() && domain[0] == '.')
        domain = domain.substring(1);
    while (!domain.isEmpty() && domain[domain.length() - 1] == '.')
        domain = domain.left(domain.length() - 1);
    return domain;
}

bool PublicSuffixStore::platformIsPublicSuffix(StringView domain) const
{
    auto cleaned = stripLeadingDots(domain);
    if (cleaned.isEmpty() || URL::hostIsIPAddress(cleaned))
        return false;

    if (equalIgnoringASCIICase(cleaned, "localhost"_s))
        return false;

    if (cleaned.find('.') == notFound)
        return true;

    return isKnownTwoLabelPublicSuffix(cleaned);
}

String PublicSuffixStore::platformTopPrivatelyControlledDomain(StringView domain) const
{
    auto cleaned = stripLeadingDots(domain);
    if (cleaned.isEmpty() || URL::hostIsIPAddress(cleaned) || platformIsPublicSuffix(cleaned))
        return { };

    auto lastDot = cleaned.reverseFind('.');
    if (lastDot == notFound || !lastDot)
        return { };

    auto prevDot = cleaned.reverseFind('.', lastDot - 1);
    if (prevDot == notFound)
        return cleaned.toString().convertToASCIILowercase();

    auto tailTwoLabels = cleaned.substring(prevDot + 1);
    if (isKnownTwoLabelPublicSuffix(tailTwoLabels)) {
        auto thirdDot = prevDot ? cleaned.reverseFind('.', prevDot - 1) : notFound;
        if (thirdDot == notFound)
            return cleaned.toString().convertToASCIILowercase();
        return cleaned.substring(thirdDot + 1).toString().convertToASCIILowercase();
    }

    return tailTwoLabels.toString().convertToASCIILowercase();
}

} // namespace WebCore

#endif // PLATFORM(MONEL) && !PLATFORM(COCOA)
