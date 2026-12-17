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
 * PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
 * THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "config.h"
#include "CertificateInfo.h"

#if PLATFORM(MONEL) && !PLATFORM(COCOA)

#include <wtf/CrossThreadCopier.h>
#include <wtf/text/MakeString.h>

namespace WebCore {

CertificateInfo::CertificateInfo(int verificationError, CertificateChain&& certificateChain)
    : m_verificationError(verificationError)
    , m_certificateChain(WTF::move(certificateChain))
{
}

CertificateInfo CertificateInfo::isolatedCopy() const
{
    return { m_verificationError, crossThreadCopy(m_certificateChain) };
}

String CertificateInfo::verificationErrorDescription() const
{
    if (!m_verificationError)
        return "Verified"_s;
    return makeString("TLS certificate verification failed (code "_s, m_verificationError, ')');
}

CertificateInfo::Certificate CertificateInfo::makeCertificate(std::span<const uint8_t> buffer)
{
    Certificate certificate;
    certificate.append(buffer);
    return certificate;
}

std::optional<CertificateSummary> CertificateInfo::summary() const
{
    if (m_certificateChain.isEmpty())
        return std::nullopt;
    return CertificateSummary { };
}

} // namespace WebCore

#endif // PLATFORM(MONEL) && !PLATFORM(COCOA)
