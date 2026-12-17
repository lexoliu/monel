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

#if USE(CHERENKOV) && !USE(CG) && !USE(SKIA)

#include <WebCore/DestinationColorSpace.h>
#include <WebCore/FloatSize.h>
#include <WebCore/ImageBuffer.h>
#include <WebCore/ImageBufferFormat.h>
#include <WebCore/RenderingMode.h>
#include <wtf/RefPtr.h>

namespace Monel {

RefPtr<WebCore::ImageBuffer> createSoftwareImageBuffer(
    const WebCore::FloatSize& size,
    WebCore::RenderingMode,
    WebCore::RenderingPurpose,
    float resolutionScale,
    const WebCore::DestinationColorSpace&,
    WebCore::ImageBufferFormat);

} // namespace Monel

#endif // USE(CHERENKOV) && !USE(CG) && !USE(SKIA)
