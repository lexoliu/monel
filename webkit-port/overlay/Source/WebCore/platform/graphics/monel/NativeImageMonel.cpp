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
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED.
 */

#include "config.h"
#include "NativeImage.h"

#if USE(CHERENKOV) && !USE(CG)

#include "Color.h"
#include "ColorTypes.h"
#include "DestinationColorSpace.h"
#include "IntSize.h"
#include "PlatformImageMonel.h"

namespace WebCore {

IntSize NativeImage::size() const
{
    return m_platformImage ? m_platformImage->size() : IntSize { };
}

bool NativeImage::hasAlpha() const
{
    return m_platformImage ? m_platformImage->hasAlpha() : false;
}

DestinationColorSpace NativeImage::colorSpace() const
{
    return m_platformImage ? m_platformImage->colorSpace() : DestinationColorSpace::SRGB();
}

std::optional<Color> NativeImage::singlePixelSolidColor() const
{
    if (!m_platformImage || m_platformImage->size() != IntSize(1, 1))
        return std::nullopt;

    auto bytes = m_platformImage->bytes();
    if (bytes.size() < 4)
        return std::nullopt;

    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t a = 255;

    switch (m_platformImage->pixelFormat()) {
    case PixelFormat::BGRA8:
        b = bytes[0];
        g = bytes[1];
        r = bytes[2];
        a = bytes[3];
        break;
    case PixelFormat::BGRX8:
        b = bytes[0];
        g = bytes[1];
        r = bytes[2];
        a = 255;
        break;
    case PixelFormat::RGBA8:
        r = bytes[0];
        g = bytes[1];
        b = bytes[2];
        a = bytes[3];
        break;
    default:
        return std::nullopt;
    }

    if (m_platformImage->isPremultiplied() && a > 0 && a < 255) {
        r = static_cast<uint8_t>(std::min<unsigned>(255, (static_cast<unsigned>(r) * 255u + a / 2u) / a));
        g = static_cast<uint8_t>(std::min<unsigned>(255, (static_cast<unsigned>(g) * 255u + a / 2u) / a));
        b = static_cast<uint8_t>(std::min<unsigned>(255, (static_cast<unsigned>(b) * 255u + a / 2u) / a));
    }

    return Color { SRGBA<uint8_t> { r, g, b, a } };
}

void NativeImage::clearSubimages()
{
}

} // namespace WebCore

#endif // USE(CHERENKOV) && !USE(CG)
