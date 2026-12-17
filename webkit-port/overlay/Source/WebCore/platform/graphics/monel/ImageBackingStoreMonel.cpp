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
#include "ImageBackingStore.h"

#if USE(CHERENKOV) && !USE(CG)

#include "DestinationColorSpace.h"
#include "PixelFormat.h"
#include "PlatformImageMonel.h"

namespace WebCore {

PlatformImagePtr ImageBackingStore::image() const
{
    if (!m_pixels || m_size.isEmpty())
        return nullptr;

    // ImageBackingStore stores PackedColor::ARGB, which on little-endian hosts
    // has memory byte order B, G, R, A (PixelFormat::BGRA8).
    unsigned bytesPerRow = static_cast<unsigned>(m_size.width()) * sizeof(uint32_t);
    return MonelPlatformImage::create(
        Ref { *m_pixels },
        m_size,
        bytesPerRow,
        PixelFormat::BGRA8,
        DestinationColorSpace::SRGB(),
        true,
        m_premultiplyAlpha);
}

} // namespace WebCore

#endif // USE(CHERENKOV) && !USE(CG)
