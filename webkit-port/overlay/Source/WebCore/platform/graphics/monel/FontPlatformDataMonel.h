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

#pragma once

#if USE(CHERENKOV) && USE(FREETYPE)

#include <WebCore/SharedBuffer.h>
#include <atomic>
#include <ft2build.h>
#include FT_FREETYPE_H
#include <hb.h>
#include <span>
#include <wtf/Lock.h>
#include <wtf/Ref.h>
#include <wtf/ThreadSafeRefCounted.h>
#include <wtf/Vector.h>
#include <wtf/text/WTFString.h>

namespace WebCore {

struct MonelFontVariationCoordinate {
    uint32_t tag { 0 };
    float value { 0 };
};

class MonelFontFace final : public ThreadSafeRefCounted<MonelFontFace> {
public:
    WEBCORE_EXPORT static FT_Library sharedFreeTypeLibrary();
    WEBCORE_EXPORT static Lock& sharedFreeTypeLock();

    WEBCORE_EXPORT static RefPtr<MonelFontFace> createFromFile(const String& filePath, uint32_t faceIndex);
    WEBCORE_EXPORT static RefPtr<MonelFontFace> createFromData(Ref<SharedBuffer>&& fontData, uint32_t faceIndex);

    WEBCORE_EXPORT ~MonelFontFace();

    uint64_t cherenkovFontID() const { return m_cherenkovFontID; }
    FT_Face ftFace() const { return m_ftFace; }
    const String& filePath() const { return m_filePath; }
    uint32_t faceIndex() const { return m_faceIndex; }
    String familyName() const;
    bool isFixedPitch() const;
    bool isBold() const;
    bool isItalic() const;
    bool isColorBitmapFont() const;

    // Raw SFNT font bytes for Cherenkov GPU font registration.
    WEBCORE_EXPORT std::span<const uint8_t> sfntBytes() const;

    // HarfBuzz font configured for the given pixel size.
    WEBCORE_EXPORT hb_font_t* scaledHarfBuzzFont(float pixelSize);

    // Clone with variable-font design coordinates applied.
    WEBCORE_EXPORT RefPtr<MonelFontFace> cloneWithVariations(const Vector<MonelFontVariationCoordinate>&) const;
    const Vector<MonelFontVariationCoordinate>& variationCoordinates() const { return m_variationCoordinates; }

private:
    MonelFontFace(FT_Face, Ref<SharedBuffer>&& fontBytes, String filePath, uint32_t faceIndex, Vector<MonelFontVariationCoordinate>&&);

    static uint64_t nextFontID()
    {
        static std::atomic<uint64_t> counter { 1 };
        return counter.fetch_add(1, std::memory_order_relaxed);
    }

    uint64_t m_cherenkovFontID;
    FT_Face m_ftFace { nullptr };
    Ref<SharedBuffer> m_fontBytes;
    String m_filePath;
    uint32_t m_faceIndex { 0 };
    Vector<MonelFontVariationCoordinate> m_variationCoordinates;
    hb_font_t* m_hbFont { nullptr };
    float m_hbFontPixelSize { -1.0f };
    mutable Lock m_hbLock;
};

} // namespace WebCore

#endif // USE(CHERENKOV) && USE(FREETYPE)
