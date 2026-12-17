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
#include "GlyphPage.h"

#if USE(CHERENKOV) && USE(FREETYPE)

#include "Font.h"
#include "FontPlatformDataMonel.h"
#include <hb.h>

namespace WebCore {

bool GlyphPage::fill(std::span<const char16_t> buffer)
{
    const Font& font = this->font();
    auto* hbFont = font.platformData().hbFont();
    if (!hbFont)
        return false;

    StringView stringView(buffer);
    auto codePoints = stringView.codePoints();
    auto iterator = codePoints.begin();

    bool haveGlyphs = false;
    for (unsigned i = 0; i < GlyphPage::size && iterator != codePoints.end(); ++i, ++iterator) {
        hb_codepoint_t glyph = 0;
        if (hb_font_get_nominal_glyph(hbFont, *iterator, &glyph) && glyph) {
            setGlyphForIndex(i, static_cast<Glyph>(glyph), font.colorGlyphType(static_cast<Glyph>(glyph)));
            haveGlyphs = true;
        }
    }

    return haveGlyphs;
}

} // namespace WebCore

#endif // USE(CHERENKOV) && USE(FREETYPE)
