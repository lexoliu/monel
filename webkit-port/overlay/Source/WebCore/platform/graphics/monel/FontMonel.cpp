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
#include "Font.h"

#if USE(CHERENKOV) && USE(FREETYPE)

#include "FloatConversion.h"
#include "FontPlatformDataMonel.h"
#include "Path.h"
#include <cmath>
#include <ft2build.h>
#include FT_FREETYPE_H
#include FT_OUTLINE_H
#include FT_TRUETYPE_TABLES_H
#include <hb.h>

namespace WebCore {

static bool configureFreeTypeSize(FT_Face face, float pixelSize)
{
    if (!face || pixelSize <= 0)
        return false;
    FT_F26Dot6 size26_6 = static_cast<FT_F26Dot6>(std::lround(pixelSize * 64.0f));
    return !FT_Set_Char_Size(face, 0, size26_6, 72, 72);
}

static float ft26Dot6ToFloat(FT_Pos value)
{
    return static_cast<float>(value) / 64.0f;
}

Path Font::platformPathForGlyph(Glyph glyph) const
{
    Path path;
    auto* monelFace = m_platformData.monelFontFace();
    if (!monelFace || !m_platformData.size())
        return path;

    Locker locker { MonelFontFace::sharedFreeTypeLock() };
    FT_Face face = monelFace->ftFace();
    if (!configureFreeTypeSize(face, m_platformData.size()))
        return path;

    if (FT_Load_Glyph(face, glyph, FT_LOAD_NO_BITMAP | FT_LOAD_NO_HINTING))
        return path;

    if (face->glyph->format != FT_GLYPH_FORMAT_OUTLINE)
        return path;

    FT_Outline_Funcs funcs { };
    funcs.move_to = [](const FT_Vector* to, void* user) -> int {
        static_cast<Path*>(user)->moveTo({ ft26Dot6ToFloat(to->x), -ft26Dot6ToFloat(to->y) });
        return 0;
    };
    funcs.line_to = [](const FT_Vector* to, void* user) -> int {
        static_cast<Path*>(user)->addLineTo({ ft26Dot6ToFloat(to->x), -ft26Dot6ToFloat(to->y) });
        return 0;
    };
    funcs.conic_to = [](const FT_Vector* control, const FT_Vector* to, void* user) -> int {
        static_cast<Path*>(user)->addQuadCurveTo(
            { ft26Dot6ToFloat(control->x), -ft26Dot6ToFloat(control->y) },
            { ft26Dot6ToFloat(to->x), -ft26Dot6ToFloat(to->y) });
        return 0;
    };
    funcs.cubic_to = [](const FT_Vector* c1, const FT_Vector* c2, const FT_Vector* to, void* user) -> int {
        static_cast<Path*>(user)->addBezierCurveTo(
            { ft26Dot6ToFloat(c1->x), -ft26Dot6ToFloat(c1->y) },
            { ft26Dot6ToFloat(c2->x), -ft26Dot6ToFloat(c2->y) },
            { ft26Dot6ToFloat(to->x), -ft26Dot6ToFloat(to->y) });
        return 0;
    };

    FT_Outline_Decompose(&face->glyph->outline, &funcs, &path);
    return path;
}

FloatRect Font::platformBoundsForGlyph(Glyph glyph) const
{
    auto* monelFace = m_platformData.monelFontFace();
    if (!monelFace || !m_platformData.size())
        return { };

    Locker locker { MonelFontFace::sharedFreeTypeLock() };
    FT_Face face = monelFace->ftFace();
    if (!configureFreeTypeSize(face, m_platformData.size()))
        return { };

    if (FT_Load_Glyph(face, glyph, FT_LOAD_NO_BITMAP | FT_LOAD_NO_HINTING))
        return { };

    const auto& metrics = face->glyph->metrics;
    float x = ft26Dot6ToFloat(metrics.horiBearingX);
    float y = -ft26Dot6ToFloat(metrics.horiBearingY);
    float width = ft26Dot6ToFloat(metrics.width);
    float height = ft26Dot6ToFloat(metrics.height);
    return FloatRect(x, y, width, height);
}

float Font::platformWidthForGlyph(Glyph glyph) const
{
    auto* monelFace = m_platformData.monelFontFace();
    if (!monelFace || !m_platformData.size())
        return 0;

    if (auto* hbFont = m_platformData.hbFont()) {
        hb_position_t advance = m_platformData.orientation() == FontOrientation::Vertical
            ? -hb_font_get_glyph_v_advance(hbFont, glyph)
            : hb_font_get_glyph_h_advance(hbFont, glyph);
        return static_cast<float>(advance) / 65536.0f;
    }

    Locker locker { MonelFontFace::sharedFreeTypeLock() };
    FT_Face face = monelFace->ftFace();
    if (!configureFreeTypeSize(face, m_platformData.size()))
        return 0;
    if (FT_Load_Glyph(face, glyph, FT_LOAD_NO_BITMAP | FT_LOAD_NO_HINTING))
        return 0;
    return ft26Dot6ToFloat(face->glyph->advance.x);
}

void Font::platformInit()
{
    auto* monelFace = m_platformData.monelFontFace();
    if (!monelFace || !m_platformData.size())
        return;

    Locker locker { MonelFontFace::sharedFreeTypeLock() };
    FT_Face face = monelFace->ftFace();
    if (!configureFreeTypeSize(face, m_platformData.size()))
        return;

    float unitsPerEm = face->units_per_EM ? static_cast<float>(face->units_per_EM) : 1000.0f;
    float scale = m_platformData.size() / unitsPerEm;

    float ascent = std::round(face->ascender * scale);
    float descent = std::round(-face->descender * scale);
    float height = std::round(face->height * scale);
    float lineGap = std::max(0.0f, height - (ascent + descent));

    m_fontMetrics.setAscent(ascent);
    m_fontMetrics.setDescent(descent);
    m_fontMetrics.setLineGap(lineGap);
    m_fontMetrics.setLineSpacing(lroundf(ascent) + lroundf(descent) + lroundf(lineGap));
    m_fontMetrics.setUnitsPerEm(static_cast<unsigned>(unitsPerEm));

    if (auto* os2 = static_cast<TT_OS2*>(FT_Get_Sfnt_Table(face, ft_sfnt_os2))) {
        if (os2->version != 0xFFFF && os2->sCapHeight > 0)
            m_fontMetrics.setCapHeight(os2->sCapHeight * scale);
        if (os2->version != 0xFFFF && os2->sxHeight > 0)
            m_fontMetrics.setXHeight(os2->sxHeight * scale);
        if (os2->xAvgCharWidth > 0)
            m_avgCharWidth = os2->xAvgCharWidth * scale;
    }

    if (face->underline_position)
        m_fontMetrics.setUnderlinePosition(-face->underline_position * scale);
    if (face->underline_thickness)
        m_fontMetrics.setUnderlineThickness(face->underline_thickness * scale);

    m_maxCharWidth = std::round(face->max_advance_width * scale);

    m_emojiType = NoEmojiGlyphs { };

    if (equalIgnoringASCIICase(monelFace->familyName(), "Ahem"_s))
        m_allowsAntialiasing = false;
}

void Font::platformCharWidthInit()
{
    m_avgCharWidth = 0.0f;
    m_maxCharWidth = 0.0f;
    initCharWidths();
}

RefPtr<Font> Font::platformCreateScaledFont(const FontDescription&, float scaleFactor) const
{
    return Font::create(
        FontPlatformData(
            RefPtr<MonelFontFace> { m_platformData.monelFontFace() },
            RefPtr<FcPattern> { m_platformData.fcPattern() },
            scaleFactor * m_platformData.size(),
            m_platformData.isFixedWidth(),
            m_platformData.syntheticBold(),
            m_platformData.syntheticOblique(),
            m_platformData.orientation(),
            m_platformData.widthVariant(),
            m_platformData.textRenderingMode(),
            Vector<hb_feature_t> { m_platformData.features() },
            m_platformData.customPlatformData()),
        origin(),
        IsInterstitial::No);
}

RefPtr<Font> Font::platformCreateHalfWidthFont() const
{
    return Font::create(
        FontPlatformData(
            RefPtr<MonelFontFace> { m_platformData.monelFontFace() },
            RefPtr<FcPattern> { m_platformData.fcPattern() },
            m_platformData.size(),
            m_platformData.isFixedWidth(),
            m_platformData.syntheticBold(),
            m_platformData.syntheticOblique(),
            m_platformData.orientation(),
            FontWidthVariant::HalfWidth,
            m_platformData.textRenderingMode(),
            Vector<hb_feature_t> { m_platformData.features() },
            m_platformData.customPlatformData()),
        origin(),
        IsInterstitial::No);
}

void Font::determinePitch()
{
    m_treatAsFixedPitch = m_platformData.isFixedPitch();
}

bool Font::variantCapsSupportedForSynthesis(FontVariantCaps fontVariantCaps) const
{
    switch (fontVariantCaps) {
    case FontVariantCaps::Small:
    case FontVariantCaps::Petite:
    case FontVariantCaps::AllSmall:
    case FontVariantCaps::AllPetite:
        return false;
    default:
        return true;
    }
}

bool Font::platformSupportsCodePoint(char32_t character, std::optional<char32_t> variation) const
{
    if (auto* hbFont = m_platformData.hbFont()) {
        hb_codepoint_t glyph = 0;
        if (variation)
            return hb_font_get_variation_glyph(hbFont, character, *variation, &glyph) && glyph != 0;
        return hb_font_get_nominal_glyph(hbFont, character, &glyph) && glyph != 0;
    }

    auto* monelFace = m_platformData.monelFontFace();
    if (!monelFace || !monelFace->ftFace())
        return false;

    Locker locker { MonelFontFace::sharedFreeTypeLock() };
    if (variation)
        return FT_Face_GetCharVariantIndex(monelFace->ftFace(), character, *variation) != 0;
    return FT_Get_Char_Index(monelFace->ftFace(), character) != 0;
}

} // namespace WebCore

#endif // USE(CHERENKOV) && USE(FREETYPE)
