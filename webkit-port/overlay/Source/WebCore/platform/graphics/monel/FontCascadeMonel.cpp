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
#include "FontCascadeInlines.h"

#if USE(CHERENKOV) && USE(FREETYPE)

#include "FontCache.h"
#include "GraphicsContext.h"
#include "SurrogatePairAwareTextIterator.h"
#include <wtf/text/CharacterProperties.h>

namespace WebCore {

void FontCascade::drawGlyphs(GraphicsContext&, const Font&, std::span<const GlyphBufferGlyph>, std::span<const GlyphBufferAdvance>, const FloatPoint&, FontSmoothingMode)
{
    RELEASE_ASSERT_WITH_MESSAGE(false, "Monel Cherenkov requires text drawing via DisplayList::RecorderImpl -> GPUProcess Cherenkov");
}

bool FontCascade::canUseGlyphDisplayList(const Style::ComputedStyle&)
{
    return true;
}

ResolvedEmojiPolicy FontCascade::resolveEmojiPolicy(FontVariantEmoji fontVariantEmoji, char32_t character)
{
    switch (fontVariantEmoji) {
    case FontVariantEmoji::Normal:
        if (isEmojiWithPresentationByDefault(character)
            || isEmojiModifierBase(character)
            || isEmojiFitzpatrickModifier(character))
            return ResolvedEmojiPolicy::RequireEmoji;
        break;
    case FontVariantEmoji::Unicode:
        if (u_hasBinaryProperty(character, UCHAR_EMOJI))
            return isEmojiWithPresentationByDefault(character) ? ResolvedEmojiPolicy::RequireEmoji : ResolvedEmojiPolicy::RequireText;
        break;
    case FontVariantEmoji::Text:
        return ResolvedEmojiPolicy::RequireText;
    case FontVariantEmoji::Emoji:
        if (u_hasBinaryProperty(character, UCHAR_EMOJI))
            return ResolvedEmojiPolicy::RequireEmoji;
        break;
    }
    return ResolvedEmojiPolicy::NoPreference;
}

RefPtr<const Font> FontCascade::fontForCombiningCharacterSequence(StringView stringView) const
{
    ASSERT(!stringView.isEmpty());
    auto codePoints = stringView.codePoints();
    auto iterator = codePoints.begin();
    char32_t baseCharacter = *iterator;
    ++iterator;
    bool isOnlySingleCodePoint = iterator == codePoints.end();

    auto [emojiPolicy, shouldForceEmojiFont] = [&]() -> std::pair<ResolvedEmojiPolicy, bool> {
        if (!isOnlySingleCodePoint) {
            if (*iterator == emojiVariationSelector)
                return { ResolvedEmojiPolicy::RequireEmoji, true };
            if (*iterator == textVariationSelector)
                return { ResolvedEmojiPolicy::RequireText, false };
        }
        auto policy = resolveEmojiPolicy(m_fontDescription.variantEmoji(), baseCharacter);
        return { policy, policy == ResolvedEmojiPolicy::RequireEmoji && m_fontDescription.variantEmoji() == FontVariantEmoji::Emoji };
    }();

    char32_t baseCharacterForBaseFont = shouldForceEmojiFont ? emojiCat : baseCharacter;
    GlyphData baseCharacterGlyphData = glyphDataForCharacter(baseCharacterForBaseFont, false, FontVariant::Normal, emojiPolicy);
    if (!baseCharacterGlyphData.glyph)
        return nullptr;

    auto fontMatchesEmojiPolicy = [](const Font* font, ResolvedEmojiPolicy policy) -> bool {
        if (!font)
            return false;
        switch (policy) {
        case ResolvedEmojiPolicy::RequireEmoji:
            return font->platformData().isColorBitmapFont();
        case ResolvedEmojiPolicy::RequireText:
            return !font->platformData().isColorBitmapFont();
        case ResolvedEmojiPolicy::NoPreference:
            return true;
        }
        return true;
    };

    if (isOnlySingleCodePoint && !shouldForceEmojiFont && fontMatchesEmojiPolicy(baseCharacterGlyphData.font.get(), emojiPolicy))
        return baseCharacterGlyphData.font.get();

    bool triedBaseCharacterFont = false;
    for (unsigned i = 0; !fallbackRangesAt(i).isNull(); ++i) {
        auto& fontRanges = fallbackRangesAt(i);
        if (fontRanges.isGenericFontFamily() && isPrivateUseAreaCharacter(baseCharacter))
            continue;
        const Font* font = fontRanges.fontForCharacter(baseCharacter);
        if (!font || !fontMatchesEmojiPolicy(font, emojiPolicy))
            continue;
        if (font == baseCharacterGlyphData.font)
            triedBaseCharacterFont = true;
        if (font->canRenderCombiningCharacterSequence(stringView))
            return font;
    }

    if (!triedBaseCharacterFont && baseCharacterGlyphData.font && baseCharacterGlyphData.font->canRenderCombiningCharacterSequence(stringView))
        return baseCharacterGlyphData.font.get();

    return baseCharacterGlyphData.font.get();
}

} // namespace WebCore

#endif // USE(CHERENKOV) && USE(FREETYPE)
