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
#include "FontCache.h"

#if USE(CHERENKOV) && USE(FREETYPE)

#include "FcUniquePtr.h"
#include "Font.h"
#include "FontCreationContext.h"
#include "FontDescription.h"
#include "FontFeatureValues.h"
#include "FontPlatformDataMonel.h"
#include "FontSetCache.h"
#include "FontTaggedSettings.h"
#include "RefPtrFontconfig.h"
#include "StyleFontSizeFunctions.h"
#include <fontconfig/fontconfig.h>
#include <hb.h>
#include <limits>
#include <wtf/Assertions.h>
#include <wtf/text/CString.h>
#include <wtf/text/CharacterProperties.h>
#include <wtf/unicode/CharacterNames.h>

namespace WebCore {

FontSetCache::FontSet::FontSet(RefPtr<FcPattern>&& fontPattern)
    : pattern(WTF::move(fontPattern))
{
    FcResult result;
    fontSet.reset(FcFontSort(nullptr, pattern.get(), FcTrue, nullptr, &result));
    if (!fontSet)
        return;
    for (int i = 0; i < fontSet->nfont; ++i) {
        FcPattern* fontSetPattern = fontSet->fonts[i];
        FcCharSet* charSet = nullptr;
        if (FcPatternGetCharSet(fontSetPattern, FC_CHARSET, 0, &charSet) == FcResultMatch)
            patterns.append({ fontSetPattern, charSet });
    }
}

RefPtr<FcPattern> FontSetCache::bestForCharacters(const FontDescription& fontDescription, bool preferColoredFont, StringView stringView)
{
    auto addResult = m_cache.ensure(FontSetCacheKey(fontDescription, preferColoredFont), [&fontDescription, preferColoredFont]() -> std::unique_ptr<FontSetCache::FontSet> {
        RefPtr<FcPattern> pattern = adoptRef(FcPatternCreate());
        FcPatternAddBool(pattern.get(), FC_SCALABLE, FcTrue);
#ifdef FC_COLOR
        if (preferColoredFont)
            FcPatternAddBool(pattern.get(), FC_COLOR, FcTrue);
#else
        UNUSED_VARIABLE(preferColoredFont);
#endif
        if (!FontCache::configurePatternForFontDescription(pattern.get(), fontDescription))
            return nullptr;

        FcConfigSubstitute(nullptr, pattern.get(), FcMatchPattern);
        FcDefaultSubstitute(pattern.get());
        return makeUnique<FontSetCache::FontSet>(WTF::move(pattern));
    });

    if (!addResult.iterator->value)
        return nullptr;

    auto& cachedFontSet = *addResult.iterator->value;
    if (cachedFontSet.patterns.isEmpty()) {
        FcResult result;
        return adoptRef(FcFontMatch(nullptr, cachedFontSet.pattern.get(), &result));
    }

    FcUniquePtr<FcCharSet> fontConfigCharSet(FcCharSetCreate());
    bool hasNonIgnorableCharacters = false;
    for (char32_t character : stringView.codePoints()) {
        if (!isDefaultIgnorableCodePoint(character)) {
            FcCharSetAddChar(fontConfigCharSet.get(), character);
            hasNonIgnorableCharacters = true;
        }
    }

    FcPattern* bestPattern = nullptr;
    if (hasNonIgnorableCharacters) {
        int minScore = std::numeric_limits<int>::max();
        for (const auto& [pattern, charSet] : cachedFontSet.patterns) {
            if (!charSet)
                continue;

            int score = FcCharSetSubtractCount(fontConfigCharSet.get(), charSet);
            if (!score) {
                bestPattern = pattern;
                break;
            }
            if (score < minScore) {
                bestPattern = pattern;
                minScore = score;
            }
        }
    }

    if (!bestPattern)
        bestPattern = cachedFontSet.patterns[0].first;

    return adoptRef(FcFontRenderPrepare(nullptr, cachedFontSet.pattern.get(), bestPattern));
}

void FontSetCache::clear()
{
    m_cache.clear();
}

void FontCache::platformInit()
{
    if (!FcInit())
        RELEASE_ASSERT_WITH_MESSAGE(false, "Monel failed to initialize Fontconfig");
}

static int fontWeightToFontconfigWeight(FontSelectionValue weight)
{
    if (weight < FontSelectionValue(150))
        return FC_WEIGHT_THIN;
    if (weight < FontSelectionValue(250))
        return FC_WEIGHT_ULTRALIGHT;
    if (weight < FontSelectionValue(350))
        return FC_WEIGHT_LIGHT;
    if (weight < FontSelectionValue(450))
        return FC_WEIGHT_REGULAR;
    if (weight < FontSelectionValue(550))
        return FC_WEIGHT_MEDIUM;
    if (weight < FontSelectionValue(650))
        return FC_WEIGHT_SEMIBOLD;
    if (weight < FontSelectionValue(750))
        return FC_WEIGHT_BOLD;
    if (weight < FontSelectionValue(850))
        return FC_WEIGHT_EXTRABOLD;
    return FC_WEIGHT_ULTRABLACK;
}

bool FontCache::configurePatternForFontDescription(FcPattern* pattern, const FontDescription& fontDescription)
{
    if (!FcPatternAddInteger(pattern, FC_SLANT, fontDescription.fontStyleSlope() ? FC_SLANT_ITALIC : FC_SLANT_ROMAN))
        return false;
    if (!FcPatternAddInteger(pattern, FC_WEIGHT, fontWeightToFontconfigWeight(fontDescription.weight())))
        return false;
    if (!FcPatternAddDouble(pattern, FC_PIXEL_SIZE, fontDescription.usedSize()))
        return false;
    return true;
}

static std::unique_ptr<FontPlatformData> createFontPlatformDataFromPattern(
    RefPtr<FcPattern>&& matchedPattern,
    const FontDescription& fontDescription,
    const FontCreationContext& fontCreationContext,
    OptionSet<FontLookupOptions> options)
{
    if (!matchedPattern)
        return nullptr;

    FcChar8* filePath = nullptr;
    if (FcPatternGetString(matchedPattern.get(), FC_FILE, 0, &filePath) != FcResultMatch || !filePath)
        return nullptr;

    int faceIndex = 0;
    FcPatternGetInteger(matchedPattern.get(), FC_INDEX, 0, &faceIndex);

    auto face = MonelFontFace::createFromFile(String::fromUTF8(reinterpret_cast<const char*>(filePath)), static_cast<uint32_t>(std::max(0, faceIndex)));
    if (!face)
        return nullptr;

    bool fixedWidth = face->isFixedPitch();
    int spacing = 0;
    if (FcPatternGetInteger(matchedPattern.get(), FC_SPACING, 0, &spacing) == FcResultMatch && spacing == FC_MONO)
        fixedWidth = true;

    bool allowSyntheticBold = fontDescription.allowsSyntheticBold() && !options.contains(FontLookupOptions::DisallowBoldSynthesis);
    bool syntheticBold = allowSyntheticBold && isFontWeightBold(fontDescription.weight()) && !face->isBold();

    bool allowSyntheticOblique = fontDescription.allowsSyntheticOblique() && !options.contains(FontLookupOptions::DisallowObliqueSynthesis);
    bool syntheticOblique = allowSyntheticOblique && isItalic(fontDescription.fontStyleSlope()) && !face->isItalic();

    auto features = FontCache::computeFeatures(fontDescription, fontCreationContext);
    FontMetadata metadata {
        fontDescription.adjustedSizeForFontFace(fontCreationContext.sizeAdjust()),
        fontDescription.orientation(),
        fontDescription.widthVariant(),
        syntheticBold,
        syntheticOblique,
        fontCreationContext.metricsOverrides()
    };
    auto platformData = makeUnique<FontPlatformData>(WTF::move(face), WTF::move(matchedPattern), metadata, fixedWidth, WTF::move(features));
    platformData->updateSizeWithFontSizeAdjust(fontDescription.fontSizeAdjust(), fontDescription.usedSize());
    return platformData;
}

static const char* mapGenericFamilyName(const AtomString& family)
{
    if (equalLettersIgnoringASCIICase(family, "sans-serif"_s) || equalLettersIgnoringASCIICase(family, "system-ui"_s) || equalLettersIgnoringASCIICase(family, "-webkit-standard"_s))
        return "sans-serif";
    if (equalLettersIgnoringASCIICase(family, "serif"_s))
        return "serif";
    if (equalLettersIgnoringASCIICase(family, "monospace"_s))
        return "monospace";
    if (equalLettersIgnoringASCIICase(family, "cursive"_s))
        return "cursive";
    if (equalLettersIgnoringASCIICase(family, "fantasy"_s))
        return "fantasy";
    return nullptr;
}

std::unique_ptr<FontPlatformData> FontCache::createFontPlatformData(const FontDescription& fontDescription, const AtomString& family, const FontCreationContext& fontCreationContext, OptionSet<FontLookupOptions> options)
{
    RefPtr<FcPattern> pattern = adoptRef(FcPatternCreate());
    FcPatternAddBool(pattern.get(), FC_SCALABLE, FcTrue);

    auto familyUTF8 = makeUTF8CString(family.string());
    if (const char* generic = mapGenericFamilyName(family))
        FcPatternAddString(pattern.get(), FC_FAMILY, reinterpret_cast<const FcChar8*>(generic));
    else if (!familyUTF8.isNull() && familyUTF8.length())
        FcPatternAddString(pattern.get(), FC_FAMILY, reinterpret_cast<const FcChar8*>(familyUTF8.data()));
    else
        FcPatternAddString(pattern.get(), FC_FAMILY, reinterpret_cast<const FcChar8*>("sans-serif"));

    if (!configurePatternForFontDescription(pattern.get(), fontDescription))
        return nullptr;

    FcConfigSubstitute(nullptr, pattern.get(), FcMatchPattern);
    FcDefaultSubstitute(pattern.get());

    FcResult result = FcResultNoMatch;
    RefPtr<FcPattern> matched = adoptRef(FcFontMatch(nullptr, pattern.get(), &result));
    if (!matched)
        return nullptr;

    return createFontPlatformDataFromPattern(WTF::move(matched), fontDescription, fontCreationContext, options);
}

RefPtr<Font> FontCache::systemFallbackForCharacterCluster(const FontDescription& description, const Font&, IsForPlatformFont, PreferColoredFont preferColoredFont, StringView stringView)
{
    auto codePoints = stringView.codePoints();
    auto iterator = codePoints.begin();
    if (iterator == codePoints.end())
        return nullptr;
    char32_t baseCharacter = *iterator;
    if (isDefaultIgnorableCodePoint(baseCharacter) || isPrivateUseAreaCharacter(baseCharacter))
        return nullptr;

    RefPtr<FcPattern> matched = m_fontSetCache.bestForCharacters(description, preferColoredFont == PreferColoredFont::Yes, stringView);
    auto platformData = createFontPlatformDataFromPattern(WTF::move(matched), description, { }, { });
    if (!platformData)
        return nullptr;
    return fontForPlatformData(*platformData);
}

Vector<String> FontCache::systemFontFamilies()
{
    Vector<String> families;
    RefPtr<FcPattern> pattern = adoptRef(FcPatternCreate());
    FcUniquePtr<FcObjectSet> objectSet(FcObjectSetBuild(FC_FAMILY, nullptr));
    FcUniquePtr<FcFontSet> fontSet(FcFontList(nullptr, pattern.get(), objectSet.get()));
    if (!fontSet)
        return families;

    HashSet<String> seen;
    for (int i = 0; i < fontSet->nfont; ++i) {
        FcChar8* family = nullptr;
        if (FcPatternGetString(fontSet->fonts[i], FC_FAMILY, 0, &family) == FcResultMatch && family) {
            String name = String::fromUTF8(reinterpret_cast<const char*>(family));
            if (seen.add(name).isNewEntry)
                families.append(WTF::move(name));
        }
    }
    return families;
}

bool FontCache::isSystemFontForbiddenForEditing(const String&)
{
    return false;
}

Vector<FontSelectionCapabilities> FontCache::getFontSelectionCapabilitiesInFamily(const AtomString&, AllowUserInstalledFonts)
{
    return { };
}

Ref<Font> FontCache::lastResortFallbackFont(const FontDescription& description)
{
    static MainThreadNeverDestroyed<AtomString> sansSerif("sans-serif"_s);
    if (auto font = fontForFamily(description, sansSerif.get()))
        return font.releaseNonNull();

    if (auto face = MonelFontFace::createFromFile("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"_s, 0)) {
        FontPlatformData platformData(WTF::move(face), nullptr, description.computedSize(), false, false, false, description.orientation());
        return fontForPlatformData(platformData);
    }

    RELEASE_ASSERT_WITH_MESSAGE(false, "Monel could not resolve any fallback TrueType font via Fontconfig or DejaVuSans.ttf");
}

ASCIILiteral FontCache::platformAlternateFamilyName(const String& familyName)
{
    if (equalLettersIgnoringASCIICase(familyName, "arial"_s) || equalLettersIgnoringASCIICase(familyName, "helvetica"_s))
        return "sans-serif"_s;
    if (equalLettersIgnoringASCIICase(familyName, "times new roman"_s) || equalLettersIgnoringASCIICase(familyName, "times"_s))
        return "serif"_s;
    if (equalLettersIgnoringASCIICase(familyName, "courier new"_s) || equalLettersIgnoringASCIICase(familyName, "courier"_s))
        return "monospace"_s;
    return { };
}

Vector<hb_feature_t> FontCache::computeFeatures(const FontDescription& fontDescription, const FontCreationContext& fontCreationContext)
{
    Vector<hb_feature_t> features;
    auto appendFeature = [&](hb_tag_t tag, uint32_t value) {
        features.append({ tag, value, 0, static_cast<unsigned>(-1) });
    };

    if (const auto* faceFeatures = fontCreationContext.features()) {
        for (const auto& setting : *faceFeatures)
            appendFeature(HB_TAG(setting.tag()[0], setting.tag()[1], setting.tag()[2], setting.tag()[3]), static_cast<uint32_t>(setting.value()));
    }
    for (const auto& setting : fontDescription.features())
        appendFeature(HB_TAG(setting.tag()[0], setting.tag()[1], setting.tag()[2], setting.tag()[3]), static_cast<uint32_t>(setting.value()));

    return features;
}

void FontCache::platformPurgeInactiveFontData()
{
    m_fontSetCache.clear();
}

void FontCache::platformInvalidate()
{
    m_fontSetCache.clear();
}

} // namespace WebCore

#endif // USE(CHERENKOV) && USE(FREETYPE)
