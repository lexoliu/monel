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
#include "TextShaper.h"

#if USE(CHERENKOV) && USE(HARFBUZZ)

#include "Font.h"
#include "FontDescription.h"
#include "HbUniquePtr.h"
#include "SurrogatePairAwareTextIterator.h"
#include "TextFlags.h"
#include "TextRenderingPolicies.h"
#include <wtf/text/CString.h>
#include <hb-icu.h>
#include <hb-ot.h>
#include <hb.h>

namespace WebCore {

static inline float harfBuzzPositionToFloat(hb_position_t value)
{
    return static_cast<float>(value) / (1 << 16);
}

static void appendShapedRun(ShapedGlyphRuns& runs, hb_buffer_t* buffer, const Font& font, unsigned begin, unsigned end)
{
    runs.constructAndAppend();
    auto& run = runs.last();
    run.font = &font;
    run.stringBegin = begin;
    run.stringEnd = end;
    run.isLTR = HB_DIRECTION_IS_FORWARD(hb_buffer_get_direction(buffer));

    auto count = hb_buffer_get_length(buffer);
    if (!count)
        return;
    run.glyphs.grow(count);
    run.advances.grow(count);
    run.origins.grow(count);
    run.stringIndices.grow(count);

    WTF_ALLOW_UNSAFE_BUFFER_USAGE_BEGIN
    auto info = std::span(hb_buffer_get_glyph_infos(buffer, nullptr), count);
    auto positions = std::span(hb_buffer_get_glyph_positions(buffer, nullptr), count);
    WTF_ALLOW_UNSAFE_BUFFER_USAGE_END
    for (unsigned i = 0; i < count; ++i) {
        run.stringIndices[i] = info[i].cluster;
        run.glyphs[i] = info[i].codepoint;
        if (font.isZeroWidthSpaceGlyph(run.glyphs[i]) || !font.platformData().size())
            continue;
        // HarfBuzz uses positive y upwards, WebCore uses positive y downwards.
        const auto& position = positions[i];
        run.advances[i] = { harfBuzzPositionToFloat(position.x_advance), -harfBuzzPositionToFloat(position.y_advance) };
        run.origins[i] = { harfBuzzPositionToFloat(position.x_offset), -harfBuzzPositionToFloat(position.y_offset) };
    }
    run.initialAdvance = toFloatSize(run.origins.first());
}

static std::optional<UScriptCode> characterScript(char32_t character)
{
    UErrorCode errorCode = U_ZERO_ERROR;
    UScriptCode script = uscript_getScript(character, &errorCode);
    if (U_FAILURE(errorCode))
        return std::nullopt;
    return script;
}

struct MonelHBRun {
    unsigned startIndex;
    unsigned endIndex;
    UScriptCode script;
};

static std::optional<MonelHBRun> findNextRun(std::span<const char16_t> characters, unsigned offset)
{
    SurrogatePairAwareTextIterator textIterator(characters.subspan(offset), offset, characters.size());
    char32_t character = 0;
    unsigned clusterLength = 0;
    if (!textIterator.consume(character, clusterLength))
        return std::nullopt;

    auto currentScript = characterScript(character);
    if (!currentScript)
        return std::nullopt;

    unsigned startIndex = offset;
    for (textIterator.advance(clusterLength); textIterator.consume(character, clusterLength); textIterator.advance(clusterLength)) {
        if (TextRenderingPolicies::treatAsZeroWidthSpace(character))
            continue;

        auto nextScript = characterScript(character);
        if (!nextScript)
            return std::nullopt;

        if (nextScript == USCRIPT_INHERITED || nextScript == USCRIPT_COMMON)
            continue;
        if (currentScript == USCRIPT_INHERITED || currentScript == USCRIPT_COMMON) {
            currentScript = nextScript;
            continue;
        }

        if (currentScript != nextScript && !uscript_hasScript(character, currentScript.value()))
            return MonelHBRun { startIndex, textIterator.currentIndex(), currentScript.value() };
    }

    return MonelHBRun { startIndex, textIterator.currentIndex(), currentScript.value() };
}

void TextShaper::shape(const Font& font, std::span<const char16_t> characters, bool, std::span<const PrecomposedCluster>, ShapedGlyphRuns& runs, NOESCAPE const ScopedLambda<void(ShapedGlyphRun&, const SubstitutedFont&)>&) const
{
    // Font selection already resolved fallback. HarfBuzz performs canonical composition.
    const auto& fontPlatformData = font.platformData();
    auto* hbFont = fontPlatformData.hbFont();
    RELEASE_ASSERT_WITH_MESSAGE(hbFont, "Monel TextShaper requires a HarfBuzz font");

    const auto& features = fontPlatformData.features();
    const hb_feature_t* featuresData = features.isEmpty() ? nullptr : features.span().data();
    unsigned featuresSize = features.size();
    Vector<hb_feature_t> featuresWithKerning;
    if (!m_parameters.enableKerning) {
        featuresWithKerning.reserveInitialCapacity(featuresSize + 1);
        constexpr hb_feature_t kernFeature { HB_TAG('k', 'e', 'r', 'n'), 0, 0, HB_FEATURE_GLOBAL_END };
        featuresWithKerning.append(kernFeature);
        featuresWithKerning.appendVector(features);
        featuresData = featuresWithKerning.span().data();
        featuresSize = featuresWithKerning.size();
    }

    HbUniquePtr<hb_buffer_t> buffer(hb_buffer_create());
    auto locale = makeUTF8CString(m_fontDescription.usedLocale().string());
    auto language = hb_language_from_string(byteCast<char>(locale.span()).data(), locale.length());
    bool isRTL = m_parameters.direction == TextDirection::RTL;

    auto shapeRun = [&](const MonelHBRun& run) {
        hb_buffer_set_cluster_level(buffer.get(), HB_BUFFER_CLUSTER_LEVEL_CHARACTERS);
        hb_buffer_set_language(buffer.get(), language);
        hb_buffer_set_script(buffer.get(), hb_icu_script_to_script(run.script));

        if (!m_parameters.mayUseNaturalWritingDirection || m_parameters.directionalOverride)
            hb_buffer_set_direction(buffer.get(), isRTL ? HB_DIRECTION_RTL : HB_DIRECTION_LTR);
        else
            hb_buffer_set_direction(buffer.get(), hb_script_get_horizontal_direction(hb_icu_script_to_script(run.script)));

        hb_buffer_add_utf16(buffer.get(), reinterpret_cast<const uint16_t*>(characters.data()), characters.size(), run.startIndex, run.endIndex - run.startIndex);
        hb_shape(hbFont, buffer.get(), featuresData, featuresSize);
        appendShapedRun(runs, buffer.get(), font, run.startIndex, run.endIndex);
        hb_buffer_reset(buffer.get());
    };

    Vector<MonelHBRun, 4> reversed;
    unsigned offset = 0;
    while (offset < characters.size()) {
        auto run = findNextRun(characters, offset);
        if (!run)
            break;
        offset = run->endIndex;
        if (isRTL)
            reversed.append(*run);
        else
            shapeRun(*run);
    }
    for (auto it = reversed.rbegin(); it != reversed.rend(); ++it)
        shapeRun(*it);
}

} // namespace WebCore

#endif // USE(CHERENKOV) && USE(HARFBUZZ)
