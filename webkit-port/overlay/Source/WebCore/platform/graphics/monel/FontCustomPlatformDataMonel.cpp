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
#include "FontCustomPlatformData.h"

#if USE(CHERENKOV) && USE(FREETYPE)

#include "FontCache.h"
#include "FontCreationContext.h"
#include "FontDescription.h"
#include "FontPlatformDataMonel.h"
#include <ft2build.h>
#include FT_FREETYPE_H
#include FT_MULTIPLE_MASTERS_H

namespace WebCore {

FontCustomPlatformData::FontCustomPlatformData(Ref<MonelFontFace>&& face, FontPlatformData::CreationData&& data)
    : m_monelFace(WTF::move(face))
    , creationData(WTF::move(data))
    , m_renderingResourceIdentifier(RenderingResourceIdentifier::generate())
{
}

FontCustomPlatformData::~FontCustomPlatformData() = default;

static uint32_t makeFourByteTag(const FontTag& tag)
{
    return (static_cast<uint32_t>(static_cast<uint8_t>(tag[0])) << 24)
        | (static_cast<uint32_t>(static_cast<uint8_t>(tag[1])) << 16)
        | (static_cast<uint32_t>(static_cast<uint8_t>(tag[2])) << 8)
        | static_cast<uint32_t>(static_cast<uint8_t>(tag[3]));
}

FontPlatformData FontCustomPlatformData::fontPlatformData(const FontDescription& description, const FontCreationContext& fontCreationContext)
{
    Ref<MonelFontFace> face = m_monelFace;
    bool hasWeightVariationAxis = false;
    bool hasSlopeVariationAxis = false;

    Vector<MonelFontVariationCoordinate> variations;
    {
        Locker locker { MonelFontFace::sharedFreeTypeLock() };
        FT_MM_Var* mmVar = nullptr;
        if (!FT_Get_MM_Var(face->ftFace(), &mmVar) && mmVar) {
            auto hasTag = [&](uint32_t tag) -> bool {
                for (unsigned i = 0; i < mmVar->num_axis; ++i) {
                    if (mmVar->axis[i].tag == tag)
                        return true;
                }
                return false;
            };
            constexpr uint32_t wghtTag = FT_MAKE_TAG('w', 'g', 'h', 't');
            constexpr uint32_t wdthTag = FT_MAKE_TAG('w', 'd', 't', 'h');
            constexpr uint32_t slntTag = FT_MAKE_TAG('s', 'l', 'n', 't');
            constexpr uint32_t italTag = FT_MAKE_TAG('i', 't', 'a', 'l');
            hasWeightVariationAxis = hasTag(wghtTag);
            hasSlopeVariationAxis = hasTag(slntTag) || hasTag(italTag);

            auto addIfSupported = [&](uint32_t tag, float value) {
                if (hasTag(tag))
                    variations.append({ tag, value });
            };

            float weight = description.weight();
            if (auto weightRange = fontCreationContext.fontFaceCapabilities().weight)
                weight = std::clamp(weight, static_cast<float>(weightRange->minimum), static_cast<float>(weightRange->maximum));
            addIfSupported(wghtTag, weight);

            float width = description.width();
            if (auto widthRange = fontCreationContext.fontFaceCapabilities().width)
                width = std::clamp(width, static_cast<float>(widthRange->minimum), static_cast<float>(widthRange->maximum));
            addIfSupported(wdthTag, width);

            if (variationStyleAxis(description, fontCreationContext.fontFaceCapabilities()) == FontStyleAxis::ital)
                addIfSupported(italTag, 1.0f);
            else {
                float slope = description.fontStyleSlope().value_or(normalItalicValue());
                if (auto slopeRange = fontCreationContext.fontFaceCapabilities().slope)
                    slope = std::clamp(slope, static_cast<float>(slopeRange->minimum), static_cast<float>(slopeRange->maximum));
                addIfSupported(slntTag, -slope);
            }

            for (const auto& variation : description.variationSettings())
                addIfSupported(makeFourByteTag(variation.tag()), variation.value());

            FT_Done_MM_Var(MonelFontFace::sharedFreeTypeLibrary(), mmVar);
        }
    }

    if (!variations.isEmpty()) {
        if (auto cloned = face->cloneWithVariations(variations))
            face = cloned.releaseNonNull();
    }

    auto size = description.adjustedSizeForFontFace(fontCreationContext.sizeAdjust());
    auto features = FontCache::computeFeatures(description, fontCreationContext);
    FontMetadata metadata {
        size,
        description.orientation(),
        description.widthVariant(),
        shouldSynthesize(fontCreationContext.synthesisValues().bold, hasWeightVariationAxis),
        shouldSynthesize(fontCreationContext.synthesisValues().italic, hasSlopeVariationAxis),
        fontCreationContext.metricsOverrides()
    };
    FontPlatformData platformData(WTF::move(face), nullptr, metadata, false, WTF::move(features), this);
    platformData.updateSizeWithFontSizeAdjust(description.fontSizeAdjust(), description.usedSize());
    return platformData;
}

RefPtr<FontCustomPlatformData> FontCustomPlatformData::create(SharedBuffer& buffer, const String& itemInCollection)
{
    uint32_t faceIndex = 0;
    RefPtr<MonelFontFace> face;
    bool isCollection = spanHasPrefix(buffer.span(), "ttcf"_span);
    if (itemInCollection.isNull() || !isCollection) {
        face = MonelFontFace::createFromData(Ref { buffer }, 0);
    } else {
        while (true) {
            auto candidate = MonelFontFace::createFromData(Ref { buffer }, faceIndex++);
            if (!candidate)
                break;
            if (equalIgnoringASCIICase(candidate->familyName(), itemInCollection)) {
                face = WTF::move(candidate);
                break;
            }
        }
    }

    if (!face)
        return nullptr;

    FontPlatformData::CreationData creationData { buffer, itemInCollection };
    return adoptRef(new FontCustomPlatformData(face.releaseNonNull(), WTF::move(creationData)));
}

RefPtr<FontCustomPlatformData> FontCustomPlatformData::createMemorySafe(SharedBuffer&, const String&)
{
    return nullptr;
}

bool FontCustomPlatformData::supportsFormat(const String& format)
{
    return equalLettersIgnoringASCIICase(format, "truetype"_s)
        || equalLettersIgnoringASCIICase(format, "opentype"_s)
#if HAVE(WOFF_SUPPORT) || USE(WOFF2)
        || equalLettersIgnoringASCIICase(format, "woff2"_s)
#if ENABLE(VARIATION_FONTS)
        || equalLettersIgnoringASCIICase(format, "woff2-variations"_s)
#endif
#endif
#if ENABLE(VARIATION_FONTS)
        || equalLettersIgnoringASCIICase(format, "woff-variations"_s)
        || equalLettersIgnoringASCIICase(format, "truetype-variations"_s)
        || equalLettersIgnoringASCIICase(format, "opentype-variations"_s)
#endif
        || equalLettersIgnoringASCIICase(format, "woff"_s)
        || equalLettersIgnoringASCIICase(format, "svg"_s);
}

bool FontCustomPlatformData::supportsTechnology(const FontTechnology&)
{
    return true;
}

std::optional<Ref<FontCustomPlatformData>> FontCustomPlatformData::tryMakeFromSerializationData(FontCustomPlatformSerializedData&& data, bool)
{
    RefPtr custom = FontCustomPlatformData::create(data.fontFaceData.get(), data.itemInCollection);
    if (!custom)
        return std::nullopt;
    custom->m_renderingResourceIdentifier = data.renderingResourceIdentifier;
    return custom.releaseNonNull();
}

FontCustomPlatformSerializedData FontCustomPlatformData::serializedData() const
{
    return FontCustomPlatformSerializedData { creationData.fontFaceData, creationData.itemInCollection, m_renderingResourceIdentifier };
}

} // namespace WebCore

#endif // USE(CHERENKOV) && USE(FREETYPE)
