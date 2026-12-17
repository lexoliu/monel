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
#include "FontPlatformData.h"

#if USE(CHERENKOV) && USE(FREETYPE)

#include "FontCache.h"
#include "FontCustomPlatformData.h"
#include "FontPlatformDataMonel.h"
#include "OpenTypeTypes.h"
#include <cstdio>
#include <fontconfig/fontconfig.h>
#include <ft2build.h>
#include FT_FREETYPE_H
#include FT_MULTIPLE_MASTERS_H
#include FT_SFNT_NAMES_H
#include FT_TRUETYPE_TABLES_H
#include <hb-ft.h>
#include <hb-ot.h>
#include <wtf/HashMap.h>
#include <wtf/Hasher.h>
#include <wtf/NeverDestroyed.h>
#include <wtf/text/CString.h>
#include <wtf/text/MakeString.h>
#include <wtf/text/StringHash.h>

namespace WebCore {

Lock& MonelFontFace::sharedFreeTypeLock()
{
    static NeverDestroyed<Lock> lock;
    return lock.get();
}

FT_Library MonelFontFace::sharedFreeTypeLibrary()
{
    static FT_Library library = []() {
        FT_Library lib = nullptr;
        FT_Error error = FT_Init_FreeType(&lib);
        RELEASE_ASSERT_WITH_MESSAGE(!error && lib, "Monel failed to initialize FreeType library");
        return lib;
    }();
    return library;
}

static RefPtr<SharedBuffer> readFileBytes(const String& path)
{
    auto utf8 = path.utf8();
    FILE* file = std::fopen(utf8.data(), "rb");
    if (!file)
        return nullptr;

    if (std::fseek(file, 0, SEEK_END) != 0) {
        std::fclose(file);
        return nullptr;
    }
    long size = std::ftell(file);
    if (size <= 0 || std::fseek(file, 0, SEEK_SET) != 0) {
        std::fclose(file);
        return nullptr;
    }

    Vector<uint8_t> bytes(static_cast<size_t>(size));
    size_t readBytes = std::fread(bytes.mutableSpan().data(), 1, bytes.size(), file);
    std::fclose(file);
    if (readBytes != bytes.size())
        return nullptr;

    return SharedBuffer::create(WTF::move(bytes));
}

RefPtr<MonelFontFace> MonelFontFace::createFromFile(const String& filePath, uint32_t faceIndex)
{
    if (filePath.isEmpty())
        return nullptr;

    static NeverDestroyed<Lock> cacheLock;
    static NeverDestroyed<HashMap<String, RefPtr<MonelFontFace>>> faceCache;
    String cacheKey = makeString(filePath, '#', faceIndex);
    {
        Locker locker { cacheLock.get() };
        if (auto cached = faceCache.get().get(cacheKey))
            return cached;
    }

    auto bytes = readFileBytes(filePath);
    if (!bytes)
        return nullptr;

    FT_Face face = nullptr;
    {
        Locker locker { sharedFreeTypeLock() };
        auto span = bytes->span();
        FT_Error error = FT_New_Memory_Face(sharedFreeTypeLibrary(), span.data(), static_cast<FT_Long>(span.size()), static_cast<FT_Long>(faceIndex), &face);
        if (error || !face)
            return nullptr;
    }

    RefPtr<MonelFontFace> created = adoptRef(*new MonelFontFace(face, bytes.releaseNonNull(), filePath, faceIndex, { }));
    {
        Locker locker { cacheLock.get() };
        auto result = faceCache.get().add(cacheKey, created);
        if (!result.isNewEntry && result.iterator->value)
            return result.iterator->value;
    }
    return created;
}

RefPtr<MonelFontFace> MonelFontFace::createFromData(Ref<SharedBuffer>&& fontData, uint32_t faceIndex)
{
    FT_Face face = nullptr;
    {
        Locker locker { sharedFreeTypeLock() };
        auto span = fontData->span();
        FT_Error error = FT_New_Memory_Face(sharedFreeTypeLibrary(), span.data(), static_cast<FT_Long>(span.size()), static_cast<FT_Long>(faceIndex), &face);
        if (error || !face)
            return nullptr;
    }

    return adoptRef(*new MonelFontFace(face, WTF::move(fontData), { }, faceIndex, { }));
}

MonelFontFace::MonelFontFace(FT_Face face, Ref<SharedBuffer>&& fontBytes, String filePath, uint32_t faceIndex, Vector<MonelFontVariationCoordinate>&& variationCoordinates)
    : m_cherenkovFontID(nextFontID())
    , m_ftFace(face)
    , m_fontBytes(WTF::move(fontBytes))
    , m_filePath(WTF::move(filePath))
    , m_faceIndex(faceIndex)
    , m_variationCoordinates(WTF::move(variationCoordinates))
{
    if (!m_variationCoordinates.isEmpty()) {
        Locker locker { sharedFreeTypeLock() };
        FT_MM_Var* mmVar = nullptr;
        if (!FT_Get_MM_Var(m_ftFace, &mmVar) && mmVar) {
            Vector<FT_Fixed> coords(mmVar->num_axis);
            for (unsigned i = 0; i < mmVar->num_axis; ++i)
                coords[i] = mmVar->axis[i].def;
            for (const auto& coord : m_variationCoordinates) {
                for (unsigned i = 0; i < mmVar->num_axis; ++i) {
                    if (mmVar->axis[i].tag == coord.tag) {
                        FT_Fixed fixedVal = static_cast<FT_Fixed>(std::lround(coord.value * 65536.0f));
                        coords[i] = std::clamp(fixedVal, mmVar->axis[i].minimum, mmVar->axis[i].maximum);
                        break;
                    }
                }
            }
            FT_Set_Var_Design_Coordinates(m_ftFace, coords.size(), coords.mutableSpan().data());
            FT_Done_MM_Var(sharedFreeTypeLibrary(), mmVar);
        }
    }
}

MonelFontFace::~MonelFontFace()
{
    if (m_hbFont) {
        hb_font_destroy(m_hbFont);
        m_hbFont = nullptr;
    }
    if (m_ftFace) {
        Locker locker { sharedFreeTypeLock() };
        FT_Done_Face(m_ftFace);
        m_ftFace = nullptr;
    }
}

String MonelFontFace::familyName() const
{
    if (!m_ftFace || !m_ftFace->family_name)
        return { };
    return String::fromUTF8(m_ftFace->family_name);
}

bool MonelFontFace::isFixedPitch() const
{
    return m_ftFace && FT_IS_FIXED_WIDTH(m_ftFace);
}

bool MonelFontFace::isBold() const
{
    return m_ftFace && (m_ftFace->style_flags & FT_STYLE_FLAG_BOLD);
}

bool MonelFontFace::isItalic() const
{
    return m_ftFace && (m_ftFace->style_flags & FT_STYLE_FLAG_ITALIC);
}

bool MonelFontFace::isColorBitmapFont() const
{
    if (!m_ftFace)
        return false;
    return FT_HAS_COLOR(m_ftFace) && !FT_IS_SCALABLE(m_ftFace);
}

std::span<const uint8_t> MonelFontFace::sfntBytes() const
{
    return m_fontBytes->span();
}

hb_font_t* MonelFontFace::scaledHarfBuzzFont(float pixelSize)
{
    Locker locker { m_hbLock };
    if (!m_hbFont) {
        Locker ftLocker { sharedFreeTypeLock() };
        auto span = m_fontBytes->span();
        hb_blob_t* blob = hb_blob_create(reinterpret_cast<const char*>(span.data()), static_cast<unsigned>(span.size()), HB_MEMORY_MODE_READONLY, nullptr, nullptr);
        hb_face_t* hbFace = hb_face_create(blob, m_faceIndex);
        hb_blob_destroy(blob);
        m_hbFont = hb_font_create(hbFace);
        hb_face_destroy(hbFace);
        hb_ot_font_set_funcs(m_hbFont);

        if (!m_variationCoordinates.isEmpty()) {
            Vector<hb_variation_t> hbVars;
            hbVars.reserveInitialCapacity(m_variationCoordinates.size());
            for (const auto& coord : m_variationCoordinates)
                hbVars.append({ coord.tag, coord.value });
            hb_font_set_variations(m_hbFont, hbVars.span().data(), static_cast<unsigned>(hbVars.size()));
        }
    }

    if (m_hbFontPixelSize != pixelSize) {
        int scale = static_cast<int>(std::lround(pixelSize * 65536.0f));
        hb_font_set_scale(m_hbFont, scale, scale);
        hb_font_set_ptem(m_hbFont, pixelSize);
        m_hbFontPixelSize = pixelSize;
    }
    return m_hbFont;
}

RefPtr<MonelFontFace> MonelFontFace::cloneWithVariations(const Vector<MonelFontVariationCoordinate>& variations) const
{
    FT_Face face = nullptr;
    {
        Locker locker { sharedFreeTypeLock() };
        auto span = m_fontBytes->span();
        FT_Error error = FT_New_Memory_Face(sharedFreeTypeLibrary(), span.data(), static_cast<FT_Long>(span.size()), static_cast<FT_Long>(m_faceIndex), &face);
        if (error || !face)
            return nullptr;
    }

    Vector<MonelFontVariationCoordinate> copied = variations;
    return adoptRef(*new MonelFontFace(face, Ref { m_fontBytes }, m_filePath, m_faceIndex, WTF::move(copied)));
}

FontPlatformData::FontPlatformData(RefPtr<MonelFontFace>&& face, RefPtr<FcPattern>&& pattern, float size, bool fixedWidth, bool syntheticBold, bool syntheticOblique, FontOrientation orientation, FontWidthVariant widthVariant, TextRenderingMode textRenderingMode, Vector<hb_feature_t>&& features, const FontCustomPlatformData* customPlatformData)
    : FontPlatformData(WTF::move(face), WTF::move(pattern), FontMetadata { size, orientation, widthVariant, textRenderingMode, syntheticBold, syntheticOblique }, fixedWidth, WTF::move(features), customPlatformData)
{
}

FontPlatformData::FontPlatformData(RefPtr<MonelFontFace>&& face, RefPtr<FcPattern>&& pattern, const FontMetadata& metadata, bool fixedWidth, Vector<hb_feature_t>&& features, const FontCustomPlatformData* customPlatformData)
    : FontPlatformData(metadata, customPlatformData)
{
    m_monelFace = WTF::move(face);
    m_pattern = WTF::move(pattern);
    m_features = WTF::move(features);
    m_fixedWidth = fixedWidth || (m_monelFace && m_monelFace->isFixedPitch());
    m_isColorBitmapFont = m_monelFace && m_monelFace->isColorBitmapFont();
}

FontPlatformData::FontPlatformData(const FontMetadata& metadata, RefPtr<FontCustomPlatformData>&& customPlatformData)
    : FontPlatformData(metadata, customPlatformData.get())
{
    if (customPlatformData) {
        m_monelFace = customPlatformData->m_monelFace.ptr();
        m_fixedWidth = m_monelFace->isFixedPitch();
        m_isColorBitmapFont = m_monelFace->isColorBitmapFont();
    }
}

std::optional<FontPlatformData> FontPlatformData::fromIPCData(const FontMetadata& metadata, IPCData&& ipcData)
{
    return WTF::switchOn(ipcData,
        [&](const FontPlatformSerializedData& data) -> std::optional<FontPlatformData> {
            RefPtr<MonelFontFace> face;
            if (!data.fontData.isEmpty()) {
                auto buffer = SharedBuffer::create(Vector<uint8_t> { data.fontData });
                face = MonelFontFace::createFromData(WTF::move(buffer), data.faceIndex);
            } else if (!data.fontFilePath.isEmpty()) {
                face = MonelFontFace::createFromFile(data.fontFilePath, data.faceIndex);
            }
            if (!face)
                return std::nullopt;
            return FontPlatformData(WTF::move(face), nullptr, metadata, false, { });
        },
        [&](CustomFontCreationData& data) -> std::optional<FontPlatformData> {
            auto fontFaceData = SharedBuffer::create(WTF::move(data.fontFaceData));
            if (RefPtr custom = FontCustomPlatformData::create(fontFaceData, data.itemInCollection))
                return FontPlatformData(metadata, WTF::move(custom));
            return std::nullopt;
        });
}

FontPlatformData::IPCData FontPlatformData::toIPCData() const
{
    if (auto* data = creationData())
        return CustomFontCreationData { { data->fontFaceData->span() }, data->itemInCollection };

    if (m_monelFace) {
        if (!m_monelFace->filePath().isEmpty())
            return FontPlatformSerializedData { m_monelFace->filePath(), m_monelFace->faceIndex(), { } };
        auto bytes = m_monelFace->sfntBytes();
        return FontPlatformSerializedData { { }, m_monelFace->faceIndex(), Vector<uint8_t> { bytes } };
    }
    return FontPlatformSerializedData { };
}

bool FontPlatformData::isFixedPitch() const
{
    return m_fixedWidth || (m_monelFace && m_monelFace->isFixedPitch());
}

unsigned FontPlatformData::hash() const
{
    return computeHash(
        m_monelFace ? m_monelFace->cherenkovFontID() : 0ull,
        m_metadata.pointSize,
        m_isHashTableDeletedValue,
        m_metadata.widthVariant,
        m_metadata.textRenderingMode,
        m_metadata.orientation,
        m_metadata.isSyntheticBold,
        m_metadata.isSyntheticOblique);
}

bool FontPlatformData::platformIsEqual(const FontPlatformData& other) const
{
    if (m_monelFace == other.m_monelFace)
        return m_features == other.m_features;
    if (!m_monelFace || !other.m_monelFace)
        return false;
    return m_monelFace->cherenkovFontID() == other.m_monelFace->cherenkovFontID() && m_features == other.m_features;
}

#if !LOG_DISABLED
String FontPlatformData::description() const
{
    return familyName();
}
#endif

String FontPlatformData::familyName() const
{
    return m_monelFace ? m_monelFace->familyName() : String { };
}

RefPtr<SharedBuffer> FontPlatformData::openTypeTable(uint32_t table) const
{
    if (!m_monelFace || !m_monelFace->ftFace())
        return nullptr;

    Locker locker { MonelFontFace::sharedFreeTypeLock() };
    FT_ULong tag = FT_MAKE_TAG((table >> 24) & 0xff, (table >> 16) & 0xff, (table >> 8) & 0xff, table & 0xff);
    FT_ULong length = 0;
    if (FT_Load_Sfnt_Table(m_monelFace->ftFace(), tag, 0, nullptr, &length) || !length)
        return nullptr;

    Vector<uint8_t> buffer(length);
    if (FT_Load_Sfnt_Table(m_monelFace->ftFace(), tag, 0, buffer.mutableSpan().data(), &length))
        return nullptr;

    return SharedBuffer::create(WTF::move(buffer));
}

FontPlatformData FontPlatformData::create(const Attributes& data, const FontCustomPlatformData* custom)
{
    Vector<hb_feature_t> features = data.m_features;
    if (custom)
        return FontPlatformData(RefPtr<MonelFontFace> { custom->m_monelFace.ptr() }, nullptr, data.m_metadata, false, WTF::move(features), custom);

    RefPtr<MonelFontFace> face;
    if (!data.m_fontFilePath.isEmpty())
        face = MonelFontFace::createFromFile(data.m_fontFilePath, data.m_faceIndex);
    return FontPlatformData(WTF::move(face), nullptr, data.m_metadata, false, WTF::move(features), nullptr);
}

FontPlatformData::Attributes FontPlatformData::attributes() const
{
    return {
        m_metadata,
        familyName(),
        m_monelFace ? m_monelFace->filePath() : String { },
        m_monelFace ? m_monelFace->faceIndex() : 0u,
        Vector<hb_feature_t> { m_features }
    };
}

hb_font_t* FontPlatformData::hbFont() const
{
    return m_monelFace ? m_monelFace->scaledHarfBuzzFont(m_metadata.pointSize) : nullptr;
}

#if ENABLE(MATHML) && USE(HARFBUZZ)
HbUniquePtr<hb_font_t> FontPlatformData::createOpenTypeMathHarfBuzzFont() const
{
    auto* font = hbFont();
    if (!font)
        return nullptr;
    auto* face = hb_font_get_face(font);
    if (!hb_ot_math_has_data(face))
        return nullptr;
    return HbUniquePtr<hb_font_t>(hb_font_create(face));
}
#endif

bool FontPlatformData::hasCompatibleCharmap() const
{
    if (!m_monelFace || !m_monelFace->ftFace())
        return false;
    return m_monelFace->ftFace()->charmap != nullptr;
}

FcPattern* FontPlatformData::fcPattern() const
{
    return m_pattern.get();
}

void FontPlatformData::updateSize(float size)
{
    m_metadata.pointSize = size;
}

FontPlatformData FontPlatformData::cloneWithOrientation(const FontPlatformData& source, FontOrientation orientation)
{
    FontPlatformData copy(source);
    copy.m_metadata.orientation = orientation;
    return copy;
}

FontPlatformData FontPlatformData::cloneWithSize(const FontPlatformData& source, float size)
{
    FontPlatformData copy(source);
    copy.updateSize(size);
    return copy;
}

Vector<FontPlatformData::FontVariationAxis> FontPlatformData::variationAxes(ShouldLocalizeAxisNames) const
{
    Vector<FontVariationAxis> axes;
    if (!m_monelFace || !m_monelFace->ftFace())
        return axes;

    Locker locker { MonelFontFace::sharedFreeTypeLock() };
    FT_MM_Var* mmVar = nullptr;
    if (FT_Get_MM_Var(m_monelFace->ftFace(), &mmVar) || !mmVar)
        return axes;

    axes.reserveInitialCapacity(mmVar->num_axis);
    for (unsigned i = 0; i < mmVar->num_axis; ++i) {
        const auto& axis = mmVar->axis[i];
        char tagChars[4] = {
            static_cast<char>((axis.tag >> 24) & 0xff),
            static_cast<char>((axis.tag >> 16) & 0xff),
            static_cast<char>((axis.tag >> 8) & 0xff),
            static_cast<char>(axis.tag & 0xff)
        };
        axes.append({
            axis.name ? String::fromUTF8(axis.name) : String { },
            String(std::span<const char, 4> { tagChars }),
            static_cast<float>(axis.def) / 65536.0f,
            static_cast<float>(axis.minimum) / 65536.0f,
            static_cast<float>(axis.maximum) / 65536.0f
        });
    }
    FT_Done_MM_Var(MonelFontFace::sharedFreeTypeLibrary(), mmVar);
    return axes;
}

} // namespace WebCore

#endif // USE(CHERENKOV) && USE(FREETYPE)
