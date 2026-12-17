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
#include "ImageUtilities.h"

#if USE(CHERENKOV) && !USE(CG)

#include "MIMETypeRegistry.h"
#include "NativeImage.h"
#include "PixelFormat.h"
#include "PlatformImageMonel.h"
#include <png.h>
#include <wtf/text/WTFString.h>

namespace WebCore {

static Vector<uint8_t> encodePNG(const MonelPlatformImage& image)
{
    Vector<uint8_t> output;
    if (image.width() <= 0 || image.height() <= 0)
        return output;

    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png)
        return output;
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_write_struct(&png, nullptr);
        return output;
    }

    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        output.clear();
        return output;
    }

    png_set_write_fn(
        png,
        &output,
        [](png_structp pngPtr, png_bytep data, png_size_t length) {
            auto* buffer = static_cast<Vector<uint8_t>*>(png_get_io_ptr(pngPtr));
            buffer->append(std::span<const uint8_t> { data, length });
        },
        [](png_structp) { });

    png_set_IHDR(
        png,
        info,
        static_cast<png_uint_32>(image.width()),
        static_cast<png_uint_32>(image.height()),
        8,
        PNG_COLOR_TYPE_RGBA,
        PNG_INTERLACE_NONE,
        PNG_COMPRESSION_TYPE_DEFAULT,
        PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    Vector<uint8_t> rgbaRow(static_cast<size_t>(image.width()) * 4);
    auto source = image.bytes();
    const unsigned stride = image.bytesPerRow();
    const bool isBGRA = image.pixelFormat() == PixelFormat::BGRA8 || image.pixelFormat() == PixelFormat::BGRX8;
    const bool isOpaque = image.pixelFormat() == PixelFormat::BGRX8;

    for (int y = 0; y < image.height(); ++y) {
        const size_t rowOffset = static_cast<size_t>(y) * stride;
        for (int x = 0; x < image.width(); ++x) {
            const size_t src = rowOffset + static_cast<size_t>(x) * 4;
            const size_t dst = static_cast<size_t>(x) * 4;
            uint8_t r = isBGRA ? source[src + 2] : source[src + 0];
            uint8_t g = source[src + 1];
            uint8_t b = isBGRA ? source[src + 0] : source[src + 2];
            uint8_t a = isOpaque ? 255 : source[src + 3];
            if (image.isPremultiplied() && a > 0 && a < 255) {
                r = static_cast<uint8_t>(std::min<unsigned>(255, (static_cast<unsigned>(r) * 255u + a / 2u) / a));
                g = static_cast<uint8_t>(std::min<unsigned>(255, (static_cast<unsigned>(g) * 255u + a / 2u) / a));
                b = static_cast<uint8_t>(std::min<unsigned>(255, (static_cast<unsigned>(b) * 255u + a / 2u) / a));
            }
            rgbaRow[dst + 0] = r;
            rgbaRow[dst + 1] = g;
            rgbaRow[dst + 2] = b;
            rgbaRow[dst + 3] = a;
        }
        png_write_row(png, rgbaRow.mutableSpan().data());
    }

    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    return output;
}

Vector<uint8_t> platformEncodeData(const NativeImage& nativeImage, const String& mimeType, std::optional<double>)
{
    auto platformImage = nativeImage.platformImage();
    if (!platformImage)
        return { };

    if (equalLettersIgnoringASCIICase(mimeType, "image/png"_s) || mimeType.isEmpty())
        return encodePNG(*platformImage);

    // Default to PNG encoding per HTML Canvas specification when a format is unsupported.
    return encodePNG(*platformImage);
}

} // namespace WebCore

#endif // USE(CHERENKOV) && !USE(CG)
