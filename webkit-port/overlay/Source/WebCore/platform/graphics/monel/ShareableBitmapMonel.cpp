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
#include "ShareableBitmap.h"

#if USE(CHERENKOV) && !USE(CG)

#include "BitmapImage.h"
#include "GraphicsContextMonel.h"
#include "NativeImage.h"
#include "PlatformImageMonel.h"

namespace WebCore {

DestinationColorSpace ShareableBitmapConfiguration::validateColorSpace(const DestinationColorSpace& colorSpace)
{
    return colorSpace;
}

CheckedUint32 ShareableBitmapConfiguration::calculateBitsPerComponent(PixelFormat pixelFormat, const DestinationColorSpace&)
{
    switch (pixelFormat) {
    case PixelFormat::RGBA8:
    case PixelFormat::BGRA8:
    case PixelFormat::BGRX8:
        return 8;
#if ENABLE(PIXEL_FORMAT_RGB10)
    case PixelFormat::RGB10:
        return 10;
#endif
#if ENABLE(PIXEL_FORMAT_RGB10A8)
    case PixelFormat::RGB10A8:
        return 10;
#endif
#if ENABLE(PIXEL_FORMAT_RGBA16F)
    case PixelFormat::RGBA16F:
        return 16;
#endif
    }
    RELEASE_ASSERT_NOT_REACHED();
}

CheckedUint32 ShareableBitmapConfiguration::calculateBytesPerPixel(PixelFormat pixelFormat, const DestinationColorSpace&)
{
    switch (pixelFormat) {
    case PixelFormat::RGBA8:
    case PixelFormat::BGRA8:
    case PixelFormat::BGRX8:
#if ENABLE(PIXEL_FORMAT_RGB10)
    case PixelFormat::RGB10:
#endif
        return 4;
#if ENABLE(PIXEL_FORMAT_RGB10A8)
    case PixelFormat::RGB10A8:
        return 5;
#endif
#if ENABLE(PIXEL_FORMAT_RGBA16F)
    case PixelFormat::RGBA16F:
        return 8;
#endif
    }
    RELEASE_ASSERT_NOT_REACHED();
}

CheckedUint32 ShareableBitmapConfiguration::calculateBytesPerRow(const IntSize& size, PixelFormat pixelFormat, const DestinationColorSpace& colorSpace)
{
    return CheckedUint32(size.width()) * calculateBytesPerPixel(pixelFormat, colorSpace);
}

std::unique_ptr<GraphicsContext> ShareableBitmap::createGraphicsContext()
{
    return makeUnique<GraphicsContextMonel>(size(), colorSpace(), RenderingMode::Unaccelerated, RenderingPurpose::ShareableSnapshot);
}

void ShareableBitmap::paint(GraphicsContext& context, const IntPoint& destination, const IntRect& source)
{
    paint(context, 1, destination, source);
}

void ShareableBitmap::paint(GraphicsContext& context, float scaleFactor, const IntPoint& destination, const IntRect& source)
{
    auto image = NativeImage::create(createPlatformImage(BackingStoreCopy::DontCopyBackingStore));
    if (!image)
        return;

    FloatRect scaledSource(source);
    scaledSource.scale(scaleFactor);
    FloatRect scaledDestination(destination, source.size());
    scaledDestination.scale(scaleFactor);
    context.drawNativeImage(*image, scaledDestination, scaledSource, ImagePaintingOptions { context.compositeMode().operation, context.compositeMode().blendMode });
}

RefPtr<Image> ShareableBitmap::createImage()
{
    return BitmapImage::create(createPlatformImage(BackingStoreCopy::DontCopyBackingStore));
}

PlatformImagePtr ShareableBitmap::createBasePlatformImage(BackingStoreCopy, ShouldInterpolate)
{
    Vector<uint8_t> copied(span());
    return MonelPlatformImage::createFromBytes(
        WTF::move(copied),
        size(),
        bytesPerRow(),
        pixelFormat(),
        colorSpace(),
        !m_configuration.isOpaque(),
        true);
}

PlatformImagePtr ShareableBitmap::createPlatformImage(BackingStoreCopy copy, ShouldInterpolate shouldInterpolate)
{
    return createBasePlatformImage(copy, shouldInterpolate);
}

void ShareableBitmap::setOwnershipOfMemory(const ProcessIdentity&)
{
}

} // namespace WebCore

#endif // USE(CHERENKOV) && !USE(CG)
