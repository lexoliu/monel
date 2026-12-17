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

#if USE(CHERENKOV) && !USE(CG)

#include <WebCore/DestinationColorSpace.h>
#include <WebCore/IntSize.h>
#include <WebCore/PixelFormat.h>
#include <WebCore/SharedBuffer.h>
#include <atomic>
#include <span>
#include <wtf/Ref.h>
#include <wtf/RefCounted.h>
#include <wtf/ThreadSafeRefCounted.h>
#include <wtf/Vector.h>

namespace WebCore {

class MonelPlatformImage final : public ThreadSafeRefCounted<MonelPlatformImage> {
public:
    static Ref<MonelPlatformImage> create(
        Ref<FragmentedSharedBuffer::DataSegment>&& data,
        const IntSize& size,
        unsigned bytesPerRow,
        PixelFormat pixelFormat,
        const DestinationColorSpace& colorSpace,
        bool hasAlpha,
        bool isPremultiplied)
    {
        return adoptRef(*new MonelPlatformImage(WTF::move(data), size, bytesPerRow, pixelFormat, colorSpace, hasAlpha, isPremultiplied));
    }

    static Ref<MonelPlatformImage> createFromBytes(
        Vector<uint8_t>&& bytes,
        const IntSize& size,
        unsigned bytesPerRow,
        PixelFormat pixelFormat,
        const DestinationColorSpace& colorSpace,
        bool hasAlpha,
        bool isPremultiplied)
    {
        auto segment = FragmentedSharedBuffer::DataSegment::create(WTF::move(bytes));
        return create(WTF::move(segment), size, bytesPerRow, pixelFormat, colorSpace, hasAlpha, isPremultiplied);
    }

    const IntSize& size() const { return m_size; }
    int width() const { return m_size.width(); }
    int height() const { return m_size.height(); }
    unsigned bytesPerRow() const { return m_bytesPerRow; }
    PixelFormat pixelFormat() const { return m_pixelFormat; }
    const DestinationColorSpace& colorSpace() const { return m_colorSpace; }
    bool hasAlpha() const { return m_hasAlpha; }
    bool isPremultiplied() const { return m_isPremultiplied; }
    uint64_t uniqueID() const { return m_uniqueID; }
    std::span<const uint8_t> bytes() const { return m_data->span(); }

private:
    MonelPlatformImage(
        Ref<FragmentedSharedBuffer::DataSegment>&& data,
        const IntSize& size,
        unsigned bytesPerRow,
        PixelFormat pixelFormat,
        const DestinationColorSpace& colorSpace,
        bool hasAlpha,
        bool isPremultiplied)
        : m_data(WTF::move(data))
        , m_size(size)
        , m_bytesPerRow(bytesPerRow)
        , m_pixelFormat(pixelFormat)
        , m_colorSpace(colorSpace)
        , m_hasAlpha(hasAlpha)
        , m_isPremultiplied(isPremultiplied)
        , m_uniqueID(nextUniqueID())
    {
    }

    static uint64_t nextUniqueID()
    {
        static std::atomic<uint64_t> counter { 1 };
        return counter.fetch_add(1, std::memory_order_relaxed);
    }

    Ref<FragmentedSharedBuffer::DataSegment> m_data;
    IntSize m_size;
    unsigned m_bytesPerRow;
    PixelFormat m_pixelFormat;
    DestinationColorSpace m_colorSpace;
    bool m_hasAlpha;
    bool m_isPremultiplied;
    uint64_t m_uniqueID;
};

} // namespace WebCore

#endif // USE(CHERENKOV) && !USE(CG)
