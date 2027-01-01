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
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.
 */

#pragma once

#include <WebCore/ImageBufferBackend.h>
#include <vector>

namespace WebCore {

class ImageBufferMonelBackend final : public ImageBufferBackend {
public:
    static std::unique_ptr<ImageBufferMonelBackend> create(const ImageBufferParameters&, const ImageBufferCreationContext&);
    ~ImageBufferMonelBackend() final;

    GraphicsContext& context() final { return *m_context; }
    bool canMapBackingStore() const final { return true; }
    RefPtr<NativeImage> copyNativeImage() final;
    RefPtr<NativeImage> createNativeImageReference() final;
    void getPixelBuffer(const IntRect&, PixelBuffer&) final;
    void putPixelBuffer(const PixelBufferSourceView&, const IntRect&, const IntPoint&, AlphaPremultiplication) final;
    String debugDescription() const final;

private:
    explicit ImageBufferMonelBackend(const ImageBufferParameters&);
    unsigned bytesPerRow() const final;

    std::vector<uint8_t> m_pixels;
    std::unique_ptr<GraphicsContext> m_context;
};

} // namespace WebCore
