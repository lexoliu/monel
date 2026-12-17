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

#include <WebCore/AffineTransform.h>
#include <WebCore/DestinationColorSpace.h>
#include <WebCore/GraphicsContext.h>
#include <WebCore/IntRect.h>
#include <wtf/Vector.h>

namespace WebCore {

// Production Monel rendering uses DisplayList::RecorderImpl replayed to
// Cherenkov in GPUProcess. GraphicsContextMonel exists only to satisfy
// WebCore direct-context APIs (such as ShareableBitmap::createGraphicsContext)
// and fails fast with a diagnostic if CPU rasterization is invoked directly.
class WEBCORE_EXPORT GraphicsContextMonel final : public GraphicsContext {
public:
    GraphicsContextMonel(const IntSize&, const DestinationColorSpace&, RenderingMode = RenderingMode::Unaccelerated, RenderingPurpose = RenderingPurpose::Unspecified);
    ~GraphicsContextMonel() final;

    bool hasPlatformContext() const final { return false; }
    const DestinationColorSpace& colorSpace() const final { return m_colorSpace; }
    RenderingMode renderingMode() const final { return m_renderingMode; }

    void didUpdateState(GraphicsContextState&) final;

    void save(GraphicsContextState::Purpose = GraphicsContextState::Purpose::SaveRestore) final;
    void restore(GraphicsContextState::Purpose = GraphicsContextState::Purpose::SaveRestore) final;

    void translate(float, float) final;
    void rotate(float) final;
    using GraphicsContext::scale;
    void scale(const FloatSize&) final;
    void concatCTM(const AffineTransform&) final;
    void setCTM(const AffineTransform&) final;
    AffineTransform getCTM(IncludeDeviceScale = PossiblyIncludeDeviceScale) const final;

    void setLineCap(LineCap) final;
    void setLineDash(const DashArray&, float) final;
    void setLineJoin(LineJoin) final;
    void setMiterLimit(float) final;

    void resetClip() final;
    void clip(const FloatRect&) final;
    void clipOut(const FloatRect&) final;
    void clipOut(const Path&) final;
    void clipPath(const Path&, WindRule) final;
    IntRect clipBounds() const final;
    void clipToImageBuffer(ImageBuffer&, const FloatRect&) final;

    void beginTransparencyLayer(float) final;
    void beginTransparencyLayer(CompositeOperator, BlendMode) final;
    void endTransparencyLayer() final;

    using GraphicsContext::fillRect;
    void fillRect(const FloatRect&, RequiresClipToRect = RequiresClipToRect::Yes) final;
    void fillRect(const FloatRect&, const Color&) final;
    void fillRect(const FloatRect&, Gradient&, const AffineTransform&, RequiresClipToRect = RequiresClipToRect::Yes) final;
    void fillRoundedRectImpl(const FloatRoundedRect&, const Color&) final;
    void fillRectWithRoundedHole(const FloatRect&, const FloatRoundedRect&, const Color&) final;
    void fillPath(const Path&) final;
    void strokeRect(const FloatRect&, float) final;
    void strokePath(const Path&) final;
    void clearRect(const FloatRect&) final;

    void drawNativeImage(const NativeImage&, const FloatRect&, const FloatRect&, ImagePaintingOptions) final;
    void drawPattern(const NativeImage&, const FloatRect&, const FloatRect&, const AffineTransform&, const FloatPoint&, const FloatSize&, ImagePaintingOptions) final;
    void drawRect(const FloatRect&, float) final;
    void drawLine(const FloatPoint&, const FloatPoint&) final;
    void drawLinesForText(const FloatPoint&, float, std::span<const FloatSegment>, bool, bool, StrokeStyle) final;
    void drawDotsForDocumentMarker(const FloatRect&, DocumentMarkerLineStyle) final;
    void drawEllipse(const FloatRect&) final;
    void drawFocusRing(const Path&, float, const Color&, float) final;
    void drawFocusRing(const Vector<FloatRect>&, float, const Color&, float) final;

private:
    struct SavedState {
        AffineTransform ctm;
        IntRect clipBounds;
    };

    IntSize m_size;
    DestinationColorSpace m_colorSpace;
    RenderingMode m_renderingMode;
    AffineTransform m_ctm;
    IntRect m_clipBounds;
    Vector<SavedState> m_savedStates;
};

} // namespace WebCore

#endif // USE(CHERENKOV) && !USE(CG)
