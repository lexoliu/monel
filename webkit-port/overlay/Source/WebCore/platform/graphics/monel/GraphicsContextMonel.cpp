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
#include "GraphicsContextMonel.h"

#if USE(CHERENKOV) && !USE(CG)

#include "FloatRect.h"
#include "Path.h"

namespace WebCore {

static inline void failDirectSoftwareRasterization(const char* operation)
{
    RELEASE_ASSERT_WITH_MESSAGE(false, "Monel Cherenkov forbids direct CPU rasterization in GraphicsContextMonel::%s; record via DisplayList::RecorderImpl to GPUProcess Cherenkov instead", operation);
}

GraphicsContextMonel::GraphicsContextMonel(const IntSize& size, const ColorSpace& colorSpace, RenderingMode renderingMode, RenderingPurpose)
    : m_size(size)
    , m_colorSpace(colorSpace)
    , m_renderingMode(renderingMode)
    , m_clipBounds(IntPoint(), size)
{
}

GraphicsContextMonel::~GraphicsContextMonel() = default;

void GraphicsContextMonel::didUpdateState(GraphicsContextState&)
{
}

void GraphicsContextMonel::save(GraphicsContextState::Purpose purpose)
{
    GraphicsContext::save(purpose);
    m_savedStates.append({ m_ctm, m_clipBounds });
}

void GraphicsContextMonel::restore(GraphicsContextState::Purpose purpose)
{
    GraphicsContext::restore(purpose);
    if (!m_savedStates.isEmpty()) {
        auto state = m_savedStates.takeLast();
        m_ctm = state.ctm;
        m_clipBounds = state.clipBounds;
    }
}

void GraphicsContextMonel::translate(float x, float y)
{
    m_ctm.translate(x, y);
}

void GraphicsContextMonel::rotate(float radians)
{
    m_ctm.rotateRadians(radians);
}

void GraphicsContextMonel::scale(const FloatSize& size)
{
    m_ctm.scale(size);
}

void GraphicsContextMonel::concatCTM(const AffineTransform& transform)
{
    m_ctm.multiply(transform);
}

void GraphicsContextMonel::setCTM(const AffineTransform& transform)
{
    m_ctm = transform;
}

AffineTransform GraphicsContextMonel::getCTM(IncludeDeviceScale) const
{
    return m_ctm;
}

void GraphicsContextMonel::setLineCap(LineCap) { }
void GraphicsContextMonel::setLineDash(const DashArray&, float) { }
void GraphicsContextMonel::setLineJoin(LineJoin) { }
void GraphicsContextMonel::setMiterLimit(float) { }

void GraphicsContextMonel::resetClip()
{
    m_clipBounds = IntRect(IntPoint(), m_size);
}

void GraphicsContextMonel::clip(const FloatRect& rect)
{
    m_clipBounds.intersect(enclosingIntRect(m_ctm.mapRect(rect)));
}

void GraphicsContextMonel::clipOut(const FloatRect&) { }
void GraphicsContextMonel::clipOut(const Path&) { }

void GraphicsContextMonel::clipPath(const Path& path, WindRule)
{
    m_clipBounds.intersect(enclosingIntRect(m_ctm.mapRect(path.fastBoundingRect())));
}

IntRect GraphicsContextMonel::clipBounds() const
{
    return m_clipBounds;
}

void GraphicsContextMonel::clipToNativeImage(const NativeImage&, const FloatRect& rect)
{
    m_clipBounds.intersect(enclosingIntRect(m_ctm.mapRect(rect)));
}

void GraphicsContextMonel::beginTransparencyLayer(float opacity)
{
    GraphicsContext::beginTransparencyLayer(opacity);
    m_savedStates.append({ m_ctm, m_clipBounds });
}

void GraphicsContextMonel::beginTransparencyLayer(CompositeOperator op, BlendMode mode)
{
    GraphicsContext::beginTransparencyLayer(op, mode);
    m_savedStates.append({ m_ctm, m_clipBounds });
}

void GraphicsContextMonel::endTransparencyLayer()
{
    GraphicsContext::endTransparencyLayer();
    if (!m_savedStates.isEmpty()) {
        auto state = m_savedStates.takeLast();
        m_ctm = state.ctm;
        m_clipBounds = state.clipBounds;
    }
}

void GraphicsContextMonel::fillRect(const FloatRect&, RequiresClipToRect) { failDirectSoftwareRasterization("fillRect"); }
void GraphicsContextMonel::fillRect(const FloatRect&, const Color&) { failDirectSoftwareRasterization("fillRect(Color)"); }
void GraphicsContextMonel::fillRect(const FloatRect&, const Gradient&, const AffineTransform&, RequiresClipToRect) { failDirectSoftwareRasterization("fillRect(Gradient)"); }
void GraphicsContextMonel::fillRoundedRectImpl(const FloatRoundedRect&, const Color&) { failDirectSoftwareRasterization("fillRoundedRectImpl"); }
void GraphicsContextMonel::fillRectWithRoundedHole(const FloatRect&, const FloatRoundedRect&, const Color&) { failDirectSoftwareRasterization("fillRectWithRoundedHole"); }
void GraphicsContextMonel::fillPath(const Path&) { failDirectSoftwareRasterization("fillPath"); }
void GraphicsContextMonel::strokeRect(const FloatRect&, float) { failDirectSoftwareRasterization("strokeRect"); }
void GraphicsContextMonel::strokePath(const Path&) { failDirectSoftwareRasterization("strokePath"); }
void GraphicsContextMonel::clearRect(const FloatRect&) { failDirectSoftwareRasterization("clearRect"); }
void GraphicsContextMonel::drawNativeImage(const NativeImage&, const FloatRect&, const FloatRect&, RasterDrawingOptions) { failDirectSoftwareRasterization("drawNativeImage"); }
void GraphicsContextMonel::drawPattern(const NativeImage&, const FloatRect&, const FloatRect&, const AffineTransform&, const FloatPoint&, const FloatSize&, RasterDrawingOptions) { failDirectSoftwareRasterization("drawPattern"); }
void GraphicsContextMonel::drawRect(const FloatRect&, float) { failDirectSoftwareRasterization("drawRect"); }
void GraphicsContextMonel::drawLine(const FloatPoint&, const FloatPoint&) { failDirectSoftwareRasterization("drawLine"); }
void GraphicsContextMonel::drawLinesForText(const FloatPoint&, float, std::span<const FloatSegment>, bool, bool, StrokeStyle) { failDirectSoftwareRasterization("drawLinesForText"); }
void GraphicsContextMonel::drawDotsForDocumentMarker(const FloatRect&, DocumentMarkerLineStyle) { failDirectSoftwareRasterization("drawDotsForDocumentMarker"); }
void GraphicsContextMonel::drawEllipse(const FloatRect&) { failDirectSoftwareRasterization("drawEllipse"); }
void GraphicsContextMonel::drawFocusRing(const Path&, float, const Color&, float) { failDirectSoftwareRasterization("drawFocusRing(Path)"); }
void GraphicsContextMonel::drawFocusRing(const Vector<FloatRect>&, float, const Color&, float) { failDirectSoftwareRasterization("drawFocusRing(Rects)"); }

} // namespace WebCore

#endif // USE(CHERENKOV) && !USE(CG)
