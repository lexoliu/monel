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

#include "IpcProtocol.h"

#include <WebCore/DisplayListRecorder.h>
#include <WebCore/GraphicsContextState.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <wtf/CheckedPtr.h>

namespace Monel {

struct CachedFontEntry;
struct FontRegistrationCache;
struct ImageRegistrationCache;
class MonelRemoteCanvasSharing;

class MonelIpcGraphicsContext final : public WebCore::DisplayList::Recorder {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelIpcGraphicsContext);
    WTF_MAKE_NONCOPYABLE(MonelIpcGraphicsContext);
public:
    MonelIpcGraphicsContext(
        const WebCore::FloatRect& viewportRect,
        uint64_t pageId,
        uint64_t frameNumber,
        Ipc::IpcWriter& writer,
        FontRegistrationCache& fontCache,
        ImageRegistrationCache& imageCache,
        std::vector<uint8_t>& packedOpsOut);
    ~MonelIpcGraphicsContext() final;

    std::span<const uint8_t> finishPackedOps();
    std::optional<Ipc::LayerContentPicturePacked> finishLayerPicture(uint32_t width, uint32_t height);
    // Incremental commit for persistent Remote 2D Canvas contexts: unwinds open
    // wire scopes for balanced ops, returns packed bytes + opCount + reset flag,
    // and retains each scope's relative transform so subsequent draw
    // calls preserve the canvas's active CTM and save stack.
    struct CanvasCommit {
        std::vector<uint8_t> packedOps;
        uint32_t opCount { 0 };
        bool reset { false };
        bool referencesResources { false };
    };
    CanvasCommit takeCommittedOps();
    bool hasPendingOps() const { return m_opCount > 0 || m_pendingFullClear; }
    void setCanvasTarget(MonelRemoteCanvasSharing&);
    void setOutputRootTransform(const WebCore::AffineTransform& transform);
    uint32_t opCount() const { return m_opCount; }

    void save(WebCore::GraphicsContextState::Purpose = WebCore::GraphicsContextState::Purpose::SaveRestore) final;
    void saveTransform() final;
    bool restoreTransform() final;
    bool restore(WebCore::GraphicsContextState::Purpose = WebCore::GraphicsContextState::Purpose::SaveRestore) final;

    void translate(float x, float y) final;
    void rotate(float angleInRadians) final;
    using WebCore::GraphicsContext::scale;
    void scale(const WebCore::FloatSize&) final;
    void concatCTM(const WebCore::AffineTransform&) final;
    void setCTM(const WebCore::AffineTransform&) final;

    void setLineCap(WebCore::LineCap) final;
    void setLineDash(const WebCore::DashArray&, float dashOffset) final;
    void setLineJoin(WebCore::LineJoin) final;
    void setMiterLimit(float) final;

    void resetClip() final;
    void clip(const WebCore::FloatRect&) final;
    void clipRoundedRect(const WebCore::FloatRoundedRect&) final;
    void clipOut(const WebCore::FloatRect&) final;
    void clipOut(const WebCore::Path&) final;
    void clipOutRoundedRect(const WebCore::FloatRoundedRect&) final;
    void clipPath(const WebCore::Path&, WebCore::WindRule) final;
    void clipToNativeImage(const WebCore::NativeImage&, const WebCore::FloatRect&) final;

    void beginTransparencyLayer(float opacity) final;
    void beginTransparencyLayer(WebCore::CompositeOperator, WebCore::BlendMode) final;
    void endTransparencyLayer() final;

    void drawFilteredImageBuffer(WebCore::ImageBuffer*, const WebCore::FloatRect&, WebCore::Filter&, WebCore::FilterResults&) final;
    void drawImageBuffer(WebCore::ImageBuffer&, const WebCore::FloatRect& destRect, const WebCore::FloatRect& srcRect, WebCore::RasterDrawingOptions) final;
    void drawNativeImage(const WebCore::NativeImage&, const WebCore::FloatRect& destRect, const WebCore::FloatRect& srcRect, WebCore::RasterDrawingOptions) final;
    void drawSystemImage(WebCore::SystemImage&, const WebCore::FloatRect& destinationRect) final;

#if USE(CHERENKOV) && !USE(CG) && !USE(SKIA)
    RefPtr<WebCore::ImageBuffer> createImageBuffer(
        const WebCore::FloatSize&,
        float resolutionScale = 1,
        const WebCore::ColorSpace& = WebCore::ColorSpace::SRGB(),
        std::optional<WebCore::RenderingMode> = std::nullopt,
        std::optional<WebCore::RenderingMethod> = std::nullopt,
        WebCore::ImageBufferFormat = { WebCore::PixelFormat::BGRA8 }) const final;
    RefPtr<WebCore::ImageBuffer> createAlignedImageBuffer(
        const WebCore::FloatSize&,
        const WebCore::ColorSpace& = WebCore::ColorSpace::SRGB(),
        std::optional<WebCore::RenderingMethod> = std::nullopt) const final;
    RefPtr<WebCore::ImageBuffer> createAlignedImageBuffer(
        const WebCore::FloatRect&,
        const WebCore::ColorSpace& = WebCore::ColorSpace::SRGB(),
        std::optional<WebCore::RenderingMethod> = std::nullopt) const final;
#endif

    void drawRect(const WebCore::FloatRect&, float borderThickness) final;
    void drawLine(const WebCore::FloatPoint&, const WebCore::FloatPoint&) final;
    void drawLinesForText(const WebCore::FloatPoint&, float thickness, std::span<const WebCore::FloatSegment>, bool isPrinting, bool doubleLines, WebCore::StrokeStyle) final;
    void drawDotsForDocumentMarker(const WebCore::FloatRect&, WebCore::DocumentMarkerLineStyle) final;
    void drawEllipse(const WebCore::FloatRect&) final;
    void drawPath(const WebCore::Path&) final;
    void drawFocusRing(const WebCore::Path&, float outlineWidth, const WebCore::Color&, float zoomFactor) final;
    void drawFocusRing(const Vector<WebCore::FloatRect>&, float outlineWidth, const WebCore::Color&, float zoomFactor) final;

    void drawPattern(const WebCore::NativeImage&, const WebCore::FloatRect& destRect, const WebCore::FloatRect& tileRect, const WebCore::AffineTransform& patternTransform, const WebCore::FloatPoint& phase, const WebCore::FloatSize& spacing, WebCore::RasterDrawingOptions) final;
    void drawPattern(WebCore::ImageBuffer&, const WebCore::FloatRect& destRect, const WebCore::FloatRect& tileRect, const WebCore::AffineTransform& patternTransform, const WebCore::FloatPoint& phase, const WebCore::FloatSize& spacing, WebCore::RasterDrawingOptions) final;

    void fillEllipse(const WebCore::FloatRect&) final;
    void fillPath(const WebCore::Path&) final;
    using WebCore::GraphicsContext::fillRect;
    void fillRect(const WebCore::FloatRect&, RequiresClipToRect = RequiresClipToRect::Yes) final;
    void fillRect(const WebCore::FloatRect&, const WebCore::Color&) final;
    void fillRect(const WebCore::FloatRect&, const WebCore::Gradient&) final;
    void fillRect(const WebCore::FloatRect&, const WebCore::Gradient&, const WebCore::AffineTransform&, RequiresClipToRect = RequiresClipToRect::Yes) final;
    void fillRect(const WebCore::FloatRect&, const WebCore::Color&, WebCore::CompositeOperator, WebCore::BlendMode) final;
    void fillRoundedRect(const WebCore::FloatRoundedRect&, const WebCore::Color&, WebCore::BlendMode) final;
    void fillRectWithRoundedHole(const WebCore::FloatRect&, const WebCore::FloatRoundedRect& roundedHoleRect, const WebCore::Color&) final;

    void drawGlyphs(const WebCore::Font&, std::span<const WebCore::GlyphBufferGlyph>, std::span<const WebCore::GlyphBufferAdvance>, const WebCore::FloatPoint& localAnchor, WebCore::FontSmoothingMode) final;
    void drawGlyphsImmediate(const WebCore::FontBase&, std::span<const WebCore::GlyphBufferGlyph>, std::span<const WebCore::GlyphBufferAdvance>, const WebCore::FloatPoint& localAnchor, WebCore::FontSmoothingMode) final;
    void drawDisplayList(const WebCore::DisplayList::DisplayList&, WebCore::ControlFactory&) final;

#if ENABLE(VIDEO)
    void drawVideoFrame(const WebCore::VideoFrame&, const WebCore::FloatRect&, WebCore::ShouldDiscardAlpha, WebCore::RasterDrawingOptions) final;
#endif

    // Draws a pre-registered Process-1 image (such as a hardware-decoded video
    // frame uploaded directly into Cherenkov by Process 1) without copying
    // pixels over IPC.
    void drawExternalImage(uint64_t imageId, uint32_t width, uint32_t height, const WebCore::FloatRect& destRect);

    void strokeRect(const WebCore::FloatRect&, float lineWidth) final;
    void strokeEllipse(const WebCore::FloatRect&) final;
    void strokePath(const WebCore::Path&) final;
    void clearRect(const WebCore::FloatRect&) final;
    void drawControlPart(WebCore::ControlPart&, const WebCore::FloatRoundedRect& borderRect, float deviceScaleFactor, const WebCore::ControlStyle&) final;

    void applyDeviceScaleFactor(float) final;
    void beginPage(const WebCore::FloatRect&) final;
    void endPage() final;
    void setURLForRect(const WTF::URL&, const WebCore::FloatRect&) final;

private:
    struct DropShadowState {
        bool active { false };
        double offsetX { 0.0 };
        double offsetY { 0.0 };
        double blurRadius { 0.0 };
        Ipc::ColorF32 color { 0.0f, 0.0f, 0.0f, 1.0f, Ipc::ColorSpace::Srgb };
        float opacity { 1.0f };
    };

    struct EmittedState {
        Ipc::StrokeStyle strokeStyle;
        Ipc::ColorF32 fillColor { 0.0f, 0.0f, 0.0f, 1.0f, Ipc::ColorSpace::Srgb };
        Ipc::ColorF32 strokeColor { 0.0f, 0.0f, 0.0f, 1.0f, Ipc::ColorSpace::Srgb };
        float alpha { 1.0f };
        Ipc::CompositeOperator compositeOperator { Ipc::CompositeOperator::SourceOver };
        Ipc::BlendMode blendMode { Ipc::BlendMode::Normal };
        DropShadowState dropShadow;
    };

    struct TrackedState {
        Ipc::StrokeStyle strokeStyle;
        Ipc::ColorF32 fillColor { 0.0f, 0.0f, 0.0f, 1.0f, Ipc::ColorSpace::Srgb };
        Ipc::ColorF32 strokeColor { 0.0f, 0.0f, 0.0f, 1.0f, Ipc::ColorSpace::Srgb };
        float alpha { 1.0f };
        Ipc::CompositeOperator compositeOperator { Ipc::CompositeOperator::SourceOver };
        Ipc::BlendMode blendMode { Ipc::BlendMode::Normal };
        WebCore::WindRule fillRule { WebCore::WindRule::NonZero };
        WebCore::TextDrawingModeFlags textDrawingMode { WebCore::TextDrawingMode::Fill };
        WebCore::InterpolationQuality imageInterpolationQuality { WebCore::InterpolationQuality::Default };
        RefPtr<const WebCore::Gradient> fillGradient;
        WebCore::AffineTransform fillGradientTransform;
        DropShadowState dropShadow;
        bool hasClip { false };
    };

    enum class EmittedScope : uint8_t {
        Save,
        TransparencyLayer,
    };

    struct PendingScope {
        bool emitted { false };
        bool isTransparencyLayer { false };
        WebCore::AffineTransform pendingTransform;
        WebCore::AffineTransform emittedTransform { };
    };

    static constexpr uint8_t kStateNeedFill = 1u << 0;
    static constexpr uint8_t kStateNeedStroke = 1u << 1;
    static constexpr uint8_t kStateNeedCommon = 1u << 2;

    bool canEmitNormalOp() const;
    bool canEmitScopedPushOp() const;
    bool intersectsViewport(const WebCore::FloatRect& localRect) const;
    void appendPendingTransform(const WebCore::AffineTransform& transform);
    bool flushPendingScopesAndTransforms();
    bool syncStateForDraw(uint8_t stateMask);
    bool pushInternalSave();
    void popInternalSave();

    void appendStateChangeItemIfNecessary() final;
    void resetScopeEmission();
    bool emitSaveRaw();
    void emitRestoreRaw();
    bool emitConcatTransformRaw(const Ipc::Transform2d& t);
    void emitClipRect(const Ipc::RectF64& rect);
    void emitClipRoundedRect(const Ipc::RectF64& rect, const Ipc::CornerRadii& radii);
    void emitClipPath(std::span<const Ipc::PathElement> elements, Ipc::FillRule fillRule);
    bool emitSetFillColorRaw(const Ipc::ColorF32& color);
    bool emitSetStrokeColorRaw(const Ipc::ColorF32& color);
    bool emitStrokeStyleRaw(const Ipc::StrokeStyle& style);
    bool emitSetAlphaRaw(float alpha);
    bool emitSetCompositeModeRaw(Ipc::CompositeOperator op, Ipc::BlendMode mode);
    bool emitSetDropShadowRaw(double offsetX, double offsetY, double blurRadius, const Ipc::ColorF32& color, float opacity);
    bool emitClearDropShadowRaw();
    bool emitBeginTransparencyLayerRaw(float opacity, Ipc::CompositeOperator op, Ipc::BlendMode mode, std::optional<float> blurSigma);
    void emitEndTransparencyLayerRaw();
    void emitFillRect(const Ipc::RectF64& rect);
    void emitFillRoundedRect(const Ipc::RectF64& rect, const Ipc::CornerRadii& radii);
    void emitFillPath(std::span<const Ipc::PathElement> elements, Ipc::FillRule fillRule);
    void emitStrokePath(std::span<const Ipc::PathElement> elements);
    void emitDrawImage(uint64_t imageId, const Ipc::RectF64& srcRect, const Ipc::RectF64& dstRect, Ipc::ImageSampling sampling, float opacity);
    void emitFillLinearGradient(const Ipc::RectF64& rect, double sx, double sy, double ex, double ey, Ipc::GradientSpread spread, std::span<const Ipc::GradientStop> stops);
    void emitFillRadialGradient(const Ipc::RectF64& rect, double sx, double sy, float sr, double ex, double ey, float er, float aspectRatio, Ipc::GradientSpread spread, std::span<const Ipc::GradientStop> stops);

    void emitGradientFill(const WebCore::FloatRect& rect, const WebCore::Gradient& gradient, const WebCore::AffineTransform& gradientSpaceTransform);
    bool ensureFontRegistered(const WebCore::FontBase& font, const CachedFontEntry*& outEntry);
    bool ensureImageRegistered(const WebCore::NativeImage& image, uint64_t& outImageId, WebCore::IntSize& outSize);

    WebCore::FloatRect m_viewportRect;
    uint64_t m_pageId { 0 };
    uint64_t m_frameNumber { 0 };
    Ipc::IpcWriter& m_writer;
    FontRegistrationCache& m_fontCache;
    ImageRegistrationCache& m_imageCache;
    std::vector<uint8_t>& m_packedOps;
    const size_t m_pictureStart;
    uint32_t m_opCount { 0 };
    bool m_referencesResources { false };
    std::vector<Ipc::PathElement> m_pathScratch;
    std::vector<Ipc::GradientStop> m_stopScratch;
    TrackedState m_tracked;
    std::vector<TrackedState> m_trackedStack;
    std::vector<TrackedState> m_layerTrackedStack;
    EmittedState m_emitted;
    std::vector<EmittedState> m_emittedStack;
    std::vector<PendingScope> m_scopes;
    size_t m_flushedScopePrefix { 1 };
    std::vector<bool> m_layerEmittedStack;
    std::vector<EmittedScope> m_emittedScopes;
    uint32_t m_layerDepth { 0 };
    uint32_t m_emittedSaveDepth { 0 };
    uint32_t m_emittedLayerDepth { 0 };
    CheckedPtr<MonelRemoteCanvasSharing> m_canvasTarget;
    bool m_pendingFullClear { false };
    WebCore::AffineTransform m_outputRootTransform;
};

} // namespace Monel
