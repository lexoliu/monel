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
#include "DisplayListCherenkov.h"

#if USE(CHERENKOV)

#include "CSSFilterRenderer.h"
#include "ColorMatrix.h"
#include "FEBlend.h"
#include "FEColorMatrix.h"
#include "FEComponentTransfer.h"
#include "FEComposite.h"
#include "FEConvolveMatrix.h"
#include "FEDiffuseLighting.h"
#include "FEDisplacementMap.h"
#include "FEDropShadow.h"
#include "FEFlood.h"
#include "FEGaussianBlur.h"
#include "FEImage.h"
#include "FEMerge.h"
#include "FEMorphology.h"
#include "FEOffset.h"
#include "FESpecularLighting.h"
#include "FETurbulence.h"
#include "Font.h"
#include "FontCascade.h"
#include "GlyphBufferMembers.h"
#include "ImageBuffer.h"
#include "Logging.h"
#include "SVGFilterRenderer.h"
#include "SampledGradientBuilder.h"
#include "SourceAlpha.h"
#include <limits>

namespace WebCore {
namespace DisplayList {

CherenkovGradient makeCherenkovGradient(const Gradient& gradient)
{
    auto sampledStops = sampleGradientStops<ExtendedSRGBA<float>>(gradient.colorInterpolationMethod(), gradient.stops().sorted().stops());
    RELEASE_ASSERT(sampledStops.colorComponents.size() == sampledStops.locations.size() * 4);

    Vector<CherenkovGradientStop> stops;
    stops.reserveInitialCapacity(sampledStops.locations.size());
    for (size_t index = 0; index < sampledStops.locations.size(); ++index) {
        size_t componentIndex = index * 4;
        stops.append({
            sampledStops.locations[index],
            sampledStops.colorComponents[componentIndex],
            sampledStops.colorComponents[componentIndex + 1],
            sampledStops.colorComponents[componentIndex + 2],
            sampledStops.colorComponents[componentIndex + 3]
        });
    }
    return {
        gradient.data(),
        gradient.spreadMethod(),
        gradient.colorInterpolationMethod().alphaPremultiplication,
        WTF::move(stops)
    };
}

struct CherenkovFilterValueGeometry {
    FloatRect primitiveSubregion;
    FloatRect imageRect;
};

static uint32_t appendCherenkovImageFilterEffect(CherenkovImageFilterGraph& graph, Vector<CherenkovFilterValueGeometry>& valueGeometries, Filter& filter, FilterEffect& effect, Vector<uint32_t>&& inputs, const std::optional<FilterEffectGeometry>& effectGeometry = std::nullopt)
{
    Vector<FloatRect> inputPrimitiveSubregions;
    Vector<FloatRect> inputImageRects;
    for (auto input : inputs) {
        RELEASE_ASSERT(input < valueGeometries.size());
        inputPrimitiveSubregions.append(valueGeometries[input].primitiveSubregion);
        inputImageRects.append(valueGeometries[input].imageRect);
    }
    auto geometry = effect.resolveGeometry(filter, inputPrimitiveSubregions.span(), inputImageRects.span(), effectGeometry);
    auto append = [&](CherenkovImageFilterStage&& operation, Vector<uint32_t>&& operationInputs) -> uint32_t {
        graph.nodes.append({ WTF::move(operation), WTF::move(operationInputs), geometry.imageRect });
        RELEASE_ASSERT(graph.nodes.size() <= std::numeric_limits<uint32_t>::max());
        valueGeometries.append({ geometry.primitiveSubregion, geometry.imageRect });
        return graph.nodes.size();
    };
    RELEASE_ASSERT(inputs.size() == effect.numberOfImageInputs());

    switch (effect.filterType()) {
    case FilterFunction::Type::SourceGraphic:
        return inputs[0];
    case FilterFunction::Type::SourceAlpha:
        return append(CherenkovSourceAlphaFilter { }, WTF::move(inputs));
    case FilterFunction::Type::FEGaussianBlur: {
        auto& blur = downcast<FEGaussianBlur>(effect);
        auto standardDeviation = filter.resolvedSize(blur.effectiveStdDeviation(filter.renderingOptions()));
        if (standardDeviation.isZero())
            return inputs[0];
        RELEASE_ASSERT_WITH_MESSAGE(standardDeviation.width() >= 0 && standardDeviation.height() >= 0, "Monel Cherenkov received a negative Gaussian standard deviation");
        uint8_t edgeMode;
        switch (blur.edgeMode()) {
        case EdgeModeType::None:
            edgeMode = 0;
            break;
        case EdgeModeType::Duplicate:
            edgeMode = 1;
            break;
        case EdgeModeType::Wrap:
            edgeMode = 2;
            break;
        case EdgeModeType::Unknown:
            RELEASE_ASSERT_WITH_MESSAGE(false, "Monel Cherenkov received an unknown Gaussian edge mode");
        }
        return append(CherenkovGaussianFilter {
            standardDeviation.width(),
            standardDeviation.height(),
            edgeMode
        }, WTF::move(inputs));
    }
    case FilterFunction::Type::FEDropShadow: {
        auto& shadow = downcast<FEDropShadow>(effect);
        auto standardDeviation = filter.resolvedSize({ shadow.stdDeviationX(), shadow.stdDeviationY() });
        auto offset = filter.resolvedSize({ shadow.dx(), shadow.dy() });
        RELEASE_ASSERT_WITH_MESSAGE(standardDeviation.width() >= 0 && standardDeviation.height() >= 0, "Monel Cherenkov received a negative drop-shadow standard deviation");
        return append(CherenkovDropShadowFilter {
            standardDeviation.width(),
            standardDeviation.height(),
            offset.width(),
            offset.height(),
            shadow.shadowColor(),
            shadow.shadowOpacity()
        }, WTF::move(inputs));
    }
    case FilterFunction::Type::FEColorMatrix: {
        auto& colorMatrix = downcast<FEColorMatrix>(effect);
        std::array<float, 20> values;
        switch (colorMatrix.type()) {
        case ColorMatrixType::FECOLORMATRIX_TYPE_MATRIX:
            RELEASE_ASSERT_WITH_MESSAGE(colorMatrix.values().size() == values.size(), "Monel Cherenkov received an invalid color matrix");
            std::copy_n(colorMatrix.values().begin(), values.size(), values.begin());
            break;
        case ColorMatrixType::FECOLORMATRIX_TYPE_SATURATE:
            RELEASE_ASSERT_WITH_MESSAGE(colorMatrix.values().size() == 1, "Monel Cherenkov received an invalid saturate matrix");
            values = ColorMatrix<5, 4>(saturationColorMatrix(colorMatrix.values()[0])).data();
            break;
        case ColorMatrixType::FECOLORMATRIX_TYPE_HUEROTATE:
            RELEASE_ASSERT_WITH_MESSAGE(colorMatrix.values().size() == 1, "Monel Cherenkov received an invalid hue-rotate matrix");
            values = ColorMatrix<5, 4>(hueRotateColorMatrix(colorMatrix.values()[0])).data();
            break;
        case ColorMatrixType::FECOLORMATRIX_TYPE_LUMINANCETOALPHA:
            values = luminanceToAlphaColorMatrix().data();
            break;
        case ColorMatrixType::FECOLORMATRIX_TYPE_UNKNOWN:
            RELEASE_ASSERT_WITH_MESSAGE(false, "Monel Cherenkov received an unknown color-matrix type");
        }
        return append(CherenkovColorMatrixFilter { values }, WTF::move(inputs));
    }
    case FilterFunction::Type::FEComponentTransfer: {
        auto& componentTransfer = downcast<FEComponentTransfer>(effect);
        CherenkovComponentTransferFilter transfer;
        auto copyTable = [&](const ComponentTransferFunction& function, size_t offset) {
            auto table = FEComponentTransfer::computeLookupTable(function);
            std::copy(table.begin(), table.end(), transfer.values.begin() + offset);
        };
        copyTable(componentTransfer.redFunction(), 0);
        copyTable(componentTransfer.greenFunction(), 256);
        copyTable(componentTransfer.blueFunction(), 512);
        copyTable(componentTransfer.alphaFunction(), 768);
        return append(WTF::move(transfer), WTF::move(inputs));
    }
    case FilterFunction::Type::FEBlend: {
        auto& blend = downcast<FEBlend>(effect);
        return append(CherenkovBlendFilter { static_cast<uint8_t>(blend.blendMode()) }, WTF::move(inputs));
    }
    case FilterFunction::Type::FEComposite: {
        auto& composite = downcast<FEComposite>(effect);
        RELEASE_ASSERT(composite.operation() != CompositeOperationType::FECOMPOSITE_OPERATOR_UNKNOWN);
        return append(CherenkovCompositeFilter {
            static_cast<uint8_t>(composite.operation()),
            { composite.k1(), composite.k2(), composite.k3(), composite.k4() }
        }, WTF::move(inputs));
    }
    case FilterFunction::Type::FEFlood: {
        auto& flood = downcast<FEFlood>(effect);
        return append(CherenkovFloodFilter { flood.floodColor(), flood.floodOpacity() }, WTF::move(inputs));
    }
    case FilterFunction::Type::FEOffset: {
        auto& offset = downcast<FEOffset>(effect);
        auto resolvedOffset = filter.resolvedSize({ offset.dx(), offset.dy() });
        return append(CherenkovOffsetFilter { resolvedOffset.width(), resolvedOffset.height() }, WTF::move(inputs));
    }
    case FilterFunction::Type::FEMerge: {
        if (inputs.isEmpty())
            return append(CherenkovFloodFilter { Color::transparentBlack, 0 }, { });
        auto output = inputs[0];
        for (size_t index = 1; index < inputs.size(); ++index)
            output = append(CherenkovCompositeFilter { static_cast<uint8_t>(CompositeOperationType::FECOMPOSITE_OPERATOR_OVER), { } }, { inputs[index], output });
        return output;
    }
    case FilterFunction::Type::FEMorphology: {
        auto& morphology = downcast<FEMorphology>(effect);
        RELEASE_ASSERT(morphology.morphologyOperator() != MorphologyOperatorType::Unknown);
        auto radius = filter.resolvedSize({ morphology.radiusX(), morphology.radiusY() });
        if (radius.isZero())
            return inputs[0];
        return append(CherenkovMorphologyFilter {
            static_cast<uint8_t>(morphology.morphologyOperator()),
            radius.width(),
            radius.height()
        }, WTF::move(inputs));
    }
    case FilterFunction::Type::FEDisplacementMap: {
        auto& displacement = downcast<FEDisplacementMap>(effect);
        if (displacement.in2IsTainted())
            return inputs[0];
        RELEASE_ASSERT(displacement.xChannelSelector() != ChannelSelectorType::CHANNEL_UNKNOWN);
        RELEASE_ASSERT(displacement.yChannelSelector() != ChannelSelectorType::CHANNEL_UNKNOWN);
        auto scale = filter.resolvedSize({ displacement.scale(), displacement.scale() });
        return append(CherenkovDisplacementMapFilter {
            static_cast<uint8_t>(displacement.xChannelSelector()),
            static_cast<uint8_t>(displacement.yChannelSelector()),
            scale.width(),
            scale.height()
        }, WTF::move(inputs));
    }
    case FilterFunction::Type::FEConvolveMatrix: {
        auto& convolution = downcast<FEConvolveMatrix>(effect);
        RELEASE_ASSERT(convolution.kernelSize().width() > 0 && convolution.kernelSize().height() > 0);
        RELEASE_ASSERT(convolution.targetOffset().x() >= 0 && convolution.targetOffset().y() >= 0);
        RELEASE_ASSERT(convolution.divisor());
        RELEASE_ASSERT(convolution.edgeMode() != EdgeModeType::Unknown);
        auto unitLength = filter.resolvedSize({ convolution.kernelUnitLength().x(), convolution.kernelUnitLength().y() });
        if (unitLength.isZero())
            unitLength = { 1, 1 };
        return append(CherenkovConvolveMatrixFilter {
            static_cast<uint32_t>(convolution.kernelSize().width()),
            static_cast<uint32_t>(convolution.kernelSize().height()),
            convolution.divisor(),
            convolution.bias(),
            static_cast<uint32_t>(convolution.targetOffset().x()),
            static_cast<uint32_t>(convolution.targetOffset().y()),
            static_cast<uint8_t>(convolution.edgeMode()),
            unitLength.width(),
            unitLength.height(),
            convolution.preserveAlpha(),
            convolution.kernel()
        }, WTF::move(inputs));
    }
    case FilterFunction::Type::FETile: {
        RELEASE_ASSERT(inputPrimitiveSubregions.size() == 1);
        auto tileRect = filter.maxEffectRect(inputPrimitiveSubregions[0]);
        RELEASE_ASSERT(!tileRect.isEmpty());
        return append(CherenkovTileFilter { tileRect }, WTF::move(inputs));
    }
    case FilterFunction::Type::FETurbulence: {
        auto& turbulence = downcast<FETurbulence>(effect);
        RELEASE_ASSERT(turbulence.type() != TurbulenceType::Unknown);
        RELEASE_ASSERT(turbulence.baseFrequencyX() >= 0 && turbulence.baseFrequencyY() >= 0);
        auto tileSize = geometry.primitiveSubregion.size();
        RELEASE_ASSERT(!tileSize.isEmpty());
        RELEASE_ASSERT(filter.filterScale().width() > 0 && filter.filterScale().height() > 0);
        return append(CherenkovTurbulenceFilter {
            static_cast<uint8_t>(turbulence.type()),
            turbulence.baseFrequencyX(),
            turbulence.baseFrequencyY(),
            static_cast<uint32_t>(std::max(turbulence.numOctaves(), 0)),
            turbulence.seed(),
            turbulence.stitchTiles(),
            tileSize,
            filter.filterScale()
        }, WTF::move(inputs));
    }
    case FilterFunction::Type::FEDiffuseLighting:
    case FilterFunction::Type::FESpecularLighting: {
        auto& lighting = static_cast<FELighting&>(effect);
        auto specular = effect.filterType() == FilterFunction::Type::FESpecularLighting;
        auto constant = specular ? lighting.specularConstant() : lighting.diffuseConstant();
        RELEASE_ASSERT(lighting.lightSource().type() <= LightType::LS_SPOT);
        FloatPoint3D lightPosition;
        FloatPoint3D lightDirection;
        float lightSpecularExponent = 1;
        float limitingConeAngle = 0;
        switch (lighting.lightSource().type()) {
        case LightType::LS_DISTANT: {
            auto& source = downcast<DistantLightSource>(lighting.lightSource());
            lightPosition = { source.azimuth(), source.elevation(), 0 };
            break;
        }
        case LightType::LS_POINT: {
            auto& source = downcast<PointLightSource>(lighting.lightSource());
            auto position = filter.resolvedPoint3D(source.position());
            auto absolutePosition = filter.scaledByFilterScale(position.xy());
            lightPosition = { absolutePosition.x(), absolutePosition.y(), position.z() * filter.filterScale().width() };
            break;
        }
        case LightType::LS_SPOT: {
            auto& source = downcast<SpotLightSource>(lighting.lightSource());
            auto position = filter.resolvedPoint3D(source.position());
            auto pointsAt = filter.resolvedPoint3D(source.direction());
            auto absolutePosition = filter.scaledByFilterScale(position.xy());
            lightPosition = { absolutePosition.x(), absolutePosition.y(), position.z() * filter.filterScale().width() };
            lightDirection = pointsAt - position;
            lightDirection.normalize();
            lightSpecularExponent = source.specularExponent();
            limitingConeAngle = source.limitingConeAngle();
            break;
        }
        }
        return append(CherenkovLightingFilter {
            specular,
            static_cast<uint8_t>(lighting.lightSource().type()),
            lighting.lightingColor(),
            lighting.surfaceScale(),
            constant,
            lighting.specularExponent(),
            lightPosition,
            lightDirection,
            lightSpecularExponent,
            limitingConeAngle
        }, WTF::move(inputs));
    }
    case FilterFunction::Type::FEImage: {
        auto& image = downcast<FEImage>(effect);
        if (image.sourceImage().nativeImageIfExists()) {
            auto destinationRect = geometry.primitiveSubregion;
            auto sourceRect = image.sourceImageRect();
            image.preserveAspectRatio().transformRect(destinationRect, sourceRect);
            RELEASE_ASSERT(!destinationRect.isEmpty() && !sourceRect.isEmpty());
            return append(CherenkovImageFilter { image.sourceImage(), destinationRect, sourceRect }, WTF::move(inputs));
        }
        if (auto* imageBuffer = image.sourceImage().imageBufferIfExists()) {
            auto destinationRect = image.sourceImageRect();
            destinationRect.moveBy(geometry.primitiveSubregion.location());
            auto sourceRect = FloatRect { { }, imageBuffer->logicalSize() };
            RELEASE_ASSERT(!destinationRect.isEmpty() && !sourceRect.isEmpty());
            return append(CherenkovImageFilter { image.sourceImage(), destinationRect, sourceRect }, WTF::move(inputs));
        }
        RELEASE_ASSERT_WITH_MESSAGE(false, "Monel Cherenkov FEImage has no resolved image resource");
    }
    case FilterFunction::Type::CSSFilterRenderer:
    case FilterFunction::Type::SVGFilterRenderer:
        RELEASE_ASSERT_WITH_MESSAGE(false, "Monel Cherenkov filter effect '%s' is recognized but not implemented", effect.filterName().string().utf8().data());
    }
}

static uint32_t appendCherenkovSVGFilterRenderer(CherenkovImageFilterGraph& graph, Vector<CherenkovFilterValueGeometry>& valueGeometries, SVGFilterRenderer& filter, uint32_t source)
{
    RELEASE_ASSERT(source < valueGeometries.size());
    RELEASE_ASSERT(SVGFilterRenderer::isValidSVGFilterExpression(filter.expression(), filter.effects()));
    Vector<uint32_t> stack;
    for (const auto& term : filter.expression()) {
        Ref effect = filter.effects()[term.index];
        if (effect->filterType() == FilterFunction::Type::SourceGraphic)
            stack.append(source);
        auto inputCount = effect->numberOfImageInputs();
        RELEASE_ASSERT(stack.size() >= inputCount);
        Vector<uint32_t> inputs(inputCount, [&](size_t) {
            return stack.takeLast();
        });
        stack.append(appendCherenkovImageFilterEffect(graph, valueGeometries, filter, effect, WTF::move(inputs), term.geometry));
    }
    RELEASE_ASSERT(stack.size() == 1);
    return stack.takeLast();
}

static CherenkovImageFilterGraph makeCherenkovImageFilterGraph(Filter& filter, const FloatRect& sourceImageRect)
{
    CherenkovImageFilterGraph graph;
    Vector<CherenkovFilterValueGeometry> valueGeometries { { filter.filterRegion(), sourceImageRect } };
    if (RefPtr cssFilter = dynamicDowncast<CSSFilterRenderer>(filter)) {
        for (const auto& function : cssFilter->functions()) {
            if (RefPtr svgFilter = dynamicDowncast<SVGFilterRenderer>(function)) {
                graph.output = appendCherenkovSVGFilterRenderer(graph, valueGeometries, *svgFilter, graph.output);
                continue;
            }
            RELEASE_ASSERT(function->isFilterEffect());
            graph.output = appendCherenkovImageFilterEffect(graph, valueGeometries, filter, downcast<FilterEffect>(function.get()), { graph.output });
        }
        return graph;
    }

    RefPtr svgFilter = dynamicDowncast<SVGFilterRenderer>(filter);
    RELEASE_ASSERT_WITH_MESSAGE(svgFilter, "Monel Cherenkov received an unknown filter renderer");
    graph.output = appendCherenkovSVGFilterRenderer(graph, valueGeometries, *svgFilter, 0);
    return graph;
}

class CherenkovItemVisitor {
public:
    explicit CherenkovItemVisitor(CherenkovDisplayListSink& sink)
        : m_sink(sink)
    {
    }

    void operator()(const Save&) const { m_sink.save(); }
    void operator()(const Restore&) const { m_sink.restore(); }
    void operator()(const Translate& item) const { m_sink.translate(item.x(), item.y()); }
    void operator()(const Rotate& item) const { m_sink.rotate(item.angle()); }
    void operator()(const Scale& item) const { m_sink.scale(item.amount()); }
    void operator()(const SetCTM& item) const { m_sink.setCTM(item.transform()); }
    void operator()(const ConcatenateCTM& item) const { m_sink.concatenateCTM(item.transform()); }
    void operator()(const SetState& item) const { m_sink.setState(item.state()); }
    void operator()(const SetInlineFillColor& item) const { m_sink.setInlineFillColor(item.color()); }
    void operator()(const SetInlineStroke& item) const { m_sink.setInlineStroke(item.color(), item.thickness()); }
    void operator()(const SetLineCap& item) const { m_sink.setLineCap(item.lineCap()); }
    void operator()(const SetLineDash& item) const { m_sink.setLineDash(item.dashArray(), item.dashOffset()); }
    void operator()(const SetLineJoin& item) const { m_sink.setLineJoin(item.lineJoin()); }
    void operator()(const SetMiterLimit& item) const { m_sink.setMiterLimit(item.miterLimit()); }
    void operator()(const Clip& item) const { m_sink.clip(item.rect()); }
    void operator()(const ClipRoundedRect& item) const { m_sink.clipRoundedRect(item.rect()); }
    void operator()(const ClipOut& item) const { m_sink.clipOut(item.rect()); }
    void operator()(const ClipOutRoundedRect& item) const { m_sink.clipOutRoundedRect(item.rect()); }
    void operator()(const ClipOutToPath& item) const { m_sink.clipOutToPath(item.path()); }
    void operator()(const ClipPath& item) const { m_sink.clipPath(item.path(), item.windRule()); }
    void operator()(const ClipToImageBuffer& item) const { m_sink.clipToImageBuffer(item.imageBuffer(), item.destinationRect()); }
    void operator()(const ResetClip&) const { m_sink.resetClip(); }
    void operator()(const BeginTransparencyLayer& item) const { m_sink.beginTransparencyLayer(item.opacity()); }
    void operator()(const BeginTransparencyLayerWithCompositeMode& item) const { m_sink.beginTransparencyLayerWithCompositeMode(item.compositeMode()); }
    void operator()(const EndTransparencyLayer&) const { m_sink.endTransparencyLayer(); }
    void operator()(const DrawRect& item) const { m_sink.drawRect(item.rect(), item.borderThickness()); }
    void operator()(const DrawLine& item) const { m_sink.drawLine(item.point1(), item.point2()); }
    void operator()(const DrawLinesForText& item) const { m_sink.drawLinesForText(item.point(), item.thickness(), item.lineSegments().span(), item.isPrinting(), item.doubleLines(), item.style()); }
    void operator()(const DrawDotsForDocumentMarker& item) const { m_sink.drawDotsForDocumentMarker(item.rect(), item.style()); }
    void operator()(const DrawEllipse& item) const { m_sink.drawEllipse(item.rect()); }
    void operator()(const DrawPath& item) const { m_sink.drawPath(item.path()); }
    void operator()(const DrawFocusRingPath& item) const { m_sink.drawFocusRingPath(item.path(), item.outlineWidth(), item.color()); }
    void operator()(const DrawFocusRingRects& item) const { m_sink.drawFocusRingRects(item.rects(), item.outlineWidth(), item.color()); }
    void operator()(const DrawGlyphs& item) const
    {
        m_sink.drawGlyphs(item.font(), item.glyphs().span(), item.advances().span(), item.localAnchor(), item.fontSmoothingMode());
    }
    void operator()(const DrawFilteredImageBuffer& item) const { m_sink.drawFilteredImageBuffer(item.sourceImage(), item.sourceImageRect(), makeCherenkovImageFilterGraph(item.filter(), item.sourceImageRect())); }
    void operator()(const DrawImageBuffer& item) const { m_sink.drawImageBuffer(item.imageBuffer(), item.destinationRect(), item.source(), item.options()); }
    void operator()(const DrawNativeImage& item) const { m_sink.drawNativeImage(item.nativeImage(), item.destinationRect(), item.source(), item.options()); }
    void operator()(const DrawSystemImage& item) const { m_sink.drawSystemImage(item.systemImage(), item.destinationRect()); }
    void operator()(const DrawPatternImageBuffer& item) const { m_sink.drawPatternImageBuffer(item.imageBuffer(), item.destRect(), item.tileRect(), item.patternTransform(), item.phase(), item.spacing(), item.options()); }
    void operator()(const DrawPatternNativeImage& item) const { m_sink.drawPatternNativeImage(item.nativeImage(), item.destRect(), item.tileRect(), item.patternTransform(), item.phase(), item.spacing(), item.options()); }
    void operator()(const FillRect& item) const { m_sink.fillRect(item.rect(), item.requiresClipToRect()); }
    void operator()(const FillRectWithColor& item) const { m_sink.fillRectWithColor(item.rect(), item.color()); }
    void operator()(const FillCompositedRect& item) const { m_sink.fillCompositedRect(item.rect(), item.color(), item.compositeOperator(), item.blendMode()); }
    void operator()(const FillRectWithGradient& item) const { m_sink.fillGradient(item.rect(), makeCherenkovGradient(item.gradient()), { }); }
    void operator()(const FillRectWithGradientAndSpaceTransform& item) const { m_sink.fillGradient(item.rect(), makeCherenkovGradient(item.gradient()), item.gradientSpaceTransform()); }
    void operator()(const FillRoundedRect& item) const { m_sink.fillRoundedRect(item.roundedRect(), item.color(), item.blendMode()); }
    void operator()(const FillRectWithRoundedHole& item) const { m_sink.fillRectWithRoundedHole(item.rect(), item.roundedHoleRect(), item.color()); }
    void operator()(const FillPath& item) const { m_sink.fillPath(item.path()); }
    void operator()(const FillEllipse& item) const { m_sink.fillEllipse(item.rect()); }
    void operator()(const StrokeRect& item) const { m_sink.strokeRect(item.rect(), item.lineWidth()); }
    void operator()(const StrokePath& item) const { m_sink.strokePath(item.path()); }
    void operator()(const StrokeEllipse& item) const { m_sink.strokeEllipse(item.rect()); }
    void operator()(const ClearRect& item) const { m_sink.clearRect(item.rect()); }
    void operator()(const ApplyDeviceScaleFactor& item) const { m_sink.applyDeviceScaleFactor(item.scaleFactor()); }
    void operator()(const BeginPage& item) const { m_sink.beginPage(item.pageRect()); }
    void operator()(const EndPage&) const { m_sink.endPage(); }
    void operator()(const SetURLForRect& item) const { m_sink.setURLForRect(item.link(), item.destRect()); }
    void operator()(const DrawDisplayList& item) const { replayDisplayListToCherenkov(item.displayList(), m_sink); }
    void operator()(const DrawControlPart& item) const { m_sink.drawControlPart(item.part(), item.borderRect(), item.style()); }
    void operator()(const DrawPlaceholder& item) const { m_sink.drawPlaceholder(item); }
#if USE(CG)
    void operator()(const ApplyFillPattern&) const { m_sink.applyFillPattern(); }
    void operator()(const ApplyStrokePattern&) const { m_sink.applyStrokePattern(); }
#endif
#if USE(SKIA)
    void operator()(const DrawTextBlob&) const { }
#endif

private:
    CherenkovDisplayListSink& m_sink;
};

void replayDisplayListToCherenkov(const DisplayList& displayList, CherenkovDisplayListSink& sink)
{
    LOG_WITH_STREAM(DisplayLists, stream << "Replaying through Cherenkov:\n" << displayList.asText({ AsTextFlag::IncludePlatformOperations, AsTextFlag::IncludeResourceIdentifiers }));
    CherenkovItemVisitor visitor { sink };
    for (const auto& item : displayList.items())
        WTF::switchOn(item, visitor);
}

#if HAVE(IOSURFACE)
IOSurface* cherenkovImageBufferSurface(ImageBuffer& imageBuffer)
{
    return imageBuffer.surface();
}
#endif

} // namespace DisplayList
} // namespace WebCore

#endif // USE(CHERENKOV)
