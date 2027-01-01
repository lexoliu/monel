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

#include "MsgPack.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace Monel::Ipc {

inline constexpr uint32_t kProtocolVersion = 5u;
inline constexpr uint32_t kMaxMessageBytes = MsgPack::kMaxMessageBytes;
inline constexpr uint32_t kMaxUrlBytes = 256u * 1024u;
inline constexpr uint32_t kMaxHeaders = 1024u;
inline constexpr uint32_t kMaxHeaderNameBytes = 1024u;
inline constexpr uint32_t kMaxHeaderValueBytes = 64u * 1024u;
inline constexpr uint32_t kMaxTitleBytes = 4u * 1024u;
// Square favicon edge in pixels: 16 points rendered at 2x.
// FaviconChanged carries exactly kFaviconSide * kFaviconSide * 4 RGBA8 bytes.
inline constexpr uint32_t kFaviconSide = 32u;
inline constexpr uint32_t kMaxErrorBytes = 16u * 1024u;
inline constexpr uint32_t kMaxMethodBytes = 64u;
inline constexpr uint32_t kMaxSuggestedFilenameBytes = 1024u;
inline constexpr uint32_t kMaxMimeTypeBytes = 512u;
inline constexpr uint32_t kMaxWsUrlBytes = 64u * 1024u;
// MAX_RTC_DATA_CHANNEL_MESSAGE_BYTES in ipc/src/phase2.rs.
inline constexpr uint32_t kMaxRtcDataChannelMessageBytes = 256u * 1024u;
inline constexpr uint32_t kMaxDrawOpsPerFrame = 250000u;
inline constexpr uint32_t kMaxStateStackDepth = 1024u;
inline constexpr uint32_t kMaxViewportDim = 16384u;
inline constexpr uint64_t kCanvas2DImageIdBase = 0x2000000000000000ULL;
inline constexpr uint32_t kMaxCanvas2DDim = 8192u;
inline constexpr uint64_t kMaxCanvas2DBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kMaxCanvasesPerPage = 2048u;
inline constexpr uint32_t kMaxLayersPerPage = 4096u;
inline constexpr uint32_t kMaxLayerMutationsPerCommit = 2048u;
inline constexpr uint32_t kMaxLayerChildren = 4096u;
inline constexpr uint32_t kMaxAnimationsPerLayer = 16u;
inline constexpr uint32_t kMaxKeyframesPerAnimation = 64u;
inline constexpr float kMaxLayerBlurSigma = 256.0f;

// UTF-8 codepoint-boundary-safe prefix truncation helper for bounded IPC strings.
inline std::string_view truncateUtf8(std::string_view s, size_t maxBytes)
{
    if (s.size() <= maxBytes)
        return s;
    size_t cut = maxBytes;
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u)
        --cut;
    return s.substr(0, cut);
}

struct RectF64 {
    double x { 0.0 };
    double y { 0.0 };
    double width { 0.0 };
    double height { 0.0 };
};

struct CornerRadii {
    double topLeft { 0.0 };
    double topRight { 0.0 };
    double bottomRight { 0.0 };
    double bottomLeft { 0.0 };
};

struct Transform2d {
    double a { 1.0 };
    double b { 0.0 };
    double c { 0.0 };
    double d { 1.0 };
    double e { 0.0 };
    double f { 0.0 };
};

enum class ColorSpace : uint8_t {
    Srgb,
    LinearSrgb,
    DisplayP3,
    LinearDisplayP3,
    Rec2020,
    ExtendedSrgb,
    ExtendedLinearSrgb,
};

struct ColorF32 {
    float r { 0.0f };
    float g { 0.0f };
    float b { 0.0f };
    float a { 1.0f };
    ColorSpace space { ColorSpace::Srgb };
};

enum class FillRule : uint8_t {
    NonZero,
    EvenOdd,
};

struct PathMoveTo {
    double x { 0.0 };
    double y { 0.0 };
};

struct PathLineTo {
    double x { 0.0 };
    double y { 0.0 };
};

struct PathQuadTo {
    double cx { 0.0 };
    double cy { 0.0 };
    double x { 0.0 };
    double y { 0.0 };
};

struct PathCubicTo {
    double c1x { 0.0 };
    double c1y { 0.0 };
    double c2x { 0.0 };
    double c2y { 0.0 };
    double x { 0.0 };
    double y { 0.0 };
};

struct PathClose { };

using PathElement = std::variant<PathMoveTo, PathLineTo, PathQuadTo, PathCubicTo, PathClose>;

enum class StrokeCap : uint8_t {
    Butt,
    Square,
    Round,
};

enum class StrokeJoin : uint8_t {
    Bevel,
    Miter,
    Round,
};

struct StrokeStyle {
    double width { 1.0 };
    StrokeCap cap { StrokeCap::Butt };
    StrokeJoin join { StrokeJoin::Miter };
    double miterLimit { 10.0 };
    std::vector<double> dashPattern;
    double dashOffset { 0.0 };
};

enum class CompositeOperator : uint8_t {
    Clear,
    Copy,
    SourceOver,
    SourceIn,
    SourceOut,
    SourceAtop,
    DestinationOver,
    DestinationIn,
    DestinationOut,
    DestinationAtop,
    Xor,
    PlusDarker,
    PlusLighter,
    Difference,
};

enum class BlendMode : uint8_t {
    Normal,
    Multiply,
    Screen,
    Darken,
    Lighten,
    Overlay,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
    PlusDarker,
    PlusLighter,
};

enum class GradientSpread : uint8_t {
    Pad,
    Reflect,
    Repeat,
};

struct GradientStop {
    float offset { 0.0f };
    ColorF32 color;
};

struct PositionedGlyph {
    uint32_t glyphId { 0 };
    float x { 0.0f };
    float y { 0.0f };
};

struct VariationSetting {
    uint32_t tag { 0 };
    float value { 0.0f };
};

enum class ImageSampling : uint8_t {
    Nearest,
    Linear,
    Cubic,
};

enum class VideoPlaneFormat : uint8_t {
    Nv12,
    I420,
    P010,
    Rgba8,
    Bgra8,
};

enum class ImagePixelFormat : uint8_t {
    Rgba8,
    Rgba8Unpremultiplied,
    Bgra8,
    Bgrx8,
    Rgb10,
    Rgb10A8,
    Rgba16F,
};

enum class PointerButtonKind : uint8_t {
    Primary,
    Middle,
    Secondary,
    Back,
    Forward,
};

enum class CursorKind : uint8_t {
    Default,
    Pointer,
    Text,
    VerticalText,
    Crosshair,
    Move,
    NotAllowed,
    Wait,
    Progress,
    Help,
    Grab,
    Grabbing,
    ZoomIn,
    ZoomOut,
    ResizeN,
    ResizeS,
    ResizeE,
    ResizeW,
    ResizeNe,
    ResizeNw,
    ResizeSe,
    ResizeSw,
    ResizeEw,
    ResizeNs,
    ResizeNesw,
    ResizeNwse,
    ColResize,
    RowResize,
    AllScroll,
    Copy,
    Alias,
    ContextMenu,
    Cell,
    None,
};

inline constexpr uint8_t kModifierShift = 1u << 0;
inline constexpr uint8_t kModifierControl = 1u << 1;
inline constexpr uint8_t kModifierAlt = 1u << 2;
inline constexpr uint8_t kModifierMeta = 1u << 3;
inline constexpr uint8_t kModifierCapsLock = 1u << 4;
inline constexpr uint8_t kModifierRepeat = 1u << 5;
inline constexpr uint8_t kModifierValidMask = kModifierShift | kModifierControl | kModifierAlt | kModifierMeta | kModifierCapsLock | kModifierRepeat;

// Typed DrawOp variants matching crates/monel-ipc/src/draw.rs exactly.
struct OpSave { };
struct OpRestore { };
struct OpConcatTransform { Transform2d transform; };
struct OpClipRect { RectF64 rect; };
struct OpClipRoundedRect { RectF64 rect; CornerRadii radii; };
struct OpClipPath { std::vector<PathElement> elements; FillRule fillRule { FillRule::NonZero }; };
struct OpSetFillColor { ColorF32 color; };
struct OpSetStrokeColor { ColorF32 color; };
struct OpSetStrokeStyle { StrokeStyle style; };
struct OpSetAlpha { float alpha { 1.0f }; };
struct OpSetCompositeMode { CompositeOperator op { CompositeOperator::SourceOver }; BlendMode blendMode { BlendMode::Normal }; };
struct OpSetDropShadow { double offsetX { 0.0 }; double offsetY { 0.0 }; double blurRadius { 0.0 }; ColorF32 color; float opacity { 1.0f }; };
struct OpClearDropShadow { };
struct OpBeginTransparencyLayer {
    float opacity { 1.0f };
    CompositeOperator compositeOperator { CompositeOperator::SourceOver };
    BlendMode blendMode { BlendMode::Normal };
    std::optional<float> blurSigma;
};
struct OpEndTransparencyLayer { };
struct OpFillRect { RectF64 rect; };
struct OpFillRoundedRect { RectF64 rect; CornerRadii radii; };
struct OpFillPath { std::vector<PathElement> elements; FillRule fillRule { FillRule::NonZero }; };
struct OpStrokePath { std::vector<PathElement> elements; };
struct OpDrawGlyphs {
    uint64_t fontId { 0 };
    float fontSize { 0.0f };
    std::vector<PositionedGlyph> glyphs;
    std::vector<VariationSetting> variations;
    float syntheticObliqueSkew { 0.0f };
    float syntheticBoldPx { 0.0f };
};
struct OpDrawImage {
    uint64_t imageId { 0 };
    RectF64 srcRect;
    RectF64 dstRect;
    ImageSampling sampling { ImageSampling::Linear };
    float opacity { 1.0f };
};
struct OpDrawVideoPlane {
    uint64_t leaseId { 0 };
    uint32_t width { 0 };
    uint32_t height { 0 };
    VideoPlaneFormat format { VideoPlaneFormat::Rgba8 };
    RectF64 srcRect;
    RectF64 dstRect;
    float opacity { 1.0f };
};
struct OpFillLinearGradient {
    RectF64 rect;
    double startX { 0.0 };
    double startY { 0.0 };
    double endX { 0.0 };
    double endY { 0.0 };
    GradientSpread spread { GradientSpread::Pad };
    std::vector<GradientStop> stops;
};
struct OpFillRadialGradient {
    RectF64 rect;
    double startX { 0.0 };
    double startY { 0.0 };
    float startRadius { 0.0f };
    double endX { 0.0 };
    double endY { 0.0 };
    float endRadius { 0.0f };
    float aspectRatio { 1.0f };
    GradientSpread spread { GradientSpread::Pad };
    std::vector<GradientStop> stops;
};

using DrawOp = std::variant<
    OpSave,
    OpRestore,
    OpConcatTransform,
    OpClipRect,
    OpClipRoundedRect,
    OpClipPath,
    OpSetFillColor,
    OpSetStrokeColor,
    OpSetStrokeStyle,
    OpSetAlpha,
    OpSetCompositeMode,
    OpSetDropShadow,
    OpClearDropShadow,
    OpBeginTransparencyLayer,
    OpEndTransparencyLayer,
    OpFillRect,
    OpFillRoundedRect,
    OpFillPath,
    OpStrokePath,
    OpDrawGlyphs,
    OpDrawImage,
    OpDrawVideoPlane,
    OpFillLinearGradient,
    OpFillRadialGradient>;

std::vector<uint8_t> encodePackedDrawOps(const std::vector<DrawOp>& ops);

// Compositor-accelerated layer animation wire types matching `ipc/src/layers.rs`.
enum class LayerTimingKind : uint8_t {
    Linear,
    CubicBezier,
};

struct LayerTimingFunction {
    LayerTimingKind kind { LayerTimingKind::Linear };
    double x1 { 0.0 };
    double y1 { 0.0 };
    double x2 { 1.0 };
    double y2 { 1.0 };
};

enum class LayerAnimationValueKind : uint8_t {
    Opacity,
    Transform,
};

struct LayerAnimationValue {
    LayerAnimationValueKind kind { LayerAnimationValueKind::Opacity };
    float opacity { 1.0f };
    double tx { 0.0 };
    double ty { 0.0 };
    double rotateRad { 0.0 };
    double sx { 1.0 };
    double sy { 1.0 };
};

struct LayerAnimationKeyframe {
    double offset { 0.0 };
    LayerAnimationValue value;
    LayerTimingFunction timing;
};

enum class LayerAnimationDirection : uint8_t {
    Normal,
    Reverse,
    Alternate,
    AlternateReverse,
};

enum class LayerAnimationFillMode : uint8_t {
    None,
    Forwards,
    Backwards,
    Both,
};

struct LayerAnimation {
    double durationSeconds { 0.0 };
    double elapsedSeconds { 0.0 };
    double iterationCount { 1.0 };
    LayerAnimationDirection direction { LayerAnimationDirection::Normal };
    LayerAnimationFillMode fillMode { LayerAnimationFillMode::None };
    bool paused { false };
    std::vector<LayerAnimationKeyframe> keyframes;
};

// Retained compositing layer tree wire types matching `ipc/src/layers.rs`.
struct LayerProperties {
    RectF64 bounds;
    double anchorPoint[2] { 0.5, 0.5 };
    Transform2d transform;
    double scrollOffset[2] { 0.0, 0.0 };
    float opacity { 1.0f };
    BlendMode blendMode { BlendMode::Normal };
    bool masksToBounds { false };
    std::optional<std::pair<RectF64, CornerRadii>> roundedClip;
    std::optional<float> blurSigma;
    std::optional<float> backdropBlurSigma;
    int32_t zOrder { 0 };
    std::vector<LayerAnimation> animations;
};

struct LayerContentNone { };
struct LayerContentPicturePacked {
    // Later pictures can grow the page buffer. Resolve each range only when
    // serializing the complete tree into the writer's owned message.
    size_t byteOffset;
    size_t byteCount;
    uint32_t opCount;
    uint32_t contentSize[2];

    std::span<const uint8_t> packedOps(std::span<const uint8_t> pictures) const
    {
        return pictures.subspan(byteOffset, byteCount);
    }
};
struct LayerContentExternalSlot {
    uint64_t imageId { 0 };
    uint32_t srcSize[2] { 1, 1 };
    ImageSampling sampling { ImageSampling::Linear };
};

using LayerContentKind = std::variant<
    LayerContentNone,
    LayerContentPicturePacked,
    LayerContentExternalSlot>;

struct LayerMutationCreate {
    uint64_t layerId { 0 };
    std::optional<uint64_t> parentId;
    LayerProperties properties;
};
struct LayerMutationSetChildren {
    uint64_t parentId { 0 };
    std::vector<uint64_t> children;
};
struct LayerMutationUpdateProperties {
    uint64_t layerId { 0 };
    LayerProperties properties;
};
struct LayerMutationUpdateContent {
    uint64_t layerId { 0 };
    LayerContentKind content;
};
struct LayerMutationDestroy {
    uint64_t layerId { 0 };
};

using LayerMutation = std::variant<
    LayerMutationCreate,
    LayerMutationSetChildren,
    LayerMutationUpdateProperties,
    LayerMutationUpdateContent,
    LayerMutationDestroy>;

// Independently movable root scroll layer matching `ipc::layers::ScrollRoot`,
// exported on every `EngineToHost::CommitLayerTree` (`nil` payload when absent).
// `offset` is the authoritative scroll position normalized to the minimum scroll
// position; `extent` is the scrollable range (`maximum - minimum`) per axis.
struct ScrollRoot {
    uint64_t layerId { 0 };
    double offset[2] { 0.0, 0.0 };
    double extent[2] { 0.0, 0.0 };
};

// HostToEngine incoming messages.
struct MsgHello { uint32_t protocolVersion { 0 }; uint32_t maxMessageBytes { 0 }; };
struct MsgCreatePage { uint64_t pageId { 0 }; uint32_t width { 0 }; uint32_t height { 0 }; float scale { 1.0f }; };
struct MsgNavigate { uint64_t pageId { 0 }; std::string url; };
struct MsgLoadHtml { uint64_t pageId { 0 }; std::string html; std::string baseUrl; };
struct MsgReload { uint64_t pageId { 0 }; };
struct MsgStop { uint64_t pageId { 0 }; };
struct MsgGoBack { uint64_t pageId { 0 }; };
struct MsgGoForward { uint64_t pageId { 0 }; };
struct MsgResize { uint64_t pageId { 0 }; uint32_t width { 0 }; uint32_t height { 0 }; float scale { 1.0f }; };
struct MsgPointerMove { uint64_t pageId { 0 }; double x { 0.0 }; double y { 0.0 }; };
struct MsgPointerButton {
    uint64_t pageId { 0 };
    double x { 0.0 };
    double y { 0.0 };
    PointerButtonKind button { PointerButtonKind::Primary };
    bool pressed { false };
    uint8_t clickCount { 1 };
};
struct MsgWheel { uint64_t pageId { 0 }; double x { 0.0 }; double y { 0.0 }; float deltaX { 0.0f }; float deltaY { 0.0f }; bool precise { true }; uint8_t phase { 0 }; uint8_t momentumPhase { 0 }; };
struct MsgKey { uint64_t pageId { 0 }; std::string key; std::string code; bool pressed { false }; uint8_t modifiers { 0 }; };
struct MsgTextInput { uint64_t pageId { 0 }; std::string text; };
struct MsgCompositionUpdate { uint64_t pageId { 0 }; std::string text; };
struct MsgCompositionCommit { uint64_t pageId { 0 }; std::string text; };
struct MsgEvalJs { uint64_t pageId { 0 }; uint64_t requestId { 0 }; std::string script; };
struct MsgFindInPage { uint64_t pageId { 0 }; std::string query; bool forward { true }; bool caseSensitive { false }; };
struct MsgSetZoom { uint64_t pageId { 0 }; float zoom { 1.0f }; };
struct MsgVsyncTick { uint64_t pageId { 0 }; uint32_t nominalFps { 60 }; };
struct MsgFetchResponseHead {
    uint64_t requestId { 0 };
    uint16_t status { 200 };
    std::string finalUrl;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string mimeType;
};
struct MsgFetchResponseChunk { uint64_t requestId { 0 }; std::vector<uint8_t> data; };
struct MsgFetchResponseComplete { uint64_t requestId { 0 }; };
struct MsgFetchResponseFailed { uint64_t requestId { 0 }; std::string error; };
struct MsgCanvasReadbackReply { uint64_t requestId { 0 }; uint32_t width { 0 }; uint32_t height { 0 }; std::vector<uint8_t> rgba; };
struct MsgCanvas2DReadbackReply {
    uint64_t pageId { 0 };
    uint64_t requestId { 0 };
    bool ok { false };
    uint32_t width { 0 };
    uint32_t height { 0 };
    std::vector<uint8_t> pixels;
    std::string error;
};
struct MsgMediaCapabilities { bool h264Hw { false }; bool h265Hw { false }; bool av1 { false }; bool aac { false }; };
struct MsgMediaAppendAck {
    uint64_t playerId { 0 };
    uint32_t trackId { 0 };
    uint64_t requestId { 0 };
    bool ok { false };
    bool quotaExceeded { false };
    bool initialized { false };
    bool hasVideo { false };
    bool hasAudio { false };
    uint32_t width { 0 };
    uint32_t height { 0 };
    double durationSeconds { 0.0 };
    uint8_t readyState { 0 };
    std::vector<std::pair<double, double>> buffered;
    std::string errorMessage;
};
struct MsgMediaStateUpdate {
    uint64_t playerId { 0 };
    double currentTimeSeconds { 0.0 };
    double durationSeconds { 0.0 };
    uint32_t width { 0 };
    uint32_t height { 0 };
    uint8_t readyState { 0 };
    bool paused { true };
    bool ended { false };
    bool hasVideo { false };
    bool hasAudio { false };
    uint64_t completedSeekId { 0 };
    uint64_t frameSequence { 0 };
    uint64_t videoImageId { 0 };
    std::vector<std::pair<double, double>> buffered;
    std::string errorMessage;
};

// Phase 2 IPC wire types matching `ipc/src/phase2.rs` 1-to-1.
struct Phase2OriginKey {
    std::string scheme;
    std::string host;
    uint16_t port { 443 };
};

std::optional<Phase2OriginKey> parseOriginFromUrl(std::string_view url);

struct Phase2Gpu3dCreateBuffer {
    uint64_t bufferId { 0 };
    uint64_t size { 0 };
    uint32_t usageBits { 0 };
    std::string label;
};
struct Phase2Gpu3dWriteBuffer {
    uint64_t bufferId { 0 };
    uint64_t offset { 0 };
    std::vector<uint8_t> data;
};
struct Phase2Gpu3dDestroyBuffer {
    uint64_t bufferId { 0 };
};
struct Phase2Gpu3dCreateShaderModule {
    uint64_t shaderId { 0 };
    std::string wgslSource;
    std::string label;
};
struct Phase2Gpu3dDestroyShaderModule {
    uint64_t shaderId { 0 };
};
struct Phase2Gpu3dCreateRenderPipeline {
    uint64_t pipelineId { 0 };
    uint64_t vertexShaderId { 0 };
    uint64_t fragmentShaderId { 0 };
    std::string vertexEntry;
    std::string fragmentEntry;
};
struct Phase2Gpu3dCreateComputePipeline {
    uint64_t pipelineId { 0 };
    uint64_t computeShaderId { 0 };
    std::string entryPoint;
};
struct Phase2Gpu3dDestroyPipeline {
    uint64_t pipelineId { 0 };
};
struct Phase2Gpu3dRenderPass {
    uint64_t pipelineId { 0 };
    float clearRgba[4] { 0.0f, 0.0f, 0.0f, 1.0f };
    std::optional<uint64_t> vertexBufferId;
    uint32_t vertexCount { 0 };
    uint32_t instanceCount { 1 };
};
struct Phase2Gpu3dComputePass {
    uint64_t pipelineId { 0 };
    uint32_t workgroups[3] { 1, 1, 1 };
};
struct Phase2Gpu3dResizeSurface {
    uint32_t width { 1 };
    uint32_t height { 1 };
};

using Phase2Gpu3dCommand = std::variant<
    Phase2Gpu3dCreateBuffer,
    Phase2Gpu3dWriteBuffer,
    Phase2Gpu3dDestroyBuffer,
    Phase2Gpu3dCreateShaderModule,
    Phase2Gpu3dDestroyShaderModule,
    Phase2Gpu3dCreateRenderPipeline,
    Phase2Gpu3dCreateComputePipeline,
    Phase2Gpu3dDestroyPipeline,
    Phase2Gpu3dRenderPass,
    Phase2Gpu3dComputePass,
    Phase2Gpu3dResizeSurface>;

struct Phase2RtcIceServer {
    std::vector<std::string> urls;
    std::optional<std::string> username;
    std::optional<std::string> credential;
};

struct MsgPhase2SwReply {
    std::string kind;
    uint64_t requestId { 0 };
    uint64_t pageId { 0 };
    uint64_t registrationId { 0 };
    uint64_t fetchId { 0 };
    bool removed { false };
    bool handledByWorker { false };
    uint16_t status { 200 };
    std::vector<std::pair<std::string, std::string>> headers;
    std::vector<uint8_t> body;
    std::string scope;
    std::string scriptUrl;
    std::string state;
    std::string errorMessage;
};

struct MsgPhase2Gpu3dReply {
    std::string kind;
    uint64_t requestId { 0 };
    uint64_t pageId { 0 };
    uint64_t contextId { 0 };
    uint64_t generation { 0 };
    uint64_t targetImageId { 0 };
    uint32_t width { 0 };
    uint32_t height { 0 };
    uint32_t executedCommands { 0 };
    std::string errorMessage;
};

struct MsgPhase2RtcEvent {
    std::string kind;
    uint64_t requestId { 0 };
    uint64_t pageId { 0 };
    uint64_t peerId { 0 };
    uint16_t channelId { 0 };
    std::string label;
    bool isBinary { false };
    std::vector<uint8_t> data;
    std::string state;
    std::string candidate;
    std::optional<std::string> sdpMid;
    std::optional<uint16_t> sdpMLineIndex;
    std::string errorMessage;
};

struct MsgPhase2 {
    std::string payloadType;
    std::variant<
        std::monostate,
        MsgPhase2SwReply,
        MsgPhase2Gpu3dReply,
        MsgPhase2RtcEvent> body;
};

struct MsgReleaseLease { uint64_t leaseId { 0 }; };
struct MsgWsOpened {
    uint64_t wsId { 0 };
    std::string protocol;
    std::string extensions;
};
struct MsgWsMessage {
    uint64_t wsId { 0 };
    bool binary { false };
    std::vector<uint8_t> data;
};
struct MsgWsError {
    uint64_t wsId { 0 };
    std::string message;
};
struct MsgWsClosed {
    uint64_t wsId { 0 };
    bool clean { false };
    uint16_t code { 1006 };
    std::string reason;
};
struct MsgClosePage { uint64_t pageId { 0 }; };
struct MsgShutdown { };

using HostMessage = std::variant<
    MsgHello,
    MsgCreatePage,
    MsgNavigate,
    MsgLoadHtml,
    MsgReload,
    MsgStop,
    MsgGoBack,
    MsgGoForward,
    MsgResize,
    MsgPointerMove,
    MsgPointerButton,
    MsgWheel,
    MsgKey,
    MsgTextInput,
    MsgCompositionUpdate,
    MsgCompositionCommit,
    MsgEvalJs,
    MsgFindInPage,
    MsgSetZoom,
    MsgVsyncTick,
    MsgFetchResponseHead,
    MsgFetchResponseChunk,
    MsgFetchResponseComplete,
    MsgFetchResponseFailed,
    MsgCanvasReadbackReply,
    MsgCanvas2DReadbackReply,
    MsgMediaCapabilities,
    MsgMediaAppendAck,
    MsgMediaStateUpdate,
    MsgPhase2,
    MsgReleaseLease,
    MsgWsOpened,
    MsgWsMessage,
    MsgWsError,
    MsgWsClosed,
    MsgClosePage,
    MsgShutdown>;

struct DecodedEnvelope {
    uint32_t version { 0 };
    uint64_t seq { 0 };
    HostMessage message;
};

struct EnvelopeDecodeResult {
    std::optional<DecodedEnvelope> envelope;
    std::string error;
    uint32_t errorCode { 0 };

    bool ok() const { return envelope.has_value(); }
};

EnvelopeDecodeResult decodeHostEnvelope(std::span<const uint8_t> frameBytes);

class IpcWriter {
public:
    explicit IpcWriter(int outFd);
    ~IpcWriter();

    IpcWriter(const IpcWriter&) = delete;
    IpcWriter& operator=(const IpcWriter&) = delete;

    void flush();

    bool sendReady(std::string_view engineName);
    bool sendNavigationStarted(uint64_t pageId, std::string_view url);
    bool sendNavigationCommitted(uint64_t pageId, std::string_view url, bool canGoBack, bool canGoForward, bool sameDocument);
    bool sendLoadProgress(uint64_t pageId, float progress);
    bool sendSetVsyncActive(uint64_t pageId, bool active);
    bool sendTitleChanged(uint64_t pageId, std::string_view title);
    bool sendFaviconChanged(uint64_t pageId, std::span<const uint8_t> rgba);
    bool sendNavigationFinished(uint64_t pageId, std::string_view url);
    bool sendNavigationFailed(uint64_t pageId, std::string_view url, std::string_view error);
    bool sendCursorChanged(uint64_t pageId, CursorKind cursor);
    bool sendDownloadRequested(uint64_t pageId, std::string_view url, std::string_view suggestedFilename, std::string_view mimeType);
    bool sendFetchRequest(
        uint64_t requestId,
        uint64_t pageId,
        std::string_view method,
        std::string_view url,
        const std::vector<std::pair<std::string, std::string>>& headers,
        std::span<const uint8_t> body);
    bool sendFetchCancel(uint64_t requestId);
    bool sendRegisterFont(uint64_t fontId, uint64_t contentHash, uint32_t faceIndex, std::span<const uint8_t> sfntBytes);
    bool sendRegisterImage(
        uint64_t imageId,
        uint32_t width,
        uint32_t height,
        ImagePixelFormat format,
        bool premultiplied,
        std::span<const uint8_t> pixels);
    bool sendRegisterImageOwned(
        uint64_t imageId,
        uint32_t width,
        uint32_t height,
        ImagePixelFormat format,
        bool premultiplied,
        std::vector<uint8_t>&& pixels);
    bool sendRegisterImageRetained(
        uint64_t imageId,
        uint32_t width,
        uint32_t height,
        ImagePixelFormat format,
        bool premultiplied,
        std::span<const uint8_t> pixels,
        void* owner,
        void (*releaseFn)(void*));
    bool sendCommitFrame(
        uint64_t pageId,
        uint64_t generation,
        uint32_t width,
        uint32_t height,
        float scale,
        const std::vector<DrawOp>& ops,
        std::optional<uint64_t> leaseId = std::nullopt);
    bool sendCommitFramePacked(
        uint64_t pageId,
        uint64_t generation,
        uint32_t width,
        uint32_t height,
        float scale,
        const std::vector<DrawOp>& ops,
        std::optional<uint64_t> leaseId = std::nullopt);
    bool sendCommitFrameRawPacked(
        uint64_t pageId,
        uint64_t generation,
        uint32_t width,
        uint32_t height,
        float scale,
        std::span<const uint8_t> packedOps,
        std::optional<uint64_t> leaseId = std::nullopt);
    bool sendCreateCanvas2D(
        uint64_t pageId,
        uint64_t canvasId,
        uint32_t width,
        uint32_t height,
        ImagePixelFormat format,
        ColorSpace colorSpace);
    bool sendCanvas2DCommitOps(
        uint64_t pageId,
        uint64_t canvasId,
        uint64_t generation,
        bool reset,
        std::span<const uint8_t> packedOps,
        uint32_t opCount);
    bool sendCanvas2DPutPixels(
        uint64_t pageId,
        uint64_t canvasId,
        uint32_t x,
        uint32_t y,
        uint32_t width,
        uint32_t height,
        ImagePixelFormat format,
        bool premultiplied,
        std::vector<uint8_t>&& pixels);
    bool sendCanvas2DReadbackRequest(
        uint64_t pageId,
        uint64_t requestId,
        uint64_t canvasId,
        uint32_t x,
        uint32_t y,
        uint32_t width,
        uint32_t height,
        ImagePixelFormat format,
        bool unpremultiplied);
    bool sendDestroyCanvas2D(
        uint64_t pageId,
        uint64_t canvasId);
    bool sendCommitLayerTree(
        uint64_t pageId,
        uint64_t generation,
        uint32_t viewportWidth,
        uint32_t viewportHeight,
        float scale,
        uint64_t wheelAck,
        uint64_t processedSeq,
        const std::optional<ScrollRoot>& scrollRoot,
        const std::vector<uint64_t>& rootLayers,
        const std::vector<LayerMutation>& mutations,
        std::span<const uint8_t> pictures);
    bool sendWsConnect(
        uint64_t wsId,
        uint64_t pageId,
        std::string_view url,
        const std::vector<std::string>& protocols);
    bool sendWsSend(
        uint64_t wsId,
        bool binary,
        std::span<const uint8_t> data);
    bool sendWsClose(
        uint64_t wsId,
        uint16_t code,
        std::string_view reason);
    bool sendJsResult(uint64_t requestId, bool ok, std::string_view value);
    bool sendFindResult(uint64_t pageId, uint32_t matchCount, uint32_t activeIndex);
    bool sendOpenNewTab(uint64_t pageId, std::string_view url);
    bool sendImeCaretChanged(uint64_t pageId, bool editing, float x, float y, float width, float height);
    bool sendMediaCreate(uint64_t playerId, uint64_t pageId, bool isMediaSource);
    bool sendMediaDestroy(uint64_t playerId);
    bool sendMediaAppendBytes(uint64_t playerId, uint32_t trackId, uint64_t requestId, std::span<const uint8_t> data);
    bool sendMediaSetTimestampOffset(uint64_t playerId, uint32_t trackId, double offsetSeconds);
    bool sendMediaSetDuration(uint64_t playerId, double durationSeconds);
    bool sendMediaRemoveRange(uint64_t playerId, uint32_t trackId, double startSeconds, double endSeconds);
    bool sendMediaAbortBuffer(uint64_t playerId, uint32_t trackId);
    bool sendMediaEndOfStream(uint64_t playerId);
    bool sendMediaControlSimple(uint64_t playerId, std::string_view action);
    bool sendMediaControlSeek(uint64_t playerId, uint64_t requestId, double seconds);
    bool sendMediaControlRate(uint64_t playerId, double rate);
    bool sendMediaControlVolume(uint64_t playerId, double volume);
    bool sendMediaControlMuted(uint64_t playerId, bool muted);

    // Phase 2 outbound framing (`EngineToHost::Phase2 { payload: Phase2EngineToHost }`).
    bool sendPhase2SwRegister(
        uint64_t requestId,
        uint64_t pageId,
        const Phase2OriginKey& origin,
        std::string_view scope,
        std::string_view scriptUrl,
        std::string_view updateViaCache);
    bool sendPhase2SwUnregister(
        uint64_t requestId,
        uint64_t pageId,
        const Phase2OriginKey& origin,
        std::string_view scope);
    bool sendPhase2SwPostMessage(
        uint64_t requestId,
        uint64_t pageId,
        const Phase2OriginKey& origin,
        uint64_t registrationId,
        std::span<const uint8_t> payload);
    bool sendPhase2SwFetchIntercept(
        uint64_t requestId,
        uint64_t pageId,
        const Phase2OriginKey& origin,
        uint64_t registrationId,
        uint64_t fetchId,
        std::string_view method,
        std::string_view url,
        const std::vector<std::pair<std::string, std::string>>& headers,
        std::span<const uint8_t> body);

    bool sendPhase2Gpu3dCreateContext(
        uint64_t requestId,
        uint64_t pageId,
        uint64_t contextId,
        std::string_view api,
        uint32_t width,
        uint32_t height,
        bool alpha,
        bool depth,
        bool stencil,
        bool antialias);
    bool sendPhase2Gpu3dDestroyContext(
        uint64_t requestId,
        uint64_t pageId,
        uint64_t contextId);
    bool sendPhase2Gpu3dSubmitCommands(
        uint64_t requestId,
        uint64_t pageId,
        uint64_t contextId,
        uint64_t submissionId,
        const std::vector<Phase2Gpu3dCommand>& commands);
    bool sendPhase2Gpu3dPresentFrame(
        uint64_t requestId,
        uint64_t pageId,
        uint64_t contextId,
        uint64_t frameGeneration,
        uint64_t targetImageId);

    bool sendPhase2RtcCreatePeer(
        uint64_t requestId,
        uint64_t pageId,
        uint64_t peerId,
        const Phase2OriginKey& origin,
        const std::vector<Phase2RtcIceServer>& iceServers,
        std::string_view iceTransportPolicy);
    bool sendPhase2RtcClosePeer(
        uint64_t requestId,
        uint64_t pageId,
        uint64_t peerId);
    bool sendPhase2RtcSetLocalDescription(
        uint64_t requestId,
        uint64_t pageId,
        uint64_t peerId,
        std::string_view sdpType,
        std::string_view sdp);
    bool sendPhase2RtcSetRemoteDescription(
        uint64_t requestId,
        uint64_t pageId,
        uint64_t peerId,
        std::string_view sdpType,
        std::string_view sdp);
    bool sendPhase2RtcAddIceCandidate(
        uint64_t requestId,
        uint64_t pageId,
        uint64_t peerId,
        std::string_view candidate,
        const std::optional<std::string>& sdpMid,
        std::optional<uint16_t> sdpMLineIndex);
    bool sendPhase2RtcSendDataChannel(
        uint64_t requestId,
        uint64_t pageId,
        uint64_t peerId,
        uint16_t channelId,
        std::string_view label,
        bool ordered,
        bool isBinary,
        std::span<const uint8_t> data);

    bool sendError(uint32_t code, std::string_view message);

private:
    struct TailBuffer {
        const uint8_t* data { nullptr };
        size_t size { 0 };
        std::vector<uint8_t> ownedVec;
        void* opaqueOwner { nullptr };
        void (*opaqueRelease)(void*) { nullptr };

        TailBuffer() = default;
        ~TailBuffer()
        {
            if (opaqueOwner && opaqueRelease)
                opaqueRelease(opaqueOwner);
        }
        TailBuffer(const TailBuffer&) = delete;
        TailBuffer& operator=(const TailBuffer&) = delete;
        TailBuffer(TailBuffer&& other) noexcept
            : data(other.data)
            , size(other.size)
            , ownedVec(std::move(other.ownedVec))
            , opaqueOwner(other.opaqueOwner)
            , opaqueRelease(other.opaqueRelease)
        {
            other.data = nullptr;
            other.size = 0;
            other.opaqueOwner = nullptr;
            other.opaqueRelease = nullptr;
        }
        TailBuffer& operator=(TailBuffer&& other) noexcept
        {
            if (this != &other) {
                if (opaqueOwner && opaqueRelease)
                    opaqueRelease(opaqueOwner);
                data = other.data;
                size = other.size;
                ownedVec = std::move(other.ownedVec);
                opaqueOwner = other.opaqueOwner;
                opaqueRelease = other.opaqueRelease;
                other.data = nullptr;
                other.size = 0;
                other.opaqueOwner = nullptr;
                other.opaqueRelease = nullptr;
            }
            return *this;
        }

        static TailBuffer fromVector(std::vector<uint8_t>&& vec)
        {
            TailBuffer buf;
            buf.ownedVec = std::move(vec);
            buf.data = buf.ownedVec.data();
            buf.size = buf.ownedVec.size();
            return buf;
        }

        static TailBuffer fromRetained(const uint8_t* ptr, size_t len, void* owner, void (*releaseFn)(void*))
        {
            TailBuffer buf;
            buf.data = ptr;
            buf.size = len;
            buf.opaqueOwner = owner;
            buf.opaqueRelease = releaseFn;
            return buf;
        }

        std::span<const uint8_t> span() const { return { data, size }; }
        bool empty() const { return size == 0 || !data; }
    };

    struct QueuedPayload {
        std::vector<uint8_t> payloadBytes;
        TailBuffer rawTail;
        bool isCommitFrame { false };
        uint64_t commitPageId { 0 };
        uint64_t replaceImageId { 0 };
    };

    bool sendRegisterImageTail(
        uint64_t imageId,
        uint32_t width,
        uint32_t height,
        ImagePixelFormat format,
        bool premultiplied,
        TailBuffer&& pixelTail);

    template<typename PayloadWriter>
    bool writeEnvelope(
        PayloadWriter&& writePayload,
        bool isCommitFrame = false,
        uint64_t commitPageId = 0,
        size_t reserveHint = 512);
    bool enqueuePayload(QueuedPayload&& item);
    void updateQueuedBytes(size_t removed, size_t added);
    void writerThreadMain();

    int m_outFd { -1 };
    std::mutex m_queueMutex;
    std::condition_variable m_queueCv;
    std::condition_variable m_flushCv;
    std::deque<QueuedPayload> m_queue;
    size_t m_queuedBytes { 0 };
    bool m_writing { false };
    bool m_stopping { false };
    bool m_broken { false };
    uint64_t m_nextSeq { 1 };
    std::thread m_writerThread;
};

} // namespace Monel::Ipc
