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

#include <WebCore/WebGPU.h>
#include <wtf/Platform.h>
#include <wtf/Ref.h>
#include <wtf/RefPtr.h>

#if ENABLE(WEBGL)
#include <WebCore/GraphicsContextGL.h>
#include <WebCore/GraphicsContextGLAttributes.h>
#endif

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace Monel::Gpu3d {

// Bounded limits matching Process-1 `monel_gpu_process::webgpu_bridge::Gpu3dLimits`
// and `monel_ipc::phase2` GPU3D message bounds. No raw pointers or native handles
// ever cross this boundary.
inline constexpr uint32_t kMaxSurfaceDimension = 4096u;
inline constexpr uint64_t kMaxBufferBytes = 64ull * 1024ull * 1024ull;
inline constexpr uint64_t kMaxContextBufferBytes = 256ull * 1024ull * 1024ull;
inline constexpr size_t kMaxShaderSourceBytes = 256u * 1024u;
inline constexpr size_t kMaxCommandsPerBatch = 1024u;
inline constexpr size_t kMaxWriteChunkBytes = 4u * 1024u * 1024u;
inline constexpr size_t kMaxLabelBytes = 256u;

enum class ApiKind : uint8_t {
    WebGl2 = 1,
    WebGpu = 2,
};

enum class ColorFormat : uint8_t {
    Rgba8Unorm = 0,
    Bgra8Unorm = 1,
    Rgba16Float = 2,
};

enum class BufferUsage : uint32_t {
    None = 0,
    Vertex = 1u << 0,
    Index = 1u << 1,
    Uniform = 1u << 2,
    Storage = 1u << 3,
    CopySrc = 1u << 4,
    CopyDst = 1u << 5,
};

enum class VertexFormat : uint8_t {
    Float32x2 = 0,
    Float32x3 = 1,
    Float32x4 = 2,
    Unorm8x4 = 3,
    Uint32 = 4,
};

enum class PrimitiveTopology : uint8_t {
    PointList = 0,
    LineList = 1,
    LineStrip = 2,
    TriangleList = 3,
    TriangleStrip = 4,
};

enum class IndexFormat : uint8_t {
    Uint16 = 0,
    Uint32 = 1,
};

struct VertexAttributeRecord {
    VertexFormat format { VertexFormat::Float32x2 };
    uint64_t offset { 0 };
    uint32_t shaderLocation { 0 };
};

struct VertexBufferLayoutRecord {
    uint64_t arrayStride { 0 };
    bool stepPerInstance { false };
    std::vector<VertexAttributeRecord> attributes;
};

struct BufferBindingRecord {
    uint32_t binding { 0 };
    uint64_t bufferId { 0 };
    uint64_t offset { 0 };
    std::optional<uint64_t> size;
};

// Typed, bounded command records forwarded across Process 2 -> Process 1 IPC.
struct CreateBufferCmd {
    uint64_t bufferId { 0 };
    uint64_t size { 0 };
    uint32_t usage { 0 };
    std::string label;
};

struct WriteBufferCmd {
    uint64_t bufferId { 0 };
    uint64_t offset { 0 };
    std::vector<uint8_t> data;
};

struct DestroyBufferCmd {
    uint64_t bufferId { 0 };
};

struct CreateShaderModuleCmd {
    uint64_t shaderId { 0 };
    std::string wgslSource;
    std::string label;
};

struct CreateRenderPipelineCmd {
    uint64_t pipelineId { 0 };
    uint64_t vertexShaderId { 0 };
    std::string vertexEntryPoint;
    uint64_t fragmentShaderId { 0 };
    std::string fragmentEntryPoint;
    PrimitiveTopology topology { PrimitiveTopology::TriangleList };
    std::vector<VertexBufferLayoutRecord> vertexBuffers;
    std::string label;
};

struct CreateComputePipelineCmd {
    uint64_t pipelineId { 0 };
    uint64_t shaderId { 0 };
    std::string entryPoint;
    std::string label;
};

struct CreateBindGroupCmd {
    uint64_t bindGroupId { 0 };
    uint64_t pipelineId { 0 };
    bool isComputePipeline { false };
    uint32_t groupIndex { 0 };
    std::vector<BufferBindingRecord> entries;
    std::string label;
};

struct BeginRenderPassCmd {
    bool hasClearColor { false };
    double clearR { 0.0 };
    double clearG { 0.0 };
    double clearB { 0.0 };
    double clearA { 1.0 };
};

struct RenderPassSetPipelineCmd {
    uint64_t pipelineId { 0 };
};

struct RenderPassSetBindGroupCmd {
    uint32_t slot { 0 };
    uint64_t bindGroupId { 0 };
};

struct RenderPassSetVertexBufferCmd {
    uint32_t slot { 0 };
    uint64_t bufferId { 0 };
    uint64_t offset { 0 };
    std::optional<uint64_t> size;
};

struct RenderPassSetIndexBufferCmd {
    uint64_t bufferId { 0 };
    IndexFormat format { IndexFormat::Uint32 };
    uint64_t offset { 0 };
    std::optional<uint64_t> size;
};

struct RenderPassSetViewportCmd {
    float x { 0.0f };
    float y { 0.0f };
    float width { 0.0f };
    float height { 0.0f };
    float minDepth { 0.0f };
    float maxDepth { 1.0f };
};

struct RenderPassSetScissorRectCmd {
    uint32_t x { 0 };
    uint32_t y { 0 };
    uint32_t width { 0 };
    uint32_t height { 0 };
};

struct RenderPassDrawCmd {
    uint32_t vertexCount { 0 };
    uint32_t instanceCount { 1 };
    uint32_t firstVertex { 0 };
    uint32_t firstInstance { 0 };
};

struct RenderPassDrawIndexedCmd {
    uint32_t indexCount { 0 };
    uint32_t instanceCount { 1 };
    uint32_t firstIndex { 0 };
    int32_t baseVertex { 0 };
    uint32_t firstInstance { 0 };
};

struct EndRenderPassCmd { };

struct BeginComputePassCmd { };

struct ComputePassSetPipelineCmd {
    uint64_t pipelineId { 0 };
};

struct ComputePassSetBindGroupCmd {
    uint32_t slot { 0 };
    uint64_t bindGroupId { 0 };
};

struct ComputePassDispatchCmd {
    uint32_t x { 0 };
    uint32_t y { 1 };
    uint32_t z { 1 };
};

struct EndComputePassCmd { };

struct CopyBufferToBufferCmd {
    uint64_t sourceBufferId { 0 };
    uint64_t sourceOffset { 0 };
    uint64_t destinationBufferId { 0 };
    uint64_t destinationOffset { 0 };
    uint64_t size { 0 };
};

// WebGL2 high-level state/draw commands translated by Process-1 GPU3D broker.
struct GlViewportCmd {
    int32_t x { 0 };
    int32_t y { 0 };
    uint32_t width { 0 };
    uint32_t height { 0 };
};

struct GlClearCmd {
    uint32_t mask { 0 };
    float r { 0.0f };
    float g { 0.0f };
    float b { 0.0f };
    float a { 1.0f };
};

struct GlDrawArraysCmd {
    uint32_t mode { 0 };
    int32_t first { 0 };
    uint32_t count { 0 };
};

struct GlDrawElementsCmd {
    uint32_t mode { 0 };
    uint32_t count { 0 };
    uint32_t indexType { 0 };
    uint64_t byteOffset { 0 };
};

using CommandRecord = std::variant<
    CreateBufferCmd,
    WriteBufferCmd,
    DestroyBufferCmd,
    CreateShaderModuleCmd,
    CreateRenderPipelineCmd,
    CreateComputePipelineCmd,
    CreateBindGroupCmd,
    BeginRenderPassCmd,
    RenderPassSetPipelineCmd,
    RenderPassSetBindGroupCmd,
    RenderPassSetVertexBufferCmd,
    RenderPassSetIndexBufferCmd,
    RenderPassSetViewportCmd,
    RenderPassSetScissorRectCmd,
    RenderPassDrawCmd,
    RenderPassDrawIndexedCmd,
    EndRenderPassCmd,
    BeginComputePassCmd,
    ComputePassSetPipelineCmd,
    ComputePassSetBindGroupCmd,
    ComputePassDispatchCmd,
    EndComputePassCmd,
    CopyBufferToBufferCmd,
    GlViewportCmd,
    GlClearCmd,
    GlDrawArraysCmd,
    GlDrawElementsCmd>;

// Top-level Phase 2 GPU3D IPC request/reply types matching `ipc/src/phase2.rs`.
struct CreateContextRequest {
    uint64_t pageId { 0 };
    uint64_t contextId { 0 };
    ApiKind api { ApiKind::WebGpu };
    uint32_t width { 1 };
    uint32_t height { 1 };
    ColorFormat format { ColorFormat::Rgba8Unorm };
    bool premultipliedAlpha { true };
    std::string label;
};

struct DestroyContextRequest {
    uint64_t pageId { 0 };
    uint64_t contextId { 0 };
};

struct SubmitCommandsRequest {
    uint64_t pageId { 0 };
    uint64_t contextId { 0 };
    uint64_t batchSeq { 0 };
    std::vector<CommandRecord> commands;
};

struct PresentFrameRequest {
    uint64_t pageId { 0 };
    uint64_t contextId { 0 };
    uint32_t frameIndex { 0 };
};

struct Reply {
    bool ok { false };
    uint64_t contextId { 0 };
    uint64_t generation { 0 };
    uint32_t errorCode { 0 };
    std::string errorMessage;

    static Reply success(uint64_t contextId, uint64_t generation = 0)
    {
        return Reply { true, contextId, generation, 0u, { } };
    }

    static Reply failure(uint64_t contextId, uint32_t code, std::string message)
    {
        return Reply { false, contextId, 0u, code, std::move(message) };
    }
};

// Typed callback sink routing Process-2 GPU3D commands to MonelWebCoreHost IPC.
class CommandSink {
public:
    virtual ~CommandSink() = default;

    virtual Reply createContext(const CreateContextRequest&) = 0;
    virtual Reply destroyContext(const DestroyContextRequest&) = 0;
    virtual Reply submitCommands(const SubmitCommandsRequest&) = 0;
    virtual Reply presentFrame(const PresentFrameRequest&) = 0;
};

// Convenience callback-backed implementation of CommandSink for easy wiring
// inside MonelWebCoreHost without introducing circular header dependencies.
class CallbackCommandSink final : public CommandSink {
public:
    using CreateContextFn = std::function<Reply(const CreateContextRequest&)>;
    using DestroyContextFn = std::function<Reply(const DestroyContextRequest&)>;
    using SubmitCommandsFn = std::function<Reply(const SubmitCommandsRequest&)>;
    using PresentFrameFn = std::function<Reply(const PresentFrameRequest&)>;

    CallbackCommandSink(
        CreateContextFn createFn,
        DestroyContextFn destroyFn,
        SubmitCommandsFn submitFn,
        PresentFrameFn presentFn);

    Reply createContext(const CreateContextRequest&) override;
    Reply destroyContext(const DestroyContextRequest&) override;
    Reply submitCommands(const SubmitCommandsRequest&) override;
    Reply presentFrame(const PresentFrameRequest&) override;

private:
    CreateContextFn m_createFn;
    DestroyContextFn m_destroyFn;
    SubmitCommandsFn m_submitFn;
    PresentFrameFn m_presentFn;
};

// Bounded WebGL2 command session owned by Process 2, translating WebGL2 state
// and draw operations into validated IPC batches for Process-1 Gpu3dBridge.
class MonelWebGL2Session final {
public:
    MonelWebGL2Session(
        uint64_t pageId,
        uint64_t contextId,
        uint32_t width,
        uint32_t height,
        bool premultipliedAlpha,
        std::shared_ptr<CommandSink> sink);
    ~MonelWebGL2Session();

    MonelWebGL2Session(const MonelWebGL2Session&) = delete;
    MonelWebGL2Session& operator=(const MonelWebGL2Session&) = delete;

    bool isValid() const { return m_alive; }
    uint64_t pageId() const { return m_pageId; }
    uint64_t contextId() const { return m_contextId; }
    uint32_t width() const { return m_width; }
    uint32_t height() const { return m_height; }

    uint64_t createBuffer(uint64_t byteSize, uint32_t usageFlags, const std::string& label = { });
    bool writeBuffer(uint64_t bufferId, uint64_t offset, std::span<const uint8_t> data);
    bool destroyBuffer(uint64_t bufferId);
    uint64_t createShaderModule(const std::string& wgslSource, const std::string& label = { });
    bool viewport(int32_t x, int32_t y, uint32_t width, uint32_t height);
    bool clear(uint32_t mask, float r, float g, float b, float a);
    bool drawArrays(uint32_t mode, int32_t first, uint32_t count);
    bool drawElements(uint32_t mode, uint32_t count, uint32_t indexType, uint64_t byteOffset);

    Reply flush();
    Reply present(uint32_t frameIndex = 0);
    void destroy();

private:
    bool enqueueLocked(CommandRecord&& command);
    Reply flushLocked();

    uint64_t m_pageId { 0 };
    uint64_t m_contextId { 0 };
    uint32_t m_width { 1 };
    uint32_t m_height { 1 };
    bool m_alive { false };
    uint64_t m_nextResourceId { 1 };
    uint64_t m_batchSeq { 0 };
    std::shared_ptr<CommandSink> m_sink;
    std::vector<CommandRecord> m_pendingCommands;
    mutable std::mutex m_mutex;
};

// Self-contained Process-2 factory wiring WebCore's ChromeClient hooks
// (`createGPUForWebGPU` and `createGraphicsContextGL`) to Monel's typed GPU3D
// IPC command sink with zero upstream `WebKit/Source/*` edits.
class MonelGpu3dBridge final {
public:
    MonelGpu3dBridge(uint64_t pageId, std::shared_ptr<CommandSink> sink);
    ~MonelGpu3dBridge() = default;

    MonelGpu3dBridge(const MonelGpu3dBridge&) = delete;
    MonelGpu3dBridge& operator=(const MonelGpu3dBridge&) = delete;

    uint64_t pageId() const { return m_pageId; }

    // Ready for ChromeClient::createGPUForWebGPU() hookup.
    Ref<WebCore::WebGPU::GPU> createGPUForWebGPU() const;

    // Creates a bounded WebGL2 command session routed over CommandSink.
    std::unique_ptr<MonelWebGL2Session> createWebGL2Session(
        uint32_t width,
        uint32_t height,
        bool premultipliedAlpha = true) const;

#if ENABLE(WEBGL)
    // Hook signature matching ChromeClient::createGraphicsContextGL().
    RefPtr<WebCore::GraphicsContextGL> createGraphicsContextGL(
        const WebCore::GraphicsContextGLAttributes&) const;
#endif

private:
    uint64_t m_pageId { 0 };
    std::shared_ptr<CommandSink> m_sink;
    mutable std::atomic<uint64_t> m_nextContextId { 1 };
};

// Convenience free factory for one-line hookup in ChromeClient::createGPUForWebGPU().
Ref<WebCore::WebGPU::GPU> createMonelWebGPU(uint64_t pageId, std::shared_ptr<CommandSink> sink);

} // namespace Monel::Gpu3d
