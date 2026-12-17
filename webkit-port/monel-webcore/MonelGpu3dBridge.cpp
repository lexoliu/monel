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

#include "config.h"
#include "MonelGpu3dBridge.h"

#include <WebCore/WebGPUAdapter.h>
#include <WebCore/WebGPUBindGroup.h>
#include <WebCore/WebGPUBindGroupDescriptor.h>
#include <WebCore/WebGPUBindGroupEntry.h>
#include <WebCore/WebGPUBindGroupLayout.h>
#include <WebCore/WebGPUBuffer.h>
#include <WebCore/WebGPUBufferBinding.h>
#include <WebCore/WebGPUBufferDescriptor.h>
#include <WebCore/WebGPUBufferUsage.h>
#include <WebCore/WebGPUCanvasConfiguration.h>
#include <WebCore/WebGPUColor.h>
#include <WebCore/WebGPUCommandBuffer.h>
#include <WebCore/WebGPUCommandEncoder.h>
#include <WebCore/WebGPUCompilationInfo.h>
#include <WebCore/WebGPUCompilationMessage.h>
#include <WebCore/WebGPUCompositorIntegration.h>
#include <WebCore/WebGPUComputePassEncoder.h>
#include <WebCore/WebGPUComputePipeline.h>
#include <WebCore/WebGPUComputePipelineDescriptor.h>
#include <WebCore/WebGPUDevice.h>
#include <WebCore/WebGPUExternalTexture.h>
#include <WebCore/WebGPUIndexFormat.h>
#include <WebCore/WebGPULoadOp.h>
#include <WebCore/WebGPUPipelineLayout.h>
#include <WebCore/WebGPUPresentationContext.h>
#include <WebCore/WebGPUPresentationContextDescriptor.h>
#include <WebCore/WebGPUPrimitiveTopology.h>
#include <WebCore/WebGPUQuerySet.h>
#include <WebCore/WebGPUQueue.h>
#include <WebCore/WebGPURenderBundle.h>
#include <WebCore/WebGPURenderBundleEncoder.h>
#include <WebCore/WebGPURenderPassDescriptor.h>
#include <WebCore/WebGPURenderPassEncoder.h>
#include <WebCore/WebGPURenderPipeline.h>
#include <WebCore/WebGPURenderPipelineDescriptor.h>
#include <WebCore/WebGPUSampler.h>
#include <WebCore/WebGPUShaderModule.h>
#include <WebCore/WebGPUShaderModuleDescriptor.h>
#include <WebCore/WebGPUSupportedFeatures.h>
#include <WebCore/WebGPUSupportedLimits.h>
#include <WebCore/WebGPUTexture.h>
#include <WebCore/WebGPUTextureFormat.h>
#include <WebCore/WebGPUTextureView.h>
#include <WebCore/WebGPUVertexFormat.h>
#include <WebCore/WebGPUVertexStepMode.h>
#include <WebCore/WebGPUXRBinding.h>

#include <algorithm>
#include <cstring>
#include <utility>
#include <wtf/RefCounted.h>
#include <wtf/text/CString.h>

namespace Monel::Gpu3d {

namespace {

std::string toBoundedUtf8(const WTF::String& text, size_t maxBytes)
{
    if (text.isEmpty())
        return { };
    auto utf8 = text.utf8();
    size_t len = std::min(utf8.length(), maxBytes);
    return std::string(utf8.data(), len);
}

std::string clampLabel(const std::string& label)
{
    if (label.size() <= kMaxLabelBytes)
        return label;
    return label.substr(0, kMaxLabelBytes);
}

uint32_t translateBufferUsage(WebCore::WebGPU::BufferUsageFlags flags)
{
    using WebCore::WebGPU::BufferUsage;
    uint32_t out = 0;
    if (flags & static_cast<uint16_t>(BufferUsage::Vertex))
        out |= static_cast<uint32_t>(Monel::Gpu3d::BufferUsage::Vertex);
    if (flags & static_cast<uint16_t>(BufferUsage::Index))
        out |= static_cast<uint32_t>(Monel::Gpu3d::BufferUsage::Index);
    if (flags & static_cast<uint16_t>(BufferUsage::Uniform))
        out |= static_cast<uint32_t>(Monel::Gpu3d::BufferUsage::Uniform);
    if (flags & static_cast<uint16_t>(BufferUsage::Storage))
        out |= static_cast<uint32_t>(Monel::Gpu3d::BufferUsage::Storage);
    if (flags & static_cast<uint16_t>(BufferUsage::CopySource))
        out |= static_cast<uint32_t>(Monel::Gpu3d::BufferUsage::CopySrc);
    if (flags & static_cast<uint16_t>(BufferUsage::CopyDestination))
        out |= static_cast<uint32_t>(Monel::Gpu3d::BufferUsage::CopyDst);
    return out;
}

PrimitiveTopology translateTopology(WebCore::WebGPU::PrimitiveTopology topology)
{
    using WebCore::WebGPU::PrimitiveTopology;
    switch (topology) {
    case PrimitiveTopology::PointList:
        return Monel::Gpu3d::PrimitiveTopology::PointList;
    case PrimitiveTopology::LineList:
        return Monel::Gpu3d::PrimitiveTopology::LineList;
    case PrimitiveTopology::LineStrip:
        return Monel::Gpu3d::PrimitiveTopology::LineStrip;
    case PrimitiveTopology::TriangleList:
        return Monel::Gpu3d::PrimitiveTopology::TriangleList;
    case PrimitiveTopology::TriangleStrip:
        return Monel::Gpu3d::PrimitiveTopology::TriangleStrip;
    }
    return Monel::Gpu3d::PrimitiveTopology::TriangleList;
}

VertexFormat translateVertexFormat(WebCore::WebGPU::VertexFormat format)
{
    using WebCore::WebGPU::VertexFormat;
    switch (format) {
    case VertexFormat::Float32x2:
        return Monel::Gpu3d::VertexFormat::Float32x2;
    case VertexFormat::Float32x3:
        return Monel::Gpu3d::VertexFormat::Float32x3;
    case VertexFormat::Float32x4:
        return Monel::Gpu3d::VertexFormat::Float32x4;
    case VertexFormat::Unorm8x4:
        return Monel::Gpu3d::VertexFormat::Unorm8x4;
    case VertexFormat::Uint32:
        return Monel::Gpu3d::VertexFormat::Uint32;
    default:
        return Monel::Gpu3d::VertexFormat::Float32x4;
    }
}

IndexFormat translateIndexFormat(WebCore::WebGPU::IndexFormat format)
{
    return format == WebCore::WebGPU::IndexFormat::Uint16
        ? IndexFormat::Uint16
        : IndexFormat::Uint32;
}

ColorFormat translateColorFormat(WebCore::WebGPU::TextureFormat format)
{
    using WebCore::WebGPU::TextureFormat;
    switch (format) {
    case TextureFormat::Bgra8unorm:
        return ColorFormat::Bgra8Unorm;
    case TextureFormat::Rgba16float:
        return ColorFormat::Rgba16Float;
    default:
        return ColorFormat::Rgba8Unorm;
    }
}

Ref<WebCore::WebGPU::SupportedLimits> makeBoundedSupportedLimits()
{
    return WebCore::WebGPU::SupportedLimits::create(
        kMaxSurfaceDimension, // maxTextureDimension1D
        kMaxSurfaceDimension, // maxTextureDimension2D
        256u, // maxTextureDimension3D
        256u, // maxTextureArrayLayers
        4u, // maxBindGroups
        24u, // maxBindGroupsPlusVertexBuffers
        64u, // maxBindingsPerBindGroup
        8u, // maxDynamicUniformBuffersPerPipelineLayout
        4u, // maxDynamicStorageBuffersPerPipelineLayout
        16u, // maxSampledTexturesPerShaderStage
        16u, // maxSamplersPerShaderStage
        8u, // maxStorageBuffersPerShaderStage
        4u, // maxStorageTexturesPerShaderStage
        12u, // maxUniformBuffersPerShaderStage
        65536ull, // maxUniformBufferBindingSize
        kMaxBufferBytes, // maxStorageBufferBindingSize
        256u, // minUniformBufferOffsetAlignment
        256u, // minStorageBufferOffsetAlignment
        8u, // maxVertexBuffers
        kMaxBufferBytes, // maxBufferSize
        16u, // maxVertexAttributes
        2048u, // maxVertexBufferArrayStride
        16u, // maxInterStageShaderVariables
        8u, // maxColorAttachments
        32u, // maxColorAttachmentBytesPerSample
        16384u, // maxComputeWorkgroupStorageSize
        256u, // maxComputeInvocationsPerWorkgroup
        256u, // maxComputeWorkgroupSizeX
        256u, // maxComputeWorkgroupSizeY
        64u, // maxComputeWorkgroupSizeZ
        65535u, // maxComputeWorkgroupsPerDimension
        8u, // maxStorageBuffersInFragmentStage
        4u, // maxStorageTexturesInFragmentStage
        8u, // maxStorageBuffersInVertexStage
        4u // maxStorageTexturesInVertexStage
    );
}

// Shared device state coordinating bounded command submission for one WebGPU context.
class MonelWebGPUContextState final : public std::enable_shared_from_this<MonelWebGPUContextState> {
public:
    MonelWebGPUContextState(uint64_t pageId, uint64_t contextId, std::shared_ptr<CommandSink> sink)
        : m_pageId(pageId)
        , m_contextId(contextId)
        , m_sink(std::move(sink))
    {
    }

    ~MonelWebGPUContextState()
    {
        destroy();
    }

    bool ensureCreated(uint32_t width, uint32_t height, ColorFormat format, bool premultipliedAlpha, const std::string& label)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_destroyed || !m_sink)
            return false;
        if (width == 0 || height == 0 || width > kMaxSurfaceDimension || height > kMaxSurfaceDimension)
            return false;
        if (m_created)
            return true;

        CreateContextRequest req;
        req.pageId = m_pageId;
        req.contextId = m_contextId;
        req.api = ApiKind::WebGpu;
        req.width = width;
        req.height = height;
        req.format = format;
        req.premultipliedAlpha = premultipliedAlpha;
        req.label = clampLabel(label);

        Reply reply = m_sink->createContext(req);
        m_created = reply.ok;
        return m_created;
    }

    uint64_t allocateId()
    {
        return m_nextResourceId.fetch_add(1, std::memory_order_relaxed);
    }

    Reply submitBatch(std::vector<CommandRecord>&& commands)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_destroyed || !m_sink)
            return Reply::failure(m_contextId, 1u, "WebGPU context is destroyed");
        if (!m_created) {
            CreateContextRequest initReq;
            initReq.pageId = m_pageId;
            initReq.contextId = m_contextId;
            initReq.api = ApiKind::WebGpu;
            initReq.width = 1;
            initReq.height = 1;
            initReq.format = ColorFormat::Rgba8Unorm;
            initReq.premultipliedAlpha = true;
            Reply initReply = m_sink->createContext(initReq);
            if (!initReply.ok)
                return initReply;
            m_created = true;
        }
        if (commands.empty())
            return Reply::success(m_contextId);
        if (commands.size() > kMaxCommandsPerBatch)
            return Reply::failure(m_contextId, 2u, "GPU3D command batch exceeds maximum size");

        SubmitCommandsRequest req;
        req.pageId = m_pageId;
        req.contextId = m_contextId;
        req.batchSeq = ++m_batchSeq;
        req.commands = std::move(commands);
        return m_sink->submitCommands(req);
    }

    Reply present(uint32_t frameIndex)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_destroyed || !m_sink || !m_created)
            return Reply::failure(m_contextId, 1u, "WebGPU context is not active");
        PresentFrameRequest req { m_pageId, m_contextId, frameIndex };
        return m_sink->presentFrame(req);
    }

    void destroy()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_destroyed)
            return;
        m_destroyed = true;
        if (m_created && m_sink) {
            DestroyContextRequest req { m_pageId, m_contextId };
            (void)m_sink->destroyContext(req);
            m_created = false;
        }
    }

    uint64_t contextId() const { return m_contextId; }

private:
    uint64_t m_pageId { 0 };
    uint64_t m_contextId { 0 };
    std::shared_ptr<CommandSink> m_sink;
    std::atomic<uint64_t> m_nextResourceId { 1 };
    uint64_t m_batchSeq { 0 };
    bool m_created { false };
    bool m_destroyed { false };
    std::mutex m_mutex;
};

// --- WebCore::WebGPU::* adapter implementations ---

class MonelWebGPUBuffer final : public WebCore::WebGPU::Buffer {
public:
    static Ref<MonelWebGPUBuffer> create(
        std::shared_ptr<MonelWebGPUContextState> state,
        uint64_t id,
        uint64_t size,
        bool mappedAtCreation)
    {
        return adoptRef(*new MonelWebGPUBuffer(std::move(state), id, size, mappedAtCreation));
    }

    uint64_t resourceId() const { return m_id; }

    void mapAsync(WebCore::WebGPU::MapModeFlags, WebCore::WebGPU::Size64, std::optional<WebCore::WebGPU::Size64>, CompletionHandler<void(bool)>&& callback) final
    {
        callback(!m_destroyed);
    }

    void getMappedRange(WebCore::WebGPU::Size64 offset, std::optional<WebCore::WebGPU::Size64> size, NOESCAPE const Function<void(std::span<uint8_t>)>& callback) final
    {
        if (m_destroyed || offset > m_staging.size()) {
            callback({ });
            return;
        }
        size_t len = size ? static_cast<size_t>(*size) : (m_staging.size() - static_cast<size_t>(offset));
        if (static_cast<size_t>(offset) + len > m_staging.size()) {
            callback({ });
            return;
        }
        callback(std::span<uint8_t>(m_staging.data() + static_cast<size_t>(offset), len));
    }

    void unmap() final
    {
        if (m_destroyed || !m_mapped || m_staging.empty())
            return;
        m_mapped = false;
        if (m_staging.size() <= kMaxWriteChunkBytes && (m_staging.size() % 4u) == 0u) {
            std::vector<CommandRecord> batch;
            batch.emplace_back(WriteBufferCmd { m_id, 0u, m_staging });
            (void)m_state->submitBatch(std::move(batch));
        }
    }

    void destroy() final
    {
        if (m_destroyed)
            return;
        m_destroyed = true;
        m_staging.clear();
        std::vector<CommandRecord> batch;
        batch.emplace_back(DestroyBufferCmd { m_id });
        (void)m_state->submitBatch(std::move(batch));
    }

    void generateAValidationError() final { }

    std::span<uint8_t> getBufferContents() final
    {
        return m_staging;
    }

    void copyFrom(std::span<const uint8_t> src, size_t offset) final
    {
        if (m_destroyed || offset + src.size() > m_staging.size())
            return;
        std::memcpy(m_staging.data() + offset, src.data(), src.size());
    }

private:
    MonelWebGPUBuffer(std::shared_ptr<MonelWebGPUContextState> state, uint64_t id, uint64_t size, bool mappedAtCreation)
        : m_state(std::move(state))
        , m_id(id)
        , m_mapped(mappedAtCreation)
    {
        if (mappedAtCreation && size <= kMaxWriteChunkBytes)
            m_staging.resize(static_cast<size_t>(size), 0u);
    }

    void setLabelInternal(const WTF::String&) final { }

    std::shared_ptr<MonelWebGPUContextState> m_state;
    uint64_t m_id { 0 };
    bool m_mapped { false };
    bool m_destroyed { false };
    std::vector<uint8_t> m_staging;
};

class MonelWebGPUShaderModule final : public WebCore::WebGPU::ShaderModule {
public:
    static Ref<MonelWebGPUShaderModule> create(uint64_t id)
    {
        return adoptRef(*new MonelWebGPUShaderModule(id));
    }

    uint64_t resourceId() const { return m_id; }

    void compilationInfo(CompletionHandler<void(Ref<WebCore::WebGPU::CompilationInfo>&&)>&& callback) final
    {
        Vector<Ref<WebCore::WebGPU::CompilationMessage>> messages;
        callback(WebCore::WebGPU::CompilationInfo::create(WTF::move(messages)));
    }

private:
    explicit MonelWebGPUShaderModule(uint64_t id)
        : m_id(id)
    {
    }

    void setLabelInternal(const WTF::String&) final { }

    uint64_t m_id { 0 };
};

class MonelWebGPUBindGroupLayout final : public WebCore::WebGPU::BindGroupLayout {
public:
    static Ref<MonelWebGPUBindGroupLayout> create(uint64_t pipelineId, bool isCompute, uint32_t groupIndex)
    {
        return adoptRef(*new MonelWebGPUBindGroupLayout(pipelineId, isCompute, groupIndex));
    }

    uint64_t pipelineId() const { return m_pipelineId; }
    bool isComputePipeline() const { return m_isCompute; }
    uint32_t groupIndex() const { return m_groupIndex; }

private:
    MonelWebGPUBindGroupLayout(uint64_t pipelineId, bool isCompute, uint32_t groupIndex)
        : m_pipelineId(pipelineId)
        , m_isCompute(isCompute)
        , m_groupIndex(groupIndex)
    {
    }

    void setLabelInternal(const WTF::String&) final { }

    uint64_t m_pipelineId { 0 };
    bool m_isCompute { false };
    uint32_t m_groupIndex { 0 };
};

class MonelWebGPUPipelineLayout final : public WebCore::WebGPU::PipelineLayout {
public:
    static Ref<MonelWebGPUPipelineLayout> create() { return adoptRef(*new MonelWebGPUPipelineLayout()); }

private:
    MonelWebGPUPipelineLayout() = default;
    void setLabelInternal(const WTF::String&) final { }
};

class MonelWebGPUBindGroup final : public WebCore::WebGPU::BindGroup {
public:
    static Ref<MonelWebGPUBindGroup> create(uint64_t id)
    {
        return adoptRef(*new MonelWebGPUBindGroup(id));
    }

    uint64_t resourceId() const { return m_id; }

    bool updateExternalTextures(WebCore::WebGPU::ExternalTexture&) final { return false; }

private:
    explicit MonelWebGPUBindGroup(uint64_t id)
        : m_id(id)
    {
    }

    void setLabelInternal(const WTF::String&) final { }

    uint64_t m_id { 0 };
};

class MonelWebGPURenderPipeline final : public WebCore::WebGPU::RenderPipeline {
public:
    static Ref<MonelWebGPURenderPipeline> create(uint64_t id)
    {
        return adoptRef(*new MonelWebGPURenderPipeline(id));
    }

    uint64_t resourceId() const { return m_id; }

    Ref<WebCore::WebGPU::BindGroupLayout> getBindGroupLayout(uint32_t index) final
    {
        return MonelWebGPUBindGroupLayout::create(m_id, false, index);
    }

private:
    explicit MonelWebGPURenderPipeline(uint64_t id)
        : m_id(id)
    {
    }

    void setLabelInternal(const WTF::String&) final { }

    uint64_t m_id { 0 };
};

class MonelWebGPUComputePipeline final : public WebCore::WebGPU::ComputePipeline {
public:
    static Ref<MonelWebGPUComputePipeline> create(uint64_t id)
    {
        return adoptRef(*new MonelWebGPUComputePipeline(id));
    }

    uint64_t resourceId() const { return m_id; }

    Ref<WebCore::WebGPU::BindGroupLayout> getBindGroupLayout(uint32_t index) final
    {
        return MonelWebGPUBindGroupLayout::create(m_id, true, index);
    }

private:
    explicit MonelWebGPUComputePipeline(uint64_t id)
        : m_id(id)
    {
    }

    void setLabelInternal(const WTF::String&) final { }

    uint64_t m_id { 0 };
};

class MonelWebGPUTextureView final : public WebCore::WebGPU::TextureView {
public:
    static Ref<MonelWebGPUTextureView> create() { return adoptRef(*new MonelWebGPUTextureView()); }

private:
    MonelWebGPUTextureView() = default;
    void setLabelInternal(const WTF::String&) final { }
};

class MonelWebGPUTexture final : public WebCore::WebGPU::Texture {
public:
    static Ref<MonelWebGPUTexture> create() { return adoptRef(*new MonelWebGPUTexture()); }

    RefPtr<WebCore::WebGPU::TextureView> createView(const std::optional<WebCore::WebGPU::TextureViewDescriptor>&) final
    {
        return MonelWebGPUTextureView::create();
    }

    void destroy() final { }
    void undestroy() final { }

private:
    MonelWebGPUTexture() = default;
    void setLabelInternal(const WTF::String&) final { }
};

class MonelWebGPUSampler final : public WebCore::WebGPU::Sampler {
public:
    static Ref<MonelWebGPUSampler> create() { return adoptRef(*new MonelWebGPUSampler()); }

private:
    MonelWebGPUSampler() = default;
    void setLabelInternal(const WTF::String&) final { }
};

class MonelWebGPUExternalTexture final : public WebCore::WebGPU::ExternalTexture {
public:
    static Ref<MonelWebGPUExternalTexture> create() { return adoptRef(*new MonelWebGPUExternalTexture()); }

    void destroy() final { }
    void undestroy() final { }
#if PLATFORM(COCOA)
    void updateExternalTexture(CVPixelBufferRef) final { }
#endif

private:
    MonelWebGPUExternalTexture() = default;
    void setLabelInternal(const WTF::String&) final { }
};

class MonelWebGPUQuerySet final : public WebCore::WebGPU::QuerySet {
public:
    static Ref<MonelWebGPUQuerySet> create() { return adoptRef(*new MonelWebGPUQuerySet()); }

    void destroy() final { }

private:
    MonelWebGPUQuerySet() = default;
    void setLabelInternal(const WTF::String&) final { }
};

class MonelWebGPURenderBundle final : public WebCore::WebGPU::RenderBundle {
public:
    static Ref<MonelWebGPURenderBundle> create() { return adoptRef(*new MonelWebGPURenderBundle()); }

private:
    MonelWebGPURenderBundle() = default;
    void setLabelInternal(const WTF::String&) final { }
};

class MonelWebGPURenderBundleEncoder final : public WebCore::WebGPU::RenderBundleEncoder {
public:
    static Ref<MonelWebGPURenderBundleEncoder> create() { return adoptRef(*new MonelWebGPURenderBundleEncoder()); }

    void setPipeline(const WebCore::WebGPU::RenderPipeline&) final { }
    void setIndexBuffer(const WebCore::WebGPU::Buffer&, WebCore::WebGPU::IndexFormat, WebCore::WebGPU::Size64, std::optional<WebCore::WebGPU::Size64>) final { }
    void setVertexBuffer(WebCore::WebGPU::Index32, const WebCore::WebGPU::Buffer*, WebCore::WebGPU::Size64, std::optional<WebCore::WebGPU::Size64>) final { }
    void draw(WebCore::WebGPU::Size32, WebCore::WebGPU::Size32, WebCore::WebGPU::Size32, WebCore::WebGPU::Size32) final { }
    void drawIndexed(WebCore::WebGPU::Size32, WebCore::WebGPU::Size32, WebCore::WebGPU::Size32, WebCore::WebGPU::SignedOffset32, WebCore::WebGPU::Size32) final { }
    void drawIndirect(const WebCore::WebGPU::Buffer&, WebCore::WebGPU::Size64) final { }
    void drawIndexedIndirect(const WebCore::WebGPU::Buffer&, WebCore::WebGPU::Size64) final { }
    void setBindGroup(WebCore::WebGPU::Index32, const WebCore::WebGPU::BindGroup*, std::optional<Vector<WebCore::WebGPU::BufferDynamicOffset>>&&) final { }
    void setBindGroup(WebCore::WebGPU::Index32, const WebCore::WebGPU::BindGroup*, std::span<const uint32_t>, WebCore::WebGPU::Size64, WebCore::WebGPU::Size32) final { }
    void pushDebugGroup(WTF::String&&) final { }
    void popDebugGroup() final { }
    void insertDebugMarker(WTF::String&&) final { }

    RefPtr<WebCore::WebGPU::RenderBundle> finish(const WebCore::WebGPU::RenderBundleDescriptor&) final
    {
        return MonelWebGPURenderBundle::create();
    }

private:
    MonelWebGPURenderBundleEncoder() = default;
    void setLabelInternal(const WTF::String&) final { }
};

class MonelWebGPUCommandBuffer final : public WebCore::WebGPU::CommandBuffer {
public:
    static Ref<MonelWebGPUCommandBuffer> create(std::vector<CommandRecord>&& commands)
    {
        return adoptRef(*new MonelWebGPUCommandBuffer(std::move(commands)));
    }

    std::vector<CommandRecord> takeCommands()
    {
        return std::move(m_commands);
    }

private:
    explicit MonelWebGPUCommandBuffer(std::vector<CommandRecord>&& commands)
        : m_commands(std::move(commands))
    {
    }

    void setLabelInternal(const WTF::String&) final { }

    std::vector<CommandRecord> m_commands;
};

class MonelWebGPURenderPassEncoder final : public WebCore::WebGPU::RenderPassEncoder {
public:
    static Ref<MonelWebGPURenderPassEncoder> create(std::shared_ptr<std::vector<CommandRecord>> sink)
    {
        return adoptRef(*new MonelWebGPURenderPassEncoder(std::move(sink)));
    }

    void setPipeline(const WebCore::WebGPU::RenderPipeline& pipeline) final
    {
        const auto& impl = static_cast<const MonelWebGPURenderPipeline&>(pipeline);
        push(RenderPassSetPipelineCmd { impl.resourceId() });
    }

    void setIndexBuffer(const WebCore::WebGPU::Buffer& buffer, WebCore::WebGPU::IndexFormat format, WebCore::WebGPU::Size64 offset, std::optional<WebCore::WebGPU::Size64> size) final
    {
        const auto& impl = static_cast<const MonelWebGPUBuffer&>(buffer);
        push(RenderPassSetIndexBufferCmd { impl.resourceId(), translateIndexFormat(format), offset, size });
    }

    void setVertexBuffer(WebCore::WebGPU::Index32 slot, const WebCore::WebGPU::Buffer* buffer, WebCore::WebGPU::Size64 offset, std::optional<WebCore::WebGPU::Size64> size) final
    {
        if (!buffer)
            return;
        const auto& impl = static_cast<const MonelWebGPUBuffer&>(*buffer);
        push(RenderPassSetVertexBufferCmd { slot, impl.resourceId(), offset, size });
    }

    void draw(WebCore::WebGPU::Size32 vertexCount, WebCore::WebGPU::Size32 instanceCount, WebCore::WebGPU::Size32 firstVertex, WebCore::WebGPU::Size32 firstInstance) final
    {
        push(RenderPassDrawCmd { vertexCount, instanceCount, firstVertex, firstInstance });
    }

    void drawIndexed(WebCore::WebGPU::Size32 indexCount, WebCore::WebGPU::Size32 instanceCount, WebCore::WebGPU::Size32 firstIndex, WebCore::WebGPU::SignedOffset32 baseVertex, WebCore::WebGPU::Size32 firstInstance) final
    {
        push(RenderPassDrawIndexedCmd { indexCount, instanceCount, firstIndex, baseVertex, firstInstance });
    }

    void drawIndirect(const WebCore::WebGPU::Buffer&, WebCore::WebGPU::Size64) final { }
    void drawIndexedIndirect(const WebCore::WebGPU::Buffer&, WebCore::WebGPU::Size64) final { }

    void setBindGroup(WebCore::WebGPU::Index32 index, const WebCore::WebGPU::BindGroup* group, std::optional<Vector<WebCore::WebGPU::BufferDynamicOffset>>&&) final
    {
        if (!group)
            return;
        const auto& impl = static_cast<const MonelWebGPUBindGroup&>(*group);
        push(RenderPassSetBindGroupCmd { index, impl.resourceId() });
    }

    void setBindGroup(WebCore::WebGPU::Index32 index, const WebCore::WebGPU::BindGroup* group, std::span<const uint32_t>, WebCore::WebGPU::Size64, WebCore::WebGPU::Size32) final
    {
        if (!group)
            return;
        const auto& impl = static_cast<const MonelWebGPUBindGroup&>(*group);
        push(RenderPassSetBindGroupCmd { index, impl.resourceId() });
    }

    void pushDebugGroup(WTF::String&&) final { }
    void popDebugGroup() final { }
    void insertDebugMarker(WTF::String&&) final { }

    void setViewport(float x, float y, float width, float height, float minDepth, float maxDepth) final
    {
        push(RenderPassSetViewportCmd { x, y, width, height, minDepth, maxDepth });
    }

    void setScissorRect(WebCore::WebGPU::IntegerCoordinate x, WebCore::WebGPU::IntegerCoordinate y, WebCore::WebGPU::IntegerCoordinate width, WebCore::WebGPU::IntegerCoordinate height) final
    {
        push(RenderPassSetScissorRectCmd { x, y, width, height });
    }

    void setBlendConstant(WebCore::WebGPU::Color) final { }
    void setStencilReference(WebCore::WebGPU::StencilValue) final { }
    void beginOcclusionQuery(WebCore::WebGPU::Size32) final { }
    void endOcclusionQuery() final { }
    void executeBundles(Vector<Ref<WebCore::WebGPU::RenderBundle>>&&) final { }

    void end() final
    {
        if (m_ended)
            return;
        m_ended = true;
        push(EndRenderPassCmd { });
    }

private:
    explicit MonelWebGPURenderPassEncoder(std::shared_ptr<std::vector<CommandRecord>> sink)
        : m_commands(std::move(sink))
    {
    }

    void push(CommandRecord&& record)
    {
        if (m_commands && m_commands->size() < kMaxCommandsPerBatch)
            m_commands->push_back(std::move(record));
    }

    void setLabelInternal(const WTF::String&) final { }

    std::shared_ptr<std::vector<CommandRecord>> m_commands;
    bool m_ended { false };
};

class MonelWebGPUComputePassEncoder final : public WebCore::WebGPU::ComputePassEncoder {
public:
    static Ref<MonelWebGPUComputePassEncoder> create(std::shared_ptr<std::vector<CommandRecord>> sink)
    {
        return adoptRef(*new MonelWebGPUComputePassEncoder(std::move(sink)));
    }

    void setPipeline(const WebCore::WebGPU::ComputePipeline& pipeline) final
    {
        const auto& impl = static_cast<const MonelWebGPUComputePipeline&>(pipeline);
        push(ComputePassSetPipelineCmd { impl.resourceId() });
    }

    void dispatch(WebCore::WebGPU::Size32 x, WebCore::WebGPU::Size32 y, WebCore::WebGPU::Size32 z) final
    {
        push(ComputePassDispatchCmd { x, y, z });
    }

    void dispatchIndirect(const WebCore::WebGPU::Buffer&, WebCore::WebGPU::Size64) final { }

    void end() final
    {
        if (m_ended)
            return;
        m_ended = true;
        push(EndComputePassCmd { });
    }

    void setBindGroup(WebCore::WebGPU::Index32 index, const WebCore::WebGPU::BindGroup* group, std::optional<Vector<WebCore::WebGPU::BufferDynamicOffset>>&&) final
    {
        if (!group)
            return;
        const auto& impl = static_cast<const MonelWebGPUBindGroup&>(*group);
        push(ComputePassSetBindGroupCmd { index, impl.resourceId() });
    }

    void setBindGroup(WebCore::WebGPU::Index32 index, const WebCore::WebGPU::BindGroup* group, std::span<const uint32_t>, WebCore::WebGPU::Size64, WebCore::WebGPU::Size32) final
    {
        if (!group)
            return;
        const auto& impl = static_cast<const MonelWebGPUBindGroup&>(*group);
        push(ComputePassSetBindGroupCmd { index, impl.resourceId() });
    }

    void pushDebugGroup(WTF::String&&) final { }
    void popDebugGroup() final { }
    void insertDebugMarker(WTF::String&&) final { }

private:
    explicit MonelWebGPUComputePassEncoder(std::shared_ptr<std::vector<CommandRecord>> sink)
        : m_commands(std::move(sink))
    {
    }

    void push(CommandRecord&& record)
    {
        if (m_commands && m_commands->size() < kMaxCommandsPerBatch)
            m_commands->push_back(std::move(record));
    }

    void setLabelInternal(const WTF::String&) final { }

    std::shared_ptr<std::vector<CommandRecord>> m_commands;
    bool m_ended { false };
};

class MonelWebGPUCommandEncoder final : public WebCore::WebGPU::CommandEncoder {
public:
    static Ref<MonelWebGPUCommandEncoder> create()
    {
        return adoptRef(*new MonelWebGPUCommandEncoder());
    }

    RefPtr<WebCore::WebGPU::RenderPassEncoder> beginRenderPass(const WebCore::WebGPU::RenderPassDescriptor& desc) final
    {
        BeginRenderPassCmd beginCmd;
        if (!desc.colorAttachments.isEmpty() && desc.colorAttachments[0].has_value()) {
            const auto& att = *desc.colorAttachments[0];
            if (att.loadOp == WebCore::WebGPU::LoadOp::Clear) {
                beginCmd.hasClearColor = true;
                if (att.clearValue.has_value()) {
                    WTF::switchOn(
                        *att.clearValue,
                        [&](const WebCore::WebGPU::ColorDict& dict) {
                            beginCmd.clearR = dict.r;
                            beginCmd.clearG = dict.g;
                            beginCmd.clearB = dict.b;
                            beginCmd.clearA = dict.a;
                        },
                        [&](const Vector<double>& vec) {
                            if (vec.size() >= 4) {
                                beginCmd.clearR = vec[0];
                                beginCmd.clearG = vec[1];
                                beginCmd.clearB = vec[2];
                                beginCmd.clearA = vec[3];
                            }
                        });
                }
            }
        }
        if (m_commands->size() < kMaxCommandsPerBatch)
            m_commands->push_back(beginCmd);
        return MonelWebGPURenderPassEncoder::create(m_commands);
    }

    RefPtr<WebCore::WebGPU::ComputePassEncoder> beginComputePass(const std::optional<WebCore::WebGPU::ComputePassDescriptor>&) final
    {
        if (m_commands->size() < kMaxCommandsPerBatch)
            m_commands->push_back(BeginComputePassCmd { });
        return MonelWebGPUComputePassEncoder::create(m_commands);
    }

    void copyBufferToBuffer(
        const WebCore::WebGPU::Buffer& source,
        WebCore::WebGPU::Size64 sourceOffset,
        const WebCore::WebGPU::Buffer& destination,
        WebCore::WebGPU::Size64 destinationOffset,
        WebCore::WebGPU::Size64 size) final
    {
        if (m_commands->size() >= kMaxCommandsPerBatch)
            return;
        const auto& srcImpl = static_cast<const MonelWebGPUBuffer&>(source);
        const auto& dstImpl = static_cast<const MonelWebGPUBuffer&>(destination);
        m_commands->push_back(CopyBufferToBufferCmd {
            srcImpl.resourceId(),
            sourceOffset,
            dstImpl.resourceId(),
            destinationOffset,
            size,
        });
    }

    void copyBufferToTexture(const WebCore::WebGPU::ImageCopyBuffer&, const WebCore::WebGPU::ImageCopyTexture&, const WebCore::WebGPU::Extent3D&) final { }
    void copyTextureToBuffer(const WebCore::WebGPU::ImageCopyTexture&, const WebCore::WebGPU::ImageCopyBuffer&, const WebCore::WebGPU::Extent3D&) final { }
    void copyTextureToTexture(const WebCore::WebGPU::ImageCopyTexture&, const WebCore::WebGPU::ImageCopyTexture&, const WebCore::WebGPU::Extent3D&) final { }
    void clearBuffer(const WebCore::WebGPU::Buffer&, WebCore::WebGPU::Size64, std::optional<WebCore::WebGPU::Size64>) final { }
    void pushDebugGroup(WTF::String&&) final { }
    void popDebugGroup() final { }
    void insertDebugMarker(WTF::String&&) final { }
    void writeTimestamp(const WebCore::WebGPU::QuerySet&, WebCore::WebGPU::Size32) final { }
    void resolveQuerySet(const WebCore::WebGPU::QuerySet&, WebCore::WebGPU::Size32, WebCore::WebGPU::Size32, const WebCore::WebGPU::Buffer&, WebCore::WebGPU::Size64) final { }

    RefPtr<WebCore::WebGPU::CommandBuffer> finish(const WebCore::WebGPU::CommandBufferDescriptor&) final
    {
        std::vector<CommandRecord> finished = std::move(*m_commands);
        m_commands = std::make_shared<std::vector<CommandRecord>>();
        return MonelWebGPUCommandBuffer::create(std::move(finished));
    }

private:
    MonelWebGPUCommandEncoder()
        : m_commands(std::make_shared<std::vector<CommandRecord>>())
    {
    }

    void setLabelInternal(const WTF::String&) final { }

    std::shared_ptr<std::vector<CommandRecord>> m_commands;
};

class MonelWebGPUQueue final : public WebCore::WebGPU::Queue {
public:
    static Ref<MonelWebGPUQueue> create(std::shared_ptr<MonelWebGPUContextState> state)
    {
        return adoptRef(*new MonelWebGPUQueue(std::move(state)));
    }

    void submit(Vector<Ref<WebCore::WebGPU::CommandBuffer>>&& commandBuffers) final
    {
        std::vector<CommandRecord> combined;
        for (auto& buffer : commandBuffers) {
            auto& impl = static_cast<MonelWebGPUCommandBuffer&>(buffer.get());
            auto cmds = impl.takeCommands();
            if (combined.size() + cmds.size() > kMaxCommandsPerBatch)
                break;
            combined.insert(combined.end(), std::make_move_iterator(cmds.begin()), std::make_move_iterator(cmds.end()));
        }
        if (!combined.empty())
            (void)m_state->submitBatch(std::move(combined));
    }

    void onSubmittedWorkDone(CompletionHandler<void()>&& callback) final
    {
        callback();
    }

    void writeBuffer(
        const WebCore::WebGPU::Buffer& buffer,
        WebCore::WebGPU::Size64 bufferOffset,
        std::span<const uint8_t> source,
        WebCore::WebGPU::Size64 dataOffset,
        std::optional<WebCore::WebGPU::Size64> size) final
    {
        if (dataOffset > source.size())
            return;
        size_t byteLen = size ? static_cast<size_t>(*size) : (source.size() - static_cast<size_t>(dataOffset));
        if (byteLen == 0 || static_cast<size_t>(dataOffset) + byteLen > source.size())
            return;
        if (byteLen > kMaxWriteChunkBytes || (byteLen % 4u) != 0u || (bufferOffset % 4u) != 0u)
            return;

        const auto& impl = static_cast<const MonelWebGPUBuffer&>(buffer);
        WriteBufferCmd cmd;
        cmd.bufferId = impl.resourceId();
        cmd.offset = bufferOffset;
        cmd.data.assign(
            source.begin() + static_cast<std::ptrdiff_t>(dataOffset),
            source.begin() + static_cast<std::ptrdiff_t>(dataOffset + byteLen));

        std::vector<CommandRecord> batch;
        batch.push_back(std::move(cmd));
        (void)m_state->submitBatch(std::move(batch));
    }

    void writeTexture(const WebCore::WebGPU::ImageCopyTexture&, std::span<const uint8_t>, const WebCore::WebGPU::ImageDataLayout&, const WebCore::WebGPU::Extent3D&) final { }

    void writeBufferNoCopy(
        const WebCore::WebGPU::Buffer& buffer,
        WebCore::WebGPU::Size64 bufferOffset,
        std::span<uint8_t> source,
        WebCore::WebGPU::Size64 dataOffset,
        std::optional<WebCore::WebGPU::Size64> size) final
    {
        writeBuffer(buffer, bufferOffset, std::span<const uint8_t>(source.data(), source.size()), dataOffset, size);
    }

    void writeTexture(const WebCore::WebGPU::ImageCopyTexture&, std::span<uint8_t>, const WebCore::WebGPU::ImageDataLayout&, const WebCore::WebGPU::Extent3D&) final { }
    void copyExternalImageToTexture(const WebCore::WebGPU::ImageCopyExternalImage&, const WebCore::WebGPU::ImageCopyTextureTagged&, const WebCore::WebGPU::Extent3D&) final { }

    RefPtr<WebCore::NativeImage> getNativeImage(WebCore::VideoFrame&) final
    {
        return nullptr;
    }

private:
    explicit MonelWebGPUQueue(std::shared_ptr<MonelWebGPUContextState> state)
        : m_state(std::move(state))
    {
    }

    void setLabelInternal(const WTF::String&) final { }

    std::shared_ptr<MonelWebGPUContextState> m_state;
};

class MonelWebGPUDevice final : public WebCore::WebGPU::Device {
public:
    static Ref<MonelWebGPUDevice> create(
        std::shared_ptr<MonelWebGPUContextState> state,
        Ref<WebCore::WebGPU::SupportedFeatures>&& features,
        Ref<WebCore::WebGPU::SupportedLimits>&& limits)
    {
        return adoptRef(*new MonelWebGPUDevice(std::move(state), WTF::move(features), WTF::move(limits)));
    }

    std::shared_ptr<MonelWebGPUContextState> contextState() const { return m_state; }

    Ref<WebCore::WebGPU::Queue> queue() final { return m_queue; }

    void destroy() final
    {
        m_state->destroy();
    }

    RefPtr<WebCore::WebGPU::XRBinding> createXRBinding() final
    {
        return nullptr;
    }

    RefPtr<WebCore::WebGPU::Buffer> createBuffer(const WebCore::WebGPU::BufferDescriptor& desc) final
    {
        uint32_t usage = translateBufferUsage(desc.usage);
        if (desc.size == 0 || desc.size > kMaxBufferBytes || (desc.size % 4u) != 0u || usage == 0)
            return nullptr;
        uint64_t bufferId = m_state->allocateId();
        std::vector<CommandRecord> batch;
        batch.emplace_back(CreateBufferCmd {
            bufferId,
            desc.size,
            usage,
            toBoundedUtf8(desc.label, kMaxLabelBytes),
        });
        Reply reply = m_state->submitBatch(std::move(batch));
        if (!reply.ok)
            return nullptr;
        return MonelWebGPUBuffer::create(m_state, bufferId, desc.size, desc.mappedAtCreation);
    }

    RefPtr<WebCore::WebGPU::Texture> createTexture(const WebCore::WebGPU::TextureDescriptor&) final
    {
        return MonelWebGPUTexture::create();
    }

    RefPtr<WebCore::WebGPU::Sampler> createSampler(const WebCore::WebGPU::SamplerDescriptor&) final
    {
        return MonelWebGPUSampler::create();
    }

    RefPtr<WebCore::WebGPU::ExternalTexture> importExternalTexture(const WebCore::WebGPU::ExternalTextureDescriptor&) final
    {
        return MonelWebGPUExternalTexture::create();
    }

#if PLATFORM(COCOA) && ENABLE(VIDEO)
    void updateExternalTexture(const WebCore::WebGPU::ExternalTexture&, const WebCore::MediaPlayerIdentifier&) final { }
#endif

    RefPtr<WebCore::WebGPU::BindGroupLayout> createBindGroupLayout(const WebCore::WebGPU::BindGroupLayoutDescriptor&) final
    {
        return MonelWebGPUBindGroupLayout::create(0u, false, 0u);
    }

    RefPtr<WebCore::WebGPU::PipelineLayout> createPipelineLayout(const WebCore::WebGPU::PipelineLayoutDescriptor&) final
    {
        return MonelWebGPUPipelineLayout::create();
    }

    RefPtr<WebCore::WebGPU::BindGroup> createBindGroup(const WebCore::WebGPU::BindGroupDescriptor& desc) final
    {
        const auto& layoutImpl = static_cast<const MonelWebGPUBindGroupLayout&>(desc.layout.get());
        CreateBindGroupCmd cmd;
        cmd.bindGroupId = m_state->allocateId();
        cmd.pipelineId = layoutImpl.pipelineId();
        cmd.isComputePipeline = layoutImpl.isComputePipeline();
        cmd.groupIndex = layoutImpl.groupIndex();
        cmd.label = toBoundedUtf8(desc.label, kMaxLabelBytes);

        for (const auto& entry : desc.entries) {
            if (auto* bufBinding = std::get_if<WebCore::WebGPU::BufferBinding>(&entry.resource)) {
                const auto& bufImpl = static_cast<const MonelWebGPUBuffer&>(bufBinding->buffer.get());
                cmd.entries.push_back(BufferBindingRecord {
                    entry.binding,
                    bufImpl.resourceId(),
                    bufBinding->offset,
                    bufBinding->size,
                });
            }
        }

        uint64_t bindGroupId = cmd.bindGroupId;
        std::vector<CommandRecord> batch;
        batch.push_back(std::move(cmd));
        Reply reply = m_state->submitBatch(std::move(batch));
        if (!reply.ok)
            return nullptr;
        return MonelWebGPUBindGroup::create(bindGroupId);
    }

    RefPtr<WebCore::WebGPU::ShaderModule> createShaderModule(const WebCore::WebGPU::ShaderModuleDescriptor& desc) final
    {
        auto utf8 = desc.code.utf8();
        if (utf8.length() == 0 || utf8.length() > kMaxShaderSourceBytes)
            return nullptr;
        std::string source(utf8.data(), utf8.length());
        if (source.find('\0') != std::string::npos)
            return nullptr;

        uint64_t shaderId = m_state->allocateId();
        std::vector<CommandRecord> batch;
        batch.emplace_back(CreateShaderModuleCmd {
            shaderId,
            std::move(source),
            toBoundedUtf8(desc.label, kMaxLabelBytes),
        });
        Reply reply = m_state->submitBatch(std::move(batch));
        if (!reply.ok)
            return nullptr;
        return MonelWebGPUShaderModule::create(shaderId);
    }

    RefPtr<WebCore::WebGPU::ComputePipeline> createComputePipeline(const WebCore::WebGPU::ComputePipelineDescriptor& desc) final
    {
        const auto& shaderImpl = static_cast<const MonelWebGPUShaderModule&>(desc.compute.module.get());
        std::string entryPoint = toBoundedUtf8(desc.compute.entryPoint, kMaxLabelBytes);
        if (entryPoint.empty())
            return nullptr;

        uint64_t pipelineId = m_state->allocateId();
        std::vector<CommandRecord> batch;
        batch.emplace_back(CreateComputePipelineCmd {
            pipelineId,
            shaderImpl.resourceId(),
            std::move(entryPoint),
            toBoundedUtf8(desc.label, kMaxLabelBytes),
        });
        Reply reply = m_state->submitBatch(std::move(batch));
        if (!reply.ok)
            return nullptr;
        return MonelWebGPUComputePipeline::create(pipelineId);
    }

    RefPtr<WebCore::WebGPU::RenderPipeline> createRenderPipeline(const WebCore::WebGPU::RenderPipelineDescriptor& desc) final
    {
        if (!desc.fragment.has_value())
            return nullptr;
        const auto& vsImpl = static_cast<const MonelWebGPUShaderModule&>(desc.vertex.module.get());
        const auto& fsImpl = static_cast<const MonelWebGPUShaderModule&>(desc.fragment->module.get());

        CreateRenderPipelineCmd cmd;
        cmd.pipelineId = m_state->allocateId();
        cmd.vertexShaderId = vsImpl.resourceId();
        cmd.vertexEntryPoint = toBoundedUtf8(desc.vertex.entryPoint, kMaxLabelBytes);
        cmd.fragmentShaderId = fsImpl.resourceId();
        cmd.fragmentEntryPoint = toBoundedUtf8(desc.fragment->entryPoint, kMaxLabelBytes);
        cmd.topology = desc.primitive ? translateTopology(desc.primitive->topology) : PrimitiveTopology::TriangleList;
        cmd.label = toBoundedUtf8(desc.label, kMaxLabelBytes);

        for (const auto& optLayout : desc.vertex.buffers) {
            if (!optLayout.has_value())
                continue;
            VertexBufferLayoutRecord layoutRec;
            layoutRec.arrayStride = optLayout->arrayStride;
            layoutRec.stepPerInstance = optLayout->stepMode == WebCore::WebGPU::VertexStepMode::Instance;
            for (const auto& attr : optLayout->attributes) {
                layoutRec.attributes.push_back(VertexAttributeRecord {
                    translateVertexFormat(attr.format),
                    attr.offset,
                    attr.shaderLocation,
                });
            }
            cmd.vertexBuffers.push_back(std::move(layoutRec));
        }

        uint64_t pipelineId = cmd.pipelineId;
        std::vector<CommandRecord> batch;
        batch.push_back(std::move(cmd));
        Reply reply = m_state->submitBatch(std::move(batch));
        if (!reply.ok)
            return nullptr;
        return MonelWebGPURenderPipeline::create(pipelineId);
    }

    void createComputePipelineAsync(const WebCore::WebGPU::ComputePipelineDescriptor& desc, CompletionHandler<void(RefPtr<WebCore::WebGPU::ComputePipeline>&&, WTF::String&&)>&& callback) final
    {
        auto pipeline = createComputePipeline(desc);
        WTF::String error = pipeline ? WTF::String() : WTF::String::fromLatin1("Failed to create compute pipeline");
        callback(WTF::move(pipeline), WTF::move(error));
    }

    void createRenderPipelineAsync(const WebCore::WebGPU::RenderPipelineDescriptor& desc, CompletionHandler<void(RefPtr<WebCore::WebGPU::RenderPipeline>&&, WTF::String&&)>&& callback) final
    {
        auto pipeline = createRenderPipeline(desc);
        WTF::String error = pipeline ? WTF::String() : WTF::String::fromLatin1("Failed to create render pipeline");
        callback(WTF::move(pipeline), WTF::move(error));
    }

    RefPtr<WebCore::WebGPU::CommandEncoder> createCommandEncoder(const std::optional<WebCore::WebGPU::CommandEncoderDescriptor>&) final
    {
        return MonelWebGPUCommandEncoder::create();
    }

    RefPtr<WebCore::WebGPU::RenderBundleEncoder> createRenderBundleEncoder(const WebCore::WebGPU::RenderBundleEncoderDescriptor&) final
    {
        return MonelWebGPURenderBundleEncoder::create();
    }

    RefPtr<WebCore::WebGPU::QuerySet> createQuerySet(const WebCore::WebGPU::QuerySetDescriptor&) final
    {
        return MonelWebGPUQuerySet::create();
    }

    void pushErrorScope(WebCore::WebGPU::ErrorFilter) final { }

    void popErrorScope(CompletionHandler<void(bool, std::optional<WebCore::WebGPU::Error>&&)>&& callback) final
    {
        callback(true, std::nullopt);
    }

    void resolveUncapturedErrorEvent(CompletionHandler<void(bool, std::optional<WebCore::WebGPU::Error>&&)>&& callback) final
    {
        callback(false, std::nullopt);
    }

    void resolveDeviceLostPromise(CompletionHandler<void(WebCore::WebGPU::DeviceLostReason)>&& callback) final
    {
        callback(WebCore::WebGPU::DeviceLostReason::Destroyed);
    }

    Ref<WebCore::WebGPU::CommandEncoder> invalidCommandEncoder() final
    {
        return MonelWebGPUCommandEncoder::create();
    }

    Ref<WebCore::WebGPU::CommandBuffer> invalidCommandBuffer() final
    {
        return MonelWebGPUCommandBuffer::create({ });
    }

    Ref<WebCore::WebGPU::RenderPassEncoder> invalidRenderPassEncoder() final
    {
        return MonelWebGPURenderPassEncoder::create(std::make_shared<std::vector<CommandRecord>>());
    }

    Ref<WebCore::WebGPU::ComputePassEncoder> invalidComputePassEncoder() final
    {
        return MonelWebGPUComputePassEncoder::create(std::make_shared<std::vector<CommandRecord>>());
    }

    void pauseAllErrorReporting(bool) final { }

    Ref<WebCore::WebGPU::BindGroupLayout> emptyBindGroupLayout() const final
    {
        return MonelWebGPUBindGroupLayout::create(0u, false, 0u);
    }

private:
    MonelWebGPUDevice(
        std::shared_ptr<MonelWebGPUContextState> state,
        Ref<WebCore::WebGPU::SupportedFeatures>&& features,
        Ref<WebCore::WebGPU::SupportedLimits>&& limits)
        : WebCore::WebGPU::Device(WTF::move(features), WTF::move(limits))
        , m_state(state)
        , m_queue(MonelWebGPUQueue::create(std::move(state)))
    {
    }

    void setLabelInternal(const WTF::String&) final { }

    std::shared_ptr<MonelWebGPUContextState> m_state;
    Ref<MonelWebGPUQueue> m_queue;
};

class MonelWebGPUAdapter final : public WebCore::WebGPU::Adapter {
public:
    static Ref<MonelWebGPUAdapter> create(
        uint64_t pageId,
        std::shared_ptr<CommandSink> sink,
        std::shared_ptr<std::atomic<uint64_t>> nextContextId)
    {
        auto features = WebCore::WebGPU::SupportedFeatures::create(Vector<WTF::String> { });
        auto limits = makeBoundedSupportedLimits();
        return adoptRef(*new MonelWebGPUAdapter(
            pageId,
            std::move(sink),
            std::move(nextContextId),
            WTF::move(features),
            WTF::move(limits)));
    }

    bool xrCompatible() final { return false; }

    void requestDevice(const WebCore::WebGPU::DeviceDescriptor& desc, CompletionHandler<void(RefPtr<WebCore::WebGPU::Device>&&)>&& callback) final
    {
        uint64_t contextId = m_nextContextId->fetch_add(1, std::memory_order_relaxed);
        auto state = std::make_shared<MonelWebGPUContextState>(m_pageId, contextId, m_sink);
        auto deviceFeatures = WebCore::WebGPU::SupportedFeatures::clone(features());
        auto deviceLimits = WebCore::WebGPU::SupportedLimits::clone(limits());
        auto device = MonelWebGPUDevice::create(std::move(state), WTF::move(deviceFeatures), WTF::move(deviceLimits));
        if (!desc.label.isEmpty())
            device->setLabel(WTF::String(desc.label));
        callback(WTF::move(device));
    }

private:
    MonelWebGPUAdapter(
        uint64_t pageId,
        std::shared_ptr<CommandSink> sink,
        std::shared_ptr<std::atomic<uint64_t>> nextContextId,
        Ref<WebCore::WebGPU::SupportedFeatures>&& features,
        Ref<WebCore::WebGPU::SupportedLimits>&& limits)
        : WebCore::WebGPU::Adapter(WTF::String::fromLatin1("Monel wgpu SharedDevice"), features.get(), limits.get(), false, 0u, 0u)
        , m_pageId(pageId)
        , m_sink(std::move(sink))
        , m_nextContextId(std::move(nextContextId))
    {
    }

    uint64_t m_pageId { 0 };
    std::shared_ptr<CommandSink> m_sink;
    std::shared_ptr<std::atomic<uint64_t>> m_nextContextId;
};

class MonelWebGPUCompositorIntegration final : public WebCore::WebGPU::CompositorIntegration {
public:
    static Ref<MonelWebGPUCompositorIntegration> create()
    {
        return adoptRef(*new MonelWebGPUCompositorIntegration());
    }

#if PLATFORM(COCOA)
    Vector<MachSendRight> recreateRenderBuffers(int, int, WebCore::DestinationColorSpace&&, WebCore::AlphaPremultiplication, WebCore::WebGPU::TextureFormat, unsigned, WebCore::WebGPU::Device&) final
    {
        return { };
    }
#endif

    void prepareForDisplay(uint32_t, CompletionHandler<void()>&& callback) final
    {
        callback();
    }

    void withDisplayBufferAsNativeImage(uint32_t, Function<void(WebCore::NativeImage*)> callback) final
    {
        callback(nullptr);
    }

    void paintCompositedResultsToCanvas(WebCore::ImageBuffer&, uint32_t) final { }
    void updateContentsHeadroom(float) final { }

private:
    MonelWebGPUCompositorIntegration() = default;
};

class MonelWebGPUPresentationContext final : public WebCore::WebGPU::PresentationContext {
public:
    static Ref<MonelWebGPUPresentationContext> create()
    {
        return adoptRef(*new MonelWebGPUPresentationContext());
    }

    bool configure(const WebCore::WebGPU::CanvasConfiguration& config) final
    {
        const auto& deviceImpl = static_cast<const MonelWebGPUDevice&>(config.device.get());
        m_state = deviceImpl.contextState();
        bool premultiplied = config.compositingAlphaMode == WebCore::WebGPU::CanvasAlphaMode::Premultiplied;
        return m_state->ensureCreated(1u, 1u, translateColorFormat(config.format), premultiplied, "webgpu-canvas");
    }

    void unconfigure() final
    {
        m_state.reset();
    }

    void present(uint32_t frameIndex, bool) final
    {
        if (m_state)
            (void)m_state->present(frameIndex);
    }

    RefPtr<WebCore::WebGPU::Texture> getCurrentTexture(uint32_t) final
    {
        return MonelWebGPUTexture::create();
    }

    RefPtr<WebCore::NativeImage> getMetalTextureAsNativeImage(uint32_t, bool& isIOSurfaceSupportedFormat) final
    {
        isIOSurfaceSupportedFormat = false;
        return nullptr;
    }

private:
    MonelWebGPUPresentationContext() = default;

    std::shared_ptr<MonelWebGPUContextState> m_state;
};

class MonelWebGPU final : public RefCounted<MonelWebGPU>, public WebCore::WebGPU::GPU {
public:
    static Ref<MonelWebGPU> create(uint64_t pageId, std::shared_ptr<CommandSink> sink)
    {
        return adoptRef(*new MonelWebGPU(pageId, std::move(sink)));
    }

    void ref() const final { RefCounted<MonelWebGPU>::ref(); }
    void deref() const final { RefCounted<MonelWebGPU>::deref(); }

    void requestAdapter(const WebCore::WebGPU::RequestAdapterOptions&, CompletionHandler<void(RefPtr<WebCore::WebGPU::Adapter>&&)>&& callback) final
    {
        if (!m_sink) {
            callback(nullptr);
            return;
        }
        callback(MonelWebGPUAdapter::create(m_pageId, m_sink, m_nextContextId));
    }

    RefPtr<WebCore::WebGPU::PresentationContext> createPresentationContext(const WebCore::WebGPU::PresentationContextDescriptor&) final
    {
        return MonelWebGPUPresentationContext::create();
    }

    RefPtr<WebCore::WebGPU::CompositorIntegration> createCompositorIntegration() final
    {
        return MonelWebGPUCompositorIntegration::create();
    }

    void paintToCanvas(WebCore::NativeImage&, const WebCore::IntSize&, WebCore::GraphicsContext&) final { }

    bool isValid(const WebCore::WebGPU::CompositorIntegration&) const final { return true; }
    bool isValid(const WebCore::WebGPU::Buffer&) const final { return true; }
    bool isValid(const WebCore::WebGPU::Adapter&) const final { return true; }
    bool isValid(const WebCore::WebGPU::BindGroup&) const final { return true; }
    bool isValid(const WebCore::WebGPU::BindGroupLayout&) const final { return true; }
    bool isValid(const WebCore::WebGPU::CommandBuffer&) const final { return true; }
    bool isValid(const WebCore::WebGPU::CommandEncoder&) const final { return true; }
    bool isValid(const WebCore::WebGPU::ComputePassEncoder&) const final { return true; }
    bool isValid(const WebCore::WebGPU::ComputePipeline&) const final { return true; }
    bool isValid(const WebCore::WebGPU::Device&) const final { return true; }
    bool isValid(const WebCore::WebGPU::ExternalTexture&) const final { return true; }
    bool isValid(const WebCore::WebGPU::PipelineLayout&) const final { return true; }
    bool isValid(const WebCore::WebGPU::PresentationContext&) const final { return true; }
    bool isValid(const WebCore::WebGPU::QuerySet&) const final { return true; }
    bool isValid(const WebCore::WebGPU::Queue&) const final { return true; }
    bool isValid(const WebCore::WebGPU::RenderBundleEncoder&) const final { return true; }
    bool isValid(const WebCore::WebGPU::RenderBundle&) const final { return true; }
    bool isValid(const WebCore::WebGPU::RenderPassEncoder&) const final { return true; }
    bool isValid(const WebCore::WebGPU::RenderPipeline&) const final { return true; }
    bool isValid(const WebCore::WebGPU::Sampler&) const final { return true; }
    bool isValid(const WebCore::WebGPU::ShaderModule&) const final { return true; }
    bool isValid(const WebCore::WebGPU::Texture&) const final { return true; }
    bool isValid(const WebCore::WebGPU::TextureView&) const final { return true; }
    bool isValid(const WebCore::WebGPU::XRBinding&) const final { return false; }
    bool isValid(const WebCore::WebGPU::XRSubImage&) const final { return false; }
    bool isValid(const WebCore::WebGPU::XRProjectionLayer&) const final { return false; }
    bool isValid(const WebCore::WebGPU::XRView&) const final { return false; }

private:
    MonelWebGPU(uint64_t pageId, std::shared_ptr<CommandSink> sink)
        : m_pageId(pageId)
        , m_sink(std::move(sink))
        , m_nextContextId(std::make_shared<std::atomic<uint64_t>>(1u))
    {
    }

    uint64_t m_pageId { 0 };
    std::shared_ptr<CommandSink> m_sink;
    std::shared_ptr<std::atomic<uint64_t>> m_nextContextId;
};

} // namespace

// --- CallbackCommandSink ---

CallbackCommandSink::CallbackCommandSink(
    CreateContextFn createFn,
    DestroyContextFn destroyFn,
    SubmitCommandsFn submitFn,
    PresentFrameFn presentFn)
    : m_createFn(std::move(createFn))
    , m_destroyFn(std::move(destroyFn))
    , m_submitFn(std::move(submitFn))
    , m_presentFn(std::move(presentFn))
{
}

Reply CallbackCommandSink::createContext(const CreateContextRequest& req)
{
    if (!m_createFn)
        return Reply::failure(req.contextId, 1u, "createContext callback not wired");
    return m_createFn(req);
}

Reply CallbackCommandSink::destroyContext(const DestroyContextRequest& req)
{
    if (!m_destroyFn)
        return Reply::failure(req.contextId, 1u, "destroyContext callback not wired");
    return m_destroyFn(req);
}

Reply CallbackCommandSink::submitCommands(const SubmitCommandsRequest& req)
{
    if (!m_submitFn)
        return Reply::failure(req.contextId, 1u, "submitCommands callback not wired");
    return m_submitFn(req);
}

Reply CallbackCommandSink::presentFrame(const PresentFrameRequest& req)
{
    if (!m_presentFn)
        return Reply::failure(req.contextId, 1u, "presentFrame callback not wired");
    return m_presentFn(req);
}

// --- MonelWebGL2Session ---

MonelWebGL2Session::MonelWebGL2Session(
    uint64_t pageId,
    uint64_t contextId,
    uint32_t width,
    uint32_t height,
    bool premultipliedAlpha,
    std::shared_ptr<CommandSink> sink)
    : m_pageId(pageId)
    , m_contextId(contextId)
    , m_width(width)
    , m_height(height)
    , m_sink(std::move(sink))
{
    if (!m_sink || width == 0 || height == 0 || width > kMaxSurfaceDimension || height > kMaxSurfaceDimension)
        return;

    CreateContextRequest req;
    req.pageId = m_pageId;
    req.contextId = m_contextId;
    req.api = ApiKind::WebGl2;
    req.width = m_width;
    req.height = m_height;
    req.format = ColorFormat::Rgba8Unorm;
    req.premultipliedAlpha = premultipliedAlpha;
    req.label = "monel-webgl2-context";
    m_alive = m_sink->createContext(req).ok;
}

MonelWebGL2Session::~MonelWebGL2Session()
{
    destroy();
}

bool MonelWebGL2Session::enqueueLocked(CommandRecord&& command)
{
    if (!m_alive)
        return false;
    if (m_pendingCommands.size() >= kMaxCommandsPerBatch) {
        if (!flushLocked().ok)
            return false;
    }
    m_pendingCommands.push_back(std::move(command));
    return true;
}

Reply MonelWebGL2Session::flushLocked()
{
    if (!m_alive || !m_sink)
        return Reply::failure(m_contextId, 1u, "WebGL2 session is closed");
    if (m_pendingCommands.empty())
        return Reply::success(m_contextId);

    SubmitCommandsRequest req;
    req.pageId = m_pageId;
    req.contextId = m_contextId;
    req.batchSeq = ++m_batchSeq;
    req.commands = std::move(m_pendingCommands);
    m_pendingCommands.clear();
    return m_sink->submitCommands(req);
}

uint64_t MonelWebGL2Session::createBuffer(uint64_t byteSize, uint32_t usageFlags, const std::string& label)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_alive || byteSize == 0 || byteSize > kMaxBufferBytes || (byteSize % 4u) != 0u || usageFlags == 0u)
        return 0u;
    uint64_t id = m_nextResourceId++;
    if (!enqueueLocked(CreateBufferCmd { id, byteSize, usageFlags, clampLabel(label) }))
        return 0u;
    return id;
}

bool MonelWebGL2Session::writeBuffer(uint64_t bufferId, uint64_t offset, std::span<const uint8_t> data)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_alive || bufferId == 0u || data.empty() || data.size() > kMaxWriteChunkBytes)
        return false;
    if ((offset % 4u) != 0u || (data.size() % 4u) != 0u)
        return false;
    WriteBufferCmd cmd;
    cmd.bufferId = bufferId;
    cmd.offset = offset;
    cmd.data.assign(data.begin(), data.end());
    return enqueueLocked(std::move(cmd));
}

bool MonelWebGL2Session::destroyBuffer(uint64_t bufferId)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_alive || bufferId == 0u)
        return false;
    return enqueueLocked(DestroyBufferCmd { bufferId });
}

uint64_t MonelWebGL2Session::createShaderModule(const std::string& wgslSource, const std::string& label)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_alive || wgslSource.empty() || wgslSource.size() > kMaxShaderSourceBytes)
        return 0u;
    if (wgslSource.find('\0') != std::string::npos)
        return 0u;
    uint64_t id = m_nextResourceId++;
    if (!enqueueLocked(CreateShaderModuleCmd { id, wgslSource, clampLabel(label) }))
        return 0u;
    return id;
}

bool MonelWebGL2Session::viewport(int32_t x, int32_t y, uint32_t width, uint32_t height)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_alive || width == 0u || height == 0u || width > kMaxSurfaceDimension || height > kMaxSurfaceDimension)
        return false;
    return enqueueLocked(GlViewportCmd { x, y, width, height });
}

bool MonelWebGL2Session::clear(uint32_t mask, float r, float g, float b, float a)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return enqueueLocked(GlClearCmd { mask, r, g, b, a });
}

bool MonelWebGL2Session::drawArrays(uint32_t mode, int32_t first, uint32_t count)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_alive || first < 0)
        return false;
    return enqueueLocked(GlDrawArraysCmd { mode, first, count });
}

bool MonelWebGL2Session::drawElements(uint32_t mode, uint32_t count, uint32_t indexType, uint64_t byteOffset)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return enqueueLocked(GlDrawElementsCmd { mode, count, indexType, byteOffset });
}

Reply MonelWebGL2Session::flush()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return flushLocked();
}

Reply MonelWebGL2Session::present(uint32_t frameIndex)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    Reply flushed = flushLocked();
    if (!flushed.ok)
        return flushed;
    PresentFrameRequest req { m_pageId, m_contextId, frameIndex };
    return m_sink->presentFrame(req);
}

void MonelWebGL2Session::destroy()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_alive)
        return;
    m_alive = false;
    m_pendingCommands.clear();
    if (m_sink) {
        DestroyContextRequest req { m_pageId, m_contextId };
        (void)m_sink->destroyContext(req);
    }
}

// --- MonelGpu3dBridge ---

MonelGpu3dBridge::MonelGpu3dBridge(uint64_t pageId, std::shared_ptr<CommandSink> sink)
    : m_pageId(pageId)
    , m_sink(std::move(sink))
{
}

Ref<WebCore::WebGPU::GPU> MonelGpu3dBridge::createGPUForWebGPU() const
{
    return MonelWebGPU::create(m_pageId, m_sink);
}

std::unique_ptr<MonelWebGL2Session> MonelGpu3dBridge::createWebGL2Session(
    uint32_t width,
    uint32_t height,
    bool premultipliedAlpha) const
{
    uint64_t contextId = m_nextContextId.fetch_add(1, std::memory_order_relaxed);
    return std::make_unique<MonelWebGL2Session>(
        m_pageId,
        contextId,
        width,
        height,
        premultipliedAlpha,
        m_sink);
}

#if ENABLE(WEBGL)
RefPtr<WebCore::GraphicsContextGL> MonelGpu3dBridge::createGraphicsContextGL(
    const WebCore::GraphicsContextGLAttributes&) const
{
    // WebGL GraphicsContextGL backing requires ENABLE(WEBGL)=1 WebCore build;
    // route GL command execution through createWebGL2Session() + CommandSink.
    return nullptr;
}
#endif

Ref<WebCore::WebGPU::GPU> createMonelWebGPU(uint64_t pageId, std::shared_ptr<CommandSink> sink)
{
    return MonelWebGPU::create(pageId, std::move(sink));
}

} // namespace Monel::Gpu3d
