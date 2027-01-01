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

#include <WebCore/NativeImage.h>
#if ENABLE(MEDIA_STREAM) || ENABLE(WEB_CODECS)
#include <WebCore/VideoFrame.h>
#endif
#include <WebCore/WebGPUCompositorIntegration.h>
#include <WebCore/WebGPUCppAPI.h>
#include <WebCore/WebGPUPresentationContextDescriptor.h>
#include <wtf/ThreadSafeWeakPtr.h>

#include <algorithm>
#include <cstring>
#include <ranges>
#include <utility>
#include <wtf/RefCounted.h>
#include <wtf/text/CString.h>

namespace Monel::Gpu3d {

namespace {

namespace GPU = ::WebGPU;

std::string toBoundedUtf8(const WTF::String& text, size_t maxBytes)
{
    if (text.isEmpty())
        return { };
    auto utf8 = makeUTF8CString(text);
    size_t len = std::min(utf8.length(), maxBytes);
    return std::string(byteCast<char>(utf8.span()).data(), len);
}

std::string clampLabel(const std::string& label)
{
    if (label.size() <= kMaxLabelBytes)
        return label;
    return label.substr(0, kMaxLabelBytes);
}

uint32_t translateBufferUsage(OptionSet<GPU::BufferUsage> usage)
{
    // Phase 2 uses the WebGPU bit positions. Mapping lives in this process,
    // so the only extra usage the GPU needs for uploads is COPY_DST.
    using enum GPU::BufferUsage;
    if (usage.containsAny({ Invalid, Indirect, QueryResolve, MapRead }))
        return 0;
    if (usage.contains(MapWrite)) {
        if (usage != OptionSet<GPU::BufferUsage> { MapWrite, CopySource })
            return 0;
        usage.remove(MapWrite);
        usage.add(CopyDestination);
    }
    return usage.toRaw();
}

PrimitiveTopology translateTopology(GPU::PrimitiveTopology topology)
{
    using GPU::PrimitiveTopology;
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

VertexFormat translateVertexFormat(GPU::VertexFormat format)
{
    using GPU::VertexFormat;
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

IndexFormat translateIndexFormat(GPU::IndexFormat format)
{
    return format == GPU::IndexFormat::Uint16
        ? IndexFormat::Uint16
        : IndexFormat::Uint32;
}

ColorFormat translateColorFormat(GPU::TextureFormat format)
{
    using GPU::TextureFormat;
    switch (format) {
    case TextureFormat::Bgra8unorm:
        return ColorFormat::Bgra8Unorm;
    case TextureFormat::Rgba16float:
        return ColorFormat::Rgba16Float;
    default:
        return ColorFormat::Rgba8Unorm;
    }
}

GPU::Limits makeBoundedSupportedLimits()
{
    auto limits = GPU::defaultLimits();
    limits.maxTextureDimension1D = kMaxSurfaceDimension;
    limits.maxTextureDimension2D = kMaxSurfaceDimension;
    limits.maxTextureDimension3D = 256;
    limits.maxBindingsPerBindGroup = 64;
    limits.maxBufferSize = kMaxBufferBytes;
    limits.maxStorageBufferBindingSize = kMaxBufferBytes;
    limits.maxImmediateSize = 0;
    return limits;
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
        if (m_created) {
            if (width == m_width && height == m_height)
                return true;
            SubmitCommandsRequest request { m_pageId, m_contextId, ++m_batchSeq, { ResizeSurfaceCmd { width, height } } };
            if (!m_sink->submitCommands(request).ok)
                return false;
            m_width = width;
            m_height = height;
            return true;
        }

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
        m_width = width;
        m_height = height;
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
    uint32_t m_width { 1 };
    uint32_t m_height { 1 };
    bool m_created { false };
    bool m_destroyed { false };
    std::mutex m_mutex;
};

template<typename T, typename... Args>
Ref<T> makeObject(Args&&... args)
{
    return adoptRef(*new T(std::forward<Args>(args)...));
}

template<typename Interface>
class GPUObject : public Interface {
public:
    explicit GPUObject(RefPtr<StringImpl> label = nullptr)
        : m_label(WTF::move(label))
    {
    }

    void setLabel(RefPtr<StringImpl>&& label) final { m_label = WTF::move(label); }
    bool isValid() const override { return m_valid; }
    void invalidate() { m_valid = false; }

private:
    RefPtr<StringImpl> m_label;
    bool m_valid { true };
};

template<typename Interface>
class DeviceObject : public GPUObject<Interface> {
public:
    explicit DeviceObject(GPU::Device& device, RefPtr<StringImpl> label = nullptr)
        : GPUObject<Interface>(WTF::move(label))
        , m_device(device)
    {
    }

    bool isValid() const override { return GPUObject<Interface>::isValid() && !m_device->isLost(); }
    GPU::Device& owner() const { return m_device.get(); }

    void validationError(RefPtr<StringImpl> message) const
    {
        m_device->generateAValidationError(WTF::move(message));
    }

    template<typename T>
    bool accepts(const T& resource) const
    {
        return resource.isValid() && &resource.owner() == &owner();
    }

private:
    Ref<GPU::Device> m_device;
};

template<typename T, typename... Args>
Ref<T> invalidObject(GPU::Device& device, Args&&... args)
{
    auto object = makeObject<T>(device, std::forward<Args>(args)...);
    object->invalidate();
    return object;
}

class MonelWebGPUBuffer final : public DeviceObject<GPU::Buffer> {
public:
    MonelWebGPUBuffer(GPU::Device& device, std::shared_ptr<MonelWebGPUContextState> state, uint64_t id, const GPU::BufferDescriptor& descriptor)
        : DeviceObject(device, descriptor.label)
        , m_state(std::move(state))
        , m_id(id)
        , m_size(descriptor.size)
        , m_usage(descriptor.usage)
    {
        if (descriptor.mappedAtCreation)
            map(0, m_size);
    }

    GPU::Device& device() const final { return owner(); }
    uint64_t resourceId() const { return m_id; }
    uint64_t size() const final { return m_size; }
    OptionSet<GPU::BufferUsage> usage() const final { return m_usage; }
    GPU::BufferMapState mapState() const final { return m_mapState; }

    void mapAsync(OptionSet<GPU::MapMode> mode, uint64_t offset, std::optional<uint64_t> size, CompletionHandler<void(bool)>&& callback) final
    {
        if (!isValid() || m_mapState != GPU::BufferMapState::Unmapped || offset > m_size || offset % 8
            || size.value_or(m_size - offset) % 4 || size.value_or(0) > m_size - offset
            || mode != GPU::MapMode::Write || !m_usage.contains(GPU::BufferUsage::MapWrite)) {
            validationError("Invalid WebGPU buffer mapping range, mode or state"_s);
            callback(false);
            return;
        }
        map(offset, size.value_or(m_size - offset));
        callback(true);
    }

    void getMappedRange(uint64_t offset, std::optional<uint64_t> size, NOESCAPE const Function<void(std::span<uint8_t>)>& callback) final
    {
        callback(persistentMappedRange(offset, size));
    }

    std::span<uint8_t> persistentMappedRange(uint64_t offset, std::optional<uint64_t> size) final
    {
        if (!isValid() || m_mapState != GPU::BufferMapState::Mapped || offset < m_mapOffset || offset > m_size || offset % 8)
            return { };
        auto start = offset - m_mapOffset;
        auto length = size.value_or(m_size - offset);
        if (start > m_staging.size() || length > m_staging.size() - start || length % 4)
            return { };
        return std::span(m_staging).subspan(start, length);
    }

    bool write(uint64_t offset, std::span<const uint8_t> bytes)
    {
        if (!isValid() || offset > m_size || bytes.size() > m_size - offset || offset % 4 || bytes.size() % 4) {
            validationError("Invalid WebGPU buffer write range"_s);
            return false;
        }
        while (!bytes.empty()) {
            auto chunk = bytes.first(std::min(bytes.size(), kMaxWriteChunkBytes));
            std::vector<CommandRecord> batch;
            batch.emplace_back(WriteBufferCmd { m_id, offset, { chunk.begin(), chunk.end() } });
            auto reply = m_state->submitBatch(std::move(batch));
            if (!reply.ok) {
                validationError(WTF::String::fromUTF8(reply.errorMessage).impl());
                return false;
            }
            bytes = bytes.subspan(chunk.size());
            offset += chunk.size();
        }
        return true;
    }

    void unmap() final
    {
        if (m_mapState != GPU::BufferMapState::Mapped)
            return;
        m_mapState = GPU::BufferMapState::Unmapped;
        auto staging = std::exchange(m_staging, { });
        write(m_mapOffset, staging);
    }

    void destroy() final
    {
        if (!isValid())
            return;
        invalidate();
        m_mapState = GPU::BufferMapState::Unmapped;
        m_staging = { };
        std::vector<CommandRecord> batch;
        batch.emplace_back(DestroyBufferCmd { m_id });
        auto reply = m_state->submitBatch(std::move(batch));
        if (!reply.ok)
            validationError(WTF::String::fromUTF8(reply.errorMessage).impl());
    }

    std::span<uint8_t> getBufferContents() final { return m_staging; }

    void copyFrom(std::span<const uint8_t> data, size_t offset) final
    {
        if (!isValid() || offset < m_mapOffset || offset - m_mapOffset > m_staging.size() || data.size() > m_staging.size() - (offset - m_mapOffset)) {
            validationError("WebGPU copy exceeds the mapped region"_s);
            return;
        }
        std::ranges::copy(data, m_staging.begin() + (offset - m_mapOffset));
    }

private:
    void map(uint64_t offset, uint64_t length)
    {
        m_staging.resize(length);
        m_mapOffset = offset;
        m_mapState = GPU::BufferMapState::Mapped;
    }

    std::shared_ptr<MonelWebGPUContextState> m_state;
    uint64_t m_id;
    uint64_t m_size;
    OptionSet<GPU::BufferUsage> m_usage;
    GPU::BufferMapState m_mapState { GPU::BufferMapState::Unmapped };
    uint64_t m_mapOffset { 0 };
    std::vector<uint8_t> m_staging;
};

template<typename Interface>
class IdentifiedResource : public DeviceObject<Interface> {
public:
    IdentifiedResource(GPU::Device& device, uint64_t id, RefPtr<StringImpl> label = nullptr)
        : DeviceObject<Interface>(device, WTF::move(label))
        , m_id(id)
    {
    }

    uint64_t resourceId() const { return m_id; }

private:
    uint64_t m_id;
};

class MonelWebGPUShaderModule final : public IdentifiedResource<GPU::ShaderModule> {
public:
    using IdentifiedResource::IdentifiedResource;
    GPU::Device& device() const final { return owner(); }

    void compilationInfo(CompletionHandler<void(GPU::CompilationInfo&&)>&& callback) final
    {
        GPU::CompilationInfo info;
        if (!isValid())
            info.messages.append(GPU::CompilationMessage { "Invalid WebGPU shader module"_s, GPU::CompilationMessageType::Error });
        callback(WTF::move(info));
    }
};

class MonelWebGPUBindGroupLayout final : public DeviceObject<GPU::BindGroupLayout> {
public:
    MonelWebGPUBindGroupLayout(GPU::Device& device, uint64_t pipelineId = 0, bool isCompute = false, uint32_t groupIndex = 0)
        : DeviceObject(device)
        , m_pipelineId(pipelineId)
        , m_isCompute(isCompute)
        , m_groupIndex(groupIndex)
    {
    }

    uint64_t pipelineId() const { return m_pipelineId; }
    bool isComputePipeline() const { return m_isCompute; }
    uint32_t groupIndex() const { return m_groupIndex; }

private:
    uint64_t m_pipelineId;
    bool m_isCompute;
    uint32_t m_groupIndex;
};

class MonelWebGPUBindGroup final : public IdentifiedResource<GPU::BindGroup> {
public:
    using IdentifiedResource::IdentifiedResource;

    bool updateExternalTextures(GPU::ExternalTexture&) final
    {
        validationError("WebGPU external textures cannot cross the command channel"_s);
        return false;
    }
};

template<typename Interface>
class MonelWebGPUPipeline final : public IdentifiedResource<Interface> {
public:
    using IdentifiedResource<Interface>::IdentifiedResource;

    Ref<GPU::BindGroupLayout> getBindGroupLayout(uint32_t index) final
    {
        if (!this->isValid() || index >= this->owner().limits().maxBindGroups) {
            this->validationError("Invalid WebGPU pipeline or bind group index"_s);
            return invalidObject<MonelWebGPUBindGroupLayout>(this->owner());
        }
        return makeObject<MonelWebGPUBindGroupLayout>(this->owner(), this->resourceId(), std::is_same_v<Interface, GPU::ComputePipeline>, index);
    }
};

using MonelWebGPURenderPipeline = MonelWebGPUPipeline<GPU::RenderPipeline>;
using MonelWebGPUComputePipeline = MonelWebGPUPipeline<GPU::ComputePipeline>;
using MonelWebGPUPipelineLayout = DeviceObject<GPU::PipelineLayout>;
using MonelWebGPUSampler = DeviceObject<GPU::Sampler>;
using MonelWebGPUTextureView = DeviceObject<GPU::TextureView>;

class MonelWebGPUTexture final : public DeviceObject<GPU::Texture> {
public:
    MonelWebGPUTexture(GPU::Device& device, const GPU::TextureDescriptor& descriptor)
        : DeviceObject(device, descriptor.label)
        , m_size(descriptor.size)
        , m_format(descriptor.format)
        , m_usage(descriptor.usage)
        , m_dimension(descriptor.dimension)
        , m_mipLevelCount(descriptor.mipLevelCount)
        , m_sampleCount(descriptor.sampleCount)
    {
    }

    GPU::Device& device() const final { return owner(); }
    uint32_t width() const final { return m_size.width; }
    uint32_t height() const final { return m_size.height; }
    uint32_t depthOrArrayLayers() const final { return m_size.depthOrArrayLayers; }
    uint32_t mipLevelCount() const final { return m_mipLevelCount; }
    uint32_t sampleCount() const final { return m_sampleCount; }
    GPU::TextureDimension dimension() const final { return m_dimension; }
    std::optional<GPU::TextureFormat> optionalFormat() const final { return isValid() ? std::optional { m_format } : std::nullopt; }
    OptionSet<GPU::TextureUsage> usage() const final { return m_usage; }
    bool isValid() const final { return !m_destroyed && DeviceObject::isValid(); }

    RefPtr<GPU::TextureView> createView(const std::optional<GPU::TextureViewDescriptor>& descriptor) final
    {
        if (!isValid() || (descriptor && descriptor->baseMipLevel >= m_mipLevelCount)) {
            validationError("Invalid WebGPU texture view"_s);
            return createInvalidView();
        }
        return makeObject<MonelWebGPUTextureView>(owner(), descriptor ? descriptor->label : nullptr);
    }

    RefPtr<GPU::TextureView> createInvalidView() final { return invalidObject<MonelWebGPUTextureView>(owner()); }
    void destroy() final { m_destroyed = true; }
    void undestroy() final { m_destroyed = false; }

private:
    GPU::Extent3D m_size;
    GPU::TextureFormat m_format;
    OptionSet<GPU::TextureUsage> m_usage;
    GPU::TextureDimension m_dimension;
    uint32_t m_mipLevelCount;
    uint32_t m_sampleCount;
    bool m_destroyed { false };
};

class MonelWebGPUQuerySet final : public DeviceObject<GPU::QuerySet> {
public:
    using DeviceObject::DeviceObject;

    void destroy() final { invalidate(); }
    uint32_t count() const final { return 0; }
    std::optional<GPU::QueryType> type() const final { return std::nullopt; }
};

template<typename Interface>
class RecordedCommands final : public DeviceObject<Interface> {
public:
    explicit RecordedCommands(GPU::Device& device, std::vector<CommandRecord> commands = { })
        : DeviceObject<Interface>(device)
        , m_commands(std::move(commands))
    {
    }

    const std::vector<CommandRecord>& commands() const { return m_commands; }

    std::vector<CommandRecord> takeCommands()
    {
        this->invalidate();
        return std::move(m_commands);
    }

private:
    std::vector<CommandRecord> m_commands;
};

using MonelWebGPUCommandBuffer = RecordedCommands<GPU::CommandBuffer>;
using MonelWebGPURenderBundle = RecordedCommands<GPU::RenderBundle>;

// A pass borrows its parent encoder's open recording. A validation error in
// either invalidates the entire recording, including any commands already added.
struct Recording {
    std::vector<CommandRecord> commands;
    bool passOpen { false };
    bool valid { true };
};

template<typename Interface>
class Encoder : public DeviceObject<Interface> {
public:
    explicit Encoder(GPU::Device& device, std::shared_ptr<Recording> recording = std::make_shared<Recording>())
        : DeviceObject<Interface>(device)
        , m_recording(std::move(recording))
    {
    }

    bool isValid() const final { return DeviceObject<Interface>::isValid() && m_recording->valid; }

    void fail(RefPtr<StringImpl> error)
    {
        m_recording->valid = false;
        this->validationError(WTF::move(error));
    }

    void pushDebugGroup(RefPtr<StringImpl>&& label) final
    {
        if (canRecord())
            m_debugGroups.append(WTF::move(label));
    }

    void popDebugGroup() final
    {
        if (!canRecord())
            return;
        if (m_debugGroups.isEmpty())
            return fail("No WebGPU debug group to pop"_s);
        m_debugGroups.removeLast();
    }

    void insertDebugMarker(RefPtr<StringImpl>&& marker) final
    {
        if (canRecord())
            m_marker = WTF::move(marker);
    }

protected:
    bool canRecord()
    {
        constexpr bool isPass = std::is_same_v<Interface, GPU::RenderPassEncoder> || std::is_same_v<Interface, GPU::ComputePassEncoder>;
        if (isValid() && m_recording->passOpen == isPass)
            return true;
        fail("WebGPU encoder is closed, invalid or already in a pass"_s);
        return false;
    }

    bool canFinish()
    {
        if (!canRecord())
            return false;
        if (!m_debugGroups.isEmpty()) {
            fail("WebGPU encoder has unclosed debug groups"_s);
            return false;
        }
        return true;
    }

    void push(CommandRecord command)
    {
        if (!canRecord())
            return;
        if (m_recording->commands.size() == kMaxCommandsPerBatch)
            return fail("WebGPU command count exceeds the batch limit"_s);
        m_recording->commands.push_back(std::move(command));
    }

    template<typename Resource, typename Base>
    const Resource* resource(const Base& base)
    {
        auto& resource = static_cast<const Resource&>(base);
        if (!this->accepts(resource)) {
            fail("Invalid WebGPU resource or device mismatch"_s);
            return nullptr;
        }
        return &resource;
    }

    void endPass(CommandRecord command)
    {
        if (!canFinish())
            return;
        push(std::move(command));
        m_recording->passOpen = false;
        this->invalidate();
    }

    template<typename Commands>
    Ref<Commands> finishCommands()
    {
        if (!canFinish())
            return invalidObject<Commands>(this->owner());
        this->invalidate();
        return makeObject<Commands>(this->owner(), std::move(m_recording->commands));
    }

    std::shared_ptr<Recording> m_recording;

private:
    Vector<RefPtr<StringImpl>> m_debugGroups;
    RefPtr<StringImpl> m_marker;
};

template<typename Interface, typename Pipeline, typename SetPipeline, typename SetBindGroup>
class PassEncoder : public Encoder<Interface> {
public:
    using Encoder<Interface>::Encoder;

    void setBindGroup(uint32_t index, const GPU::BindGroup* group, std::optional<std::span<const uint32_t>> offsets) final
    {
        if (!group || (offsets && !offsets->empty()))
            return this->fail("WebGPU dynamic binding offsets and unbinding are unavailable"_s);
        if (auto* value = this->template resource<MonelWebGPUBindGroup>(*group))
            this->push(SetBindGroup { index, value->resourceId() });
    }

    void setImmediates(uint32_t, std::span<const uint8_t>) final
    {
        this->fail("WebGPU immediate data exceeds maxImmediateSize"_s);
    }

    void setPipeline(const Pipeline& pipeline) final
    {
        if (auto* value = this->template resource<MonelWebGPUPipeline<Pipeline>>(pipeline))
            this->push(SetPipeline { value->resourceId() });
    }
};

template<typename Interface>
class RenderEncoder : public PassEncoder<Interface, GPU::RenderPipeline, RenderPassSetPipelineCmd, RenderPassSetBindGroupCmd> {
    using Base = PassEncoder<Interface, GPU::RenderPipeline, RenderPassSetPipelineCmd, RenderPassSetBindGroupCmd>;

public:
    using Base::Base;

    void setIndexBuffer(GPU::Buffer& buffer, GPU::IndexFormat format, uint64_t offset, std::optional<uint64_t> size) final
    {
        if (auto* value = this->template resource<MonelWebGPUBuffer>(buffer))
            this->push(RenderPassSetIndexBufferCmd { value->resourceId(), translateIndexFormat(format), offset, size });
    }

    void setVertexBuffer(uint32_t slot, GPU::Buffer* buffer, uint64_t offset, std::optional<uint64_t> size) final
    {
        if (!buffer)
            return this->push(RenderPassSetVertexBufferCmd { slot, 0, 0, std::nullopt });
        if (auto* value = this->template resource<MonelWebGPUBuffer>(*buffer))
            this->push(RenderPassSetVertexBufferCmd { slot, value->resourceId(), offset, size });
    }

    void draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) final
    {
        this->push(RenderPassDrawCmd { vertexCount, instanceCount, firstVertex, firstInstance });
    }

    void drawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t baseVertex, uint32_t firstInstance) final
    {
        this->push(RenderPassDrawIndexedCmd { indexCount, instanceCount, firstIndex, baseVertex, firstInstance });
    }

    void drawIndirect(GPU::Buffer&, uint64_t) final { this->fail("WebGPU indirect draws require indirect buffers"_s); }
    void drawIndexedIndirect(GPU::Buffer&, uint64_t) final { this->fail("WebGPU indirect indexed draws require indirect buffers"_s); }
    void makeInvalid(RefPtr<StringImpl>&& error) final { this->fail(WTF::move(error)); }
};

class MonelWebGPURenderBundleEncoder final : public RenderEncoder<GPU::RenderBundleEncoder> {
public:
    using RenderEncoder::RenderEncoder;

    RefPtr<GPU::RenderBundle> finish(const GPU::RenderBundleDescriptor&) final
    {
        return finishCommands<MonelWebGPURenderBundle>();
    }
};

class MonelWebGPURenderPassEncoder final : public RenderEncoder<GPU::RenderPassEncoder> {
public:
    using RenderEncoder::RenderEncoder;

    void setViewport(float x, float y, float width, float height, float minDepth, float maxDepth) final
    {
        push(RenderPassSetViewportCmd { x, y, width, height, minDepth, maxDepth });
    }

    void setScissorRect(uint32_t x, uint32_t y, uint32_t width, uint32_t height) final
    {
        push(RenderPassSetScissorRectCmd { x, y, width, height });
    }

    void setBlendConstant(const GPU::Color&) final { fail("WebGPU blend constants are unavailable"_s); }
    void setStencilReference(uint32_t) final { fail("WebGPU stencil references are unavailable"_s); }
    void beginOcclusionQuery(uint32_t) final { fail("WebGPU occlusion queries are unavailable"_s); }
    void endOcclusionQuery() final { fail("WebGPU occlusion queries are unavailable"_s); }

    void executeBundles(std::span<const Ref<GPU::RenderBundle>> bundles) final
    {
        for (auto& bundle : bundles) {
            auto* value = resource<MonelWebGPURenderBundle>(bundle.get());
            if (!value)
                return;
            if (value->commands().size() > kMaxCommandsPerBatch - m_recording->commands.size())
                return fail("WebGPU render bundles exceed the batch limit"_s);
            for (auto& command : value->commands())
                push(command);
        }
    }

    void end() final { endPass(EndRenderPassCmd { }); }
};

class MonelWebGPUComputePassEncoder final : public PassEncoder<GPU::ComputePassEncoder, GPU::ComputePipeline, ComputePassSetPipelineCmd, ComputePassSetBindGroupCmd> {
public:
    using PassEncoder::PassEncoder;

    void dispatch(uint32_t x, uint32_t y, uint32_t z) final { push(ComputePassDispatchCmd { x, y, z }); }
    void dispatchIndirect(const GPU::Buffer&, uint64_t) final { fail("WebGPU indirect dispatch requires indirect buffers"_s); }
    void end() final { endPass(EndComputePassCmd { }); }
};

class MonelWebGPUCommandEncoder final : public Encoder<GPU::CommandEncoder> {
public:
    using Encoder::Encoder;

    RefPtr<GPU::RenderPassEncoder> beginRenderPass(const GPU::RenderPassDescriptor& descriptor) final
    {
        if (descriptor.colorAttachments.size() != 1 || !descriptor.colorAttachments.front() || descriptor.depthStencilAttachment
            || descriptor.occlusionQuerySet || descriptor.timestampWrites)
            return beginInvalidRenderPass("WebGPU requires a single color attachment without queries"_s);
        const auto& attachment = *descriptor.colorAttachments.front();
        if (attachment.resolveTarget || !std::visit([&](const auto& view) {
            return view->isValid();
        }, attachment.view))
            return beginInvalidRenderPass("Invalid WebGPU color attachment"_s);
        const auto& color = attachment.clearValue;
        push(BeginRenderPassCmd { attachment.loadOp == GPU::LoadOp::Clear, color.r, color.g, color.b, color.a });
        m_recording->passOpen = true;
        return makeObject<MonelWebGPURenderPassEncoder>(owner(), m_recording);
    }

    RefPtr<GPU::ComputePassEncoder> beginComputePass(const std::optional<GPU::ComputePassDescriptor>& descriptor) final
    {
        if (descriptor && descriptor->timestampWrites)
            return beginInvalidComputePass("WebGPU timestamps require the timestamp-query feature"_s);
        push(BeginComputePassCmd { });
        m_recording->passOpen = true;
        return makeObject<MonelWebGPUComputePassEncoder>(owner(), m_recording);
    }

    RefPtr<GPU::RenderPassEncoder> beginInvalidRenderPass(RefPtr<StringImpl>&& error) final
    {
        fail(WTF::move(error));
        return invalidObject<MonelWebGPURenderPassEncoder>(owner(), m_recording);
    }

    RefPtr<GPU::ComputePassEncoder> beginInvalidComputePass(RefPtr<StringImpl>&& error) final
    {
        fail(WTF::move(error));
        return invalidObject<MonelWebGPUComputePassEncoder>(owner(), m_recording);
    }

    void copyBufferToBuffer(const GPU::Buffer& source, uint64_t sourceOffset, GPU::Buffer& destination, uint64_t destinationOffset, uint64_t size) final
    {
        auto* src = resource<MonelWebGPUBuffer>(source);
        auto* dst = resource<MonelWebGPUBuffer>(destination);
        if (!src || !dst)
            return;
        if (src == dst || !src->usage().contains(GPU::BufferUsage::CopySource) || !dst->usage().contains(GPU::BufferUsage::CopyDestination)
            || sourceOffset % 4 || destinationOffset % 4 || size % 4 || sourceOffset > src->size() || destinationOffset > dst->size()
            || size > src->size() - sourceOffset || size > dst->size() - destinationOffset)
            return fail("Invalid WebGPU buffer copy"_s);
        push(CopyBufferToBufferCmd { src->resourceId(), sourceOffset, dst->resourceId(), destinationOffset, size });
    }

    void clearBuffer(GPU::Buffer& buffer, uint64_t offset, std::optional<uint64_t> size) final
    {
        auto* target = resource<MonelWebGPUBuffer>(buffer);
        if (!target)
            return;
        if (!target->usage().contains(GPU::BufferUsage::CopyDestination) || offset > target->size() || offset % 4
            || size.value_or(0) % 4 || size.value_or(0) > target->size() - offset)
            return fail("Invalid WebGPU buffer clear"_s);
        auto bytes = size.value_or(target->size() - offset);
        while (bytes && canRecord()) {
            auto chunk = std::min<uint64_t>(bytes, kMaxWriteChunkBytes);
            push(WriteBufferCmd { target->resourceId(), offset, std::vector<uint8_t>(chunk) });
            offset += chunk;
            bytes -= chunk;
        }
    }

    void copyBufferToTexture(const GPU::TexelCopyBufferInfo&, const GPU::TexelCopyTextureInfo&, const GPU::Extent3D&) final { fail("WebGPU texture uploads are unavailable"_s); }
    void copyTextureToBuffer(const GPU::TexelCopyTextureInfo&, const GPU::TexelCopyBufferInfo&, const GPU::Extent3D&) final { fail("WebGPU texture readback is unavailable"_s); }
    void copyTextureToTexture(const GPU::TexelCopyTextureInfo&, const GPU::TexelCopyTextureInfo&, const GPU::Extent3D&) final { fail("WebGPU texture copies are unavailable"_s); }
    void writeTimestamp(GPU::QuerySet&, uint32_t) final { fail("WebGPU timestamps require the timestamp-query feature"_s); }
    void resolveQuerySet(const GPU::QuerySet&, uint32_t, uint32_t, GPU::Buffer&, uint64_t) final { fail("WebGPU queries are unavailable"_s); }
    void makeInvalid(RefPtr<StringImpl>&& error) final { fail(WTF::move(error)); }

    RefPtr<GPU::CommandBuffer> finish(const GPU::CommandBufferDescriptor&) final
    {
        return finishCommands<MonelWebGPUCommandBuffer>();
    }
};

class MonelWebGPUQueue final : public GPUObject<GPU::Queue> {
public:
    MonelWebGPUQueue(GPU::Device& device, std::shared_ptr<MonelWebGPUContextState> state)
        : m_device(device)
        , m_state(std::move(state))
    {
    }

    RefPtr<GPU::Device> device() const final { return m_device.get(); }
    bool isValid() const final
    {
        auto owner = device();
        return owner && owner->isValid();
    }

    void submit(Vector<Ref<GPU::CommandBuffer>>&& buffers) final
    {
        auto owner = device();
        if (!owner || owner->isLost())
            return;
        std::vector<CommandRecord> combined;
        for (auto& buffer : buffers) {
            auto& impl = static_cast<MonelWebGPUCommandBuffer&>(buffer.get());
            if (!impl.isValid() || &impl.owner() != owner.get() || impl.commands().size() > kMaxCommandsPerBatch - combined.size()) {
                owner->generateAValidationError("Invalid WebGPU command buffer or oversized submission"_s);
                return;
            }
            auto commands = impl.takeCommands();
            if (combined.empty())
                combined = std::move(commands);
            else
                combined.insert(combined.end(), std::make_move_iterator(commands.begin()), std::make_move_iterator(commands.end()));
        }
        auto reply = m_state->submitBatch(std::move(combined));
        m_submitSucceeded = reply.ok;
        if (!reply.ok)
            owner->generateAValidationError(WTF::String::fromUTF8(reply.errorMessage).impl());
    }

    void onSubmittedWorkDone(CompletionHandler<void(bool)>&& callback) final
    {
        callback(isValid() && m_submitSucceeded);
    }

    void writeBuffer(GPU::Buffer& buffer, uint64_t offset, std::span<const uint8_t> bytes) final
    {
        auto owner = device();
        if (!owner || owner->isLost())
            return;
        if (&buffer.device() != owner.get() || !buffer.usage().contains(GPU::BufferUsage::CopyDestination) || buffer.mapState() != GPU::BufferMapState::Unmapped) {
            owner->generateAValidationError("Invalid WebGPU queue write destination"_s);
            return;
        }
        m_submitSucceeded = static_cast<MonelWebGPUBuffer&>(buffer).write(offset, bytes);
    }

    void writeTexture(const GPU::TexelCopyTextureInfo&, std::span<const uint8_t>, const GPU::TexelCopyBufferLayout&, const GPU::Extent3D&) final
    {
        if (auto owner = device())
            owner->generateAValidationError("WebGPU texture uploads are unavailable"_s);
    }

#if PLATFORM(COCOA)
    void copyExternalImageToTexture(const GPU::ImageCopyExternalImage&, const GPU::ImageCopyTextureTagged&, const GPU::Extent3D&) final
    {
        if (auto owner = device())
            owner->generateAValidationError("WebGPU external images cannot cross the command channel"_s);
    }
#endif

private:
    ThreadSafeWeakPtr<GPU::Device> m_device;
    std::shared_ptr<MonelWebGPUContextState> m_state;
    bool m_submitSucceeded { true };
};

class MonelWebGPUDevice final : public GPUObject<GPU::Device> {
public:
    MonelWebGPUDevice(GPU::Adapter& adapter, std::shared_ptr<MonelWebGPUContextState> state, const GPU::DeviceDescriptor& descriptor)
        : GPUObject(descriptor.label)
        , m_adapter(adapter)
        , m_state(std::move(state))
    {
    }

    ~MonelWebGPUDevice() final { destroy(); }

    GPU::Adapter& adapter() const final { return m_adapter.get(); }
    RefPtr<GPU::Instance> instance() const final { return m_adapter->instance(); }
    Vector<GPU::FeatureName> features() const final { return m_adapter->features(); }
    const GPU::Limits& limits() const final { return m_adapter->limits(); }
    const std::shared_ptr<MonelWebGPUContextState>& contextState() const { return m_state; }

    Ref<GPU::Queue> queue() final
    {
        if (!m_queue)
            m_queue = makeObject<MonelWebGPUQueue>(*this, m_state);
        return *m_queue;
    }

    bool isLost() const final { return !isValid(); }

    void destroy() final
    {
        if (isLost())
            return;
        invalidate();
        m_state->destroy();
        if (m_lostCallback)
            std::exchange(m_lostCallback, { })(GPU::DeviceLostReason::Destroyed, "WebGPU device was destroyed"_s);
    }

    void resolveDeviceLostPromise(CompletionHandler<void(GPU::DeviceLostReason, RefPtr<StringImpl>&&)>&& callback) final
    {
        if (isLost())
            return callback(GPU::DeviceLostReason::Destroyed, "WebGPU device was destroyed"_s);
        m_lostCallback = WTF::move(callback);
    }

    RefPtr<GPU::XRBinding> createXRBinding() final
    {
        generateAValidationError("This WebGPU adapter is not XR compatible"_s);
        return nullptr;
    }

    RefPtr<GPU::Buffer> createBuffer(const GPU::BufferDescriptor& desc) final
    {
        uint32_t usage = translateBufferUsage(desc.usage);
        if (isLost() || !desc.size || desc.size > kMaxBufferBytes || desc.size % 4 || !usage) {
            generateAValidationError("Invalid WebGPU buffer size or unsupported usage"_s);
            return createInvalidBuffer();
        }
        if (desc.mappedAtCreation)
            usage |= static_cast<uint32_t>(GPU::BufferUsage::CopyDestination);
        auto id = m_state->allocateId();
        if (!submit(CreateBufferCmd { id, desc.size, usage, toBoundedUtf8(WTF::String { desc.label.get() }, kMaxLabelBytes) }))
            return createInvalidBuffer();
        return makeObject<MonelWebGPUBuffer>(*this, m_state, id, desc);
    }

    RefPtr<GPU::Texture> createTexture(const GPU::TextureDescriptor& desc) final
    {
        if (isLost() || !desc.size.width || !desc.size.height || !desc.size.depthOrArrayLayers || !desc.mipLevelCount
            || !desc.sampleCount || desc.size.width > kMaxSurfaceDimension || desc.size.height > kMaxSurfaceDimension) {
            generateAValidationError("Invalid WebGPU texture dimensions"_s);
            return createInvalidTexture();
        }
        return makeObject<MonelWebGPUTexture>(*this, desc);
    }

    RefPtr<GPU::Sampler> createSampler(const GPU::SamplerDescriptor& desc) final
    {
        if (desc.lodMinClamp > desc.lodMaxClamp || !desc.maxAnisotropy) {
            generateAValidationError("Invalid WebGPU sampler limits"_s);
            return createInvalidSampler();
        }
        return makeObject<MonelWebGPUSampler>(*this, desc.label);
    }

#if PLATFORM(COCOA)
    RefPtr<GPU::ExternalTexture> importExternalTexture(const GPU::ExternalTextureDescriptor&) final
    {
        generateAValidationError("WebGPU external textures cannot cross the command channel"_s);
        return nullptr;
    }
#endif

    RefPtr<GPU::BindGroupLayout> createBindGroupLayout(const GPU::BindGroupLayoutDescriptor& desc) final
    {
        if (desc.entries.size() > limits().maxBindingsPerBindGroup) {
            generateAValidationError("WebGPU bind group layout exceeds the binding limit"_s);
            return createInvalidBindGroupLayout();
        }
        auto layout = makeObject<MonelWebGPUBindGroupLayout>(*this);
        layout->setLabel(RefPtr { desc.label });
        return layout;
    }

    RefPtr<GPU::PipelineLayout> createPipelineLayout(const GPU::PipelineLayoutDescriptor& desc) final
    {
        if (desc.immediateSize || desc.bindGroupLayouts.size() > limits().maxBindGroups
            || std::ranges::any_of(desc.bindGroupLayouts, [&](auto& entry) {
                auto& layout = static_cast<const MonelWebGPUBindGroupLayout&>(entry.get());
                return !layout.isValid() || &layout.owner() != this;
            })) {
            generateAValidationError("Invalid WebGPU pipeline layout"_s);
            return createInvalidPipelineLayout();
        }
        return makeObject<MonelWebGPUPipelineLayout>(*this, desc.label);
    }

    RefPtr<GPU::BindGroup> createBindGroup(const GPU::BindGroupDescriptor& desc) final
    {
        const auto& layoutImpl = static_cast<const MonelWebGPUBindGroupLayout&>(desc.layout.get());
        if (!layoutImpl.isValid() || &layoutImpl.owner() != this || desc.entries.size() > limits().maxBindingsPerBindGroup) {
            generateAValidationError("Invalid WebGPU bind group layout or binding count"_s);
            return createInvalidBindGroup();
        }
        CreateBindGroupCmd cmd;
        cmd.bindGroupId = m_state->allocateId();
        cmd.pipelineId = layoutImpl.pipelineId();
        cmd.isComputePipeline = layoutImpl.isComputePipeline();
        cmd.groupIndex = layoutImpl.groupIndex();
        cmd.label = toBoundedUtf8(WTF::String { desc.label.get() }, kMaxLabelBytes);
        for (const auto& entry : desc.entries) {
            auto* binding = std::get_if<GPU::BufferBinding>(&entry.resource);
            if (!binding || !binding->buffer->isValid() || &binding->buffer->device() != this || binding->offset > binding->buffer->size()
                || binding->size.value_or(0) > binding->buffer->size() - binding->offset) {
                generateAValidationError("Invalid WebGPU buffer binding"_s);
                return createInvalidBindGroup();
            }
            const auto& buffer = static_cast<const MonelWebGPUBuffer&>(binding->buffer.get());
            cmd.entries.push_back({ entry.binding, buffer.resourceId(), binding->offset, binding->size });
        }
        auto id = cmd.bindGroupId;
        if (!submit(std::move(cmd)))
            return createInvalidBindGroup();
        return makeObject<MonelWebGPUBindGroup>(*this, id, desc.label);
    }

    RefPtr<GPU::ShaderModule> createShaderModule(const GPU::ShaderModuleDescriptor& desc) final
    {
        auto source = makeUTF8CString(desc.code);
        if (!source.length() || source.length() > kMaxShaderSourceBytes || std::memchr(source.data(), 0, source.length())) {
            generateAValidationError("Invalid WebGPU shader source"_s);
            return createInvalidShaderModule();
        }
        auto id = m_state->allocateId();
        if (!submit(CreateShaderModuleCmd { id, source.toStdString(), toBoundedUtf8(WTF::String { desc.label.get() }, kMaxLabelBytes) }))
            return createInvalidShaderModule();
        return makeObject<MonelWebGPUShaderModule>(*this, id, desc.label);
    }

    RefPtr<GPU::ComputePipeline> createComputePipeline(const GPU::ComputePipelineDescriptor& desc) final
    {
        const auto& shader = static_cast<const MonelWebGPUShaderModule&>(desc.compute.module.get());
        if (!shader.isValid() || &shader.device() != this || !desc.compute.constants.empty()) {
            generateAValidationError("Invalid WebGPU compute stage"_s);
            return createInvalidComputePipeline();
        }
        auto id = m_state->allocateId();
        if (!submit(CreateComputePipelineCmd { id, shader.resourceId(), toBoundedUtf8(desc.compute.entryPoint, kMaxLabelBytes), toBoundedUtf8(WTF::String { desc.label.get() }, kMaxLabelBytes) }))
            return createInvalidComputePipeline();
        return makeObject<MonelWebGPUComputePipeline>(*this, id, desc.label);
    }

    RefPtr<GPU::RenderPipeline> createRenderPipeline(const GPU::RenderPipelineDescriptor& desc) final
    {
        if (!desc.fragment || !desc.vertex.stage.module->isValid() || !desc.fragment->stage.module->isValid()
            || &desc.vertex.stage.module->device() != this || &desc.fragment->stage.module->device() != this
            || !desc.vertex.stage.constants.empty() || !desc.fragment->stage.constants.empty()) {
            generateAValidationError("Invalid WebGPU render stages"_s);
            return createInvalidRenderPipeline();
        }
        const auto& vsImpl = static_cast<const MonelWebGPUShaderModule&>(desc.vertex.stage.module.get());
        const auto& fsImpl = static_cast<const MonelWebGPUShaderModule&>(desc.fragment->stage.module.get());

        CreateRenderPipelineCmd cmd;
        cmd.pipelineId = m_state->allocateId();
        cmd.vertexShaderId = vsImpl.resourceId();
        cmd.vertexEntryPoint = toBoundedUtf8(desc.vertex.stage.entryPoint, kMaxLabelBytes);
        cmd.fragmentShaderId = fsImpl.resourceId();
        cmd.fragmentEntryPoint = toBoundedUtf8(desc.fragment->stage.entryPoint, kMaxLabelBytes);
        cmd.topology = translateTopology(desc.primitive.topology);
        cmd.label = toBoundedUtf8(WTF::String { desc.label.get() }, kMaxLabelBytes);

        for (const auto& optLayout : desc.vertex.buffers) {
            if (!optLayout.has_value())
                continue;
            VertexBufferLayoutRecord layoutRec;
            layoutRec.arrayStride = optLayout->arrayStride;
            layoutRec.stepPerInstance = optLayout->stepMode == GPU::VertexStepMode::Instance;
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
        if (!submit(std::move(cmd)))
            return createInvalidRenderPipeline();
        return makeObject<MonelWebGPURenderPipeline>(*this, pipelineId, desc.label);
    }

    template<typename Pipeline>
    using PipelineCallback = CompletionHandler<void(std::expected<Ref<Pipeline>, GPU::PipelineError>&&)>;

    template<typename Pipeline>
    void completePipeline(RefPtr<Pipeline> pipeline, PipelineCallback<Pipeline>&& callback)
    {
        if (!pipeline || !pipeline->isValid())
            return callback(std::unexpected(GPU::PipelineError { GPU::PipelineErrorReason::Validation, "Failed to create WebGPU pipeline"_s }));
        callback(pipeline.releaseNonNull());
    }

    void createComputePipelineAsync(const GPU::ComputePipelineDescriptor& desc, PipelineCallback<GPU::ComputePipeline>&& callback) final
    {
        completePipeline(createComputePipeline(desc), WTF::move(callback));
    }

    void createComputePipelineWithPipelineLayoutFromPipelineAsync(const GPU::ComputePipelineDescriptor& desc, const GPU::ComputePipeline& previous, PipelineCallback<GPU::ComputePipeline>&& callback) final
    {
        if (!previous.isValid() || &static_cast<const MonelWebGPUComputePipeline&>(previous).owner() != this)
            return callback(std::unexpected(GPU::PipelineError { GPU::PipelineErrorReason::Validation, "Invalid WebGPU replacement pipeline"_s }));
        createComputePipelineAsync(desc, WTF::move(callback));
    }

    void createRenderPipelineAsync(const GPU::RenderPipelineDescriptor& desc, PipelineCallback<GPU::RenderPipeline>&& callback) final
    {
        completePipeline(createRenderPipeline(desc), WTF::move(callback));
    }

    void createRenderPipelineWithPipelineLayoutFromPipelineAsync(const GPU::RenderPipelineDescriptor& desc, const GPU::RenderPipeline& previous, PipelineCallback<GPU::RenderPipeline>&& callback) final
    {
        if (!previous.isValid() || &static_cast<const MonelWebGPURenderPipeline&>(previous).owner() != this)
            return callback(std::unexpected(GPU::PipelineError { GPU::PipelineErrorReason::Validation, "Invalid WebGPU replacement pipeline"_s }));
        createRenderPipelineAsync(desc, WTF::move(callback));
    }

    RefPtr<GPU::CommandEncoder> createCommandEncoder(const GPU::CommandEncoderDescriptor& descriptor) final
    {
        auto encoder = makeObject<MonelWebGPUCommandEncoder>(*this);
        encoder->setLabel(RefPtr { descriptor.label });
        return encoder;
    }

    RefPtr<GPU::RenderBundleEncoder> createRenderBundleEncoder(const GPU::RenderBundleEncoderDescriptor& descriptor) final
    {
        auto encoder = makeObject<MonelWebGPURenderBundleEncoder>(*this);
        encoder->setLabel(RefPtr { descriptor.label });
        return encoder;
    }

    RefPtr<GPU::QuerySet> createQuerySet(const GPU::QuerySetDescriptor&) final
    {
        generateAValidationError("WebGPU queries cannot cross the command channel"_s);
        return createInvalidQuerySet();
    }

    void pushErrorScope(GPU::ErrorFilter filter) final
    {
        m_errorScopes.append(ErrorScope { filter, std::nullopt });
    }

    void popErrorScope(CompletionHandler<void(bool, std::optional<GPU::Error>&&)>&& callback) final
    {
        if (m_errorScopes.isEmpty())
            return callback(false, std::nullopt);
        callback(true, m_errorScopes.takeLast().error);
    }

    void setUncapturedErrorCallback(Function<void(GPU::Error&&)>&& callback) final
    {
        m_uncapturedError = WTF::move(callback);
    }

    void generateAValidationError(RefPtr<StringImpl>&& message) final
    {
        if (m_paused || isLost())
            return;
        GPU::Error error { GPU::ErrorType::Validation, WTF::move(message) };
        for (auto& scope : std::views::reverse(m_errorScopes)) {
            if (scope.filter != GPU::ErrorFilter::Validation)
                continue;
            if (!scope.error)
                scope.error = WTF::move(error);
            return;
        }
        if (m_uncapturedError)
            m_uncapturedError(WTF::move(error));
    }

    void pauseAllErrorReporting(bool paused) final { m_paused = paused; }

    RefPtr<GPU::RenderBundleEncoder> createInvalidRenderBundleEncoder(RefPtr<StringImpl>&& error) final
    {
        auto encoder = makeObject<MonelWebGPURenderBundleEncoder>(*this);
        encoder->makeInvalid(WTF::move(error));
        return encoder;
    }

    RefPtr<GPU::BindGroup> createInvalidBindGroup() final { return invalidObject<MonelWebGPUBindGroup>(*this, 0); }
    RefPtr<GPU::BindGroupLayout> createInvalidBindGroupLayout() final { return invalidObject<MonelWebGPUBindGroupLayout>(*this); }
    RefPtr<GPU::Buffer> createInvalidBuffer() final { return invalidObject<MonelWebGPUBuffer>(*this, m_state, 0, GPU::BufferDescriptor { }); }
    RefPtr<GPU::CommandBuffer> createInvalidCommandBuffer() final { return invalidObject<MonelWebGPUCommandBuffer>(*this); }
    RefPtr<GPU::CommandEncoder> createInvalidCommandEncoder() final { return invalidObject<MonelWebGPUCommandEncoder>(*this); }
    RefPtr<GPU::ComputePipeline> createInvalidComputePipeline() final { return invalidObject<MonelWebGPUComputePipeline>(*this, 0); }
    RefPtr<GPU::PipelineLayout> createInvalidPipelineLayout() final { return invalidObject<MonelWebGPUPipelineLayout>(*this); }
    RefPtr<GPU::QuerySet> createInvalidQuerySet() final { return invalidObject<MonelWebGPUQuerySet>(*this); }
    RefPtr<GPU::RenderPipeline> createInvalidRenderPipeline() final { return invalidObject<MonelWebGPURenderPipeline>(*this, 0); }
    RefPtr<GPU::Sampler> createInvalidSampler() final { return invalidObject<MonelWebGPUSampler>(*this); }
    RefPtr<GPU::ShaderModule> createInvalidShaderModule() final { return invalidObject<MonelWebGPUShaderModule>(*this, 0); }
    RefPtr<GPU::Texture> createInvalidTexture() final { return invalidObject<MonelWebGPUTexture>(*this, GPU::TextureDescriptor { }); }

private:
    bool submit(CommandRecord command)
    {
        std::vector<CommandRecord> batch;
        batch.push_back(std::move(command));
        auto result = m_state->submitBatch(std::move(batch));
        if (!result.ok)
            generateAValidationError(WTF::String::fromUTF8(result.errorMessage).impl());
        return result.ok;
    }

    struct ErrorScope {
        GPU::ErrorFilter filter;
        std::optional<GPU::Error> error;
    };

    Ref<GPU::Adapter> m_adapter;
    std::shared_ptr<MonelWebGPUContextState> m_state;
    RefPtr<MonelWebGPUQueue> m_queue;
    Vector<ErrorScope> m_errorScopes;
    Function<void(GPU::Error&&)> m_uncapturedError;
    CompletionHandler<void(GPU::DeviceLostReason, RefPtr<StringImpl>&&)> m_lostCallback;
    bool m_paused { false };
};

class MonelWebGPUPresentationContext final : public GPUObject<GPU::PresentationContext> {
public:
    void configure(const GPU::CanvasConfiguration& config) final
    {
        unconfigure();
        auto& device = static_cast<MonelWebGPUDevice&>(config.device.get());
        auto& state = device.contextState();
        bool premultiplied = config.compositingAlphaMode == GPU::CanvasAlphaMode::Premultiplied;
        if (!state->ensureCreated(config.width, config.height, translateColorFormat(config.format), premultiplied, "webgpu-canvas")) {
            if (config.reportValidationErrors)
                device.generateAValidationError("Failed to configure the WebGPU surface"_s);
            return;
        }
        m_device = &device;
        m_size = { config.width, config.height, 1 };
        m_format = config.format;
        m_usage = config.usage;
    }

    void unconfigure() final
    {
        discardTexture();
        m_device = nullptr;
    }

    void present(uint32_t frameIndex) final
    {
        if (!m_device)
            return;
        discardTexture();
        auto reply = m_device->contextState()->present(frameIndex);
        if (!reply.ok)
            m_device->generateAValidationError(WTF::String::fromUTF8(reply.errorMessage).impl());
    }

    RefPtr<GPU::Texture> getCurrentTexture(uint32_t frameIndex) final
    {
        if (!m_device || m_device->isLost())
            return nullptr;
        if (m_texture && m_frameIndex == frameIndex)
            return m_texture;
        discardTexture();
        GPU::TextureDescriptor descriptor;
        descriptor.size = m_size;
        descriptor.format = m_format;
        descriptor.usage = m_usage;
        m_frameIndex = frameIndex;
        m_texture = m_device->createTexture(descriptor);
        return m_texture;
    }

    void renderBufferWasReplaced(uint32_t frameIndex) final
    {
        if (frameIndex == m_frameIndex)
            discardTexture();
    }

    // The remote surface protocol does not carry GPU timestamps or IOSurfaces.
    Seconds lastFrameGPUCost() const final { return 0_s; }
    Seconds lastFramePresentStall() const final { return 0_s; }
#if PLATFORM(COCOA)
    bool copyRenderBuffer(uint32_t, IOSurfaceRef, GPU::RenderBufferCopyColorSpace) final { return false; }
#endif

private:
    void discardTexture()
    {
        if (m_texture)
            std::exchange(m_texture, nullptr)->destroy();
    }

    RefPtr<MonelWebGPUDevice> m_device;
    RefPtr<GPU::Texture> m_texture;
    GPU::Extent3D m_size;
    GPU::TextureFormat m_format { GPU::TextureFormat::Bgra8unorm };
    OptionSet<GPU::TextureUsage> m_usage;
    uint32_t m_frameIndex { 0 };
};

class MonelWebGPUCompositorIntegration final : public WebCore::WebGPUCompositorIntegration {
public:
#if PLATFORM(COCOA)
    uint32_t recreateRenderBuffers(int, int, WebCore::ColorSpace&&, WebCore::AlphaPremultiplication, GPU::TextureFormat, GPU::Device& device) final
    {
        m_device = device;
        // Monel presents a single remote surface per GPU context. Its image
        // identifier travels with PresentFrame rather than a Mach send right.
        return 1;
    }

    void prepareForDisplay(uint32_t, CompletionHandler<void(MachSendRight&&, std::optional<uint32_t>)>&& callback) final
    {
        callback({ }, std::nullopt);
    }
#endif

    RefPtr<WebCore::NativeImage> copyNativeImage(uint32_t) final
    {
        if (auto device = m_device.get())
            device->generateAValidationError("WebGPU remote surfaces do not support native image readback"_s);
        return nullptr;
    }

#if ENABLE(MEDIA_STREAM) || ENABLE(WEB_CODECS)
    RefPtr<WebCore::VideoFrame> copyVideoFrame(uint32_t) final
    {
        if (auto device = m_device.get())
            device->generateAValidationError("WebGPU remote surfaces do not support video readback"_s);
        return nullptr;
    }
#endif

    void updateContentsHeadroom(float headroom) final
    {
        if (headroom > 1) {
            if (auto device = m_device.get())
                device->generateAValidationError("WebGPU remote surfaces do not support extended dynamic range"_s);
        }
    }

private:
    ThreadSafeWeakPtr<GPU::Device> m_device;
};

class MonelWebGPUInstance final : public GPUObject<GPU::Instance> {
public:
    MonelWebGPUInstance(uint64_t pageId, std::shared_ptr<CommandSink> sink, std::shared_ptr<std::atomic<uint64_t>> nextContextId)
        : m_pageId(pageId)
        , m_sink(std::move(sink))
        , m_nextContextId(std::move(nextContextId))
    {
    }

    GPU::DispatchEventsResult dispatchEvents(Seconds) final
    {
        // CommandSink delivers replies inline, without a native event queue.
        return isValid() ? GPU::DispatchEventsResult::NotNeeded : GPU::DispatchEventsResult::Failed;
    }

    void requestAdapter(const GPU::RequestAdapterOptions&, CompletionHandler<void(RefPtr<GPU::Adapter>&&)>&&) final;

#if PLATFORM(COCOA)
    RefPtr<GPU::PresentationContext> createPresentationContext(const GPU::PresentationContextDescriptor&) final
    {
        // This entry point is for the native IOSurface compositor only.
        return nullptr;
    }
#endif

    void destroy() final
    {
        if (!isValid())
            return;
        invalidate();
        for (auto& weakDevice : std::exchange(m_devices, { })) {
            if (auto device = weakDevice.get())
                device->destroy();
        }
        m_sink.reset();
    }

    Ref<GPU::Device> createDevice(GPU::Adapter& adapter, const GPU::DeviceDescriptor& descriptor)
    {
        auto contextId = m_nextContextId->fetch_add(1, std::memory_order_relaxed);
        auto state = std::make_shared<MonelWebGPUContextState>(m_pageId, contextId, m_sink);
        auto device = makeObject<MonelWebGPUDevice>(adapter, std::move(state), descriptor);
        m_devices.removeAllMatching([](auto& entry) { return !entry.get(); });
        m_devices.append(ThreadSafeWeakPtr<GPU::Device> { device.get() });
        return device;
    }

private:
    uint64_t m_pageId;
    std::shared_ptr<CommandSink> m_sink;
    std::shared_ptr<std::atomic<uint64_t>> m_nextContextId;
    Vector<ThreadSafeWeakPtr<GPU::Device>> m_devices;
};

class MonelWebGPUAdapter final : public GPUObject<GPU::Adapter> {
public:
    explicit MonelWebGPUAdapter(MonelWebGPUInstance& instance)
        : m_instance(instance)
    {
    }

    RefPtr<GPU::Instance> instance() const final { return m_instance.ptr(); }
    bool isValid() const final { return m_instance->isValid() && GPUObject::isValid(); }
    Vector<GPU::FeatureName> features() const final { return { GPU::FeatureName::CoreFeaturesAndLimits }; }
    const GPU::Limits& limits() const final { return m_limits; }
    GPU::AdapterInfo info() final { return { "Monel wgpu SharedDevice"_s }; }
    bool isXRCompatible() const final { return false; }

    void requestDevice(const GPU::DeviceDescriptor& descriptor, CompletionHandler<void(std::expected<Ref<GPU::Device>, RefPtr<StringImpl>>&&)>&& callback) final
    {
        if (!isValid() || m_requested) {
            callback(std::unexpected(RefPtr<StringImpl> { "WebGPU adapter is no longer available"_s }));
            return;
        }
        if (std::ranges::any_of(descriptor.requiredFeatures, [](auto feature) { return feature != GPU::FeatureName::CoreFeaturesAndLimits; })) {
            callback(std::unexpected(RefPtr<StringImpl> { "Unsupported WebGPU device feature"_s }));
            return;
        }
        m_requested = true;
        callback(m_instance->createDevice(*this, descriptor));
    }

private:
    Ref<MonelWebGPUInstance> m_instance;
    GPU::Limits m_limits { makeBoundedSupportedLimits() };
    bool m_requested { false };
};

void MonelWebGPUInstance::requestAdapter(const GPU::RequestAdapterOptions& options, CompletionHandler<void(RefPtr<GPU::Adapter>&&)>&& callback)
{
    if (!isValid() || !m_sink || options.forceFallbackAdapter || options.xrCompatible)
        return callback(nullptr);
    callback(makeObject<MonelWebGPUAdapter>(*this));
}

class MonelWebGPU final : public RefCounted<MonelWebGPU>, public WebCore::WebGPUIntegration {
public:
    MonelWebGPU(uint64_t pageId, std::shared_ptr<CommandSink> sink, std::shared_ptr<std::atomic<uint64_t>> nextContextId)
        : m_instance(makeObject<MonelWebGPUInstance>(pageId, std::move(sink), std::move(nextContextId)))
    {
    }

    void ref() const final { RefCounted<MonelWebGPU>::ref(); }
    void deref() const final { RefCounted<MonelWebGPU>::deref(); }
    void destroy() final { m_instance->destroy(); }
    bool isLost() const final { return !m_instance->isValid(); }

    void requestAdapter(const GPU::RequestAdapterOptions& options, CompletionHandler<void(RefPtr<GPU::Adapter>&&)>&& callback) final
    {
        m_instance->requestAdapter(options, WTF::move(callback));
    }

    RefPtr<GPU::PresentationContext> createPresentationContext(const WebCore::WebGPUPresentationContextDescriptor&) final
    {
        if (isLost())
            return nullptr;
        return makeObject<MonelWebGPUPresentationContext>();
    }

    RefPtr<WebCore::WebGPUCompositorIntegration> createCompositorIntegration() final
    {
        if (isLost())
            return nullptr;
        return makeObject<MonelWebGPUCompositorIntegration>();
    }

    void copyExternalImageToTexture(GPU::Queue& queue, const WebCore::WebGPUExternalImageSource&, const WebCore::WebGPUImageCopyTextureTagged&, const GPU::Extent3D&) final
    {
        if (auto device = queue.device())
            device->generateAValidationError("WebGPU external images cannot cross the command channel"_s);
    }

    RefPtr<WebCore::NativeImage> nativeImage(GPU::Queue& queue, WebCore::VideoFrame&) final
    {
        if (auto device = queue.device())
            device->generateAValidationError("WebGPU native video images cannot cross the command channel"_s);
        return nullptr;
    }

    RefPtr<GPU::ExternalTexture> importExternalTexture(GPU::Device& device, const WebCore::WebGPUExternalTextureDescriptor&) final
    {
        device.generateAValidationError("WebGPU external textures cannot cross the command channel"_s);
        return nullptr;
    }

#if PLATFORM(COCOA) && ENABLE(VIDEO)
    void updateExternalTexture(GPU::Device& device, const GPU::ExternalTexture&, const WebCore::MediaPlayerIdentifier&) final
    {
        device.generateAValidationError("WebGPU external textures cannot cross the command channel"_s);
    }
#endif

private:
    Ref<MonelWebGPUInstance> m_instance;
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

Ref<WebCore::WebGPUIntegration> MonelGpu3dBridge::createGPUForWebGPU() const
{
    return makeObject<MonelWebGPU>(m_pageId, m_sink, m_nextContextId);
}

std::unique_ptr<MonelWebGL2Session> MonelGpu3dBridge::createWebGL2Session(
    uint32_t width,
    uint32_t height,
    bool premultipliedAlpha) const
{
    uint64_t contextId = m_nextContextId->fetch_add(1, std::memory_order_relaxed);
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

Ref<WebCore::WebGPUIntegration> createMonelWebGPU(uint64_t pageId, std::shared_ptr<CommandSink> sink)
{
    return makeObject<MonelWebGPU>(pageId, std::move(sink), std::make_shared<std::atomic<uint64_t>>(1));
}

} // namespace Monel::Gpu3d
