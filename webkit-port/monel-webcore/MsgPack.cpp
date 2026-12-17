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

#include "MsgPack.h"

#include <bit>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#if defined(_WIN32)
#include <io.h>
#else
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace Monel::MsgPack {

std::optional<bool> Value::asBool() const
{
    if (auto* p = std::get_if<bool>(&data))
        return *p;
    return std::nullopt;
}

std::optional<int64_t> Value::asInt64() const
{
    if (auto* p = std::get_if<int64_t>(&data))
        return *p;
    if (auto* p = std::get_if<uint64_t>(&data)) {
        if (*p <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            return static_cast<int64_t>(*p);
    }
    return std::nullopt;
}

std::optional<uint64_t> Value::asUint64() const
{
    if (auto* p = std::get_if<uint64_t>(&data))
        return *p;
    if (auto* p = std::get_if<int64_t>(&data)) {
        if (*p >= 0)
            return static_cast<uint64_t>(*p);
    }
    return std::nullopt;
}

std::optional<double> Value::asDouble() const
{
    if (auto* p = std::get_if<double>(&data))
        return *p;
    if (auto* p = std::get_if<int64_t>(&data))
        return static_cast<double>(*p);
    if (auto* p = std::get_if<uint64_t>(&data))
        return static_cast<double>(*p);
    return std::nullopt;
}

std::optional<std::string_view> Value::asString() const
{
    if (auto* p = std::get_if<std::string>(&data))
        return std::string_view(*p);
    return std::nullopt;
}

const Binary* Value::asBinary() const
{
    return std::get_if<Binary>(&data);
}

const Array* Value::asArray() const
{
    return std::get_if<Array>(&data);
}

const Map* Value::asMap() const
{
    return std::get_if<Map>(&data);
}

const Value* Value::mapGet(std::string_view key) const
{
    const auto* m = asMap();
    if (!m)
        return nullptr;
    for (const auto& [k, v] : *m) {
        if (k == key)
            return &v;
    }
    return nullptr;
}

std::optional<std::vector<uint8_t>> Value::asByteSequence() const
{
    if (const auto* bin = asBinary())
        return *bin;
    if (const auto* arr = asArray()) {
        std::vector<uint8_t> out;
        out.reserve(arr->size());
        for (const auto& item : *arr) {
            auto v = item.asUint64();
            if (!v || *v > 255u)
                return std::nullopt;
            out.push_back(static_cast<uint8_t>(*v));
        }
        return out;
    }
    return std::nullopt;
}

Encoder::Encoder(size_t reserveBytes)
{
    m_buffer.reserve(reserveBytes);
}

void Encoder::appendU8(uint8_t v)
{
    m_buffer.push_back(v);
}

void Encoder::appendBE16(uint16_t v)
{
    m_buffer.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    m_buffer.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void Encoder::appendBE32(uint32_t v)
{
    m_buffer.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    m_buffer.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    m_buffer.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    m_buffer.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void Encoder::appendBE64(uint64_t v)
{
    m_buffer.push_back(static_cast<uint8_t>((v >> 56) & 0xFFu));
    m_buffer.push_back(static_cast<uint8_t>((v >> 48) & 0xFFu));
    m_buffer.push_back(static_cast<uint8_t>((v >> 40) & 0xFFu));
    m_buffer.push_back(static_cast<uint8_t>((v >> 32) & 0xFFu));
    m_buffer.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    m_buffer.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    m_buffer.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    m_buffer.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void Encoder::writeNil()
{
    appendU8(0xC0u);
}

void Encoder::writeBool(bool v)
{
    appendU8(v ? 0xC3u : 0xC2u);
}

void Encoder::writeInt(int64_t v)
{
    if (v >= 0) {
        writeUint(static_cast<uint64_t>(v));
        return;
    }
    if (v >= -32) {
        appendU8(static_cast<uint8_t>(v));
    } else if (v >= std::numeric_limits<int8_t>::min()) {
        appendU8(0xD0u);
        appendU8(static_cast<uint8_t>(static_cast<int8_t>(v)));
    } else if (v >= std::numeric_limits<int16_t>::min()) {
        appendU8(0xD1u);
        appendBE16(static_cast<uint16_t>(static_cast<int16_t>(v)));
    } else if (v >= std::numeric_limits<int32_t>::min()) {
        appendU8(0xD2u);
        appendBE32(static_cast<uint32_t>(static_cast<int32_t>(v)));
    } else {
        appendU8(0xD3u);
        appendBE64(static_cast<uint64_t>(v));
    }
}

void Encoder::writeUint(uint64_t v)
{
    if (v <= 0x7Fu) {
        appendU8(static_cast<uint8_t>(v));
    } else if (v <= 0xFFu) {
        appendU8(0xCCu);
        appendU8(static_cast<uint8_t>(v));
    } else if (v <= 0xFFFFu) {
        appendU8(0xCDu);
        appendBE16(static_cast<uint16_t>(v));
    } else if (v <= 0xFFFFFFFFu) {
        appendU8(0xCEu);
        appendBE32(static_cast<uint32_t>(v));
    } else {
        appendU8(0xCFu);
        appendBE64(v);
    }
}

void Encoder::writeFloat32(float v)
{
    appendU8(0xCAu);
    appendBE32(std::bit_cast<uint32_t>(v));
}

void Encoder::writeFloat64(double v)
{
    appendU8(0xCBu);
    appendBE64(std::bit_cast<uint64_t>(v));
}

void Encoder::writeString(std::string_view s)
{
    const size_t len = s.size();
    if (len <= 31) {
        appendU8(static_cast<uint8_t>(0xA0u | len));
    } else if (len <= 0xFFu) {
        appendU8(0xD9u);
        appendU8(static_cast<uint8_t>(len));
    } else if (len <= 0xFFFFu) {
        appendU8(0xDAu);
        appendBE16(static_cast<uint16_t>(len));
    } else {
        appendU8(0xDBu);
        appendBE32(static_cast<uint32_t>(len));
    }
    const auto* ptr = reinterpret_cast<const uint8_t*>(s.data());
    m_buffer.insert(m_buffer.end(), ptr, ptr + len);
}

void Encoder::writeBinaryHeader(size_t len)
{
    if (len <= 0xFFu) {
        appendU8(0xC4u);
        appendU8(static_cast<uint8_t>(len));
    } else if (len <= 0xFFFFu) {
        appendU8(0xC5u);
        appendBE16(static_cast<uint16_t>(len));
    } else {
        appendU8(0xC6u);
        appendBE32(static_cast<uint32_t>(len));
    }
}

void Encoder::writeBinary(std::span<const uint8_t> bytes)
{
    writeBinaryHeader(bytes.size());
    m_buffer.insert(m_buffer.end(), bytes.begin(), bytes.end());
}

void Encoder::writeArrayHeader(size_t count)
{
    if (count <= 15) {
        appendU8(static_cast<uint8_t>(0x90u | count));
    } else if (count <= 0xFFFFu) {
        appendU8(0xDCu);
        appendBE16(static_cast<uint16_t>(count));
    } else {
        appendU8(0xDDu);
        appendBE32(static_cast<uint32_t>(count));
    }
}

void Encoder::writeMapHeader(size_t count)
{
    if (count <= 15) {
        appendU8(static_cast<uint8_t>(0x80u | count));
    } else if (count <= 0xFFFFu) {
        appendU8(0xDEu);
        appendBE16(static_cast<uint16_t>(count));
    } else {
        appendU8(0xDFu);
        appendBE32(static_cast<uint32_t>(count));
    }
}

namespace {

class Decoder {
public:
    explicit Decoder(std::span<const uint8_t> input)
        : m_input(input)
    {
    }

    DecodeResult run()
    {
        auto value = decodeValue(0);
        if (!value)
            return { std::nullopt, std::move(m_error) };
        if (m_offset != m_input.size())
            return { std::nullopt, "trailing bytes after MessagePack root value" };
        return { std::move(*value), {} };
    }

private:
    bool readBytes(size_t n, std::span<const uint8_t>& out)
    {
        if (n > m_input.size() - m_offset) {
            m_error = "unexpected EOF in MessagePack stream";
            return false;
        }
        out = m_input.subspan(m_offset, n);
        m_offset += n;
        return true;
    }

    bool readU8(uint8_t& out)
    {
        std::span<const uint8_t> s;
        if (!readBytes(1, s))
            return false;
        out = s[0];
        return true;
    }

    bool readBE16(uint16_t& out)
    {
        std::span<const uint8_t> s;
        if (!readBytes(2, s))
            return false;
        out = static_cast<uint16_t>((static_cast<uint16_t>(s[0]) << 8) | static_cast<uint16_t>(s[1]));
        return true;
    }

    bool readBE32(uint32_t& out)
    {
        std::span<const uint8_t> s;
        if (!readBytes(4, s))
            return false;
        out = (static_cast<uint32_t>(s[0]) << 24)
            | (static_cast<uint32_t>(s[1]) << 16)
            | (static_cast<uint32_t>(s[2]) << 8)
            | static_cast<uint32_t>(s[3]);
        return true;
    }

    bool readBE64(uint64_t& out)
    {
        std::span<const uint8_t> s;
        if (!readBytes(8, s))
            return false;
        out = (static_cast<uint64_t>(s[0]) << 56)
            | (static_cast<uint64_t>(s[1]) << 48)
            | (static_cast<uint64_t>(s[2]) << 40)
            | (static_cast<uint64_t>(s[3]) << 32)
            | (static_cast<uint64_t>(s[4]) << 24)
            | (static_cast<uint64_t>(s[5]) << 16)
            | (static_cast<uint64_t>(s[6]) << 8)
            | static_cast<uint64_t>(s[7]);
        return true;
    }

    std::optional<Value> decodeString(size_t len)
    {
        std::span<const uint8_t> s;
        if (!readBytes(len, s))
            return std::nullopt;
        return Value(std::string(reinterpret_cast<const char*>(s.data()), s.size()));
    }

    std::optional<Value> decodeBinary(size_t len)
    {
        std::span<const uint8_t> s;
        if (!readBytes(len, s))
            return std::nullopt;
        return Value(Binary(s.begin(), s.end()));
    }

    std::optional<Value> decodeArray(size_t count, uint32_t depth)
    {
        if (count > kMaxContainerItems || count > m_input.size() - m_offset) {
            m_error = "MessagePack array size exceeds bounds";
            return std::nullopt;
        }
        Array arr;
        arr.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            auto item = decodeValue(depth + 1);
            if (!item)
                return std::nullopt;
            arr.push_back(std::move(*item));
        }
        return Value(std::move(arr));
    }

    std::optional<Value> decodeMap(size_t count, uint32_t depth)
    {
        if (count > kMaxContainerItems || count * 2 > m_input.size() - m_offset) {
            m_error = "MessagePack map size exceeds bounds";
            return std::nullopt;
        }
        Map map;
        map.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            auto keyVal = decodeValue(depth + 1);
            if (!keyVal)
                return std::nullopt;
            if (!keyVal->isString()) {
                m_error = "MessagePack map key must be a UTF-8 string";
                return std::nullopt;
            }
            auto val = decodeValue(depth + 1);
            if (!val)
                return std::nullopt;
            map.emplace_back(std::move(std::get<std::string>(keyVal->data)), std::move(*val));
        }
        return Value(std::move(map));
    }

    std::optional<Value> decodeValue(uint32_t depth)
    {
        if (depth > kMaxNestingDepth) {
            m_error = "MessagePack nesting depth exceeded";
            return std::nullopt;
        }
        uint8_t tag = 0;
        if (!readU8(tag))
            return std::nullopt;

        if (tag <= 0x7Fu)
            return Value(static_cast<uint64_t>(tag));
        if (tag >= 0xE0u)
            return Value(static_cast<int64_t>(static_cast<int8_t>(tag)));
        if ((tag & 0xF0u) == 0x80u)
            return decodeMap(tag & 0x0Fu, depth);
        if ((tag & 0xF0u) == 0x90u)
            return decodeArray(tag & 0x0Fu, depth);
        if ((tag & 0xE0u) == 0xA0u)
            return decodeString(tag & 0x1Fu);

        switch (tag) {
        case 0xC0u:
            return Value(nullptr);
        case 0xC2u:
            return Value(false);
        case 0xC3u:
            return Value(true);
        case 0xC4u: {
            uint8_t len = 0;
            if (!readU8(len))
                return std::nullopt;
            return decodeBinary(len);
        }
        case 0xC5u: {
            uint16_t len = 0;
            if (!readBE16(len))
                return std::nullopt;
            return decodeBinary(len);
        }
        case 0xC6u: {
            uint32_t len = 0;
            if (!readBE32(len))
                return std::nullopt;
            return decodeBinary(len);
        }
        case 0xCAu: {
            uint32_t bits = 0;
            if (!readBE32(bits))
                return std::nullopt;
            return Value(static_cast<double>(std::bit_cast<float>(bits)));
        }
        case 0xCBu: {
            uint64_t bits = 0;
            if (!readBE64(bits))
                return std::nullopt;
            return Value(std::bit_cast<double>(bits));
        }
        case 0xCCu: {
            uint8_t v = 0;
            if (!readU8(v))
                return std::nullopt;
            return Value(static_cast<uint64_t>(v));
        }
        case 0xCDu: {
            uint16_t v = 0;
            if (!readBE16(v))
                return std::nullopt;
            return Value(static_cast<uint64_t>(v));
        }
        case 0xCEu: {
            uint32_t v = 0;
            if (!readBE32(v))
                return std::nullopt;
            return Value(static_cast<uint64_t>(v));
        }
        case 0xCFu: {
            uint64_t v = 0;
            if (!readBE64(v))
                return std::nullopt;
            return Value(v);
        }
        case 0xD0u: {
            uint8_t v = 0;
            if (!readU8(v))
                return std::nullopt;
            return Value(static_cast<int64_t>(static_cast<int8_t>(v)));
        }
        case 0xD1u: {
            uint16_t v = 0;
            if (!readBE16(v))
                return std::nullopt;
            return Value(static_cast<int64_t>(static_cast<int16_t>(v)));
        }
        case 0xD2u: {
            uint32_t v = 0;
            if (!readBE32(v))
                return std::nullopt;
            return Value(static_cast<int64_t>(static_cast<int32_t>(v)));
        }
        case 0xD3u: {
            uint64_t v = 0;
            if (!readBE64(v))
                return std::nullopt;
            return Value(static_cast<int64_t>(v));
        }
        case 0xD9u: {
            uint8_t len = 0;
            if (!readU8(len))
                return std::nullopt;
            return decodeString(len);
        }
        case 0xDAu: {
            uint16_t len = 0;
            if (!readBE16(len))
                return std::nullopt;
            return decodeString(len);
        }
        case 0xDBu: {
            uint32_t len = 0;
            if (!readBE32(len))
                return std::nullopt;
            return decodeString(len);
        }
        case 0xDCu: {
            uint16_t count = 0;
            if (!readBE16(count))
                return std::nullopt;
            return decodeArray(count, depth);
        }
        case 0xDDu: {
            uint32_t count = 0;
            if (!readBE32(count))
                return std::nullopt;
            return decodeArray(count, depth);
        }
        case 0xDEu: {
            uint16_t count = 0;
            if (!readBE16(count))
                return std::nullopt;
            return decodeMap(count, depth);
        }
        case 0xDFu: {
            uint32_t count = 0;
            if (!readBE32(count))
                return std::nullopt;
            return decodeMap(count, depth);
        }
        default:
            m_error = "unsupported or reserved MessagePack format byte";
            return std::nullopt;
        }
    }

    std::span<const uint8_t> m_input;
    size_t m_offset { 0 };
    std::string m_error;
};

bool readExact(int fd, uint8_t* dst, size_t len, bool allowCleanEofAtStart, bool& outCleanEof, std::string& outError)
{
    outCleanEof = false;
    size_t total = 0;
    while (total < len) {
#if defined(_WIN32)
        int chunk = static_cast<int>(std::min<size_t>(len - total, static_cast<size_t>(std::numeric_limits<int>::max())));
        int n = ::_read(fd, dst + total, chunk);
#else
        ssize_t n = ::read(fd, dst + total, len - total);
#endif
        if (n < 0) {
            if (errno == EINTR)
                continue;
            outError = std::string("IPC read failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            if (total == 0 && allowCleanEofAtStart) {
                outCleanEof = true;
                return false;
            }
            outError = "unexpected EOF mid-frame on IPC stream";
            return false;
        }
        total += static_cast<size_t>(n);
    }
    return true;
}

#if defined(_WIN32)
bool writeExact(int fd, const uint8_t* src, size_t len, std::string& outError)
{
    size_t total = 0;
    while (total < len) {
        int chunk = static_cast<int>(std::min<size_t>(len - total, static_cast<size_t>(std::numeric_limits<int>::max())));
        int n = ::_write(fd, src + total, chunk);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            outError = std::string("IPC write failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            outError = "IPC write returned 0 bytes";
            return false;
        }
        total += static_cast<size_t>(n);
    }
    return true;
}
#endif

} // namespace

DecodeResult decode(std::span<const uint8_t> input)
{
    if (input.empty())
        return { std::nullopt, "empty MessagePack frame" };
    if (input.size() > kMaxMessageBytes)
        return { std::nullopt, "MessagePack frame exceeds MAX_MESSAGE_BYTES" };
    Decoder decoder(input);
    return decoder.run();
}

bool readFramedMessage(int fd, std::vector<uint8_t>& outPayload, std::string& outError, bool& outEof)
{
    outError.clear();
    outEof = false;

    uint8_t lenBuf[4] = {};
    if (!readExact(fd, lenBuf, sizeof(lenBuf), true, outEof, outError))
        return false;

    const uint32_t length = static_cast<uint32_t>(lenBuf[0])
        | (static_cast<uint32_t>(lenBuf[1]) << 8)
        | (static_cast<uint32_t>(lenBuf[2]) << 16)
        | (static_cast<uint32_t>(lenBuf[3]) << 24);

    if (length == 0) {
        outError = "IPC frame length must be greater than zero";
        return false;
    }
    if (length > kMaxMessageBytes) {
        outError = "IPC frame length exceeds MAX_MESSAGE_BYTES (8 MiB)";
        return false;
    }

    outPayload.resize(length);
    bool midEof = false;
    if (!readExact(fd, outPayload.data(), length, false, midEof, outError))
        return false;
    return true;
}

bool writeFramedMessage(int fd, std::span<const uint8_t> payload, std::string& outError)
{
    const std::span<const uint8_t> segments[1] = { payload };
    return writeFramedMessageV(fd, segments, outError);
}

bool writeFramedMessageV(int fd, std::span<const std::span<const uint8_t>> segments, std::string& outError)
{
    outError.clear();
    size_t totalLen = 0;
    for (const auto& seg : segments) {
        if (seg.size() > kMaxMessageBytes - totalLen) {
            outError = "refusing to write IPC frame exceeding MAX_MESSAGE_BYTES (8 MiB)";
            return false;
        }
        totalLen += seg.size();
    }
    if (totalLen == 0) {
        outError = "refusing to write empty IPC frame";
        return false;
    }

    const uint32_t len = static_cast<uint32_t>(totalLen);
    uint8_t header[4] = {
        static_cast<uint8_t>(len & 0xFFu),
        static_cast<uint8_t>((len >> 8) & 0xFFu),
        static_cast<uint8_t>((len >> 16) & 0xFFu),
        static_cast<uint8_t>((len >> 24) & 0xFFu),
    };

#if !defined(_WIN32)
    constexpr size_t kMaxInlineIov = 8;
    struct iovec iovs[kMaxInlineIov];
    size_t count = 0;
    iovs[count].iov_base = header;
    iovs[count].iov_len = sizeof(header);
    ++count;

    for (const auto& seg : segments) {
        if (seg.empty())
            continue;
        if (count >= kMaxInlineIov) {
            outError = "IPC writev segment count exceeded limit";
            return false;
        }
        iovs[count].iov_base = const_cast<uint8_t*>(seg.data());
        iovs[count].iov_len = seg.size();
        ++count;
    }

    size_t idx = 0;
    while (idx < count) {
        ssize_t n = ::writev(fd, iovs + idx, static_cast<int>(count - idx));
        if (n < 0) {
            if (errno == EINTR)
                continue;
            outError = std::string("IPC writev failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            outError = "IPC writev returned 0 bytes";
            return false;
        }
        size_t written = static_cast<size_t>(n);
        while (idx < count && written >= iovs[idx].iov_len) {
            written -= iovs[idx].iov_len;
            ++idx;
        }
        if (idx < count && written > 0) {
            iovs[idx].iov_base = static_cast<uint8_t*>(iovs[idx].iov_base) + written;
            iovs[idx].iov_len -= written;
        }
    }
    return true;
#else
    if (!writeExact(fd, header, sizeof(header), outError))
        return false;
    for (const auto& seg : segments) {
        if (!seg.empty() && !writeExact(fd, seg.data(), seg.size(), outError))
            return false;
    }
    return true;
#endif
}

} // namespace Monel::MsgPack
