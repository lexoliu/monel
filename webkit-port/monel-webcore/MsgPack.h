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

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace Monel::MsgPack {

inline constexpr uint32_t kMaxMessageBytes = 8u * 1024u * 1024u;
inline constexpr uint32_t kMaxNestingDepth = 64u;
inline constexpr uint32_t kMaxContainerItems = 500000u;

struct Value;

using Array = std::vector<Value>;
using MapEntry = std::pair<std::string, Value>;
using Map = std::vector<MapEntry>;
using Binary = std::vector<uint8_t>;

struct Value {
    using Storage = std::variant<
        std::monostate,
        bool,
        int64_t,
        uint64_t,
        double,
        std::string,
        Binary,
        Array,
        Map>;

    Storage data;

    Value() = default;
    Value(std::nullptr_t) : data(std::monostate {}) { }
    Value(bool v) : data(v) { }
    Value(int64_t v) : data(v) { }
    Value(uint64_t v) : data(v) { }
    Value(double v) : data(v) { }
    Value(std::string v) : data(std::move(v)) { }
    Value(Binary v) : data(std::move(v)) { }
    Value(Array v) : data(std::move(v)) { }
    Value(Map v) : data(std::move(v)) { }

    bool isNil() const { return std::holds_alternative<std::monostate>(data); }
    bool isBool() const { return std::holds_alternative<bool>(data); }
    bool isInt() const { return std::holds_alternative<int64_t>(data); }
    bool isUint() const { return std::holds_alternative<uint64_t>(data); }
    bool isFloat() const { return std::holds_alternative<double>(data); }
    bool isString() const { return std::holds_alternative<std::string>(data); }
    bool isBinary() const { return std::holds_alternative<Binary>(data); }
    bool isArray() const { return std::holds_alternative<Array>(data); }
    bool isMap() const { return std::holds_alternative<Map>(data); }

    std::optional<bool> asBool() const;
    std::optional<int64_t> asInt64() const;
    std::optional<uint64_t> asUint64() const;
    std::optional<double> asDouble() const;
    std::optional<std::string_view> asString() const;
    const Binary* asBinary() const;
    const Array* asArray() const;

    auto mapGet(this auto&& self, std::string_view key) -> decltype(&self)
    {
        if (auto* entries = std::get_if<Map>(&self.data)) {
            for (auto& [name, value] : *entries) {
                if (name == key)
                    return &value;
            }
        }
        return nullptr;
    }
    std::optional<Binary> takeByteSequence() &&;
};

class Encoder {
public:
    explicit Encoder(size_t reserveBytes = 256);

    void writeNil();
    void writeBool(bool v);
    void writeInt(int64_t v);
    void writeUint(uint64_t v);
    void writeFloat32(float v);
    void writeFloat64(double v);
    void writeString(std::string_view s);
    void writeBinaryHeader(size_t len);
    void writeBinary(std::span<const uint8_t> bytes);
    void writeArrayHeader(size_t count);
    void writeMapHeader(size_t count);
    void writeRawBytes(std::span<const uint8_t> raw)
    {
        m_buffer.insert(m_buffer.end(), raw.begin(), raw.end());
    }

    void writeKey(std::string_view key) { writeString(key); }
    void writeFieldNil(std::string_view key) { writeKey(key); writeNil(); }
    void writeFieldBool(std::string_view key, bool v) { writeKey(key); writeBool(v); }
    void writeFieldInt(std::string_view key, int64_t v) { writeKey(key); writeInt(v); }
    void writeFieldUint(std::string_view key, uint64_t v) { writeKey(key); writeUint(v); }
    void writeFieldFloat32(std::string_view key, float v) { writeKey(key); writeFloat32(v); }
    void writeFieldFloat64(std::string_view key, double v) { writeKey(key); writeFloat64(v); }
    void writeFieldString(std::string_view key, std::string_view v) { writeKey(key); writeString(v); }
    void writeFieldBinary(std::string_view key, std::span<const uint8_t> v) { writeKey(key); writeBinary(v); }

    const std::vector<uint8_t>& bytes() const { return m_buffer; }
    std::vector<uint8_t> takeBytes() { return std::move(m_buffer); }

private:
    void appendU8(uint8_t v);
    void appendBE16(uint16_t v);
    void appendBE32(uint32_t v);
    void appendBE64(uint64_t v);

    std::vector<uint8_t> m_buffer;
};

struct DecodeResult {
    std::optional<Value> value;
    std::string error;

    bool ok() const { return value.has_value(); }
};

DecodeResult decode(std::span<const uint8_t> input);

// Framing helpers: 4-byte little-endian unsigned length prefix + MessagePack body.
// Returns false on EOF or error (with errorMsg populated on protocol/IO failure).
bool readFramedMessage(int fd, std::vector<uint8_t>& outPayload, std::string& outError, bool& outEof);
bool writeFramedMessage(int fd, std::span<const uint8_t> payload, std::string& outError);
bool writeFramedMessageV(int fd, std::span<const std::span<const uint8_t>> segments, std::string& outError);

} // namespace Monel::MsgPack
