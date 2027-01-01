// Build with clang++ -std=c++23 tests/ResponseBytes.cpp MsgPack.cpp.
#include "../MsgPack.h"

#include <cassert>
#include <utility>

using namespace Monel::MsgPack;

int main()
{
    Encoder writer;
    writer.writeMapHeader(1);
    const Binary input { 0, 1, 128, 255 };
    writer.writeFieldBinary("data", input);
    auto frame = writer.takeBytes();
    auto message = decode(frame);
    assert(message.ok());
    auto* field = message.value->mapGet("data");
    assert(field && field->asBinary());
    auto* storage = field->asBinary()->data();
    auto bytes = std::move(*field).takeByteSequence();
    assert(bytes && bytes->data() == storage);
    message.value.reset();
    frame.assign(frame.size(), 0);
    assert(*bytes == input);

    auto takeArray = [](uint64_t last) {
        return Value(Array { Value(uint64_t { 0 }), Value(last) }).takeByteSequence();
    };
    assert(takeArray(255) == Binary({ 0, 255 }));
    assert(!takeArray(256));
    assert(!Value(true).takeByteSequence());
    assert(Value(Binary { }).takeByteSequence()->empty());
}
