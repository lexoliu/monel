// Build with clang++ -std=c++23 -pthread tests/IpcWriter.cpp IpcProtocol.cpp MsgPack.cpp.
#include "../IpcProtocol.h"

#include <cassert>
#include <chrono>
#include <csignal>
#include <future>
#include <poll.h>
#include <unistd.h>

using namespace std::chrono_literals;
using namespace Monel;

int main()
{
    std::signal(SIGPIPE, SIG_IGN);
    int fds[2];
    assert(!pipe(fds));
    {
        Ipc::IpcWriter writer(fds[1]);
        uint64_t sequence = 0;
        auto receive = [&](std::string_view type) {
            std::vector<uint8_t> bytes;
            std::string error;
            bool eof = false;
            assert(MsgPack::readFramedMessage(fds[0], bytes, error, eof));
            auto message = MsgPack::decode(bytes);
            assert(message.ok());
            assert(message.value->mapGet("seq")->asUint64() == ++sequence);
            auto* payload = message.value->mapGet("payload");
            assert(payload->mapGet("type")->asString() == type);
            return *payload;
        };
        auto send = [&](uint64_t id, uint32_t side) {
            // Canvas image IDs are replaceable while still queued.
            assert(writer.sendRegisterImageOwned(0x2000000000000000ULL + id, side, side,
                Ipc::ImagePixelFormat::Rgba8, true, std::vector<uint8_t>(side * side * 4, id)));
        };
        auto waitForWrite = [&] {
            pollfd reader { fds[0], POLLIN, 0 };
            assert(poll(&reader, 1, 1000) == 1 && (reader.revents & POLLIN));
        };

        // Stall the writer in a message larger than the pipe. Sixteen more
        // 4 MiB images fill the 64 MiB queue and stop the next producer.
        send(0, 1024);
        waitForWrite();
        for (unsigned id = 1; id <= 16; ++id)
            send(id, 1024);
        std::promise<void> started;
        auto producer = std::async(std::launch::async, [&] {
            started.set_value();
            return writer.sendReady("unblocked");
        });
        started.get_future().get();
        assert(producer.wait_for(100ms) == std::future_status::timeout);
        receive("RegisterImage");
        waitForWrite();

        // The head is now stuck in the pipe. Only replacements can reduce
        // the backlog below the 32 MiB resume threshold.
        for (unsigned id = 9; id <= 16; ++id)
            send(id, 1);
        assert(producer.wait_for(1s) == std::future_status::ready && producer.get());
        assert(writer.sendCommitFramePacked(1, 1, 8, 8, 1, { }));
        assert(writer.sendNavigationStarted(1, "https://example.test/"));
        assert(writer.sendCommitFramePacked(1, 2, 8, 8, 1, { }));
        auto flushed = std::async(std::launch::async, [&] { writer.flush(); });
        assert(flushed.wait_for(100ms) == std::future_status::timeout);
        for (unsigned id = 1; id <= 16; ++id) {
            auto image = receive("RegisterImage");
            auto* pixels = image.mapGet("pixels")->asBinary();
            assert(pixels->size() == (id < 9 ? 4 * 1024 * 1024 : 4));
            assert(pixels->front() == id && pixels->back() == id);
        }
        receive("Ready");
        receive("NavigationStarted");
        assert(receive("CommitFramePacked").mapGet("generation")->asUint64() == 2);
        assert(flushed.wait_for(1s) == std::future_status::ready);
        flushed.get();
        assert(writer.sendReady("idle"));
        receive("Ready");
        writer.flush();
        close(fds[0]);
        assert(writer.sendReady("broken"));
        writer.flush();
        assert(!writer.sendReady("closed"));
    }
    close(fds[1]);
}
