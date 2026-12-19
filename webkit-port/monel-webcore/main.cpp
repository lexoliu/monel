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

#include "IpcProtocol.h"
#include "MonelWebCoreHost.h"
#include "MonelWebRTCProvider.h"
#include "MsgPack.h"

#include <JavaScriptCore/InitializeThreading.h>
#include <JavaScriptCore/Options.h>
#include <WebCore/CommonAtomStrings.h>
#include <WebCore/ProcessIdentifier.h>
#include <WebCore/WebCoreJITOperations.h>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <wtf/MainThread.h>
#include <wtf/RefCounted.h>
#include <wtf/RunLoop.h>
#include <wtf/StackTrace.h>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif
#if PLATFORM(COCOA)
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread/introspection.h>
#include <pthread/qos.h>
#endif

namespace {

bool parseCliArgs(int argc, char** argv, int& outIpcFd)
{
    outIpcFd = -1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ipc-fd") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "MonelWebCore: --ipc-fd requires a file descriptor argument\n");
                return false;
            }
            char* end = nullptr;
            long val = std::strtol(argv[++i], &end, 10);
            if (!end || *end != '\0' || val < 0 || val > 65535) {
                std::fprintf(stderr, "MonelWebCore: invalid --ipc-fd value '%s'\n", argv[i]);
                return false;
            }
            outIpcFd = static_cast<int>(val);
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::fprintf(stderr, "Usage: MonelWebCore [--ipc-fd <fd>]\n");
            std::exit(0);
        } else {
            std::fprintf(stderr, "MonelWebCore: unrecognized argument '%s'\n", argv[i]);
            return false;
        }
    }
    return true;
}

#if !defined(_WIN32)
static uint8_t g_altStackMemory[128 * 1024];

void crashSignalHandler(int sig)
{
    std::fprintf(stderr, "MonelWebCore: fatal signal %d\n", sig);
    WTFReportBacktrace();
    std::fflush(stderr);
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

void installCrashHandlers()
{
    stack_t ss {};
    ss.ss_sp = g_altStackMemory;
    ss.ss_size = sizeof(g_altStackMemory);
    ss.ss_flags = 0;
    ::sigaltstack(&ss, nullptr);

    struct sigaction sa {};
    sa.sa_handler = crashSignalHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_ONSTACK | SA_RESETHAND;
    ::sigaction(SIGSEGV, &sa, nullptr);
    ::sigaction(SIGABRT, &sa, nullptr);
    ::sigaction(SIGTRAP, &sa, nullptr);
    ::sigaction(SIGBUS, &sa, nullptr);
    ::sigaction(SIGILL, &sa, nullptr);
}
#endif

#if PLATFORM(COCOA)
static pthread_introspection_hook_t g_prevPthreadHook = nullptr;

static void monelPthreadIntrospectionHook(unsigned int event, pthread_t thread, void* addr, size_t size)
{
    if (g_prevPthreadHook)
        g_prevPthreadHook(event, thread, addr, size);
    if (event == PTHREAD_INTROSPECTION_THREAD_START) {
        // Schedule JSC DFG/FTL/Wasm JIT compilers, concurrent GC markers, and IPC
        // threads on Apple Silicon Performance cores instead of Efficiency cores.
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        if (void* mem = std::malloc(64 * 1024)) {
            stack_t ss {};
            ss.ss_sp = mem;
            ss.ss_size = 64 * 1024;
            ss.ss_flags = 0;
            ::sigaltstack(&ss, nullptr);
        }
    }
}

void installDarwinThreadAltStackHook()
{
    g_prevPthreadHook = pthread_introspection_hook_install(&monelPthreadIntrospectionHook);
}
#endif

} // namespace

int main(int argc, char** argv)
{
#if PLATFORM(COCOA)
    // Run the WebCore engine main thread at user-interactive QoS so Apple Silicon
    // schedules it on Performance cores even when launched over SSH / background sessions.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    // Keep sandboxed MonelWebCore helper processes out of the macOS Dock and Cmd+Tab switcher.
    if (Class nsAppClass = objc_getClass("NSApplication")) {
        using SharedAppFn = id (*)(id, SEL);
        using SetPolicyFn = bool (*)(id, SEL, long);
        if (id app = reinterpret_cast<SharedAppFn>(objc_msgSend)(
                reinterpret_cast<id>(nsAppClass), sel_registerName("sharedApplication")))
            reinterpret_cast<SetPolicyFn>(objc_msgSend)(
                app, sel_registerName("setActivationPolicy:"), 2L /* NSApplicationActivationPolicyProhibited */);
    }
#endif
    int explicitIpcFd = -1;
    if (!parseCliArgs(argc, argv, explicitIpcFd))
        return 2;

    int ipcInFd = -1;
    int ipcOutFd = -1;
    bool closeDupOutFd = false;

#if defined(_WIN32)
    if (explicitIpcFd >= 0) {
        ipcInFd = explicitIpcFd;
        ipcOutFd = explicitIpcFd;
    } else {
        ::_setmode(::_fileno(stdin), _O_BINARY);
        ::_setmode(::_fileno(stdout), _O_BINARY);
        ipcInFd = ::_fileno(stdin);
        ipcOutFd = ::_dup(::_fileno(stdout));
        if (ipcOutFd < 0) {
            std::fprintf(stderr, "MonelWebCore: failed to dup stdout fd\n");
            return 1;
        }
        ::_dup2(::_fileno(stderr), ::_fileno(stdout));
        closeDupOutFd = true;
    }
#else
    std::signal(SIGPIPE, SIG_IGN);
    installCrashHandlers();
    if (explicitIpcFd >= 0) {
        ipcInFd = explicitIpcFd;
        ipcOutFd = explicitIpcFd;
    } else {
        ipcInFd = STDIN_FILENO;
        ipcOutFd = ::dup(STDOUT_FILENO);
        if (ipcOutFd < 0) {
            std::fprintf(stderr, "MonelWebCore: failed to dup stdout fd\n");
            return 1;
        }
        // Redirect stdout to stderr so stray library logs never corrupt binary IPC frames.
        ::dup2(STDERR_FILENO, STDOUT_FILENO);
        closeDupOutFd = true;
    }
#endif

    // Initialize JavaScriptCore, WTF, and WebCore singletons in required order.
    // WTF::initializeMainThread() calls WTF::initialize() and WTF::RunLoop::initializeMain().
#if PLATFORM(COCOA)
    WTF::initializeMainThread();
    installDarwinThreadAltStackHook();
    JSC::initialize();
    {
        JSC::Options::AllowUnfinalizedAccessScope scope;
        JSC::Options::priorityDeltaOfDFGCompilerThreads() = 0;
        JSC::Options::priorityDeltaOfFTLCompilerThreads() = 0;
        JSC::Options::priorityDeltaOfWasmCompilerThreads() = 0;
        JSC::Options::notifyOptionsChanged();
    }
#else
    JSC::initialize();
    WTF::initializeMainThread();
#endif
    WebCore::initializeCommonAtomStrings();
    WebCore::Process::setIdentifier(WebCore::Process::generateIdentifier());
    WTF::RefCountDebuggerBase::enableThreadingChecksGlobally();
    WebCore::populateJITOperations();
    Monel::installMonelPeerConnectionBackendFactory();

    auto host = std::make_unique<Monel::MonelWebCoreHost>(ipcOutFd);
    auto* hostPtr = host.get();

    std::atomic<bool> readerStop { false };
    std::thread readerThread([ipcInFd, hostPtr, &readerStop]() {
        std::vector<uint8_t> frame;
        std::string err;
        bool eof = false;
        // Per-page pending gate shared with at most one dispatched VsyncTick
        // closure: 0 means idle; while nonzero a newer tick only replaces the
        // stored nominal rate, so a main thread backlog queues at most one
        // closure per page and it delivers the freshest rate.
        std::unordered_map<uint64_t, std::shared_ptr<std::atomic<uint32_t>>> vsyncTokens;

        while (!readerStop.load(std::memory_order_relaxed)) {
            if (!Monel::MsgPack::readFramedMessage(ipcInFd, frame, err, eof)) {
                hostPtr->cancelAllSyncFetches();
                if (!eof && !err.empty()) {
                    std::fprintf(stderr, "MonelWebCore: IPC read error: %s\n", err.c_str());
                    auto errCopy = err;
                    WTF::RunLoop::mainSingleton().dispatch([hostPtr, errCopy = std::move(errCopy)]() {
                        hostPtr->handleDecodeError(1000, errCopy);
                        hostPtr->requestShutdown();
                    });
                } else {
                    WTF::RunLoop::mainSingleton().dispatch([hostPtr]() {
                        hostPtr->requestShutdown();
                    });
                }
                break;
            }

            auto decoded = Monel::Ipc::decodeHostEnvelope(frame);
            if (!decoded.ok()) {
                uint32_t code = decoded.errorCode;
                std::string msg = std::move(decoded.error);
                WTF::RunLoop::mainSingleton().dispatch([hostPtr, code, msg = std::move(msg)]() {
                    hostPtr->handleDecodeError(code, msg);
                });
                continue;
            }

            if (hostPtr->tryHandleSyncFetch(decoded.envelope->message))
                continue;

            // Tokens exist only for pages this host actually created: an
            // unknown page id can never grow the map unboundedly.
            if (const auto* create = std::get_if<Monel::Ipc::MsgCreatePage>(&decoded.envelope->message)) {
                vsyncTokens[create->pageId] = std::make_shared<std::atomic<uint32_t>>(0);
            } else if (const auto* close = std::get_if<Monel::Ipc::MsgClosePage>(&decoded.envelope->message)) {
                vsyncTokens.erase(close->pageId);
            }

            if (const auto* tick = std::get_if<Monel::Ipc::MsgVsyncTick>(&decoded.envelope->message)) {
                const auto tokenIt = vsyncTokens.find(tick->pageId);
                if (tokenIt == vsyncTokens.end()) {
                    // No token (unknown page): deliver on the plain queue so a
                    // missing coalescing token never drops the only tick.
                    auto envelopePtr = std::make_shared<Monel::Ipc::DecodedEnvelope>(std::move(*decoded.envelope));
                    WTF::RunLoop::mainSingleton().dispatch([hostPtr, envelopePtr = std::move(envelopePtr)]() {
                        hostPtr->handleEnvelope(std::move(*envelopePtr));
                    });
                    continue;
                }
                const auto& pending = tokenIt->second;
                if (pending->exchange(tick->nominalFps, std::memory_order_relaxed) != 0) {
                    // A tick closure is already queued for this page; it picks
                    // up this tick's rate when it runs, so nothing new to queue.
                    continue;
                }
                auto envelopePtr = std::make_shared<Monel::Ipc::DecodedEnvelope>(std::move(*decoded.envelope));
                WTF::RunLoop::mainSingleton().dispatch([hostPtr, envelopePtr = std::move(envelopePtr), pending]() {
                    // Deliver the freshest queued rate on the first queued
                    // envelope; intervening wheels keep their ordering.
                    std::get<Monel::Ipc::MsgVsyncTick>(envelopePtr->message).nominalFps =
                        pending->exchange(0, std::memory_order_relaxed);
                    hostPtr->handleEnvelope(std::move(*envelopePtr));
                });
                continue;
            }

            bool isShutdown = std::holds_alternative<Monel::Ipc::MsgShutdown>(decoded.envelope->message);
            if (isShutdown)
                hostPtr->cancelAllSyncFetches();
            auto envelopePtr = std::make_shared<Monel::Ipc::DecodedEnvelope>(std::move(*decoded.envelope));
            WTF::RunLoop::mainSingleton().dispatch([hostPtr, envelopePtr = std::move(envelopePtr)]() {
                hostPtr->handleEnvelope(std::move(*envelopePtr));
            });

            if (isShutdown)
                break;
        }
    });

    WTF::RunLoop::run();

    readerStop.store(true, std::memory_order_relaxed);
    if (readerThread.joinable())
        readerThread.join();

    host.reset();

    if (closeDupOutFd) {
#if defined(_WIN32)
        ::_close(ipcOutFd);
#else
        ::close(ipcOutFd);
#endif
    }

    return 0;
}
