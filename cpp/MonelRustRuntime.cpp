#include "MonelCxxBridge/lib.h"

#if defined(_WIN32)
#define MONEL_RUNTIME_EXPORT __declspec(dllexport)
#else
#define MONEL_RUNTIME_EXPORT __attribute__((visibility("default"), used))
#endif

extern "C" MONEL_RUNTIME_EXPORT int monel_rust_runtime_anchor()
{
    return static_cast<int>(monel::rust_abi_version());
}
