#include "MonelCxxBridge/lib.h"

#include <string>

int main()
{
    if (monel::rust_abi_version() != 1)
        return 1;

    auto pins = monel::source_pins();
    const auto webkit = static_cast<std::string>(pins.webkit);
    const auto waterkit = static_cast<std::string>(pins.waterkit);

    if (webkit.find("repository=https://github.com/WebKit/WebKit.git") == std::string::npos)
        return 2;
    if (webkit.find("commit=") == std::string::npos)
        return 3;
    if (waterkit.find("repository=https://github.com/water-rs/waterkit.git") == std::string::npos)
        return 4;
    if (waterkit.find("commit=") == std::string::npos)
        return 5;

    auto session = monel::new_network_session_bridge();

    return 0;
}
