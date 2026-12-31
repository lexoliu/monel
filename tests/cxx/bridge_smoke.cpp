#include "MonelCxxBridge/lib.h"

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>

namespace {

// `monel-bridge` is compiled with `-Cpanic=abort`, so contract violations
// terminate the caller process with SIGABRT. Run these negative checks in
// forked children before creating any multi-threaded Tokio or Vulkan runtime.
bool expectChildAbort(void (*body)())
{
    const pid_t pid = fork();
    if (pid < 0)
        return false;
    if (pid == 0) {
        body();
        std::_Exit(0);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR)
            return false;
    }
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

void abortOnUnbalancedRestore()
{
    auto scene = monel::new_scene_bridge(32.0, 32.0);
    scene->restore();
}

void abortOnUnbalancedEndTransparencyLayer()
{
    auto scene = monel::new_scene_bridge(32.0, 32.0);
    scene->end_transparency_layer();
}

void abortOnOutOfBoundsFilterInputRange()
{
    auto scene = monel::new_scene_bridge(32.0, 32.0);
    monel::ImageFilterStage stage {};
    stage.input_offset = 10U;
    stage.input_count = 1U;
    stage.bounds = monel::Rect { 0.0, 0.0, 16.0, 16.0 };
    stage.kind = 4U;

    rust::Vec<monel::ImageFilterStage> stages;
    stages.push_back(stage);
    rust::Vec<std::uint32_t> inputs;
    rust::Vec<float> data;

    monel::ExternalImageFilter filter {
        monel::NativeImage { 1U, 16U, 16U, monel::PixelFormat::Rgba8, 0ULL, 64ULL, 0ULL },
        monel::Rect { 0.0, 0.0, 16.0, 16.0 },
        monel::Transform { 1.0, 0.0, 0.0, 1.0, 0.0, 0.0 },
        0U,
        std::move(stages),
        std::move(inputs),
        std::move(data),
        0U,
    };
    scene->draw_external_filter(std::move(filter));
}

void abortOnOutOfBoundsFilterOutput()
{
    auto scene = monel::new_scene_bridge(32.0, 32.0);
    monel::ImageFilterStage stage {};
    stage.bounds = monel::Rect { 0.0, 0.0, 16.0, 16.0 };
    stage.kind = 5U;
    stage.opacity = 1.0F;

    rust::Vec<monel::ImageFilterStage> stages;
    stages.push_back(stage);
    rust::Vec<std::uint32_t> inputs;
    rust::Vec<float> data;

    monel::ExternalImageFilter filter {
        monel::NativeImage { 1U, 16U, 16U, monel::PixelFormat::Rgba8, 0ULL, 64ULL, 0ULL },
        monel::Rect { 0.0, 0.0, 16.0, 16.0 },
        monel::Transform { 1.0, 0.0, 0.0, 1.0, 0.0, 0.0 },
        0U,
        std::move(stages),
        std::move(inputs),
        std::move(data),
        99U,
    };
    scene->draw_external_filter(std::move(filter));
}

} // namespace
#endif

static bool hasGitPin(const std::string& pin)
{
    if (pin.find("source=git\n") == std::string::npos)
        return false;
    const auto commit = pin.find("commit=");
    if (commit == std::string::npos)
        return false;
    const auto start = commit + 7;
    return pin.find_first_not_of("0123456789abcdef", start) == start + 40 && pin[start + 40] == '\n';
}

int main()
{
#if defined(__linux__)
    if (!expectChildAbort(abortOnUnbalancedRestore))
        return 17;
    if (!expectChildAbort(abortOnUnbalancedEndTransparencyLayer))
        return 18;
    if (!expectChildAbort(abortOnOutOfBoundsFilterInputRange))
        return 19;
    if (!expectChildAbort(abortOnOutOfBoundsFilterOutput))
        return 20;
#endif

    if (monel::rust_abi_version() != 1)
        return 1;

    auto pins = monel::source_pins();
    const auto webkit = static_cast<std::string>(pins.webkit);
    const auto waterkit = static_cast<std::string>(pins.waterkit);
    const auto waterui = static_cast<std::string>(pins.waterui);

    if (webkit.find("repository=https://github.com/WebKit/WebKit.git") == std::string::npos)
        return 2;
    if (webkit.find("commit=") == std::string::npos)
        return 3;
    if (waterkit.find("repository=https://github.com/water-rs/waterkit.git") == std::string::npos)
        return 4;
    if (!hasGitPin(waterkit) || waterkit.find("version=") == std::string::npos)
        return 5;
    if (waterui.find("repository=https://github.com/water-rs/waterui.git") == std::string::npos)
        return 6;
    if (!hasGitPin(waterui))
        return 7;

    auto session = monel::new_network_session_bridge("");

    auto scene = monel::new_scene_bridge(128.0, 128.0);
    monel::RoundedRect rounded {
        monel::Rect { 8.0, 8.0, 64.0, 48.0 },
        monel::RoundedRectRadii { 8.0, 8.0, 8.0, 8.0 },
    };
    monel::ColorF32 p3Color { 1.0F, 0.25F, 0.125F, 1.0F, monel::ColorSpace::DisplayP3 };
    scene->set_fill_color_f32(p3Color);
    scene->fill_rounded_rect(rounded);
    scene->stroke_rounded_rect(rounded, 2.0);
    scene->draw_box_shadow(
        rounded,
        0.0,
        4.0,
        6.0,
        1.0,
        monel::ColorF32 { 0.0F, 0.0F, 0.0F, 0.4F, monel::ColorSpace::Srgb },
        false);
    scene->save();
    scene->clip_rounded_rect(rounded);
    scene->fill_rect_with_color_f32(monel::Rect { 0.0, 0.0, 32.0, 32.0 }, p3Color);
    scene->restore();

    if (scene->operation_count() == 0)
        return 8;
    auto submission = scene->take_submission_scene();
    if (scene->operation_count() != 0)
        return 9;

    // Exercise direct glyph-run bridge marshaling separately so `submission`
    // does not reference an unregistered font ID during GPU rendering.
    auto glyphScene = monel::new_scene_bridge(64.0, 64.0);
    std::array<monel::PositionedGlyph, 1> glyphs { monel::PositionedGlyph { 1U, 10.0F, 24.0F } };
    std::array<monel::VariationSetting, 0> variations {};
    glyphScene->draw_glyph_run(
        1ULL,
        16.0F,
        rust::Slice<const monel::PositionedGlyph>(glyphs.data(), glyphs.size()),
        rust::Slice<const monel::VariationSetting>(variations.data(), variations.size()),
        0.0F,
        0.0F);
    if (glyphScene->operation_count() == 0)
        return 10;

    auto renderer = monel::new_renderer_bridge();
    if (renderer->max_texture_dimension_2d() == 0)
        return 11;
    std::array<std::uint8_t, 0> emptyFont {};
    if (renderer->register_font(1ULL, rust::Slice<const std::uint8_t>(emptyFont.data(), emptyFont.size()), 0U))
        return 12;
    std::array<std::uint8_t, 6> corruptFont { 0x00U, 0x01U, 0x02U, 0x03U, 0xFFU, 0xEEU };
    if (renderer->register_font(2ULL, rust::Slice<const std::uint8_t>(corruptFont.data(), corruptFont.size()), 0U))
        return 21;
    renderer->unregister_font(1ULL);
    renderer->unregister_font(2ULL);

#if defined(__linux__)
    auto zeroWidth = renderer->allocate_external_image(0U, 64U, monel::PixelFormat::Rgba8);
    if (zeroWidth.width != 0U || zeroWidth.height != 0U || zeroWidth.native_handle != 0U)
        return 22;
    auto zeroHeight = renderer->allocate_external_image(64U, 0U, monel::PixelFormat::Rgba8);
    if (zeroHeight.width != 0U || zeroHeight.height != 0U || zeroHeight.native_handle != 0U)
        return 23;

    auto target = renderer->allocate_external_image(128U, 128U, monel::PixelFormat::Rgba8);
    if (target.width != 128U || target.height != 128U || target.dma_buf_stride == 0U)
        return 13;

    std::vector<std::uint8_t> shortUpload(16U, 0U);
    if (renderer->upload_external_image(target, rust::Slice<const std::uint8_t>(shortUpload.data(), shortUpload.size()))) {
        close(static_cast<int>(target.native_handle));
        return 24;
    }

    std::vector<std::uint8_t> upload(128U * 128U * 4U, 0U);
    if (!renderer->upload_external_image(target, rust::Slice<const std::uint8_t>(upload.data(), upload.size()))) {
        close(static_cast<int>(target.native_handle));
        return 14;
    }

    renderer->render_external_image(std::move(submission), target, false);

    std::vector<std::uint8_t> shortReadback(16U, 0U);
    if (renderer->readback_external_image(target, rust::Slice<std::uint8_t>(shortReadback.data(), shortReadback.size()))) {
        close(static_cast<int>(target.native_handle));
        return 25;
    }

    std::vector<std::uint8_t> readback(128U * 128U * 4U, 0U);
    if (!renderer->readback_external_image(target, rust::Slice<std::uint8_t>(readback.data(), readback.size()))) {
        close(static_cast<int>(target.native_handle));
        return 15;
    }

    // Center pixel inside the rounded rect (at 40, 32) should have non-zero color from p3Color.
    const std::size_t centerOffset = (32U * 128U + 40U) * 4U;
    if (readback[centerOffset] == 0U && readback[centerOffset + 3U] == 0U) {
        close(static_cast<int>(target.native_handle));
        return 16;
    }

    close(static_cast<int>(target.native_handle));

    // Verify HDR Rgba16F DMA-BUF target + LinearDisplayP3 wide-gamut headroom rendering.
    auto hdrScene = monel::new_scene_bridge(64.0, 64.0);
    hdrScene->fill_rect_with_color_f32(
        monel::Rect { 8.0, 8.0, 48.0, 48.0 },
        monel::ColorF32 { 1.5F, 0.5F, 0.25F, 1.0F, monel::ColorSpace::ExtendedLinearSrgb });
    auto hdrTarget = renderer->allocate_external_image(64U, 64U, monel::PixelFormat::Rgba16F);
    if (hdrTarget.width != 64U || hdrTarget.height != 64U || hdrTarget.dma_buf_stride == 0U)
        return 26;

    std::vector<std::uint8_t> hdrUpload(64U * 64U * 8U, 0U);
    if (!renderer->upload_external_image(hdrTarget, rust::Slice<const std::uint8_t>(hdrUpload.data(), hdrUpload.size()))) {
        close(static_cast<int>(hdrTarget.native_handle));
        return 27;
    }

    renderer->render_external_image_with_color_space(
        hdrScene->take_submission_scene(),
        hdrTarget,
        monel::ColorSpace::LinearDisplayP3,
        2.0F,
        false);

    std::vector<std::uint8_t> hdrReadback(64U * 64U * 8U, 0U);
    if (!renderer->readback_external_image(hdrTarget, rust::Slice<std::uint8_t>(hdrReadback.data(), hdrReadback.size()))) {
        close(static_cast<int>(hdrTarget.native_handle));
        return 28;
    }

    const std::size_t hdrCenterOffset = (32U * 64U + 32U) * 8U;
    bool hdrHasNonZero = false;
    for (std::size_t i = 0; i < 8U; ++i) {
        if (hdrReadback[hdrCenterOffset + i] != 0U) {
            hdrHasNonZero = true;
            break;
        }
    }
    close(static_cast<int>(hdrTarget.native_handle));
    if (!hdrHasNonZero)
        return 29;

    // Exercise rapid SceneBridge + RendererBridge create, render, and teardown cycles.
    for (int cycle = 0; cycle < 4; ++cycle) {
        auto cycleRenderer = monel::new_renderer_bridge();
        auto cycleScene = monel::new_scene_bridge(32.0, 32.0);
        cycleScene->fill_rect_with_color(
            monel::Rect { 0.0, 0.0, 32.0, 32.0 },
            monel::Color { 64U, 128U, 192U, 255U });
        auto cycleTarget = cycleRenderer->allocate_external_image(32U, 32U, monel::PixelFormat::Rgba8);
        if (cycleTarget.width != 32U || cycleTarget.height != 32U || cycleTarget.dma_buf_stride == 0U)
            return 30;
        cycleRenderer->render_external_image(cycleScene->take_submission_scene(), cycleTarget, false);
        close(static_cast<int>(cycleTarget.native_handle));
    }
#endif

    // Verify WaterKit-backed MediaPlayerBridge CXX ABI and hardware-only H.264/H.265 policy.
    assert(monel::media_supports_type("video/mp4", "av01.0.04M.08") == 2);
    assert(monel::media_supports_type("video/mp4", "") == 1);
    assert(monel::media_supports_type("video/webm", "vp9") == 0);
#if defined(__linux__)
    assert(monel::media_supports_type("video/mp4", "avc1.64001f") == 0);
    assert(monel::media_supports_type("video/mp4", "hvc1.1.6.L93.B0") == 0);
#endif
    auto mediaPlayer = monel::new_media_player_bridge();
    const auto mediaSnap = mediaPlayer->tick_and_state();
    assert(mediaSnap.ready_state == 0);
    assert(mediaSnap.paused);
    assert(!mediaSnap.ended);
    assert(!mediaSnap.has_video);
    assert(mediaSnap.frame_sequence == 0);
    std::array<std::uint8_t, 16> smallBgra {};
    const auto emptyCopy = mediaPlayer->copy_current_frame_bgra(
        rust::Slice<std::uint8_t>(smallBgra.data(), smallBgra.size()));
    assert(!emptyCopy.copied);

    return 0;
}
