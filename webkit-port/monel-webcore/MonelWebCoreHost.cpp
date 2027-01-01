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
#include "MonelWebCoreHost.h"

#include "MonelGpu3dBridge.h"
#include "MonelGraphicsLayer.h"
#include "MonelIpcGraphicsContext.h"
#include "MonelMediaPlayer.h"
#include "MonelRemoteCanvasBackend.h"
#include "MonelServiceWorkerProvider.h"
#include "MonelSocketProvider.h"
#include "MonelWebRTCProvider.h"

#include <JavaScriptCore/APICast.h>
#include <JavaScriptCore/JSCJSValuePropertyInlines.h>
#include <JavaScriptCore/JSLock.h>
#include <JavaScriptCore/JSONObject.h>
#include <WebCore/ActivityState.h>
#include <WebCore/BackForwardClient.h>
#include <WebCore/BackForwardController.h>
#include <WebCore/BarcodeDetectorInterface.h>
#include <WebCore/BitmapImage.h>
#include <WebCore/ImageDrawDescriptor.h>
#include <WebCore/ChromeClient.h>
#include <WebCore/ColorChooser.h>
#include <WebCore/Cursor.h>
#include <WebCore/DOMPasteAccess.h>
#include <WebCore/DOMWrapperWorld.h>
#include <WebCore/DataListSuggestionPicker.h>
#include <WebCore/DatabaseProvider.h>
#include <WebCore/DateTimeChooser.h>
#include <WebCore/DisplayRefreshMonitor.h>
#include <WebCore/DisplayRefreshMonitorFactory.h>
#include <WebCore/DisplayUpdate.h>
#include <WebCore/Document.h>
#include <WebCore/DocumentLoader.h>
#include <WebCore/DocumentPage.h>
#include <WebCore/DocumentView.h>
#include <WebCore/CompositionUnderline.h>
#include <WebCore/Editor.h>
#include <WebCore/MemoryCache.h>
#include "page/MemoryRelease.h"
#include <WebCore/EditorClient.h>
#include <WebCore/Element.h>
#include <WebCore/ElementInlines.h>
#include <WebCore/EmptyClients.h>
#include <WebCore/EventHandler.h>
#include <WebCore/EventNames.h>
#include <WebCore/ExceptionOr.h>
#include <WebCore/FaceDetectorInterface.h>
#include <WebCore/FindOptions.h>
#include <WebCore/FocusController.h>
#if PLATFORM(COCOA)
#include <WebCore/PlatformScreen.h>
#include <WebCore/ScreenProperties.h>
#endif
#include <WebCore/WindowFeatures.h>
#include <WebCore/FrameIdentifier.h>
#include <WebCore/FrameInlines.h>
#include <WebCore/FrameLoadRequest.h>
#include <WebCore/FrameLoader.h>
#include <WebCore/FrameNetworkingContext.h>
#include <WebCore/FrameSelection.h>
#include <WebCore/FrameTree.h>
#include <WebCore/FrameTreeSyncData.h>
#include <WebCore/GraphicsLayer.h>
#include <WebCore/GraphicsLayerFactory.h>
#include <WebCore/PaintInfo.h>
#include <WebCore/PixelBuffer.h>
#include <WebCore/HTMLFrameOwnerElement.h>
#include <WebCore/HTMLMediaElementEnums.h>
#include <WebCore/HandleUserInputEventResult.h>
#include <WebCore/HistoryController.h>
#include <WebCore/HistoryItem.h>
#include <WebCore/IDBConnectionToServer.h>
#include <WebCore/IDBConnectionToServerDelegate.h>
#include <WebCore/Icon.h>
#include <WebCore/ImageBuffer.h>
#include <WebCore/JSDOMGlobalObject.h>
#include <WebCore/KeyboardEvent.h>
#include <WebCore/LocalFrame.h>
#include <WebCore/LocalFrameInlines.h>
#include <WebCore/LocalFrameLoaderClient.h>
#include <WebCore/HostWindow.h>
#include <WebCore/LinkIcon.h>
#include <WebCore/LocalFrameView.h>
#include <WebCore/MIMETypeRegistry.h>
#include <WebCore/NavigationAction.h>
#include <WebCore/Node.h>
#include <WebCore/NodeDocument.h>
#include <WebCore/NodeInlines.h>
#if ENABLE(NOTIFICATIONS)
#include <WebCore/NotificationClient.h>
#include <WebCore/NotificationData.h>
#include <WebCore/NotificationResources.h>
#endif
#if ENABLE(POINTER_LOCK)
#include <WebCore/PointerLockController.h>
#endif
#include <WebCore/PageConfiguration.h>
#include <WebCore/PageIdentifier.h>
#include <WebCore/PlatformKeyboardEvent.h>
#include <WebCore/PlatformMouseEvent.h>
#include <WebCore/PlatformWheelEvent.h>
#include <WebCore/PopupMenu.h>
#include <WebCore/ProcessIdentifier.h>
#include <WebCore/ProgressTracker.h>
#include <WebCore/ProgressTrackerClient.h>
#include <WebCore/ResourceError.h>
#include <WebCore/ResourceRequest.h>
#include <WebCore/ResourceResponse.h>
#include <WebCore/ScriptController.h>
#include <WebCore/ScrollableArea.h>
#include <WebCore/ScrollingCoordinatorTypes.h>
#include <WebCore/SearchPopupMenu.h>
#include <WebCore/SecurityOrigin.h>
#include <WebCore/Settings.h>
#include <WebCore/SVGImage.h>
#include <WebCore/SharedBuffer.h>
#include <WebCore/StringWithDirection.h>
#include <WebCore/SubstituteData.h>
#include <WebCore/TextCheckerClient.h>
#include <WebCore/TextChecking.h>
#include <WebCore/TextDetectorInterface.h>
#include <WebCore/TextIndicator.h>
#include <WebCore/UndoStep.h>
#include <WebCore/WindowsKeyboardCodes.h>
#if PLATFORM(COCOA)
#include <CoreFoundation/CoreFoundation.h>
#include <WebCore/AttributedString.h>
#endif
#if ENABLE(ACCESSIBILITY_ISOLATED_TREE)
#include <WebCore/AXIsolatedTree.h>
#endif
#if USE(QUICK_LOOK)
#include <WebCore/LegacyPreviewLoaderClient.h>
#endif
#include <pal/SessionID.h>
#include <algorithm>
#include <cmath>
#include <tuple>
#include <cstdio>
#include <wtf/MonotonicTime.h>
#include <wtf/RunLoop.h>
#include <wtf/TZoneMallocInlines.h>
#include <wtf/WeakPtr.h>

namespace Monel {

namespace {

Ipc::CursorKind mapCursor(const WebCore::Cursor& cursor)
{
    switch (cursor.type()) {
    case WebCore::Cursor::Type::Pointer: return Ipc::CursorKind::Default;
    case WebCore::Cursor::Type::Hand: return Ipc::CursorKind::Pointer;
    case WebCore::Cursor::Type::IBeam: return Ipc::CursorKind::Text;
    case WebCore::Cursor::Type::VerticalText: return Ipc::CursorKind::VerticalText;
    case WebCore::Cursor::Type::Cross: return Ipc::CursorKind::Crosshair;
    case WebCore::Cursor::Type::Move: return Ipc::CursorKind::Move;
    case WebCore::Cursor::Type::NotAllowed:
    case WebCore::Cursor::Type::NoDrop: return Ipc::CursorKind::NotAllowed;
    case WebCore::Cursor::Type::Wait: return Ipc::CursorKind::Wait;
    case WebCore::Cursor::Type::Progress: return Ipc::CursorKind::Progress;
    case WebCore::Cursor::Type::Help: return Ipc::CursorKind::Help;
    case WebCore::Cursor::Type::Grab: return Ipc::CursorKind::Grab;
    case WebCore::Cursor::Type::Grabbing: return Ipc::CursorKind::Grabbing;
    case WebCore::Cursor::Type::ZoomIn: return Ipc::CursorKind::ZoomIn;
    case WebCore::Cursor::Type::ZoomOut: return Ipc::CursorKind::ZoomOut;
    case WebCore::Cursor::Type::NorthResize: return Ipc::CursorKind::ResizeN;
    case WebCore::Cursor::Type::SouthResize: return Ipc::CursorKind::ResizeS;
    case WebCore::Cursor::Type::EastResize: return Ipc::CursorKind::ResizeE;
    case WebCore::Cursor::Type::WestResize: return Ipc::CursorKind::ResizeW;
    case WebCore::Cursor::Type::NorthEastResize: return Ipc::CursorKind::ResizeNe;
    case WebCore::Cursor::Type::NorthWestResize: return Ipc::CursorKind::ResizeNw;
    case WebCore::Cursor::Type::SouthEastResize: return Ipc::CursorKind::ResizeSe;
    case WebCore::Cursor::Type::SouthWestResize: return Ipc::CursorKind::ResizeSw;
    case WebCore::Cursor::Type::EastWestResize: return Ipc::CursorKind::ResizeEw;
    case WebCore::Cursor::Type::NorthSouthResize: return Ipc::CursorKind::ResizeNs;
    case WebCore::Cursor::Type::NorthEastSouthWestResize: return Ipc::CursorKind::ResizeNesw;
    case WebCore::Cursor::Type::NorthWestSouthEastResize: return Ipc::CursorKind::ResizeNwse;
    case WebCore::Cursor::Type::ColumnResize: return Ipc::CursorKind::ColResize;
    case WebCore::Cursor::Type::RowResize: return Ipc::CursorKind::RowResize;
    case WebCore::Cursor::Type::MiddlePanning: return Ipc::CursorKind::AllScroll;
    case WebCore::Cursor::Type::Copy: return Ipc::CursorKind::Copy;
    case WebCore::Cursor::Type::Alias: return Ipc::CursorKind::Alias;
    case WebCore::Cursor::Type::ContextMenu: return Ipc::CursorKind::ContextMenu;
    case WebCore::Cursor::Type::Cell: return Ipc::CursorKind::Cell;
    case WebCore::Cursor::Type::None: return Ipc::CursorKind::None;
    default: return Ipc::CursorKind::Default;
    }
}

WebCore::MouseButton mapMouseButton(Ipc::PointerButtonKind button)
{
    switch (button) {
    case Ipc::PointerButtonKind::Primary: return WebCore::MouseButton::Left;
    case Ipc::PointerButtonKind::Middle: return WebCore::MouseButton::Middle;
    case Ipc::PointerButtonKind::Secondary: return WebCore::MouseButton::Right;
    case Ipc::PointerButtonKind::Back: return WebCore::MouseButton::Back;
    case Ipc::PointerButtonKind::Forward: return WebCore::MouseButton::Forward;
    }
    return WebCore::MouseButton::Left;
}

OptionSet<WebCore::PlatformEventModifier> mapModifiers(uint8_t modifiers)
{
    OptionSet<WebCore::PlatformEventModifier> out;
    if (modifiers & Ipc::kModifierShift)
        out.add(WebCore::PlatformEventModifier::ShiftKey);
    if (modifiers & Ipc::kModifierControl)
        out.add(WebCore::PlatformEventModifier::ControlKey);
    if (modifiers & Ipc::kModifierAlt)
        out.add(WebCore::PlatformEventModifier::AltKey);
    if (modifiers & Ipc::kModifierMeta)
        out.add(WebCore::PlatformEventModifier::MetaKey);
    if (modifiers & Ipc::kModifierCapsLock)
        out.add(WebCore::PlatformEventModifier::CapsLockKey);
    return out;
}

int windowsKeyCodeForKey(std::string_view key, std::string_view code = {})
{
    if (key == "Backspace" || key == "\x7f" || key == "\x08" || code == "Backspace") return VK_BACK;
    if (key == "Tab" || code == "Tab") return VK_TAB;
    if (key == "Enter" || code == "Enter" || code == "NumpadEnter") return VK_RETURN;
    if (key == "Escape" || code == "Escape") return VK_ESCAPE;
    if (key == " " || key == "Space" || code == "Space") return VK_SPACE;
    if (key == "PageUp" || code == "PageUp") return VK_PRIOR;
    if (key == "PageDown" || code == "PageDown") return VK_NEXT;
    if (key == "End" || code == "End") return VK_END;
    if (key == "Home" || code == "Home") return VK_HOME;
    if (key == "ArrowLeft" || code == "ArrowLeft") return VK_LEFT;
    if (key == "ArrowUp" || code == "ArrowUp") return VK_UP;
    if (key == "ArrowRight" || code == "ArrowRight") return VK_RIGHT;
    if (key == "ArrowDown" || code == "ArrowDown") return VK_DOWN;
    if (key == "Delete" || code == "Delete") return VK_DELETE;
    if (key.size() == 1) {
        unsigned char c = static_cast<unsigned char>(key[0]);
        if (c >= 'a' && c <= 'z')
            return static_cast<int>(c - 'a' + 'A');
        if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'))
            return static_cast<int>(c);
    }
    if (code.size() == 4 && code.substr(0, 3) == "Key") {
        unsigned char c = static_cast<unsigned char>(code[3]);
        if (c >= 'A' && c <= 'Z')
            return static_cast<int>(c);
    }
    if (code.size() == 6 && code.substr(0, 5) == "Digit") {
        unsigned char c = static_cast<unsigned char>(code[5]);
        if (c >= '0' && c <= '9')
            return static_cast<int>(c);
    }
    return 0;
}

bool isNamedNonPrintableKey(std::string_view key)
{
    if (key.empty())
        return true;
    if (key == " " || key == "Space")
        return false;
    // Named W3C keys are multi-character ASCII identifiers (e.g. "Backspace", "ArrowLeft", "Shift").
    if (key.size() > 1) {
        bool allAsciiIdent = true;
        for (unsigned char c : key) {
            if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))) {
                allAsciiIdent = false;
                break;
            }
        }
        if (allAsciiIdent)
            return true;
    }
    if (key.size() == 1) {
        unsigned char c = static_cast<unsigned char>(key[0]);
        return c < 0x20 || c == 0x7F;
    }
    return false;
}

String keyIdentifierForKey(std::string_view key, const String& keyStr)
{
    if (key == "Enter") return "Enter"_s;
    if (key == "Backspace") return "U+0008"_s;
    if (key == "Tab") return "U+0009"_s;
    if (key == "Escape") return "U+001B"_s;
    if (key == "Delete") return "U+007F"_s;
    if (key == "ArrowLeft") return "Left"_s;
    if (key == "ArrowRight") return "Right"_s;
    if (key == "ArrowUp") return "Up"_s;
    if (key == "ArrowDown") return "Down"_s;
    if (key == "Home") return "Home"_s;
    if (key == "End") return "End"_s;
    if (key == "PageUp") return "PageUp"_s;
    if (key == "PageDown") return "PageDown"_s;
    return keyStr;
}

std::string toStdString(const String& s)
{
    if (s.isEmpty())
        return {};
    return makeUTF8CString(s).toStdString();
}

class MonelFrameNetworkingContext final : public WebCore::FrameNetworkingContext {
public:
    static Ref<MonelFrameNetworkingContext> create(WebCore::LocalFrame* frame)
    {
        return adoptRef(*new MonelFrameNetworkingContext(frame));
    }

    WebCore::CookieStorageSession* storageSession() const final { return nullptr; }
#if PLATFORM(COCOA)
    bool localFileContentSniffingEnabled() const final { return false; }
    RetainPtr<CFDataRef> sourceApplicationAuditData() const final { return nullptr; }
    WebCore::ResourceError blockedError(const WebCore::ResourceRequest& request) const final
    {
        return WebCore::ResourceError("MonelNetwork"_s, -100, request.url(), "Blocked"_s, WebCore::ResourceError::Type::AccessControl);
    }
#elif PLATFORM(WIN)
    WebCore::ResourceError blockedError(const WebCore::ResourceRequest& request) const final
    {
        return WebCore::ResourceError("MonelNetwork"_s, -100, request.url(), "Blocked"_s, WebCore::ResourceError::Type::AccessControl);
    }
#endif

private:
    explicit MonelFrameNetworkingContext(WebCore::LocalFrame* frame)
        : WebCore::FrameNetworkingContext(frame)
    {
    }
};

class MonelChromeClient final : public WebCore::ChromeClient {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelChromeClient);
public:
    explicit MonelChromeClient(MonelWebCorePage& owner)
        : m_owner(owner)
        , m_graphicsLayerFactory([&owner]() {
            owner.markDirtyAndSchedulePaint();
        })
    {
    }

    void chromeDestroyed() final { }

    void setWindowRect(const WebCore::FloatRect&) final { }
    WebCore::FloatRect windowRect() const final
    {
        auto sz = m_owner.viewportSize();
        return WebCore::FloatRect(0, 0, sz.width(), sz.height());
    }
    WebCore::FloatRect pageRect() const final { return windowRect(); }

    void focus() final { }
    void unfocus() final { }
    bool canTakeFocus(WebCore::FocusDirection) const final { return true; }
    void takeFocus(WebCore::FocusDirection) final { }
    void focusedElementChanged(WebCore::Element*, WebCore::LocalFrame*, WebCore::FocusOptions) final { }
    void focusedFrameChanged(WebCore::Frame*) final { }

    RefPtr<WebCore::Page> createWindow(WebCore::LocalFrame& openerFrame, const String& openedMainFrameName, const WebCore::WindowFeatures& features, const WebCore::NavigationAction& navigationAction) final
    {
        const auto url = navigationAction.url();
        const bool isBlankTarget = openedMainFrameName.isEmpty()
            || equalLettersIgnoringASCIICase(openedMainFrameName, "_blank"_s);
        const bool isUnnamedUnsizedHttp = url.isValid()
            && url.protocolIsInHTTPFamily()
            && isBlankTarget
            && !features.width
            && !features.height;
        bool isCrossOrigin = false;
        if (isUnnamedUnsizedHttp) {
            auto* doc = openerFrame.document();
            isCrossOrigin = !doc || !doc->securityOrigin().isSameOriginAs(WebCore::SecurityOrigin::create(url).get());
        }
        if (isUnnamedUnsizedHttp
            && (navigationAction.type() == WebCore::NavigationType::LinkClicked
                || navigationAction.type() == WebCore::NavigationType::Other
                || isCrossOrigin)) {
            m_owner.host().writer().sendOpenNewTab(m_owner.hostPageId(), toStdString(url.string()));
            return nullptr;
        }
        WebCore::LocalFrame* opener = features.wantsNoOpener() ? nullptr : &openerFrame;
        return m_owner.host().createPopupPage(m_owner.hostPageId(), opener, openedMainFrameName, features);
    }
    void show() final { }
    bool canRunModal() const final { return false; }
    void runModal() final { }
    bool isPopup() const final { return m_owner.isPopup(); }
    void setResizable(bool) final { }

    void addMessageToConsole(JSC::MessageSource, JSC::MessageLevel, const String& message, unsigned lineNumber, unsigned, const String& sourceID) final
    {
        std::fprintf(stderr, "[MonelWebCore console] %s:%u: %s\n", toStdString(sourceID).c_str(), lineNumber, toStdString(message).c_str());
    }

    bool canRunBeforeUnloadConfirmPanel() final { return false; }
    bool runBeforeUnloadConfirmPanel(String&&, WebCore::LocalFrame&) final { return true; }
    void closeWindow() final
    {
        if (!m_owner.isPopup())
            return;
        auto& host = m_owner.host();
        const uint64_t popupId = m_owner.pageId();
        WTF::RunLoop::mainSingleton().dispatch([&host, popupId] {
            host.closePopupPage(popupId);
        });
    }
    void rootFrameAdded(const WebCore::LocalFrame&) final { }
    void rootFrameRemoved(const WebCore::LocalFrame&) final { }

    void runJavaScriptAlert(WebCore::LocalFrame&, const String&) final { }
    bool runJavaScriptConfirm(WebCore::LocalFrame&, const String&) final { return false; }
    bool runJavaScriptPrompt(WebCore::LocalFrame&, const String&, const String&, String&) final { return false; }

    RefPtr<WebCore::PopupMenu> createPopupMenu(WebCore::PopupMenuClient&) const final { return nullptr; }
    RefPtr<WebCore::SearchPopupMenu> createSearchPopupMenu(WebCore::PopupMenuClient&) const final { return nullptr; }

    WebCore::KeyboardUIMode keyboardUIMode() final { return WebCore::KeyboardAccessDefault; }

    bool hasAccessoryMousePointingDevice() const final { return true; }
    bool hoverSupportedByPrimaryPointingDevice() const final { return true; }
    bool hoverSupportedByAnyAvailablePointingDevice() const final { return true; }
    std::optional<WebCore::PointerCharacteristics> pointerCharacteristicsOfPrimaryPointingDevice() const final { return WebCore::PointerCharacteristics::Fine; }
    OptionSet<WebCore::PointerCharacteristics> pointerCharacteristicsOfAllAvailablePointingDevices() const final { return { WebCore::PointerCharacteristics::Fine }; }

    void invalidateRootView(const WebCore::IntRect&) final { m_owner.markRootWindowDirtyAndSchedulePaint(); }
    void invalidateContentsAndRootView(const WebCore::IntRect&) final
    {
        if (m_owner.retainedLayersEnabled() && m_owner.hasRootGraphicsLayer() && !m_owner.rootWindowHadContent())
            m_owner.markDirtyAndSchedulePaint();
        else
            m_owner.markRootWindowDirtyAndSchedulePaint();
    }
    void invalidateContentsForSlowScroll(const WebCore::IntRect&) final
    {
        if (m_owner.retainedLayersEnabled() && m_owner.hasRootGraphicsLayer() && !m_owner.rootWindowHadContent())
            m_owner.markDirtyAndSchedulePaint();
        else
            m_owner.markRootWindowDirtyAndSchedulePaint();
    }
    void scroll(const WebCore::IntSize&, const WebCore::IntRect&, const WebCore::IntRect&) final
    {
        if (m_owner.retainedLayersEnabled() && m_owner.hasRootGraphicsLayer() && !m_owner.rootWindowHadContent())
            m_owner.markDirtyAndSchedulePaint();
        else
            m_owner.markRootWindowDirtyAndSchedulePaint();
    }

    WebCore::IntPoint screenToRootView(const WebCore::IntPoint& p) const final { return p; }
    WebCore::IntPoint rootViewToScreen(const WebCore::IntPoint& p) const final { return p; }
    WebCore::IntRect rootViewToScreen(const WebCore::IntRect& r) const final { return r; }
    WebCore::IntPoint accessibilityScreenToRootView(const WebCore::IntPoint& p) const final { return p; }
    WebCore::IntRect rootViewToAccessibilityScreen(const WebCore::IntRect& r) const final { return r; }

    void didFinishLoadingImageForElement(WebCore::HTMLImageElement&) final
    {
        if (m_owner.retainedLayersEnabled() && m_owner.hasRootGraphicsLayer() && !m_owner.rootWindowHadContent())
            m_owner.markDirtyAndSchedulePaint();
        else
            m_owner.markRootWindowDirtyAndSchedulePaint();
    }

    RefPtr<WebCore::ImageBuffer> createImageBuffer(
        const WebCore::FloatSize& size,
        WebCore::RenderingMode renderingMode,
        WebCore::RenderingPurpose purpose,
        float resolutionScale,
        const WebCore::ColorSpace& colorSpace,
        WebCore::ImageBufferFormat format) const final
    {
        if (purpose == WebCore::RenderingPurpose::Canvas && !m_owner.isPopup()) {
            // A canvas of any size can sample a GPU-resident video frame.
            // Its dimensions alone do not determine the backing it needs.
            if (auto remote = createRemoteCanvasImageBuffer(m_owner.pageId(), size, resolutionScale, colorSpace, format))
                return remote;
        }
        UNUSED_PARAM(renderingMode);
        return nullptr;
    }

#if HAVE(WEBGPU_IMPLEMENTATION)
    RefPtr<WebCore::WebGPUIntegration> createGPUForWebGPU() const final
    {
        return m_owner.gpu3dBridge().createGPUForWebGPU();
    }
#endif

#if ENABLE(WEBGL)
    RefPtr<WebCore::GraphicsContextGL> createGraphicsContextGL(const WebCore::GraphicsContextGLAttributes& attributes) const final
    {
        return m_owner.gpu3dBridge().createGraphicsContextGL(attributes);
    }
#endif

    PlatformPageClient platformPageClient() const final { return nullptr; }
    void contentsSizeChanged(WebCore::LocalFrame&, const WebCore::IntSize&) const final { }
    void intrinsicContentsSizeChanged(const WebCore::IntSize&) const final { }
    void mouseDidMoveOverElement(const WebCore::HitTestResult&, OptionSet<WebCore::PlatformEventModifier>, const String&, WebCore::TextDirection) final { }
    void print(WebCore::LocalFrame&, const WebCore::StringWithDirection&) final { }
    void exceededDatabaseQuota(WebCore::LocalFrame&, const String&, WebCore::DatabaseDetails) final { }

    RefPtr<WebCore::ColorChooser> createColorChooser(WebCore::ColorChooserClient&, const WebCore::Color&) final { return nullptr; }
    RefPtr<WebCore::DataListSuggestionPicker> createDataListSuggestionPicker(WebCore::DataListSuggestionsClient&) final { return nullptr; }
    bool canShowDataListSuggestionLabels() const final { return false; }
    RefPtr<WebCore::DateTimeChooser> createDateTimeChooser(WebCore::DateTimeChooserClient&) final { return nullptr; }

    void setTextIndicator(RefPtr<WebCore::TextIndicator>&&) const final { }
    void updateTextIndicator(RefPtr<WebCore::TextIndicator>&&) const final { }
    WebCore::DisplayRefreshMonitorFactory* displayRefreshMonitorFactory() const final
    {
        return &m_displayRefreshFactory;
    }

    void runOpenPanel(WebCore::LocalFrame&, WebCore::FileChooser&) final { }
    void showShareSheet(WebCore::ShareDataWithParsedURL&&, CompletionHandler<void(bool)>&& handler) final { handler(false); }
    void loadIconForFiles(const Vector<String>&, WebCore::FileIconLoader&) final { }

    void elementDidFocus(WebCore::Element&, const WebCore::FocusOptions&) final { m_owner.scheduleImeCaretUpdate(); }
    void elementDidBlur(WebCore::Element&) final { m_owner.scheduleImeCaretUpdate(); }

    void setCursor(const WebCore::Cursor& cursor) final
    {
        auto kind = mapCursor(cursor);
        if (!m_owner.isPopup() && kind != m_lastCursor) {
            m_lastCursor = kind;
            m_owner.host().writer().sendCursorChanged(m_owner.pageId(), kind);
        }
    }
    void setCursorHiddenUntilMouseMoves(bool) final { }

    void scrollContainingScrollViewsToRevealRect(const WebCore::IntRect&) const final { }
    void scrollMainFrameToRevealRect(const WebCore::IntRect&) const final { }

    void attachRootGraphicsLayer(WebCore::LocalFrame& frame, WebCore::GraphicsLayer* layer) final
    {
        if (!frame.isMainFrame())
            return;
        m_owner.attachRootGraphicsLayer(layer);
    }
    void attachViewOverlayGraphicsLayer(WebCore::GraphicsLayer* layer) final
    {
        m_owner.attachViewOverlayGraphicsLayer(layer);
    }
    void setNeedsOneShotDrawingSynchronization() final { m_owner.markDirtyAndSchedulePaint(); }
    void triggerRenderingUpdate() final { m_owner.scheduleRenderingUpdate(); }
    bool allowsAcceleratedCompositing() const final { return !m_owner.isPopup() && m_owner.retainedLayersEnabled(); }
    // Route the main frame's flow content into a real page backing so the
    // scrolled content rasterizes into an independently movable retained
    // layer. TiledBacking itself stays null; the resident-grid subdivision is
    // serialized by MonelGraphicsLayer, not platform CA tiles.
    bool shouldUseTiledBackingForFrameView(const WebCore::LocalFrameView& view) const final
    {
        return allowsAcceleratedCompositing() && view.frame().isMainFrame();
    }
    CompositingTriggerFlags allowedCompositingTriggers() const final
    {
        return (!m_owner.isPopup() && m_owner.retainedLayersEnabled())
            ? static_cast<CompositingTriggerFlags>(AllTriggers)
            : 0;
    }
    WebCore::GraphicsLayerFactory* graphicsLayerFactory() const final { return &m_graphicsLayerFactory; }

#if PLATFORM(WIN)
    void AXStartFrameLoad() final { }
    void AXFinishFrameLoad() final { }
#endif
#if ENABLE(ORIENTATION_EVENTS)
    WebCore::IntDegrees deviceOrientation() const final { return 0; }
#endif

    void wheelEventHandlersChanged(bool) final
    {
        // Wheel handler presence gates async root-scroll eligibility; force a
        // commit so the next CommitLayerTree re-exports scroll_root accurately.
        m_owner.markDirtyAndSchedulePaint();
    }
    void didAssociateFormControls(const Vector<Ref<WebCore::Element>>&, WebCore::LocalFrame&) final { }
    bool shouldNotifyOnFormChanges() final { return false; }
    RefPtr<WebCore::Icon> createIconForFiles(const Vector<String>&) final { return nullptr; }

    RefPtr<WebCore::ShapeDetection::BarcodeDetector> createBarcodeDetector(const WebCore::ShapeDetection::BarcodeDetectorOptions&) const final { return nullptr; }
    void getBarcodeDetectorSupportedFormats(CompletionHandler<void(Vector<WebCore::ShapeDetection::BarcodeFormat>&&)>&& completionHandler) const final { completionHandler({}); }
    RefPtr<WebCore::ShapeDetection::FaceDetector> createFaceDetector(const WebCore::ShapeDetection::FaceDetectorOptions&) const final { return nullptr; }
    RefPtr<WebCore::ShapeDetection::TextDetector> createTextDetector() const final { return nullptr; }

#if ENABLE(FULLSCREEN_API)
    void enterFullScreenForElement(WebCore::Element&, WebCore::HTMLMediaElementEnums::VideoFullscreenMode, CompletionHandler<void(WebCore::ExceptionOr<void>)>&& willEnterFullscreen, CompletionHandler<bool(bool)>&& didEnterFullscreen) final
    {
        willEnterFullscreen(WebCore::Exception { WebCore::ExceptionCode::NotSupportedError });
        didEnterFullscreen(false);
    }
#endif

#if ENABLE(POINTER_LOCK)
    void requestPointerLock(CompletionHandler<void(WebCore::PointerLockRequestResult)>&& completionHandler) final
    {
        completionHandler(WebCore::PointerLockRequestResult::Unsupported);
    }
#endif

private:
    class MonelDisplayRefreshMonitor final : public WebCore::DisplayRefreshMonitor {
    public:
        static Ref<MonelDisplayRefreshMonitor> create(WebCore::PlatformDisplayID displayID, MonelWebCorePage& owner)
        {
            return adoptRef(*new MonelDisplayRefreshMonitor(displayID, owner));
        }

        ~MonelDisplayRefreshMonitor() final
        {
            if (auto* owner = liveOwner()) {
                owner->setVsyncTickHandler(nullptr);
                owner->setDisplayRefreshDemand(false);
            }
        }

        std::optional<WebCore::FramesPerSecond> displayNominalFramesPerSecond() final { return m_nominalFps; }

        bool requestRefreshCallback() final
        {
            Locker locker { lock() };
            if (!startNotificationMechanism())
                return false;
            setIsScheduled(true);
            return true;
        }

        // Display demand only: ticks arrive from the host's real presentation
        // pipeline (VsyncTick); no fixed CF/run-loop timer runs inside the
        // sandboxed engine.
        bool startNotificationMechanism() final
        {
            m_active = true;
            if (auto* owner = liveOwner())
                owner->setDisplayRefreshDemand(true);
            return true;
        }

        void stopNotificationMechanism() final
        {
            m_active = false;
            if (auto* owner = liveOwner())
                owner->setDisplayRefreshDemand(false);
        }

        void onHostVsyncTick(uint32_t nominalFps)
        {
            if (!m_active)
                return;
            if (nominalFps >= 1 && nominalFps <= 240 && nominalFps != m_nominalFps) {
                m_nominalFps = nominalFps;
                m_update = WebCore::DisplayUpdate { 0, m_nominalFps };
            }
            m_update = m_update.nextUpdate();
            displayLinkFired(m_update);
        }

    private:
        MonelWebCorePage* liveOwner() const
        {
            return m_ownerHandle ? *m_ownerHandle : nullptr;
        }

        MonelDisplayRefreshMonitor(WebCore::PlatformDisplayID displayID, MonelWebCorePage& owner)
            : WebCore::DisplayRefreshMonitor(displayID)
            , m_ownerHandle(owner.aliveHandle())
        {
            Locker locker { lock() };
            // Keep the display clock warm across short JS bursts (e.g. consecutive
            // Speedometer subtests) so rAF stays continuously phase-locked.
            setMaxUnscheduledFireCount(15);
            owner.setVsyncTickHandler([this](uint32_t fps) {
                onHostVsyncTick(fps);
            });
        }

        std::shared_ptr<MonelWebCorePage*> m_ownerHandle;
        bool m_active { false };
        uint32_t m_nominalFps { 60 };
        WebCore::DisplayUpdate m_update { 0, 60 };
    };

    class MonelDisplayRefreshMonitorFactory final : public WebCore::DisplayRefreshMonitorFactory {
    public:
        explicit MonelDisplayRefreshMonitorFactory(MonelWebCorePage& owner)
            : m_owner(owner)
        {
        }

        RefPtr<WebCore::DisplayRefreshMonitor> createDisplayRefreshMonitor(WebCore::PlatformDisplayID displayID) final
        {
            return MonelDisplayRefreshMonitor::create(displayID, m_owner);
        }

    private:
        MonelWebCorePage& m_owner;
    };

    MonelWebCorePage& m_owner;
    Ipc::CursorKind m_lastCursor { Ipc::CursorKind::Default };
    mutable MonelDisplayRefreshMonitorFactory m_displayRefreshFactory { m_owner };
    mutable MonelGraphicsLayerFactory m_graphicsLayerFactory;
};

class MonelProgressTrackerClient final : public WebCore::ProgressTrackerClient {
public:
    explicit MonelProgressTrackerClient(MonelWebCorePage& owner)
        : m_owner(owner)
    {
    }

    void progressStarted(WebCore::LocalFrame&) final
    {
        if (!m_owner.isPopup())
            m_owner.host().writer().sendLoadProgress(m_owner.pageId(), 0.0f);
    }

    void progressEstimateChanged(WebCore::LocalFrame&) final
    {
        if (m_owner.isPopup())
            return;
        if (auto* page = m_owner.corePage()) {
            float progress = static_cast<float>(page->progress().estimatedProgress());
            m_owner.host().writer().sendLoadProgress(m_owner.pageId(), progress);
        }
    }

    void progressFinished(WebCore::LocalFrame&) final
    {
        if (!m_owner.isPopup())
            m_owner.host().writer().sendLoadProgress(m_owner.pageId(), 1.0f);
        m_owner.schedulePaint();
    }

private:
    MonelWebCorePage& m_owner;
};

// Decoded favicon sources larger than this are rejected before rasterizing;
// real favicons are far smaller (a touch icon is 180px).
constexpr float kFaviconMaxSourceDimension = 1024.0f;

// Confirms the owning page is still alive, non-popup, and still showing the
// document the icon decision was issued for. Icon fetch and SVG parsing can
// complete after the page navigated away or was torn down.
MonelWebCorePage* liveFaviconOwner(
    const std::shared_ptr<MonelWebCorePage*>& ownerHandle,
    const WeakPtr<WebCore::Document, WebCore::WeakPtrImplWithEventTargetData>& expectedDocument)
{
    auto* owner = ownerHandle ? *ownerHandle : nullptr;
    if (!owner || owner->isPopup())
        return nullptr;
    auto* document = expectedDocument.get();
    if (!document)
        return nullptr;
    auto* mainFrame = owner->mainFrame();
    if (!mainFrame || mainFrame->document() != document)
        return nullptr;
    return owner;
}

// Rasterizes a decoded icon into the fixed 16pt @2x straight-alpha RGBA8
// thumbnail and publishes it over IPC.
void publishFavicon(MonelWebCorePage& owner, WebCore::Image& image, const WTF::URL& url)
{
    if (!owner.corePage())
        return;
    constexpr float side = static_cast<float>(Ipc::kFaviconSide);
    auto rendition = WebCore::ImageRenditionOptions::forDocument(*owner.mainFrame()->document(), url);
    auto dimensions = image.naturalDimensions(rendition);
    bool scalable = image.usesConcreteObjectSizeAsViewport();
    WebCore::FloatSize source = scalable ? WebCore::FloatSize { side, side }
        : WebCore::FloatSize { dimensions.width.value_or(0), dimensions.height.value_or(0) };
    // Scalable sources rasterize at container size; the dimension bound only
    // applies to raster sources to reject hostile oversized bitmaps.
    if (source.isEmpty()
        || (!scalable && (source.width() > kFaviconMaxSourceDimension || source.height() > kFaviconMaxSourceDimension)))
        return;
    WebCore::HostWindow* hostWindow = nullptr;
    if (auto* mainFrame = owner.mainFrame())
        hostWindow = mainFrame->view() ? static_cast<WebCore::ScrollView*>(mainFrame->view())->hostWindow() : nullptr;
    RefPtr<WebCore::ImageBuffer> buffer = WebCore::ImageBuffer::create(
        { side, side },
        WebCore::RenderingMode::Unaccelerated,
        WebCore::RenderingPurpose::Snapshot,
        1.0f,
        WebCore::ColorSpace::SRGB(),
        WebCore::PixelFormat::BGRA8,
        hostWindow);
    if (!buffer)
        return;
    const float scale = std::min(side / source.width(), side / source.height());
    const WebCore::FloatRect destination {
        (side - source.width() * scale) / 2.0f,
        (side - source.height() * scale) / 2.0f,
        source.width() * scale,
        source.height() * scale
    };
    WebCore::ImageDrawDescriptor descriptor { WebCore::ConcreteObjectSize::fixed(source), WTF::move(rendition) };
    if (image.draw(buffer->context(), descriptor, destination) != WebCore::ImageDrawResult::DidDraw)
        return;
    auto pixels = buffer->getPixelBuffer(
        { WebCore::AlphaPremultiplication::Unpremultiplied, WebCore::PixelFormat::RGBA8, WebCore::ColorSpace::SRGB() },
        WebCore::IntRect { 0, 0, static_cast<int>(Ipc::kFaviconSide), static_cast<int>(Ipc::kFaviconSide) });
    if (!pixels)
        return;
    owner.host().writer().sendFaviconChanged(owner.pageId(), pixels->bytes());
}

class MonelFrameLoaderClient final : public WebCore::LocalFrameLoaderClient {
public:
    MonelFrameLoaderClient(WebCore::LocalFrame& frame, WebCore::FrameLoader& frameLoader, MonelWebCorePage& owner)
        : WebCore::LocalFrameLoaderClient(frameLoader)
        , m_frame(frame)
        , m_owner(owner)
    {
    }

    Ref<WebCore::DocumentLoader> createDocumentLoader(WebCore::ResourceRequest&& request, WebCore::SubstituteData&& substituteData, WebCore::ResourceRequest&&) final
    {
        return WebCore::DocumentLoader::create(WTF::move(request), WTF::move(substituteData));
    }

    Ref<WebCore::DocumentLoader> createDocumentLoader(WebCore::ResourceRequest&& request, WebCore::SubstituteData&& substituteData) final
    {
        return WebCore::DocumentLoader::create(WTF::move(request), WTF::move(substituteData));
    }

    bool hasWebView() const final { return true; }
    void makeRepresentation(WebCore::DocumentLoader*) final { }
    void forceLayoutForNonHTML() final { }
    void setCopiesOnScroll() final { }
    void detachedFromParent2() final { }
    void detachedFromParent3() final { }

    void convertMainResourceLoadToDownload(WebCore::DocumentLoader*, const WebCore::ResourceRequest& req, const WebCore::ResourceResponse& resp) final
    {
        if (m_owner.isPopup())
            return;
        m_owner.host().writer().sendDownloadRequested(
            m_owner.pageId(),
            toStdString(req.url().string()),
            toStdString(resp.suggestedFilename()),
            toStdString(resp.mimeType()));
    }

    void assignIdentifierToInitialRequest(WebCore::ResourceLoaderIdentifier, WebCore::DocumentLoader*, const WebCore::ResourceRequest&) final { }
    bool shouldUseCredentialStorage(WebCore::DocumentLoader*, WebCore::ResourceLoaderIdentifier) final { return false; }
    void dispatchWillSendRequest(WebCore::DocumentLoader*, WebCore::ResourceLoaderIdentifier, WebCore::ResourceRequest&, const WebCore::ResourceResponse&, const std::optional<WebCore::NetworkRequestDetails>&) final { }
    void dispatchDidReceiveAuthenticationChallenge(WebCore::DocumentLoader*, WebCore::ResourceLoaderIdentifier, const WebCore::AuthenticationChallenge&) final { }
#if USE(PROTECTION_SPACE_AUTH_CALLBACK)
    bool canAuthenticateAgainstProtectionSpace(WebCore::DocumentLoader*, WebCore::ResourceLoaderIdentifier, const WebCore::ProtectionSpace&) final { return false; }
#endif
    void dispatchDidReceiveResponse(WebCore::DocumentLoader*, WebCore::ResourceLoaderIdentifier, const WebCore::ResourceResponse&) final { }
    void dispatchDidReceiveContentLength(WebCore::DocumentLoader*, WebCore::ResourceLoaderIdentifier, int) final { }
    void dispatchDidFinishLoading(WebCore::DocumentLoader*, WebCore::ResourceLoaderIdentifier) final { }
#if ENABLE(DATA_DETECTION)
    void dispatchDidFinishDataDetection(NSArray*) final { }
#endif
    void dispatchDidFailLoading(WebCore::DocumentLoader*, WebCore::ResourceLoaderIdentifier, const WebCore::ResourceError&) final { }
    bool dispatchDidLoadResourceFromMemoryCache(WebCore::DocumentLoader*, const WebCore::ResourceRequest&, const WebCore::ResourceResponse&, int) final { return false; }

    void emitSameDocumentUrlUpdate()
    {
        if (!m_frame->isMainFrame() || m_owner.isPopup())
            return;
        std::string url;
        if (auto* loader = m_frame->loader().documentLoader())
            url = toStdString(loader->url().string());
        if (!url.empty()) {
            m_owner.host().writer().sendNavigationCommitted(
                m_owner.pageId(),
                url,
                m_owner.canGoBack(),
                m_owner.canGoForward(),
                /* sameDocument */ true);
        }
    }

    void dispatchDidDispatchOnloadEvents(WebCore::DocumentWasOpenedByScript) final { m_owner.schedulePaint(); }
    void dispatchDidReceiveServerRedirectForProvisionalLoad() final
    {
        if (!m_frame->isMainFrame() || m_owner.isPopup())
            return;
        if (auto* loader = m_frame->loader().provisionalDocumentLoader()) {
            std::string url = toStdString(loader->url().string());
            if (!url.empty())
                m_owner.host().writer().sendNavigationStarted(m_owner.pageId(), url);
        }
    }
    void dispatchDidCancelClientRedirect() final { }
    void dispatchWillPerformClientRedirect(const WTF::URL&, double, WallTime, WebCore::LockBackForwardList) final { }
    void dispatchDidChangeLocationWithinPage() final { emitSameDocumentUrlUpdate(); }
    void dispatchDidPushStateWithinPage() final { emitSameDocumentUrlUpdate(); }
    void dispatchDidReplaceStateWithinPage() final { emitSameDocumentUrlUpdate(); }
    void dispatchDidPopStateWithinPage(WebCore::IsNavigationToCurrentFragment) final { emitSameDocumentUrlUpdate(); }
    void dispatchWillClose() final { }

    void dispatchDidStartProvisionalLoad() final
    {
        if (!m_frame->isMainFrame() || m_owner.isPopup())
            return;
        std::string url;
        if (auto* loader = m_frame->loader().provisionalDocumentLoader())
            url = toStdString(loader->url().string());
        m_owner.host().writer().sendNavigationStarted(m_owner.pageId(), url);
    }

    void dispatchDidReceiveTitle(const WebCore::StringWithDirection& title) final
    {
        if (!m_frame->isMainFrame() || m_owner.isPopup())
            return;
        m_owner.host().writer().sendTitleChanged(m_owner.pageId(), toStdString(title.string));
    }

    void getLoadDecisionForIcons(const Vector<std::pair<WebCore::LinkIcon&, uint64_t>>& icons) final
    {
        RefPtr<WebCore::DocumentLoader> loader = m_frame->loader().documentLoader();
        if (!loader)
            return;
        const auto rejectAll = [&] {
            for (auto& entry : icons)
                loader->didGetLoadDecisionForIcon(false, entry.second, [](WebCore::FragmentedSharedBuffer*) { });
        };
        if (!m_frame->isMainFrame() || m_owner.isPopup()) {
            rejectAll();
            return;
        }

        // Rank each icon: (0, size) favors exact then nearest larger favicon;
        // (1, target - size) the largest smaller; (2, 0) unspecified size;
        // (3, 0) non-favicon. The minimum wins or there is no favicon.
        const auto rank = [](const std::pair<WebCore::LinkIcon&, uint64_t>& entry) -> std::tuple<unsigned, unsigned> {
            const auto& icon = entry.first;
            if (icon.type != WebCore::LinkIconType::Favicon)
                return { 3u, 0u };
            if (!icon.size)
                return { 2u, 0u };
            if (*icon.size >= Ipc::kFaviconSide)
                return { 0u, *icon.size };
            return { 1u, Ipc::kFaviconSide - *icon.size };
        };
        const auto best = std::ranges::min_element(icons, {}, rank);
        if (std::get<0>(rank(*best)) == 3u) {
            rejectAll();
            return;
        }
        const auto& [selected, selectedId] = *best;

        for (auto& entry : icons) {
            if (&entry.first != &selected)
                loader->didGetLoadDecisionForIcon(false, entry.second, [](WebCore::FragmentedSharedBuffer*) { });
        }

        // SVG by declared MIME type, .svg path, or an SVG data URL.
        const bool isSvgIcon = selected.mimeType.startsWithIgnoringASCIICase("image/svg+xml"_s)
            || StringView(selected.url.string()).startsWith("data:image/svg"_s)
            || selected.url.path().endsWithIgnoringASCIICase(".svg"_s);
        const auto ownerHandle = m_owner.aliveHandle();
        WeakPtr<WebCore::Document, WebCore::WeakPtrImplWithEventTargetData> expectedDocument { m_frame->document() };
        loader->didGetLoadDecisionForIcon(true, selectedId,
            [ownerHandle, expectedDocument = WTF::move(expectedDocument), isSvgIcon, iconURL = selected.url](WebCore::FragmentedSharedBuffer* data) mutable {
                auto* owner = liveFaviconOwner(ownerHandle, expectedDocument);
                if (!owner || !data || data->isEmpty() || data->size() > Ipc::kMaxMessageBytes)
                    return;
                if (isSvgIcon) {
                    WebCore::SVGImage::tryCreateFromData(
                        data->makeContiguous()->span(),
                        [ownerHandle, expectedDocument, iconURL](RefPtr<WebCore::SVGImage>&& image) mutable {
                            auto* owner = liveFaviconOwner(ownerHandle, expectedDocument);
                            if (!owner || !image)
                                return;
                            publishFavicon(*owner, *image, iconURL);
                        });
                    return;
                }
                auto image = WebCore::BitmapImage::create();
                if (image->setData(RefPtr { data }, true) == WebCore::EncodedDataStatus::Error)
                    return;
                publishFavicon(*owner, image.get(), iconURL);
            });
    }

    void dispatchDidCommitLoad(const std::optional<WebCore::BackForwardCacheCommitData>&) final
    {
        m_owner.schedulePaint();
        if (m_frame->isMainFrame())
            MonelRemoteCanvasRegistry::clearReadbacks(m_owner.pageId());
        if (!m_frame->isMainFrame() || m_owner.isPopup())
            return;
        WebCore::MemoryCache::singleton().pruneDeadResourcesToSize(0);
        WebCore::releaseMemory(
            WTF::Critical::Yes,
            WTF::Synchronous::No,
            WebCore::MaintainBackForwardCache::No,
            WebCore::MaintainMemoryCache::No);
        WTF::releaseFastMallocFreeMemory();
        std::string url;
        if (auto* loader = m_frame->loader().documentLoader())
            url = toStdString(loader->url().string());
        m_owner.host().writer().sendNavigationCommitted(
            m_owner.pageId(),
            url,
            m_owner.canGoBack(),
            m_owner.canGoForward(),
            /* sameDocument */ false);
    }

    void dispatchDidFailProvisionalLoad(const WebCore::ResourceError& error, WebCore::WillContinueLoading, WebCore::WillInternallyHandleFailure) final
    {
        if (!m_frame->isMainFrame() || m_owner.isPopup())
            return;
        m_owner.host().writer().sendNavigationFailed(
            m_owner.pageId(),
            toStdString(error.failingURL().string()),
            toStdString(error.localizedDescription()));
    }

    void dispatchDidFailLoad(const WebCore::ResourceError& error) final
    {
        if (!m_frame->isMainFrame() || m_owner.isPopup())
            return;
        m_owner.host().writer().sendNavigationFailed(
            m_owner.pageId(),
            toStdString(error.failingURL().string()),
            toStdString(error.localizedDescription()));
    }

    void dispatchDidFinishDocumentLoad() final { m_owner.schedulePaint(); }

    void dispatchDidFinishLoad() final
    {
        if (!m_frame->isMainFrame()) {
            m_owner.schedulePaint();
            return;
        }
        if (m_owner.isPopup())
            return;
        std::string url;
        if (auto* loader = m_frame->loader().documentLoader())
            url = toStdString(loader->url().string());
        m_owner.markDirty();
        m_owner.paintNow();
        m_owner.host().writer().sendNavigationFinished(m_owner.pageId(), url);
    }

    void dispatchDidReachLayoutMilestone(OptionSet<WebCore::LayoutMilestone>) final { m_owner.schedulePaint(); }
    void dispatchDidReachVisuallyNonEmptyState() final { m_owner.schedulePaint(); }

    WebCore::LocalFrame* dispatchCreatePage(const WebCore::NavigationAction& action, WebCore::NewFrameOpenerPolicy openerPolicy, const String& frameName) final
    {
        const auto& url = action.url();
        const bool isBlankTarget = frameName.isEmpty() || equalLettersIgnoringASCIICase(frameName, "_blank"_s);
        if (isBlankTarget && url.isValid() && url.protocolIsInHTTPFamily()) {
            m_owner.host().writer().sendOpenNewTab(m_owner.hostPageId(), toStdString(url.string()));
            return nullptr;
        }
        WebCore::LocalFrame* opener = openerPolicy == WebCore::NewFrameOpenerPolicy::Suppress ? nullptr : m_frame.ptr();
        if (auto page = m_owner.host().createPopupPage(m_owner.hostPageId(), opener, frameName, WebCore::WindowFeatures {}))
            return page->localMainFrame();
        return nullptr;
    }
    void dispatchShow() final { }

    void dispatchDecidePolicyForResponse(const WebCore::ResourceResponse& response, const WebCore::ResourceRequest& request, const String& downloadAttribute, WebCore::FramePolicyFunction&& function) final
    {
        if (!downloadAttribute.isEmpty() || (!response.mimeType().isEmpty() && !canShowMIMEType(response.mimeType()))) {
            if (!m_owner.isPopup()) {
                m_owner.host().writer().sendDownloadRequested(
                    m_owner.pageId(),
                    toStdString(request.url().string()),
                    !downloadAttribute.isEmpty() ? toStdString(downloadAttribute) : toStdString(response.suggestedFilename()),
                    toStdString(response.mimeType()));
            }
            function(WebCore::PolicyAction::Ignore);
            return;
        }
        function(WebCore::PolicyAction::Use);
    }

    void dispatchDecidePolicyForNewWindowAction(const WebCore::NavigationAction& action, const WebCore::ResourceRequest& request, WebCore::FormState*, const String& frameName, std::optional<WebCore::HitTestResult>&&, WebCore::FramePolicyFunction&& function) final
    {
        const auto& url = request.url();
        const bool isBlankTarget = frameName.isEmpty() || equalLettersIgnoringASCIICase(frameName, "_blank"_s);
        if (isBlankTarget && url.isValid() && url.protocolIsInHTTPFamily()) {
            auto* doc = m_frame->document();
            const bool isCrossOrigin = !doc || !doc->securityOrigin().isSameOriginAs(WebCore::SecurityOrigin::create(url).get());
            if (action.type() == WebCore::NavigationType::LinkClicked || isCrossOrigin) {
                m_owner.host().writer().sendOpenNewTab(m_owner.hostPageId(), toStdString(url.string()));
                function(WebCore::PolicyAction::Ignore);
                return;
            }
        }
        function(WebCore::PolicyAction::Use);
    }

    void dispatchDecidePolicyForNavigationAction(const WebCore::NavigationAction&, const WebCore::ResourceRequest& request, const WebCore::ResourceResponse&, WebCore::FormState*, const String&, std::optional<WebCore::NavigationIdentifier>, std::optional<WebCore::HitTestResult>&&, bool, WebCore::NavigationUpgradeToHTTPSBehavior, WebCore::SandboxFlags, WebCore::PolicyDecisionMode, WebCore::FramePolicyFunction&& function) final
    {
        if (m_owner.isPopup()
            && m_frame->isMainFrame()
            && request.url().isValid()
            && request.url().protocolIsInHTTPFamily()) {
            m_owner.host().writer().sendOpenNewTab(m_owner.hostPageId(), toStdString(request.url().string()));
            auto& host = m_owner.host();
            const uint64_t popupId = m_owner.pageId();
            WTF::RunLoop::mainSingleton().dispatch([&host, popupId] {
                host.closePopupPage(popupId);
            });
            function(WebCore::PolicyAction::Ignore);
            return;
        }
        function(WebCore::PolicyAction::Use);
    }

    void updateSandboxFlags(WebCore::SandboxFlags) final { }
    void updateOpener(std::optional<WebCore::FrameIdentifier>) final { }
    void setPrinting(bool, WebCore::FloatSize, WebCore::FloatSize, float, WebCore::AdjustViewSize) final { }
    void cancelPolicyCheck() final { }
    void dispatchUnableToImplementPolicy(const WebCore::ResourceError&) final { }

    void dispatchWillSendSubmitEvent(Ref<WebCore::FormState>&&) final { }
    void dispatchWillSubmitForm(WebCore::FormState&, WTF::URL&&, String&&, CompletionHandler<void()>&& completionHandler) final { completionHandler(); }

    void revertToProvisionalState(WebCore::DocumentLoader*) final { }
    void setMainDocumentError(WebCore::DocumentLoader*, const WebCore::ResourceError&) final { }
    void setMainFrameDocumentReady(bool) final { }

    void startDownload(const WebCore::ResourceRequest& request, const String& suggestedName, WebCore::FromDownloadAttribute) final
    {
        if (m_owner.isPopup())
            return;
        m_owner.host().writer().sendDownloadRequested(
            m_owner.pageId(),
            toStdString(request.url().string()),
            toStdString(suggestedName),
            "application/octet-stream");
    }

    void willChangeTitle(WebCore::DocumentLoader*) final { }
    void didChangeTitle(WebCore::DocumentLoader*) final { }
    void willReplaceMultipartContent() final { }
    void didReplaceMultipartContent() final { }

    void committedLoad(WebCore::DocumentLoader* loader, const WebCore::SharedBuffer& data) final
    {
        if (loader)
            loader->commitData(data);
    }

    void finishedLoading(WebCore::DocumentLoader* loader) final
    {
        if (loader)
            committedLoad(loader, WebCore::SharedBuffer::create());
    }

    void loadStorageAccessQuirksIfNeeded() final { }
    bool shouldFallBack(const WebCore::ResourceError&) const final { return false; }

    bool canHandleRequest(const WebCore::ResourceRequest&) const final { return true; }
    bool canShowMIMEType(const String& mimeType) const final
    {
        return mimeType.isEmpty() || WebCore::MIMETypeRegistry::canShowMIMEType(mimeType);
    }
    bool canShowMIMETypeAsHTML(const String& mimeType) const final
    {
        return equalLettersIgnoringASCIICase(mimeType, "text/html"_s);
    }
    bool representationExistsForURLScheme(StringView) const final { return false; }
    String generatedMIMETypeForURLScheme(StringView) const final { return emptyString(); }

    void frameLoadCompleted() final { }
    void restoreViewState() final { }
    void provisionalLoadStarted() final { }
    void didFinishLoad() final { }
    void prepareForDataSourceReplacement() final { }
    void updateCachedDocumentLoader(WebCore::DocumentLoader&) final { }

    void setTitle(const WebCore::StringWithDirection&, const WTF::URL&) final { }

    String userAgent(const WTF::URL&) const final
    {
#if OS(DARWIN)
        return "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15"_s;
#elif OS(WINDOWS)
        return "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15"_s;
#else
        return "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15"_s;
#endif
    }

    void savePlatformDataToCachedFrame(WebCore::CachedFrame*) final { }
    void transitionToCommittedFromCachedFrame(WebCore::CachedFrame*) final { }

    void transitionToCommittedForNewPage(InitializingIframe) final
    {
        const bool isMain = m_frame->isMainFrame();
        m_frame->createView(
            isMain ? m_owner.viewportSize() : WebCore::IntSize(),
            isMain ? std::optional<WebCore::Color>(WebCore::Color::white) : std::optional<WebCore::Color>(WebCore::Color::transparentBlack),
            WebCore::IntSize(),
            false,
            WebCore::ScrollbarMode::Auto,
            false,
            WebCore::ScrollbarMode::Auto,
            false);
    }

    void didRestoreFromBackForwardCache() final { m_owner.schedulePaint(); }
    void updateGlobalHistory() final { }
    void updateGlobalHistoryRedirectLinks() final { }
    WebCore::ShouldGoToHistoryItem shouldGoToHistoryItem(WebCore::HistoryItem&, WebCore::IsSameDocumentNavigation) const final { return WebCore::ShouldGoToHistoryItem::Yes; }
    bool supportsAsyncShouldGoToHistoryItem() const final { return false; }
    void shouldGoToHistoryItemAsync(WebCore::HistoryItem&, CompletionHandler<void(WebCore::ShouldGoToHistoryItem)>&& handler) const final { handler(WebCore::ShouldGoToHistoryItem::Yes); }
    void goBackOrForwardExported(int distance) const
    {
        if (!distance)
            return;
        auto* page = m_owner.corePage();
        if (!page)
            return;
        auto& bf = page->backForward();
        if (distance == -1) {
            bf.goBack();
            return;
        }
        if (distance == 1) {
            bf.goForward();
            return;
        }
        RefPtr localMainFrame = page->localMainFrame();
        if (!localMainFrame)
            return;
        auto frameID = localMainFrame->frameID();
        RefPtr historyItem = bf.client().itemAtIndex(distance, frameID);
        if (!historyItem) {
            if (distance > 0) {
                if (unsigned forwardCount = bf.client().forwardListCount())
                    historyItem = bf.client().itemAtIndex(static_cast<int>(forwardCount), frameID);
            } else {
                if (unsigned backCount = bf.client().backListCount())
                    historyItem = bf.client().itemAtIndex(-static_cast<int>(backCount), frameID);
            }
        }
        if (historyItem)
            page->goToItem(*localMainFrame, *historyItem, WebCore::FrameLoadType::IndexedBackForward, WebCore::ShouldTreatAsContinuingLoad::No);
    }
    void dispatchGoToBackForwardItemAtIndex(int steps) final
    {
        goBackOrForwardExported(steps);
    }
    void dispatchEnqueueHistoryTraversalToItem(WebCore::BackForwardFrameItemIdentifier identifier, CompletionHandler<void(bool)>&& completion) final
    {
        RefPtr page = m_owner.corePage();
        RefPtr mainFrame = page ? page->localMainFrame() : nullptr;
        if (!mainFrame) {
            completion(false);
            return;
        }

        // The relative index can change between scheduling and dispatch.
        // Only navigate if the requested frame item is still in this page.
        auto containsItem = [identifier](auto&& self, const WebCore::HistoryItem& item) -> bool {
            if (item.frameItemID() == identifier)
                return true;
            return std::ranges::any_of(item.children(), [&](auto& child) { return self(self, child.get()); });
        };
        for (auto& item : page->backForward().client().allItems(mainFrame->frameID())) {
            if (!containsItem(containsItem, item.get()))
                continue;
            page->goToItem(*mainFrame, item.get(), WebCore::FrameLoadType::IndexedBackForward, WebCore::ShouldTreatAsContinuingLoad::No);
            completion(true);
            return;
        }
        completion(false);
    }
    void saveViewStateToItem(WebCore::HistoryItem&) final { }
    bool canCachePage() const final { return false; }

    RefPtr<WebCore::LocalFrame> createFrame(const AtomString& name, WebCore::HTMLFrameOwnerElement& ownerElement) final
    {
        auto* page = m_owner.corePage();
        if (!page)
            return nullptr;
        auto effectiveSandboxFlags = ownerElement.sandboxFlags();
        effectiveSandboxFlags.add(m_frame->effectiveSandboxFlags());
        auto effectiveReferrerPolicy = ownerElement.referrerPolicy();
        if (effectiveReferrerPolicy == WebCore::ReferrerPolicy::EmptyString) {
            if (auto* topDoc = page->localTopDocument())
                effectiveReferrerPolicy = topDoc->referrerPolicy();
        }
        auto subframe = WebCore::LocalFrame::createSubframe(
            *page,
            [owner = &m_owner](WebCore::LocalFrame& frame, WebCore::FrameLoader& frameLoader) {
                return makeUniqueRefWithoutRefCountedCheck<MonelFrameLoaderClient>(frame, frameLoader, *owner);
            },
            WebCore::FrameIdentifier::generate(),
            effectiveSandboxFlags,
            effectiveReferrerPolicy,
            ownerElement,
            WebCore::FrameTreeSyncData::create());
        subframe->tree().setSpecifiedName(name);
        subframe->init();
        if (!subframe->page())
            return nullptr;
        m_owner.schedulePaint();
        return subframe;
    }
    RefPtr<WebCore::Widget> createPlugin(WebCore::HTMLPlugInElement&, const WTF::URL&, const Vector<AtomString>&, const Vector<AtomString>&, const String&, bool) final { return nullptr; }
    WebCore::ObjectContentType objectContentType(const WTF::URL&, const String& mimeType) final
    {
        return canShowMIMEType(mimeType) ? WebCore::ObjectContentType::Frame : WebCore::ObjectContentType::None;
    }
    AtomString overrideMediaType() const final { return nullAtom(); }
    void redirectDataToPlugin(WebCore::Widget&) final { }
    void dispatchDidClearWindowObjectInWorld(WebCore::DOMWrapperWorld&) final { }

#if PLATFORM(COCOA)
    RemoteAXObjectRef accessibilityRemoteObject() final { return nullptr; }
    WebCore::IntPoint accessibilityRemoteFrameOffset() final { return {}; }
#if ENABLE(ACCESSIBILITY_ISOLATED_TREE)
    void setIsolatedTree(Ref<WebCore::AXIsolatedTree>&&) final { }
    RefPtr<WebCore::AXIsolatedTree> isolatedTree() const final { return nullptr; }
#endif
    void willCacheResponse(WebCore::DocumentLoader*, WebCore::ResourceLoaderIdentifier, NSCachedURLResponse* response, CompletionHandler<void(NSCachedURLResponse*)>&& completionHandler) const final
    {
        completionHandler(response);
    }
#endif

#if USE(QUICK_LOOK)
    RefPtr<WebCore::LegacyPreviewLoaderClient> createPreviewLoaderClient(const String&, const String&) final { return nullptr; }
#endif

    Ref<WebCore::FrameNetworkingContext> createNetworkingContext() final
    {
        return MonelFrameNetworkingContext::create(m_frame.ptr());
    }

    bool isEmptyFrameLoaderClient() const final { return false; }
    void prefetchDNS(const String&) final { }
    void sendH2Ping(const WTF::URL&, CompletionHandler<void(std::expected<Seconds, WebCore::ResourceError>&&)>&& handler) final
    {
        handler(makeUnexpected(WebCore::ResourceError()));
    }

    bool hasFrameSpecificStorageAccess() final { return false; }
    void revokeFrameSpecificStorageAccess() final { }
    void dispatchLoadEventToOwnerElementInAnotherProcess() final { }
    RefPtr<WebCore::HistoryItem> createHistoryItemTree(bool clipAtTarget, WebCore::BackForwardItemIdentifier itemID) const final
    {
        Ref frame = m_frame.get();
        return frame->loader().history().createItemTree(frame, clipAtTarget, itemID);
    }

private:
    WeakRef<WebCore::LocalFrame> m_frame;
    MonelWebCorePage& m_owner;
};

class MonelEditorClient final : public WebCore::EditorClient {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(MonelEditorClient);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(MonelEditorClient);
public:
    explicit MonelEditorClient(MonelWebCorePage& owner)
        : m_owner(owner)
    {
    }

private:
    static constexpr size_t kMaxUndoDepth = 100;

    bool shouldDeleteRange(const std::optional<WebCore::SimpleRange>&) final { return true; }
    bool smartInsertDeleteEnabled() final { return false; }
    bool isSelectTrailingWhitespaceEnabled() const final { return false; }
    bool isContinuousSpellCheckingEnabled() final { return false; }
    void toggleContinuousSpellChecking() final { }
    bool isGrammarCheckingEnabled() final { return false; }
    void toggleGrammarChecking() final { }
    int spellCheckerDocumentTag() final { return -1; }

    bool shouldBeginEditing(const WebCore::SimpleRange&) final { return true; }
    bool shouldEndEditing(const WebCore::SimpleRange&) final { return true; }
    bool shouldInsertNode(WebCore::Node&, const std::optional<WebCore::SimpleRange>&, WebCore::EditorInsertAction) final { return true; }
    bool shouldInsertText(const String&, const std::optional<WebCore::SimpleRange>&, WebCore::EditorInsertAction) final { return true; }
    bool shouldChangeSelectedRange(const std::optional<WebCore::SimpleRange>&, const std::optional<WebCore::SimpleRange>&, WebCore::Affinity, bool) final { return true; }

    bool shouldApplyStyle(const WebCore::StyleProperties&, const std::optional<WebCore::SimpleRange>&) final { return true; }
    void didApplyStyle() final { }
    bool shouldMoveRangeAfterDelete(const WebCore::SimpleRange&, const WebCore::SimpleRange&) final { return true; }

    void didBeginEditing() final { m_owner.scheduleImeCaretUpdate(); }
    void respondToChangedContents() final { m_owner.scheduleImeCaretUpdate(); }
    void respondToChangedSelection(WebCore::LocalFrame*) final { m_owner.scheduleImeCaretUpdate(); }
    void updateEditorStateAfterLayoutIfEditabilityChanged() final { m_owner.scheduleImeCaretUpdate(); }
    void discardedComposition(const WebCore::Document&) final { m_owner.schedulePaint(); }
    void canceledComposition() final { m_owner.schedulePaint(); }
    void didUpdateComposition() final { m_owner.schedulePaint(); }
    void didEndEditing() final { m_owner.schedulePaint(); }
    void didEndUserTriggeredSelectionChanges() final { }
    void willWriteSelectionToPasteboard(const std::optional<WebCore::SimpleRange>&) final { }
    void didWriteSelectionToPasteboard() final { }
    void getClientPasteboardData(const std::optional<WebCore::SimpleRange>&, Vector<std::pair<String, RefPtr<WebCore::SharedBuffer>>>&) final { }

    void registerUndoStep(WebCore::UndoStep& step) final
    {
        if (m_undoStack.size() >= kMaxUndoDepth)
            m_undoStack.removeAt(0);
        if (!m_inRedo)
            m_redoStack.clear();
        m_undoStack.append(Ref { step });
    }

    void registerRedoStep(WebCore::UndoStep& step) final
    {
        if (m_redoStack.size() >= kMaxUndoDepth)
            m_redoStack.removeAt(0);
        m_redoStack.append(Ref { step });
    }

    void clearUndoRedoOperations() final
    {
        m_undoStack.clear();
        m_redoStack.clear();
    }

    WebCore::DOMPasteAccessResponse requestDOMPasteAccess(WebCore::DOMPasteAccessCategory, WebCore::FrameIdentifier, const String&) final
    {
        return WebCore::DOMPasteAccessResponse::GrantedForGesture;
    }

#if PLATFORM(COCOA)
    HashMap<WebCore::FrameIdentifier, WebCore::AttributedString> collectAttributedStringsForRemoteFrames(WebCore::FrameIdentifier, const Vector<WebCore::FrameIdentifier>&) final
    {
        return { };
    }
#endif

    bool canCopyCut(WebCore::LocalFrame*, bool defaultValue) const final { return defaultValue; }
    bool canPaste(WebCore::LocalFrame*, bool defaultValue) const final { return defaultValue; }
    bool canUndo() const final { return !m_undoStack.isEmpty(); }
    bool canRedo() const final { return !m_redoStack.isEmpty(); }

    void undo() final
    {
        if (m_undoStack.isEmpty())
            return;
        auto step = m_undoStack.takeLast();
        step->unapply();
    }

    void redo() final
    {
        if (m_redoStack.isEmpty())
            return;
        auto step = m_redoStack.takeLast();
        m_inRedo = true;
        step->reapply();
        m_inRedo = false;
    }

    static const char* commandForKeyDown(const WebCore::KeyboardEvent& event)
    {
        const bool shift = event.shiftKey();
        const bool ctrl = event.ctrlKey();
        const bool alt = event.altKey();
        const bool meta = event.metaKey();
#if OS(DARWIN)
        const bool primary = meta && !ctrl;
        const bool wordMod = alt && !ctrl && !meta;
        const bool lineMod = meta && !ctrl && !alt;
#else
        const bool primary = ctrl && !meta;
        const bool wordMod = ctrl && !meta && !alt;
        const bool lineMod = false;
#endif
        const unsigned vk = event.keyCode();

        if (primary && !alt) {
            if (vk == 'A' && !shift) return "SelectAll";
            if (vk == 'C' && !shift) return "Copy";
            if (vk == 'X' && !shift) return "Cut";
            if (vk == 'V' && !shift) return "Paste";
            if (vk == 'Z' && !shift) return "Undo";
            if ((vk == 'Z' && shift) || (vk == 'Y' && !shift)) return "Redo";
        }

        if (vk == VK_BACK) {
            if (wordMod) return "DeleteWordBackward";
            if (lineMod) return "DeleteToBeginningOfLine";
            if (!ctrl && !meta) return "DeleteBackward";
        }
        if (vk == VK_DELETE) {
            if (wordMod) return "DeleteWordForward";
            if (!ctrl && !meta) return "DeleteForward";
        }
        if (vk == VK_LEFT) {
            if (lineMod) return shift ? "MoveToBeginningOfLineAndModifySelection" : "MoveToBeginningOfLine";
            if (wordMod) return shift ? "MoveWordLeftAndModifySelection" : "MoveWordLeft";
            if (!ctrl && !meta && !alt) return shift ? "MoveLeftAndModifySelection" : "MoveLeft";
        }
        if (vk == VK_RIGHT) {
            if (lineMod) return shift ? "MoveToEndOfLineAndModifySelection" : "MoveToEndOfLine";
            if (wordMod) return shift ? "MoveWordRightAndModifySelection" : "MoveWordRight";
            if (!ctrl && !meta && !alt) return shift ? "MoveRightAndModifySelection" : "MoveRight";
        }
        if (vk == VK_UP) {
            if (lineMod) return shift ? "MoveToBeginningOfDocumentAndModifySelection" : "MoveToBeginningOfDocument";
            if (!ctrl && !meta && !alt) return shift ? "MoveUpAndModifySelection" : "MoveUp";
        }
        if (vk == VK_DOWN) {
            if (lineMod) return shift ? "MoveToEndOfDocumentAndModifySelection" : "MoveToEndOfDocument";
            if (!ctrl && !meta && !alt) return shift ? "MoveDownAndModifySelection" : "MoveDown";
        }
        if (vk == VK_HOME) {
            if (primary) return shift ? "MoveToBeginningOfDocumentAndModifySelection" : "MoveToBeginningOfDocument";
            if (!ctrl && !meta && !alt) return shift ? "MoveToBeginningOfLineAndModifySelection" : "MoveToBeginningOfLine";
        }
        if (vk == VK_END) {
            if (primary) return shift ? "MoveToEndOfDocumentAndModifySelection" : "MoveToEndOfDocument";
            if (!ctrl && !meta && !alt) return shift ? "MoveToEndOfLineAndModifySelection" : "MoveToEndOfLine";
        }
        if (vk == VK_PRIOR && !ctrl && !meta && !alt)
            return shift ? "MovePageUpAndModifySelection" : "MovePageUp";
        if (vk == VK_NEXT && !ctrl && !meta && !alt)
            return shift ? "MovePageDownAndModifySelection" : "MovePageDown";
        return nullptr;
    }

    void handleKeyboardEvent(WebCore::KeyboardEvent& event) final
    {
        auto* frame = m_owner.focusedOrMainFrame();
        if (!frame)
            return;

        auto* platformEvent = event.underlyingPlatformEvent();
        if (!platformEvent || platformEvent->windowsVirtualKeyCode() == VK_PROCESSKEY)
            return;

        if (event.type() == WebCore::eventNames().keydownEvent) {
            if (const char* cmdName = commandForKeyDown(event)) {
                const bool readOnlyAllowed = std::strcmp(cmdName, "SelectAll") == 0
                    || std::strcmp(cmdName, "Copy") == 0;
                if (!readOnlyAllowed && !frame->editor().canEdit())
                    return;
                auto command = frame->editor().command(String::fromLatin1(cmdName));
                if (!command.isTextInsertion() && command.isSupported()) {
                    command.execute();
                    event.setDefaultHandled();
                    if (m_owner.rootWindowHadContent())
                        m_owner.markRootWindowDirtyAndSchedulePaint();
                    else
                        m_owner.markDirtyAndSchedulePaint();
                }
            }
            return;
        }

        if (!frame->editor().canEdit())
            return;

        if (event.type() == WebCore::eventNames().keypressEvent) {
            if (platformEvent->controlKey() || platformEvent->metaKey())
                return;

            unsigned ch = event.charCode();
            if (ch == '\r' || ch == '\n') {
                const char* cmdName = event.shiftKey() ? "InsertLineBreak" : "InsertNewline";
                auto command = frame->editor().command(String::fromLatin1(cmdName));
                if (command.isEnabled()) {
                    command.execute();
                    event.setDefaultHandled();
                }
                return;
            }
            if (ch == '\t') {
                const char* cmdName = event.shiftKey() ? "InsertBacktab" : "InsertTab";
                auto command = frame->editor().command(String::fromLatin1(cmdName));
                if (command.isEnabled()) {
                    command.execute();
                    event.setDefaultHandled();
                }
                return;
            }
            if (ch < ' ')
                return;

            const String& text = platformEvent->text();
            if (!text.isEmpty() && frame->editor().insertText(text, &event))
                event.setDefaultHandled();
        }
    }

    void handleInputMethodKeydown(WebCore::KeyboardEvent&) final { }

    void textFieldDidBeginEditing(WebCore::Element&) final { m_owner.scheduleImeCaretUpdate(); }
    void textFieldDidEndEditing(WebCore::Element&) final { m_owner.scheduleImeCaretUpdate(); }
    void textDidChangeInTextField(WebCore::Element&) final { m_owner.scheduleImeCaretUpdate(); }
    bool doTextFieldCommandFromEvent(WebCore::Element&, WebCore::KeyboardEvent*) final { return false; }
    void textWillBeDeletedInTextField(WebCore::Element&) final { m_owner.scheduleImeCaretUpdate(); }
    void textDidChangeInTextArea(WebCore::Element&) final { m_owner.scheduleImeCaretUpdate(); }
    void overflowScrollPositionChanged() final { m_owner.schedulePaint(); }
    void subFrameScrollPositionChanged() final { m_owner.schedulePaint(); }

#if PLATFORM(IOS_FAMILY)
    void startDelayingAndCoalescingContentChangeNotifications() final { }
    void stopDelayingAndCoalescingContentChangeNotifications() final { }
    bool hasRichlyEditableSelection() final { return false; }
    int getPasteboardItemsCount() final { return 0; }
    RefPtr<WebCore::DocumentFragment> documentFragmentFromDelegate(int) final { return nullptr; }
    bool performsTwoStepPaste(WebCore::DocumentFragment*) final { return false; }
    void updateStringForFind(const String&) final { }
#endif

    bool performTwoStepDrop(WebCore::DocumentFragment&, const WebCore::SimpleRange&, bool) final { return false; }

#if PLATFORM(COCOA)
    void setInsertionPasteboard(const String&) final { }
#endif

#if USE(APPKIT)
    void uppercaseWord() final { }
    void lowercaseWord() final { }
    void capitalizeWord() final { }
    bool canApplyCaseTransformations(const String&) final { return true; }
    bool canConvertToTraditionalChinese(const String&) final { return false; }
    bool canConvertToSimplifiedChinese(const String&) final { return false; }
    void convertToTraditionalChinese() final { }
    void convertToSimplifiedChinese() final { }
#endif

#if USE(AUTOMATIC_TEXT_REPLACEMENT)
    void showSubstitutionsPanel(bool) final { }
    bool substitutionsPanelIsShowing() final { return false; }
    void toggleSmartInsertDelete() final { }
    bool isAutomaticQuoteSubstitutionEnabled() final { return false; }
    void toggleAutomaticQuoteSubstitution() final { }
    bool isAutomaticLinkDetectionEnabled() final { return false; }
    void toggleAutomaticLinkDetection() final { }
    bool isAutomaticDashSubstitutionEnabled() final { return false; }
    void toggleAutomaticDashSubstitution() final { }
    bool isAutomaticTextReplacementEnabled() final { return false; }
    void toggleAutomaticTextReplacement() final { }
    bool isAutomaticSpellingCorrectionEnabled() final { return false; }
    void toggleAutomaticSpellingCorrection() final { }
    bool isSmartListsEnabled() final { return false; }
    void toggleSmartLists() final { }
#endif

#if PLATFORM(GTK)
    bool shouldShowUnicodeMenu() final { return false; }
#endif

    WebCore::TextCheckerClient* textChecker() final { return &m_textCheckerClient; }

    void updateSpellingUIWithGrammarString(const String&, const WebCore::GrammarDetail&) final { }
    void updateSpellingUIWithMisspelledWord(const String&) final { }
    void showSpellingUI(bool) final { }
    bool spellingUIIsShowing() final { return false; }
    void setInputMethodState(WebCore::Element*) final { }

    class MonelTextCheckerClient final : public WebCore::TextCheckerClient {
        bool shouldEraseMarkersAfterChangeSelection(WebCore::TextCheckingType) const final { return true; }
        void ignoreWordInSpellDocument(const String&) final { }
        void learnWord(const String&) final { }
        void checkSpellingOfString(StringView, int*, int*) final { }
        void checkGrammarOfString(StringView, Vector<WebCore::GrammarDetail>&, int*, int*) final { }
#if USE(UNIFIED_TEXT_CHECKING)
        Vector<WebCore::TextCheckingResult> checkTextOfParagraph(StringView, OptionSet<WebCore::TextCheckingType>, const WebCore::VisibleSelection&) final { return { }; }
#endif
        void getGuessesForWord(const String&, const String&, const WebCore::VisibleSelection&, Vector<String>&) final { }
        void requestCheckingOfString(WebCore::TextCheckingRequest&, const WebCore::VisibleSelection&) final { }
        void requestExtendedCheckingOfString(WebCore::TextCheckingRequest&, const WebCore::VisibleSelection&) final { }
    };

    MonelWebCorePage& m_owner;
    MonelTextCheckerClient m_textCheckerClient;
    Vector<Ref<WebCore::UndoStep>> m_undoStack;
    Vector<Ref<WebCore::UndoStep>> m_redoStack;
    bool m_inRedo { false };
};

} // namespace

class MonelBackForwardClient final : public WebCore::BackForwardClient {
public:
    static Ref<MonelBackForwardClient> create()
    {
        return adoptRef(*new MonelBackForwardClient());
    }

    void addItem(Ref<WebCore::HistoryItem>&& item) final
    {
        if (m_currentIndex) {
            size_t next = *m_currentIndex + 1;
            if (next < m_entries.size())
                m_entries.shrink(next);
        }
        m_entries.append(WTF::move(item));
        m_currentIndex = m_entries.size() - 1;
    }

    void setChildItem(WebCore::BackForwardFrameItemIdentifier, Ref<WebCore::HistoryItem>&&) final { }

    void goToItem(WebCore::HistoryItem& target) final
    {
        for (size_t i = 0; i < m_entries.size(); ++i) {
            if (m_entries[i].ptr() == &target) {
                m_currentIndex = i;
                return;
            }
        }
    }

    Vector<Ref<WebCore::HistoryItem>> allItems(WebCore::FrameIdentifier) final
    {
        return m_entries;
    }

    RefPtr<WebCore::HistoryItem> itemAtIndex(int offset, WebCore::FrameIdentifier) final
    {
        if (!m_currentIndex)
            return nullptr;
        int64_t idx = static_cast<int64_t>(*m_currentIndex) + static_cast<int64_t>(offset);
        if (idx < 0 || static_cast<size_t>(idx) >= m_entries.size())
            return nullptr;
        return m_entries[static_cast<size_t>(idx)].copyRef();
    }

    unsigned backListCount() const final
    {
        return m_currentIndex ? static_cast<unsigned>(*m_currentIndex) : 0u;
    }

    unsigned forwardListCount() const final
    {
        if (!m_currentIndex || *m_currentIndex + 1 >= m_entries.size())
            return 0u;
        return static_cast<unsigned>(m_entries.size() - 1 - *m_currentIndex);
    }

    bool containsItem(const WebCore::HistoryItem& item) const final
    {
        for (const auto& entry : m_entries) {
            if (entry.ptr() == &item)
                return true;
        }
        return false;
    }

    void close() final
    {
        m_entries.clear();
        m_currentIndex = std::nullopt;
    }

private:
    MonelBackForwardClient() = default;

    Vector<Ref<WebCore::HistoryItem>> m_entries;
    std::optional<size_t> m_currentIndex;
};

#if ENABLE(NOTIFICATIONS)
class MonelNotificationClient final : public WebCore::NotificationClient {
public:
    bool show(WebCore::ScriptExecutionContext&, WebCore::NotificationData&&, RefPtr<WebCore::NotificationResources>&&, CompletionHandler<void()>&& completionHandler) final
    {
        if (completionHandler)
            completionHandler();
        return false;
    }

    void cancel(WebCore::NotificationData&&) final { }
    void notificationObjectDestroyed(WebCore::NotificationData&&) final { }
    void notificationControllerDestroyed() final { delete this; }

    void requestPermission(WebCore::ScriptExecutionContext&, PermissionHandler&& handler) final
    {
        if (handler)
            handler(Permission::Denied);
    }

    Permission checkPermission(WebCore::ScriptExecutionContext*) final
    {
        return Permission::Denied;
    }
};
#endif

#if PLATFORM(COCOA)
static void syncMonelPlatformScreenProperties(uint32_t viewportWidth, uint32_t viewportHeight, float scale)
{
    const float screenW = static_cast<float>(std::max<uint32_t>(viewportWidth, 1440u));
    const float screenH = static_cast<float>(std::max<uint32_t>(viewportHeight, 900u));
    const float safeScale = (std::isfinite(scale) && scale > 0.0f) ? scale : 1.0f;
    WebCore::ScreenData data;
    data.screenRect = WebCore::FloatRect(0.0f, 0.0f, screenW, screenH);
    data.screenAvailableRect = WebCore::FloatRect(0.0f, 25.0f, screenW, std::max(1.0f, screenH - 25.0f));
    data.colorSpace = WebCore::ColorSpace::SRGB();
    data.screenDepth = 24;
    data.screenDepthPerComponent = 8;
    data.screenSupportsExtendedColor = true;
    data.scaleFactor = safeScale;
    data.screenSize = WebCore::FloatSize(screenW * 0.264583f, screenH * 0.264583f);

    WebCore::ScreenProperties props;
    props.primaryDisplayID = 1;
    props.screenDataMap.set(1, WTF::move(data));
    WebCore::PlatformScreen::updateSingletonProperties(WTF::move(props));
}
#endif

MonelWebCorePage::MonelWebCorePage(MonelWebCoreHost& host, uint64_t pageId, uint32_t width, uint32_t height, float scale, uint64_t openerHostPageId, WebCore::LocalFrame* openerFrame)
    : m_host(host)
    , m_pageId(pageId)
    , m_openerHostPageId(openerHostPageId)
    , m_width(width)
    , m_height(height)
    , m_scale(scale)
    , m_backForwardClient(MonelBackForwardClient::create())
{
    static constexpr uint64_t kGpu3dImageIdBase = 0x4000000000000000ULL;
    auto gpu3dFrameGen = std::make_shared<std::atomic<uint64_t>>(1);
    auto gpu3dSink = std::make_shared<Gpu3d::CallbackCommandSink>(
        [this](const Gpu3d::CreateContextRequest& req) -> Gpu3d::Reply {
            const uint64_t rid = m_host.nextPhase2RequestId();
            const std::string_view api = req.api == Gpu3d::ApiKind::WebGl2 ? "WebGl2" : "WebGpu";
            if (!m_host.writer().sendPhase2Gpu3dCreateContext(rid, req.pageId, req.contextId, api, req.width, req.height, true, true, false, false))
                return Gpu3d::Reply::failure(req.contextId, 1, "failed to send Gpu3dCreateContext");
            return Gpu3d::Reply::success(req.contextId);
        },
        [this](const Gpu3d::DestroyContextRequest& req) -> Gpu3d::Reply {
            const uint64_t rid = m_host.nextPhase2RequestId();
            if (!m_host.writer().sendPhase2Gpu3dDestroyContext(rid, req.pageId, req.contextId))
                return Gpu3d::Reply::failure(req.contextId, 2, "failed to send Gpu3dDestroyContext");
            return Gpu3d::Reply::success(req.contextId);
        },
        [this](const Gpu3d::SubmitCommandsRequest& req) -> Gpu3d::Reply {
            std::vector<Ipc::Phase2Gpu3dCommand> wireCmds;
            wireCmds.reserve(req.commands.size());
            bool inRenderPass = false;
            Ipc::Phase2Gpu3dRenderPass activeRenderPass;
            bool inComputePass = false;
            Ipc::Phase2Gpu3dComputePass activeComputePass;

            for (const auto& cmd : req.commands) {
                std::visit([&](const auto& c) {
                    using T = std::decay_t<decltype(c)>;
                    if constexpr (std::is_same_v<T, Gpu3d::ResizeSurfaceCmd>) {
                        wireCmds.push_back(Ipc::Phase2Gpu3dResizeSurface { c.width, c.height });
                    } else if constexpr (std::is_same_v<T, Gpu3d::CreateBufferCmd>) {
                        wireCmds.push_back(Ipc::Phase2Gpu3dCreateBuffer { c.bufferId, c.size, c.usage, c.label });
                    } else if constexpr (std::is_same_v<T, Gpu3d::WriteBufferCmd>) {
                        if (!c.data.empty())
                            wireCmds.push_back(Ipc::Phase2Gpu3dWriteBuffer { c.bufferId, c.offset, c.data });
                    } else if constexpr (std::is_same_v<T, Gpu3d::DestroyBufferCmd>) {
                        wireCmds.push_back(Ipc::Phase2Gpu3dDestroyBuffer { c.bufferId });
                    } else if constexpr (std::is_same_v<T, Gpu3d::CreateShaderModuleCmd>) {
                        if (!c.wgslSource.empty())
                            wireCmds.push_back(Ipc::Phase2Gpu3dCreateShaderModule { c.shaderId, c.wgslSource, c.label });
                    } else if constexpr (std::is_same_v<T, Gpu3d::CreateRenderPipelineCmd>) {
                        wireCmds.push_back(Ipc::Phase2Gpu3dCreateRenderPipeline {
                            c.pipelineId,
                            c.vertexShaderId,
                            c.fragmentShaderId,
                            c.vertexEntryPoint.empty() ? "vs_main" : c.vertexEntryPoint,
                            c.fragmentEntryPoint.empty() ? "fs_main" : c.fragmentEntryPoint
                        });
                    } else if constexpr (std::is_same_v<T, Gpu3d::CreateComputePipelineCmd>) {
                        wireCmds.push_back(Ipc::Phase2Gpu3dCreateComputePipeline {
                            c.pipelineId,
                            c.shaderId,
                            c.entryPoint.empty() ? "main" : c.entryPoint
                        });
                    } else if constexpr (std::is_same_v<T, Gpu3d::BeginRenderPassCmd>) {
                        inRenderPass = true;
                        activeRenderPass = Ipc::Phase2Gpu3dRenderPass {};
                        if (c.hasClearColor) {
                            activeRenderPass.clearRgba[0] = static_cast<float>(c.clearR);
                            activeRenderPass.clearRgba[1] = static_cast<float>(c.clearG);
                            activeRenderPass.clearRgba[2] = static_cast<float>(c.clearB);
                            activeRenderPass.clearRgba[3] = static_cast<float>(c.clearA);
                        }
                    } else if constexpr (std::is_same_v<T, Gpu3d::RenderPassSetPipelineCmd>) {
                        if (inRenderPass)
                            activeRenderPass.pipelineId = c.pipelineId;
                    } else if constexpr (std::is_same_v<T, Gpu3d::RenderPassSetVertexBufferCmd>) {
                        if (inRenderPass && c.slot == 0)
                            activeRenderPass.vertexBufferId = c.bufferId ? std::optional { c.bufferId } : std::nullopt;
                    } else if constexpr (std::is_same_v<T, Gpu3d::RenderPassDrawCmd>) {
                        if (inRenderPass && activeRenderPass.pipelineId != 0 && c.vertexCount > 0) {
                            activeRenderPass.vertexCount = c.vertexCount;
                            activeRenderPass.instanceCount = std::max<uint32_t>(1u, c.instanceCount);
                            wireCmds.push_back(activeRenderPass);
                        }
                    } else if constexpr (std::is_same_v<T, Gpu3d::EndRenderPassCmd>) {
                        inRenderPass = false;
                    } else if constexpr (std::is_same_v<T, Gpu3d::BeginComputePassCmd>) {
                        inComputePass = true;
                        activeComputePass = Ipc::Phase2Gpu3dComputePass {};
                    } else if constexpr (std::is_same_v<T, Gpu3d::ComputePassSetPipelineCmd>) {
                        if (inComputePass)
                            activeComputePass.pipelineId = c.pipelineId;
                    } else if constexpr (std::is_same_v<T, Gpu3d::ComputePassDispatchCmd>) {
                        if (inComputePass && activeComputePass.pipelineId != 0 && c.x > 0 && c.y > 0 && c.z > 0) {
                            activeComputePass.workgroups[0] = c.x;
                            activeComputePass.workgroups[1] = c.y;
                            activeComputePass.workgroups[2] = c.z;
                            wireCmds.push_back(activeComputePass);
                        }
                    } else if constexpr (std::is_same_v<T, Gpu3d::EndComputePassCmd>) {
                        inComputePass = false;
                    }
                }, cmd);
            }

            if (wireCmds.empty())
                return Gpu3d::Reply::success(req.contextId);

            const uint64_t rid = m_host.nextPhase2RequestId();
            const uint64_t subId = req.batchSeq != 0 ? req.batchSeq : rid;
            if (!m_host.writer().sendPhase2Gpu3dSubmitCommands(rid, req.pageId, req.contextId, subId, wireCmds))
                return Gpu3d::Reply::failure(req.contextId, 3, "failed to send Gpu3dSubmitCommands");
            return Gpu3d::Reply::success(req.contextId);
        },
        [this, gpu3dFrameGen](const Gpu3d::PresentFrameRequest& req) -> Gpu3d::Reply {
            const uint64_t rid = m_host.nextPhase2RequestId();
            const uint64_t gen = gpu3dFrameGen->fetch_add(1, std::memory_order_relaxed);
            const uint64_t targetImageId = kGpu3dImageIdBase | req.contextId;
            if (!m_host.writer().sendPhase2Gpu3dPresentFrame(rid, req.pageId, req.contextId, gen, targetImageId))
                return Gpu3d::Reply::failure(req.contextId, 4, "failed to send Gpu3dPresentFrame");
            return Gpu3d::Reply::success(req.contextId, gen);
        });
    m_gpu3dBridge = std::make_unique<Gpu3d::MonelGpu3dBridge>(m_pageId, std::move(gpu3dSink));

    auto sdpTypeStr = [](MonelSdpType t) -> std::string_view {
        switch (t) {
        case MonelSdpType::Offer: return "Offer";
        case MonelSdpType::Answer: return "Answer";
        case MonelSdpType::Pranswer: return "Pranswer";
        case MonelSdpType::Rollback: return "Rollback";
        }
        return "Offer";
    };

    auto nextRtcPeerId = std::make_shared<std::atomic<uint64_t>>(1);
    auto nextRtcChannelId = std::make_shared<std::atomic<uint64_t>>(1);
    MonelWebRTCCallbacks rtcCallbacks;
    rtcCallbacks.onCreatePeerConnection = [this, nextRtcPeerId](uint64_t pid, const MonelPeerConnectionConfig& cfg) -> uint64_t {
        const uint64_t peerId = nextRtcPeerId->fetch_add(1, std::memory_order_relaxed);
        const uint64_t rid = m_host.nextPhase2RequestId();
        auto origin = Ipc::parseOriginFromUrl(currentPageUrl());
        if (!origin)
            origin = Ipc::Phase2OriginKey { "https", "localhost", 443 };
        std::vector<Ipc::Phase2RtcIceServer> servers;
        servers.reserve(cfg.iceServers.size());
        for (const auto& s : cfg.iceServers) {
            if (!s.urls.empty())
                servers.push_back(Ipc::Phase2RtcIceServer { s.urls, s.username, s.credential });
        }
        const std::string_view policy = cfg.iceTransportPolicy == MonelIceTransportPolicy::Relay ? "RelayOnly" : "All";
        m_host.writer().sendPhase2RtcCreatePeer(rid, pid, peerId, *origin, servers, policy);
        return peerId;
    };
    rtcCallbacks.onClosePeerConnection = [this](uint64_t pid, uint64_t peerId) {
        if (peerId == 0)
            return;
        m_host.writer().sendPhase2RtcClosePeer(m_host.nextPhase2RequestId(), pid, peerId);
    };
    rtcCallbacks.onSetLocalDescription = [this, sdpTypeStr](uint64_t pid, uint64_t peerId, MonelSdpType type, const std::string& sdp) -> bool {
        return m_host.writer().sendPhase2RtcSetLocalDescription(m_host.nextPhase2RequestId(), pid, peerId, sdpTypeStr(type), sdp);
    };
    rtcCallbacks.onSetRemoteDescription = [this, sdpTypeStr](uint64_t pid, uint64_t peerId, MonelSdpType type, const std::string& sdp) -> bool {
        return m_host.writer().sendPhase2RtcSetRemoteDescription(m_host.nextPhase2RequestId(), pid, peerId, sdpTypeStr(type), sdp);
    };
    rtcCallbacks.onAddIceCandidate = [this](uint64_t pid, uint64_t peerId, const std::string& candidate, const std::optional<std::string>& sdpMid, std::optional<uint16_t> sdpMLineIndex) -> bool {
        return m_host.writer().sendPhase2RtcAddIceCandidate(m_host.nextPhase2RequestId(), pid, peerId, candidate, sdpMid, sdpMLineIndex);
    };
    rtcCallbacks.onCreateDataChannel = [nextRtcChannelId](uint64_t, uint64_t, const MonelDataChannelConfig& cfg) -> uint64_t {
        if (cfg.id)
            return *cfg.id;
        return nextRtcChannelId->fetch_add(1, std::memory_order_relaxed);
    };
    rtcCallbacks.onSendDataChannelMessage = [this](uint64_t pid, uint64_t peerId, uint64_t channelId, bool isBinary, std::span<const uint8_t> data) -> bool {
        const uint16_t ch = static_cast<uint16_t>(std::min<uint64_t>(channelId, 65535u));
        return m_host.writer().sendPhase2RtcSendDataChannel(m_host.nextPhase2RequestId(), pid, peerId, ch, "monel-dc", true, isBinary, data);
    };

    auto config = WebCore::pageConfigurationWithEmptyClients(WebCore::PageIdentifier::generate(), PAL::SessionID::defaultSessionID());
    config.cookieJar = m_host.cookieJar();
    if (openerFrame)
        config.mainFrameOpener = openerFrame;
    config.socketProvider = MonelSocketProvider::create(hostPageId());
    auto rtcProvider = MonelWebRTCProvider::create(hostPageId(), std::move(rtcCallbacks));
    m_webRTCProvider = rtcProvider.ptr();
    config.webRTCProvider = WTF::move(rtcProvider);
    config.chromeClient = makeUniqueRef<MonelChromeClient>(*this);
    config.editorClient = makeUniqueRef<MonelEditorClient>(*this);
    m_host.storageBundle().attachToPageConfiguration(config);
    config.progressTrackerClient = makeUniqueRef<MonelProgressTrackerClient>(*this);
    config.backForwardClient = m_backForwardClient.copyRef();
    config.mainFrameCreationParameters = WebCore::PageConfiguration::LocalMainFrameCreationParameters {
        CompletionHandler<UniqueRef<WebCore::LocalFrameLoaderClient>(WebCore::LocalFrame&, WebCore::FrameLoader&)> {
            [this](WebCore::LocalFrame& frame, WebCore::FrameLoader& frameLoader) {
                return makeUniqueRefWithoutRefCountedCheck<MonelFrameLoaderClient>(frame, frameLoader, *this);
            }
        },
        WebCore::SandboxFlags {},
        WebCore::ReferrerPolicy::EmptyString
    };

    m_page = WebCore::Page::create(WTF::move(config));
#if ENABLE(NOTIFICATIONS)
    WebCore::provideNotification(m_page.get(), new MonelNotificationClient());
#endif
    m_page->setGroupName("MonelDefaultGroup"_s);
    if (isPopup())
        m_page->setOpenedByDOM();
    auto& settings = m_page->settings();
    static bool memoryCacheConfigured = false;
    if (!memoryCacheConfigured) {
        memoryCacheConfigured = true;
        WebCore::MemoryCache::singleton().setCapacities(64 * 1024 * 1024, 128 * 1024 * 1024, 256 * 1024 * 1024);
    }
    settings.setScriptEnabled(true);
    settings.setBeaconAPIEnabled(true);
    settings.setJavaScriptCanOpenWindowsAutomatically(true);
    settings.setCookieEnabled(true);
    settings.setLocalStorageEnabled(true);
    settings.setSessionStorageEnabled(true);
    settings.setIndexedDBAPIEnabled(true);
    settings.setCacheAPIEnabled(true);
    settings.setServiceWorkersEnabled(true);
    settings.setSharedWorkerEnabled(true);
    settings.setWebGLEnabled(true);
    settings.setWebGPUEnabled(true);
#if ENABLE(WEB_RTC)
    settings.setPeerConnectionEnabled(true);
    settings.setWebRTCEncryptionEnabled(true);
#endif
#if ENABLE(MEDIA_STREAM)
    settings.setMediaDevicesEnabled(true);
#endif
    settings.setMediaPlaybackEnabled(true);
    settings.setMediaSourceEnabled(true);
    settings.setMediaCapabilitiesEnabled(true);
    settings.setMediaDataLoadsAutomatically(true);
    settings.setMediaPreloadingEnabled(true);
    settings.setRequiresUserGestureForAudioPlayback(false);
    settings.setRequiresUserGestureForVideoPlayback(false);
    settings.setRequiresUserGestureToLoadVideo(false);
    settings.setInlineMediaPlaybackRequiresPlaysInlineAttribute(false);
    settings.setScrollAnimatorEnabled(true);
    settings.setMomentumScrollingAnimatorEnabled(true);
    settings.setOpportunisticSweepingAndGarbageCollectionEnabled(true);
    settings.setLazyImageLoadingEnabled(true);
    settings.setLazyIframeLoadingEnabled(true);
    settings.setCompressionStreamEnabled(true);
    settings.setVisualViewportAPIEnabled(true);
#if ENABLE(WEB_AUDIO)
    settings.setWebAudioEnabled(true);
#endif
    settings.setDownloadAttributeEnabled(true);
    settings.setUserActivationAPIEnabled(true);
    settings.setInteractiveFormValidationEnabled(true);
#if ENABLE(VP9)
    settings.setVP9DecoderEnabled(true);
#endif
    settings.setAcceleratedCompositingEnabled(!isPopup() && retainedLayersEnabled());
    // Ordinary simple documents must still produce a real composited scroll
    // layer so the host can scroll it asynchronously between commits.
    settings.setForceCompositingMode(!isPopup() && retainedLayersEnabled());
#if ENABLE(THREADED_ANIMATIONS)
    // Monel exports CSS transform/opacity animations to its GPU compositor via
    // GraphicsLayer::addAnimation() rather than WebCore's AcceleratedEffectStack.
    // On macOS, ENABLE(THREADED_ANIMATIONS) defaults ThreadedTimeBasedAnimationsEnabled
    // to true, which causes KeyframeEffect::applyPendingAcceleratedActions() to return
    // early without calling MonelGraphicsLayer::addAnimation().
    settings.setThreadedTimeBasedAnimationsEnabled(false);
    settings.setThreadedScrollDrivenAnimationsEnabled(false);
#endif
#if ENABLE(FORM_CONTROL_REFRESH)
    // Use WebCore vector-based form controls on macOS so painting checkboxes/buttons
    // inside sandboxed Process 2 never invokes AppKit NSButtonCell -> SwiftUICore ->
    // RenderBox -> MTLCreateSystemDefaultDevice -> IOServiceOpen inside heel.
    settings.setFormControlRefreshEnabled(true);
#endif
    settings.setLoadsImagesAutomatically(true);
    settings.setDOMPasteAllowed(true);
    settings.setDefaultFontSize(16);
    settings.setDefaultFixedFontSize(13);
#if PLATFORM(COCOA)
    settings.setStandardFontFamily("Times"_s);
    settings.setFixedFontFamily("Menlo"_s);
    settings.setSerifFontFamily("Times"_s);
    settings.setSansSerifFontFamily("Helvetica"_s);
#else
    settings.setStandardFontFamily("sans-serif"_s);
    settings.setFixedFontFamily("monospace"_s);
    settings.setSerifFontFamily("serif"_s);
    settings.setSansSerifFontFamily("sans-serif"_s);
#endif

#if PLATFORM(COCOA)
    syncMonelPlatformScreenProperties(m_width, m_height, m_scale);
#endif
    m_page->setDeviceScaleFactor(m_scale);

    if (auto* frame = mainFrame()) {
        frame->init();
        if (!frame->view())
            frame->createView(viewportSize(), WebCore::Color::white, WebCore::IntSize(), false);
        // DisplayRefreshMonitorManager dedups monitors per display id; each
        // page needs its own so rAF demand and host ticks stay per-page
        // instead of firing on another page's shared monitor. Dispatch
        // through ScrollView so this stays a virtual call: the concrete
        // FrameView::hostWindow is not exported from WebCore.
        if (auto* view = frame->view()) {
            if (auto* hostWindow = static_cast<WebCore::ScrollView*>(view)->hostWindow())
                hostWindow->windowScreenDidChange(m_host.nextDisplayID(), std::nullopt);
        }
        m_page->focusController().setFocusedFrame(frame);
    }

    m_page->setActivityState({
        WebCore::ActivityState::WindowIsActive,
        WebCore::ActivityState::IsFocused,
        WebCore::ActivityState::IsVisible,
        WebCore::ActivityState::IsInWindow
    });
    m_page->focusController().setActive(true);
    m_page->focusController().setFocused(true);
}

MonelWebCorePage::~MonelWebCorePage()
{
    m_vsyncTickHandler = nullptr;
    m_displayRefreshDemand = false;
    setVsyncActive(false);
    if (m_aliveHandle)
        *m_aliveHandle = nullptr;
    m_rootGraphicsLayer = nullptr;
    m_overlayGraphicsLayer = nullptr;
    m_liveLayerIds.clear();
    m_rootWindowHadContent = false;
    m_lastRootWindowHash = 0;
    m_lastRootWindowBytes = 0;
    m_rootWindowContentDirty = true;
    m_rootWindowPropertiesDirty = true;
    if (m_webRTCProvider) {
        m_webRTCProvider->revokeAllPeers();
        m_webRTCProvider = nullptr;
    }
    if (m_page) {
        m_page->editorClient().clearUndoRedoOperations();
        m_host.storageBundle().releasePage(*m_page);
    }
    if (auto* frame = mainFrame())
        frame->loader().detachFromParent();
    m_backForwardClient->close();
    m_page = nullptr;
    m_gpu3dBridge.reset();
    m_host.imageCache().releaseCanvasSlotsForPage(m_pageId);
}

std::string MonelWebCorePage::currentPageUrl() const
{
    if (auto* frame = mainFrame()) {
        if (auto* doc = frame->document())
            return toStdString(doc->url().string());
    }
    return { };
}

WebCore::LocalFrame* MonelWebCorePage::mainFrame() const
{
    return m_page ? m_page->localMainFrame() : nullptr;
}

WebCore::LocalFrame* MonelWebCorePage::focusedOrMainFrame() const
{
    if (!m_page)
        return nullptr;
    return m_page->focusController().focusedOrMainFrame();
}

bool MonelWebCorePage::canGoBack() const
{
    return m_backForwardClient->backListCount() > 0;
}

bool MonelWebCorePage::canGoForward() const
{
    return m_backForwardClient->forwardListCount() > 0;
}

void MonelWebCorePage::navigate(const std::string& url)
{
    auto* frame = mainFrame();
    if (!frame)
        return;
    WTF::URL targetUrl(String::fromUTF8(url).releaseImpl());
    if (!targetUrl.isValid()) {
        m_host.writer().sendNavigationFailed(m_pageId, url, "Invalid navigation URL");
        return;
    }
    WebCore::ResourceRequest req { WTF::move(targetUrl) };
    WebCore::FrameLoadRequest loadReq { *frame, WTF::move(req) };
    loadReq.setIsRequestFromClientOrUserInput();
    m_hasDirtyPaint = true;
    m_rootWindowContentDirty = true;
    frame->loader().load(WTF::move(loadReq));
}

void MonelWebCorePage::loadHtml(const std::string& html, const std::string& baseUrl)
{
    auto* frame = mainFrame();
    if (!frame)
        return;
    WTF::URL url = baseUrl.empty() ? WTF::URL("about:blank"_s) : WTF::URL(String::fromUTF8(baseUrl).releaseImpl());
    if (!url.isValid())
        url = WTF::URL("about:blank"_s);

    auto data = WebCore::SharedBuffer::create(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(html.data()), html.size()));
    WebCore::ResourceResponse response(WTF::URL(url), "text/html"_s, static_cast<long long>(html.size()), "UTF-8"_s);
    response.setHTTPStatusCode(200);
    WebCore::SubstituteData substituteData(WTF::move(data), WTF::URL(url), WTF::move(response), WebCore::SubstituteData::SessionHistoryVisibility::Visible);
    WebCore::ResourceRequest req { WTF::URL(url) };
    WebCore::FrameLoadRequest loadReq { *frame, WTF::move(req), WTF::move(substituteData) };
    loadReq.setIsRequestFromClientOrUserInput();
    m_rootWindowContentDirty = true;
    frame->loader().load(WTF::move(loadReq));
    schedulePaint();
}

void MonelWebCorePage::reload()
{
    if (auto* frame = mainFrame())
        frame->loader().reload();
}

void MonelWebCorePage::stop()
{
    if (auto* frame = mainFrame())
        frame->loader().stopAllLoaders();
}

void MonelWebCorePage::goBack()
{
    if (m_page)
        m_page->backForward().goBack();
}

void MonelWebCorePage::goForward()
{
    if (m_page)
        m_page->backForward().goForward();
}

void MonelWebCorePage::resize(uint32_t width, uint32_t height, float scale)
{
    m_width = width;
    m_height = height;
    m_scale = scale;
    m_rootWindowPropertiesDirty = true;
    m_rootWindowContentDirty = true;
#if PLATFORM(COCOA)
    syncMonelPlatformScreenProperties(m_width, m_height, m_scale);
#endif
    if (m_page) {
        m_page->setDeviceScaleFactor(m_scale);
        m_page->screenPropertiesDidChange();
    }
    if (auto* frame = mainFrame()) {
        if (auto* view = frame->view()) {
            view->resize(static_cast<int>(m_width), static_cast<int>(m_height));
            view->setNeedsLayoutAfterViewConfigurationChange();
        }
    }
    schedulePaint();
}

void MonelWebCorePage::pointerMove(double x, double y)
{
    auto* frame = mainFrame();
    if (!frame)
        return;
    WebCore::DoublePoint pt(x, y);
    WebCore::PlatformMouseEvent event(
        pt, pt,
        std::unexpected(WebCore::MouseButtonState::None),
        WebCore::PlatformEvent::Type::MouseMoved,
        0,
        OptionSet<WebCore::PlatformEventModifier> {},
        MonotonicTime::now(),
        0.0,
        WebCore::SyntheticClickType::NoTap,
        WebCore::MouseEventInputSource::Default);
    frame->eventHandler().mouseMoved(event);
}

void MonelWebCorePage::pointerButton(double x, double y, Ipc::PointerButtonKind button, bool pressed, uint8_t clickCount)
{
    auto* frame = mainFrame();
    if (!frame)
        return;
    WebCore::DoublePoint pt(x, y);
    WebCore::PlatformMouseEvent event(
        pt, pt,
        mapMouseButton(button),
        pressed ? WebCore::PlatformEvent::Type::MousePressed : WebCore::PlatformEvent::Type::MouseReleased,
        static_cast<int>(clickCount),
        OptionSet<WebCore::PlatformEventModifier> {},
        MonotonicTime::now(),
        0.0,
        WebCore::SyntheticClickType::NoTap,
        WebCore::MouseEventInputSource::Default);
    if (pressed) {
        if (m_page) {
            m_page->focusController().setActive(true);
            m_page->focusController().setFocused(true);
        }
        frame->eventHandler().handleMousePressEvent(event);
        if (button == Ipc::PointerButtonKind::Secondary)
            frame->eventHandler().sendContextMenuEvent(event);
    } else {
        frame->eventHandler().handleMouseReleaseEvent(event);
    }
    reportImeCaret();
    schedulePaint();
}

namespace {

WebCore::PlatformWheelEventPhase mapWheelPhase(uint8_t phase)
{
#if ENABLE(ASYNC_SCROLLING) || ENABLE(KINETIC_SCROLLING)
    switch (phase) {
    case 1: return WebCore::PlatformWheelEventPhase::Began;
    case 2: return WebCore::PlatformWheelEventPhase::Changed;
    case 3: return WebCore::PlatformWheelEventPhase::Ended;
    case 4: return WebCore::PlatformWheelEventPhase::Cancelled;
    default: return WebCore::PlatformWheelEventPhase::None;
    }
#else
    UNUSED_PARAM(phase);
    return WebCore::PlatformWheelEventPhase::None;
#endif
}

class MonelPlatformWheelEvent final : public WebCore::PlatformWheelEvent {
public:
    MonelPlatformWheelEvent(
        WebCore::IntPoint pos,
        float deltaX,
        float deltaY,
        bool precise,
        uint8_t phase,
        uint8_t momentumPhase)
        : WebCore::PlatformWheelEvent(
            pos, pos,
            deltaX, deltaY,
            deltaX / 40.0f, deltaY / 40.0f,
            WebCore::PlatformWheelEventGranularity::ScrollByPixelWheelEvent,
            false, false, false, false)
    {
        m_hasPreciseScrollingDeltas = precise;
        m_phase = mapWheelPhase(phase);
        m_momentumPhase = mapWheelPhase(momentumPhase);
    }
};

} // namespace

void MonelWebCorePage::dispatchWheelImmediate(double x, double y, float deltaX, float deltaY, bool precise, uint8_t phase, uint8_t momentumPhase)
{
    auto* frame = mainFrame();
    if (!frame)
        return;
    // IPC Wheel uses W3C WheelEvent sign (positive deltaY scrolls down).
    // WebCore PlatformWheelEvent uses the inverted sign (negative deltaY scrolls down).
    const float wkDeltaX = -deltaX;
    const float wkDeltaY = -deltaY;
    WebCore::IntPoint pt(static_cast<int>(std::lround(x)), static_cast<int>(std::lround(y)));
    MonelPlatformWheelEvent event(pt, wkDeltaX, wkDeltaY, precise, phase, momentumPhase);
    // Blocking DOM dispatch is authoritative for every wheel event: WebCore
    // decides cancellation, nested scroll targets and axis restrictions; no
    // blind view->scrollBy shortcut may bypass them.
    frame->eventHandler().handleWheelEvent(event, { WebCore::WheelEventProcessingSteps::SynchronousScrolling, WebCore::WheelEventProcessingSteps::BlockingDOMEventDispatch });
    schedulePaint();
}

void MonelWebCorePage::stepSmoothScroll()
{
    const auto now = MonotonicTime::now();
    double dt = (now - m_smoothScrollLastTick).seconds();
    m_smoothScrollLastTick = now;
    dt = std::clamp(dt, 0.001, 0.05);

    // Critically damped exponential ease at 120Hz (smooth mouse-wheel glide).
    const float alpha = static_cast<float>(1.0 - std::exp(-16.0 * dt));
    float rawX = m_smoothScrollRemX * alpha;
    float rawY = m_smoothScrollRemY * alpha;
    float stepX = (std::abs(m_smoothScrollRemX) < 1.0f) ? m_smoothScrollRemX : std::trunc(rawX);
    float stepY = (std::abs(m_smoothScrollRemY) < 1.0f) ? m_smoothScrollRemY : std::trunc(rawY);
    if (stepX == 0.0f && std::abs(m_smoothScrollRemX) >= 1.0f)
        stepX = std::copysign(1.0f, m_smoothScrollRemX);
    if (stepY == 0.0f && std::abs(m_smoothScrollRemY) >= 1.0f)
        stepY = std::copysign(1.0f, m_smoothScrollRemY);

    m_smoothScrollRemX -= stepX;
    m_smoothScrollRemY -= stepY;

    if (std::abs(stepX) > 0.01f || std::abs(stepY) > 0.01f)
        dispatchWheelImmediate(m_smoothScrollX, m_smoothScrollY, stepX, stepY, true, 0, 0);

    if (std::abs(m_smoothScrollRemX) < 0.25f && std::abs(m_smoothScrollRemY) < 0.25f) {
        m_smoothScrollRemX = 0.0f;
        m_smoothScrollRemY = 0.0f;
    }
    updateVsyncDemand();
}

void MonelWebCorePage::wheel(double x, double y, float deltaX, float deltaY, bool precise, uint8_t phase, uint8_t momentumPhase, uint64_t wheelSeq)
{
    if (precise || phase != 0 || momentumPhase != 0) {
        // Trackpad pixel-precise contact & native platform momentum inertia:
        // cancel any leftover discrete wheel ease and track 1:1.
        m_smoothScrollRemX = 0.0f;
        m_smoothScrollRemY = 0.0f;
        dispatchWheelImmediate(x, y, deltaX, deltaY, true, phase, momentumPhase);
        // Acknowledge the wheel sequence after dispatch but before any async
        // paint so the next CommitLayerTree reports the true consumption point.
        m_lastWheelSeq = wheelSeq;
        return;
    }

    // Discrete mouse wheel notch: ease across display ticks, not a fixed 8ms grid.
    m_smoothScrollX = x;
    m_smoothScrollY = y;
    const bool wasIdle = std::abs(m_smoothScrollRemX) < 0.25f && std::abs(m_smoothScrollRemY) < 0.25f;
    m_smoothScrollRemX += deltaX;
    m_smoothScrollRemY += deltaY;
    m_lastWheelSeq = wheelSeq;
    if (wasIdle) {
        // First step sizes to one nominal presentation interval, not a fixed
        // 60Hz guess.
        m_smoothScrollLastTick = MonotonicTime::now()
            - Seconds(1.0 / static_cast<double>(m_tickNominalFps));
        stepSmoothScroll();
    }
}

void MonelWebCorePage::keyEvent(const std::string& key, const std::string& code, bool pressed, uint8_t modifiers)
{
    auto* frame = focusedOrMainFrame();
    if (!frame)
        return;
    auto mods = mapModifiers(modifiers);
    bool isRepeat = (modifiers & Ipc::kModifierRepeat) != 0;
    const std::string normalizedKey = (key == "Space" || code == "Space")
        ? std::string(" ")
        : ((key == "\x7f" || key == "\x08" || code == "Backspace") ? std::string("Backspace") : key);
    String keyStr = String::fromUTF8(normalizedKey);
    String codeStr = String::fromUTF8(code);
    String keyIdent = keyIdentifierForKey(normalizedKey, keyStr);
    const bool hasShortcutMod = mods.contains(WebCore::PlatformEventModifier::ControlKey)
        || mods.contains(WebCore::PlatformEventModifier::MetaKey);
    String textStr;
    if (pressed && !hasShortcutMod) {
        if (normalizedKey == "Enter")
            textStr = "\r"_s;
        else if (normalizedKey == "Tab")
            textStr = "\t"_s;
        else if (!isNamedNonPrintableKey(normalizedKey))
            textStr = keyStr;
    }
    int vk = windowsKeyCodeForKey(normalizedKey, code);

    WebCore::PlatformKeyboardEvent event(
        pressed ? WebCore::PlatformEvent::Type::RawKeyDown : WebCore::PlatformEvent::Type::KeyUp,
        textStr,
        textStr,
        keyIdent,
        codeStr,
        keyStr,
        vk,
        isRepeat,
        false,
        false,
        mods,
        MonotonicTime::now());
    const bool keyDownHandled = frame->eventHandler().keyEvent(event);

    // Do not synthesize a follow-up Char event when RawKeyDown was already handled
    // (for example when a site calls preventDefault() on Space to toggle video playback
    // without scrolling the page).
    if (!keyDownHandled && pressed && !textStr.isEmpty()) {
        int charVk = (normalizedKey == "Enter") ? VK_RETURN : ((normalizedKey == "Tab") ? VK_TAB : 0);
        WebCore::PlatformKeyboardEvent charEvent(
            WebCore::PlatformEvent::Type::Char,
            textStr,
            textStr,
            keyIdent,
            codeStr,
            keyStr,
            charVk,
            isRepeat,
            false,
            false,
            mods,
            MonotonicTime::now());
        frame->eventHandler().keyEvent(charEvent);
        if (normalizedKey != "Enter" && normalizedKey != "Tab") {
            m_lastKeyInsertedText = normalizedKey;
            m_lastKeyInsertTime = MonotonicTime::now();
        }
    }
    reportImeCaret();
    if (m_rootWindowHadContent)
        markRootWindowDirtyAndSchedulePaint();
    else
        markDirtyAndSchedulePaint();
}

void MonelWebCorePage::textInput(const std::string& text)
{
    auto* frame = focusedOrMainFrame();
    if (!frame || text.empty())
        return;
    if (!m_lastKeyInsertedText.empty() && text == m_lastKeyInsertedText
        && (MonotonicTime::now() - m_lastKeyInsertTime) < Seconds::fromMilliseconds(50)) {
        m_lastKeyInsertedText.clear();
        return;
    }
    m_lastKeyInsertedText.clear();
    frame->editor().insertText(String::fromUTF8(text), nullptr);
    reportImeCaret();
    if (m_rootWindowHadContent)
        markRootWindowDirtyAndSchedulePaint();
    else
        markDirtyAndSchedulePaint();
}

void MonelWebCorePage::compositionUpdate(const std::string& text)
{
    auto* frame = focusedOrMainFrame();
    if (!frame)
        return;
    if (text.empty()) {
        frame->editor().cancelComposition();
    } else {
        String str = String::fromUTF8(text);
        Vector<WebCore::CompositionUnderline> underlines;
        underlines.append(WebCore::CompositionUnderline(
            0,
            str.length(),
            WebCore::CompositionUnderlineColor::TextColor,
            WebCore::Color::black,
            false));
        frame->editor().setComposition(str, underlines, {}, {}, str.length(), str.length());
    }
    reportImeCaret();
    if (m_rootWindowHadContent)
        markRootWindowDirtyAndSchedulePaint();
    else
        markDirtyAndSchedulePaint();
}

void MonelWebCorePage::compositionCommit(const std::string& text)
{
    auto* frame = focusedOrMainFrame();
    if (!frame)
        return;
    if (text.empty())
        frame->editor().confirmComposition();
    else
        frame->editor().confirmComposition(String::fromUTF8(text));
    reportImeCaret();
    if (m_rootWindowHadContent)
        markRootWindowDirtyAndSchedulePaint();
    else
        markDirtyAndSchedulePaint();
}

void MonelWebCorePage::reportImeCaret()
{
    auto* frame = focusedOrMainFrame();
    bool editing = false;
    float x = 0.0f;
    float y = 0.0f;
    float w = 2.0f;
    float h = 20.0f;

    if (frame) {
        auto* doc = frame->document();
        auto* focused = doc ? doc->focusedElement() : nullptr;
        editing = frame->selection().selection().isContentEditable()
            || (focused && focused->isTextField());
        if (editing) {
            auto caretRect = frame->selection().absoluteCaretBounds();
            if (auto* view = frame->view()) {
                if (!caretRect.isEmpty()) {
                    auto winRect = view->contentsToWindow(caretRect);
                    x = static_cast<float>(winRect.x());
                    y = static_cast<float>(winRect.y());
                    w = static_cast<float>(std::max(winRect.width(), 2));
                    h = static_cast<float>(std::max(winRect.height(), 16));
                } else if (focused) {
                    auto box = focused->boundingBoxInRootViewCoordinates();
                    x = static_cast<float>(box.x());
                    y = static_cast<float>(box.y());
                    w = 2.0f;
                    h = static_cast<float>(std::clamp(box.height(), 16, 40));
                }
            }
        }
    }

    const bool changed = (editing != m_lastImeEditing)
        || (editing && (std::abs(x - m_lastImeX) >= 1.0f
            || std::abs(y - m_lastImeY) >= 1.0f
            || std::abs(w - m_lastImeW) >= 1.0f
            || std::abs(h - m_lastImeH) >= 1.0f));
    if (!changed)
        return;

    m_lastImeEditing = editing;
    m_lastImeX = x;
    m_lastImeY = y;
    m_lastImeW = w;
    m_lastImeH = h;
    if (!isPopup())
        m_host.writer().sendImeCaretChanged(m_pageId, editing, x, y, w, h);
}

void MonelWebCorePage::evalJs(uint64_t requestId, const std::string& script)
{
    auto* frame = mainFrame();
    if (!frame) {
        m_host.writer().sendJsResult(requestId, false, "page has no main frame");
        return;
    }

    auto& world = WebCore::mainThreadNormalWorldSingleton();
    auto result = frame->script().executeUserAgentScriptInWorld(world, String::fromUTF8(script), true);
    if (!result.has_value()) {
        m_host.writer().sendJsResult(requestId, false, toStdString(result.error().message));
        return;
    }

    auto* globalObject = frame->script().globalObject(world);
    if (!globalObject) {
        m_host.writer().sendJsResult(requestId, true, "null");
        return;
    }

    JSC::JSLockHolder locker(globalObject);
    JSC::JSValue val = result.value();
    std::string serialized;
    if (val.isUndefined()) {
        serialized = "null";
    } else {
        String json = JSC::JSONStringify(globalObject, val, 0);
        if (json.isNull())
            serialized = toStdString(val.toWTFString(globalObject));
        else
            serialized = toStdString(json);
    }

    m_host.writer().sendJsResult(requestId, true, serialized);
}

void MonelWebCorePage::findInPage(const std::string& query, bool forward, bool caseSensitive)
{
    if (!m_page)
        return;
    if (query.empty()) {
        m_page->unmarkAllTextMatches();
        m_lastFindQuery.clear();
        m_lastFindActiveIndex = 0;
        m_host.writer().sendFindResult(m_pageId, 0, 0);
        schedulePaint();
        return;
    }

    WebCore::FindOptions options { WebCore::FindOption::WrapAround };
    if (!caseSensitive)
        options.add(WebCore::FindOption::CaseInsensitive);
    if (!forward)
        options.add(WebCore::FindOption::Backwards);

    String queryStr = String::fromUTF8(query);
    unsigned count = m_page->countFindMatches(queryStr, options, 10000);
    auto found = m_page->findString(queryStr, options);
    if (count == 0) {
        m_lastFindActiveIndex = 0;
    } else if (query != m_lastFindQuery) {
        m_lastFindActiveIndex = 0;
    } else if (found.range) {
        m_lastFindActiveIndex = forward
            ? ((m_lastFindActiveIndex + 1) % count)
            : ((m_lastFindActiveIndex + count - 1) % count);
    }
    m_lastFindQuery = query;
    m_host.writer().sendFindResult(m_pageId, count, count > 0 ? m_lastFindActiveIndex : 0);
    schedulePaint();
}

void MonelWebCorePage::setZoom(float zoom)
{
    if (auto* frame = mainFrame()) {
        frame->setPageZoomFactor(zoom);
        m_rootWindowContentDirty = true;
        schedulePaint();
    }
}

void MonelWebCorePage::setVsyncActive(bool active)
{
    if (isPopup() || m_vsyncActive == active)
        return;
    m_vsyncActive = active;
    if (!m_host.isShuttingDown())
        m_host.writer().sendSetVsyncActive(m_pageId, active);
}

void MonelWebCorePage::setDisplayRefreshDemand(bool active)
{
    if (isPopup() || m_displayRefreshDemand == active)
        return;
    m_displayRefreshDemand = active;
    updateVsyncDemand();
}

// Presentation demand aggregation: an active display-refresh monitor (rAF),
// a pending paint, or an in-flight discrete wheel ease each require the host's
// presentation ticks. The host stops ticking once every demand source idles.
void MonelWebCorePage::updateVsyncDemand()
{
    if (isPopup() || m_suppressPaintScheduling)
        return;
    const bool demanded = m_displayRefreshDemand
        || m_paintScheduled
        || m_hasDirtyPaint
        || std::abs(m_smoothScrollRemX) >= 0.25f
        || std::abs(m_smoothScrollRemY) >= 0.25f;
    setVsyncActive(demanded);
}

void MonelWebCorePage::handleVsyncTick(uint32_t nominalFps)
{
    // One host presentation tick: drive rAF, step the discrete wheel ease,
    // then flush any pending paint as a single CommitLayerTree.
    if (nominalFps >= 1 && nominalFps <= 240)
        m_tickNominalFps = nominalFps;
    if (m_vsyncTickHandler)
        m_vsyncTickHandler(nominalFps);
    if (std::abs(m_smoothScrollRemX) >= 0.25f || std::abs(m_smoothScrollRemY) >= 0.25f)
        stepSmoothScroll();
    // A paint dirtied during a suppressed collect leaves m_paintScheduled
    // unset, so flush on either marker; the tick consumes the paint.
    if (m_paintScheduled || m_hasDirtyPaint) {
        m_paintScheduled = false;
        paintNow();
    }
    updateVsyncDemand();
}

void MonelWebCorePage::markDirty()
{
    if (!isPopup() && !m_suppressPaintScheduling)
        m_hasDirtyPaint = true;
}

void MonelWebCorePage::markDirtyAndSchedulePaint()
{
    if (isPopup() || m_suppressPaintScheduling)
        return;
    m_hasDirtyPaint = true;
    if (m_inPaint)
        return;
    schedulePaint();
}

void MonelWebCorePage::markRootWindowDirtyAndSchedulePaint()
{
    if (isPopup() || m_suppressPaintScheduling)
        return;
    m_rootWindowContentDirty = true;
    markDirtyAndSchedulePaint();
}

void MonelWebCorePage::scheduleRenderingUpdate()
{
    if (isPopup() || m_suppressPaintScheduling)
        return;
    // Rendering updates ride the host presentation tick; a zero-delay timer
    // would repaint off cadence and, when updateRendering reschedules mid-paint,
    // loop fast enough to starve the runloop.
    m_paintScheduled = true;
    if (!m_inPaint)
        updateVsyncDemand();
}

void MonelWebCorePage::schedulePaint()
{
    if (isPopup() || m_suppressPaintScheduling)
        return;
    m_hasDirtyPaint = true;
    if (m_inPaint)
        return;
    if (m_paintScheduled)
        return;
    m_paintScheduled = true;
    // Paints ride the host presentation tick (VsyncTick), never a fixed timer
    // grid; raising display demand requests the next tick when idle.
    updateVsyncDemand();
}

void MonelWebCorePage::scheduleImeCaretUpdate()
{
    if (isPopup() || m_needsImeCaretUpdate)
        return;
    m_needsImeCaretUpdate = true;
    if (!m_inPaint && !m_paintScheduled)
        scheduleRenderingUpdate();
}

bool MonelWebCorePage::retainedLayersEnabled() const
{
    static const bool enabled = []() {
        const char* env = std::getenv("MONEL_RETAINED_LAYERS");
        return !env || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

void MonelWebCorePage::attachRootGraphicsLayer(WebCore::GraphicsLayer* layer)
{
    if (m_rootGraphicsLayer == layer)
        return;
    m_rootGraphicsLayer = layer;
    markDirtyAndSchedulePaint();
}

void MonelWebCorePage::attachViewOverlayGraphicsLayer(WebCore::GraphicsLayer* layer)
{
    if (m_overlayGraphicsLayer == layer)
        return;
    m_overlayGraphicsLayer = layer;
    markDirtyAndSchedulePaint();
}

// Async root-scroll grant: the host may translate the scrolled-contents layer
// ahead of the next commit only when WebCore can prove the root scroller owns
// all wheel input and all motion on that layer is linear with page offset.
// Each gate below rejects a case where native dispatch could deliver a wheel
// elsewhere, constrain the offset to snap points, or move another element.
std::optional<Ipc::ScrollRoot> MonelWebCorePage::computeScrollRoot() const
{
    if (!retainedLayersEnabled() || isPopup())
        return std::nullopt;
    auto* frame = mainFrame();
    if (!frame)
        return std::nullopt;
    auto* view = frame->view();
    auto* document = frame->document();
    if (!view || !document)
        return std::nullopt;

    // Wheel listeners may preventDefault or consume the event before the root
    // scroller sees it; only a clean document can scroll asynchronously.
    if (document->hasWheelEventHandlers())
        return std::nullopt;
    // Child frames and nested scrollable areas take wheel input independently.
    if (frame->tree().firstChild())
        return std::nullopt;
    if (const auto* areas = view->scrollableAreas(); areas && !areas->isEmptyIgnoringNullReferences())
        return std::nullopt;
    // Fixed/sticky elements and slow-repaint objects move relative to the
    // viewport: translating the scrolled layer alone would desync them.
    if (view->hasViewportConstrainedObjects())
        return std::nullopt;
    if (const auto* slow = view->slowRepaintObjects(); slow && std::ranges::any_of(*slow, [](const auto& object) { return !!object; }))
        return std::nullopt;
    // Root scroll snapping constrains motion to snap points, not free offsets.
    if (view->snapOffsetsInfo())
        return std::nullopt;
    // A non-zero scroll origin (RTL / sideways writing modes) breaks the
    // positive-delta -> positive-offset convention the host relies on.
    if (!view->scrollOrigin().isZero())
        return std::nullopt;

    const auto position = view->scrollPosition();
    const auto minimum = view->minimumScrollPosition();
    const auto maximum = view->maximumScrollPosition();

    auto* monelLayer = MonelGraphicsLayer::from(view->graphicsLayerForScrolledContents());
    if (!monelLayer)
        return std::nullopt;
    const uint64_t layerId = monelLayer->layerId();
    if (!layerId || !m_liveLayerIds.contains(layerId))
        return std::nullopt;
    // The scrolled-contents layer must actually track the negated scroll
    // position: if WebCore keeps it elsewhere the host-side translation
    // model is wrong.
    const auto layerPos = monelLayer->position();
    if (layerPos.x() != -static_cast<float>(position.x())
        || layerPos.y() != -static_cast<float>(position.y()))
        return std::nullopt;

    // The staged offset is only safe while the viewport stays inside the
    // rasterized tile coverage; find the page backing under the scroll layer
    // and take the union of its resident tiles as covered document rect.
    WebCore::IntRect coverage;
    {
        std::vector<WebCore::GraphicsLayer*> stack { monelLayer };
        while (!stack.empty()) {
            auto* node = MonelGraphicsLayer::from(stack.back());
            stack.pop_back();
            if (!node)
                continue;
            if (node->isPageTiledBacking()) {
                for (const auto& tile : node->pageTiles()) {
                    if (coverage.isEmpty())
                        coverage = tile.rect;
                    else
                        coverage.unite(tile.rect);
                }
                break;
            }
            for (const auto& child : node->children())
                stack.push_back(child.ptr());
        }
    }
    if (coverage.isEmpty())
        return std::nullopt;

    // Per axis the host may stage deltas only inside the covered interval:
    // lo = max(minimum, coverageStart), hi = min(maximum, coverageEnd -
    // visibleLength); the exported offset/extent normalize position against
    // that interval so clamping cannot reveal unrasterized document space.
    const auto visible = view->visibleContentRect();
    auto axisInterval = [](int pos, int mn, int mx, int covStart, int covEnd, int visibleLen,
                            double& outOffset, double& outExtent) -> bool {
        const int lo = std::max(mn, covStart);
        const int hi = std::min(mx, covEnd - visibleLen);
        if (hi <= lo) {
            outOffset = 0.0;
            outExtent = 0.0;
            return true;
        }
        if (pos < lo || pos > hi)
            return false;
        outOffset = static_cast<double>(pos - lo);
        outExtent = static_cast<double>(hi - lo);
        return true;
    };
    double offsetX = 0.0, offsetY = 0.0, extentX = 0.0, extentY = 0.0;
    if (!axisInterval(position.x(), minimum.x(), maximum.x(),
            coverage.x(), coverage.maxX(),
            static_cast<int>(visible.width()), offsetX, extentX))
        return std::nullopt;
    if (!axisInterval(position.y(), minimum.y(), maximum.y(),
            coverage.y(), coverage.maxY(),
            static_cast<int>(visible.height()), offsetY, extentY))
        return std::nullopt;

    // Axes whose scrollbar mode forbids user scrolling cannot move; report
    // zero extent so the host clamps those deltas away, and reject a blocked
    // axis already holding a non-zero offset (non-normal geometry).
    const bool xBlocked = view->horizontalScrollbarMode() == WebCore::ScrollbarMode::AlwaysOff;
    const bool yBlocked = view->verticalScrollbarMode() == WebCore::ScrollbarMode::AlwaysOff;
    if (xBlocked) {
        if (offsetX != 0.0)
            return std::nullopt;
        extentX = 0.0;
    }
    if (yBlocked) {
        if (offsetY != 0.0)
            return std::nullopt;
        extentY = 0.0;
    }
    if (extentX <= 0.0 && extentY <= 0.0)
        return std::nullopt;

    Ipc::ScrollRoot root;
    root.layerId = layerId;
    root.offset[0] = offsetX;
    root.offset[1] = offsetY;
    root.extent[0] = extentX;
    root.extent[1] = extentY;
    return root;
}

void MonelWebCorePage::paintNow()
{
    m_paintScheduled = false;
    if (isPopup() || m_inPaint || m_host.isShuttingDown())
        return;
    auto* frame = mainFrame();
    if (!frame || !m_page)
        return;
    auto* view = frame->view();
    if (!view)
        return;

    static const bool perfLog = std::getenv("MONEL_PERF_LOG") != nullptr;
    const MonotonicTime t0 = perfLog ? MonotonicTime::now() : MonotonicTime {};

    m_inPaint = true;
    m_page->updateRendering();
    if (view->needsLayout())
        view->updateLayoutAndStyleIfNeededRecursive();
    // WebCore flushes each local root and its subframes during finalization.
    m_page->finalizeRenderingUpdate({ });

    if (m_needsImeCaretUpdate) {
        m_needsImeCaretUpdate = false;
        reportImeCaret();
    }

    if (!m_hasDirtyPaint) {
        m_inPaint = false;
        updateVsyncDemand();
        return;
    }

    const MonotonicTime tUpdate = perfLog ? MonotonicTime::now() : MonotonicTime {};
    m_hasDirtyPaint = false;

    const uint64_t nextGeneration = m_frameGeneration + 1;
    MonelRemoteCanvasRegistry::flushAllForPage(m_pageId);

    if (retainedLayersEnabled() && (m_rootGraphicsLayer || m_overlayGraphicsLayer)) {
        if (m_rootWindowLayerId == 0)
            m_rootWindowLayerId = allocateSyntheticLayerId();

        std::vector<WebCore::GraphicsLayer*> roots;
        if (m_rootGraphicsLayer)
            roots.push_back(m_rootGraphicsLayer);
        if (m_overlayGraphicsLayer)
            roots.push_back(m_overlayGraphicsLayer);

        std::optional<Ipc::LayerContentKind> rootWindowContent;
        const bool needPaintRootWindow = m_rootWindowContentDirty || !m_liveLayerIds.contains(m_rootWindowLayerId);
        if (needPaintRootWindow) {
            WebCore::IntRect dirtyRect(0, 0, static_cast<int>(m_width), static_cast<int>(m_height));
            WebCore::FloatRect viewportFloat(0.0f, 0.0f, static_cast<float>(m_width), static_cast<float>(m_height));
            MonelIpcGraphicsContext rootCtx(
                viewportFloat,
                m_pageId,
                nextGeneration,
                m_host.writer(),
                m_host.fontCache(),
                m_host.imageCache(),
                m_packedOpsBuffer);
            m_suppressPaintScheduling = true;
            auto savedBehavior = view->paintBehavior();
            view->setPaintBehavior(savedBehavior - WebCore::PaintBehavior::FlattenCompositingLayers);
            {
                ActiveMonelIpcGraphicsContextScope activeContextScope(&rootCtx);
                view->paint(rootCtx, dirtyRect);
            }
            view->setPaintBehavior(savedBehavior);
            m_suppressPaintScheduling = false;
            auto rootPacked = rootCtx.finishPackedOps();
            const uint32_t rootOpCount = rootCtx.opCount();
            const bool layerAlreadyLive = m_liveLayerIds.contains(m_rootWindowLayerId);
            if (rootOpCount > 0 && rootPacked.size() >= 4) {
                uint64_t hash = 14695981039346656037ULL;
                for (uint8_t b : rootPacked) {
                    hash ^= static_cast<uint64_t>(b);
                    hash *= 1099511628211ULL;
                }
                const bool unchanged = layerAlreadyLive
                    && m_rootWindowHadContent
                    && hash == m_lastRootWindowHash
                    && rootPacked.size() == m_lastRootWindowBytes;
                if (!unchanged) {
                    m_lastRootWindowHash = hash;
                    m_lastRootWindowBytes = rootPacked.size();
                    Ipc::LayerContentPicturePacked pic;
                    pic.packedOps.assign(rootPacked.begin(), rootPacked.end());
                    pic.opCount = rootOpCount;
                    pic.contentSize[0] = std::clamp(m_width, 1u, Ipc::kMaxViewportDim);
                    pic.contentSize[1] = std::clamp(m_height, 1u, Ipc::kMaxViewportDim);
                    rootWindowContent = std::move(pic);
                }
            } else if (!layerAlreadyLive || m_rootWindowHadContent) {
                m_lastRootWindowHash = 0;
                m_lastRootWindowBytes = 0;
                rootWindowContent = Ipc::LayerContentNone {};
            }
        }

        std::vector<uint64_t> rootIds;
        std::vector<Ipc::LayerMutation> mutations;
        m_suppressPaintScheduling = true;
        const WebCore::IntRect documentViewport(
            view->scrollOffset(),
            WebCore::IntSize(static_cast<int>(m_width), static_cast<int>(m_height)));
        const bool collected = collectRetainedLayerTreeCommit(
            roots,
            m_rootWindowLayerId,
            documentViewport,
            m_width,
            m_height,
            m_scale,
            m_rootWindowPropertiesDirty,
            std::move(rootWindowContent),
            m_rootWindowHadContent,
            m_liveLayerIds,
            m_pageId,
            nextGeneration,
            m_host.writer(),
            m_host.fontCache(),
            m_host.imageCache(),
            m_packedOpsBuffer,
            rootIds,
            mutations);
        m_suppressPaintScheduling = false;

        if (collected && !rootIds.empty()) {
            m_rootWindowContentDirty = false;
            m_rootWindowPropertiesDirty = false;
            const MonotonicTime tPaint = perfLog ? MonotonicTime::now() : MonotonicTime {};
            m_frameGeneration = nextGeneration;
            const std::optional<Ipc::ScrollRoot> scrollRoot = computeScrollRoot();
            m_host.writer().sendCommitLayerTree(
                m_pageId,
                m_frameGeneration,
                m_width,
                m_height,
                m_scale,
                m_lastWheelSeq,
                m_lastProcessedSeq,
                scrollRoot,
                rootIds,
                mutations);
            m_host.imageCache().sweepStaleCanvasSlots(m_pageId, m_frameGeneration);
            if (perfLog) {
                const MonotonicTime tSend = MonotonicTime::now();
                std::fprintf(
                    stderr,
                    "[perf] layers gen=%llu update_us=%lld paint_us=%lld send_us=%lld roots=%zu mutations=%zu live=%zu\n",
                    static_cast<unsigned long long>(m_frameGeneration),
                    static_cast<long long>((tUpdate - t0).microseconds()),
                    static_cast<long long>((tPaint - tUpdate).microseconds()),
                    static_cast<long long>((tSend - tPaint).microseconds()),
                    rootIds.size(),
                    mutations.size(),
                    m_liveLayerIds.size());
            }
            m_inPaint = false;
            updateVsyncDemand();
            return;
        }
    }

    // Flat CommitFramePacked clears Process 1's RetainedLayerTree and
    // ProtocolSession layer state; reset local retained sync tracking so any
    // subsequent CommitLayerTree emits fresh Create + SetChildren + UpdateContent
    // for m_rootWindowLayerId and every reachable MonelGraphicsLayer.
    m_liveLayerIds.clear();
    m_rootWindowHadContent = false;
    m_lastRootWindowHash = 0;
    m_lastRootWindowBytes = 0;
    m_rootWindowContentDirty = true;
    m_rootWindowPropertiesDirty = true;

    WebCore::IntRect dirtyRect(0, 0, static_cast<int>(m_width), static_cast<int>(m_height));
    WebCore::FloatRect viewportFloat(0.0f, 0.0f, static_cast<float>(m_width), static_cast<float>(m_height));

    MonelIpcGraphicsContext context(
        viewportFloat,
        m_pageId,
        nextGeneration,
        m_host.writer(),
        m_host.fontCache(),
        m_host.imageCache(),
        m_packedOpsBuffer);

    m_suppressPaintScheduling = true;
    auto savedBehavior = view->paintBehavior();
    view->setPaintBehavior(savedBehavior | WebCore::PaintBehavior::FlattenCompositingLayers);
    {
        ActiveMonelIpcGraphicsContextScope activeContextScope(&context);
        view->paint(context, dirtyRect);
    }
    view->setPaintBehavior(savedBehavior);
    m_suppressPaintScheduling = false;
    auto packedOps = context.finishPackedOps();
    const uint32_t opCount = context.opCount();
    const MonotonicTime tPaint = perfLog ? MonotonicTime::now() : MonotonicTime {};
    m_frameGeneration = nextGeneration;

    m_host.writer().sendCommitFrameRawPacked(
        m_pageId,
        m_frameGeneration,
        m_width,
        m_height,
        m_scale,
        packedOps);
    m_host.imageCache().sweepStaleCanvasSlots(m_pageId, m_frameGeneration);
    if (perfLog) {
        const MonotonicTime tSend = MonotonicTime::now();
        std::fprintf(
            stderr,
            "[perf] gen=%llu update_us=%lld paint_us=%lld send_us=%lld ops=%u bytes=%zu\n",
            static_cast<unsigned long long>(m_frameGeneration),
            static_cast<long long>((tUpdate - t0).microseconds()),
            static_cast<long long>((tPaint - tUpdate).microseconds()),
            static_cast<long long>((tSend - tPaint).microseconds()),
            opCount,
            packedOps.size());
    }
    m_inPaint = false;
    updateVsyncDemand();
}

MonelWebCoreHost::MonelWebCoreHost(int outFd)
    : m_writer(outFd)
    , m_cookieJar(MonelCookieJar::create())
    , m_storageBundle(MonelStorageBundle::create())
{
    m_strategies = std::make_unique<MonelPlatformStrategies>(
        m_writer,
        [this](WebCore::Page* page) {
            return pageIdForCorePage(page);
        });
    m_strategies->monelLoaderStrategy().setCookieJar(m_cookieJar.ptr());
    WebCore::setPlatformStrategies(m_strategies.get());
    MonelMediaRegistry::install(m_writer, [this]() -> uint64_t {
        if (!m_pages.empty())
            return m_pages.begin()->first;
        return 1;
    });
    MonelWebSocketRegistry::install(m_writer);
    MonelRemoteCanvasRegistry::install(m_writer, m_fontCache, m_imageCache);

    auto activePageId = [this]() -> uint64_t {
        if (!m_pages.empty())
            return m_pages.begin()->first;
        return 1;
    };
    auto updateViaCacheStr = [](WebCore::ServiceWorkerUpdateViaCache mode) -> std::string_view {
        switch (mode) {
        case WebCore::ServiceWorkerUpdateViaCache::Imports: return "Imports";
        case WebCore::ServiceWorkerUpdateViaCache::All: return "All";
        case WebCore::ServiceWorkerUpdateViaCache::None: return "None";
        }
        return "Imports";
    };

    MonelServiceWorkerCallbacks swCallbacks;
    swCallbacks.onRegister = [this, activePageId, updateViaCacheStr](const MonelSwRegistrationRecord& rec, const std::string&) {
        auto origin = Ipc::parseOriginFromUrl(rec.scopeUrl);
        if (!origin)
            return;
        m_writer.sendPhase2SwRegister(
            nextPhase2RequestId(),
            activePageId(),
            *origin,
            rec.scopeUrl,
            rec.scriptUrl,
            updateViaCacheStr(rec.updateViaCache));
    };
    swCallbacks.onUnregister = [this, activePageId](uint64_t, const std::string& scopeUrl) {
        auto origin = Ipc::parseOriginFromUrl(scopeUrl);
        if (!origin)
            return;
        m_writer.sendPhase2SwUnregister(nextPhase2RequestId(), activePageId(), *origin, scopeUrl);
    };
    swCallbacks.onPostMessage = [this, activePageId](const MonelSwPostMessagePayload& payload) {
        auto origin = Ipc::parseOriginFromUrl(payload.scriptUrl);
        if (!origin)
            origin = Ipc::parseOriginFromUrl(payload.sourceOrigin);
        if (!origin || payload.registrationId == 0)
            return;
        m_writer.sendPhase2SwPostMessage(
            nextPhase2RequestId(),
            activePageId(),
            *origin,
            payload.registrationId,
            payload.wireBytes);
    };
    swCallbacks.onFetchIntercept = [this, activePageId](const MonelSwFetchRequest& req, MonelSwFetchCompletion&&) -> bool {
        auto origin = Ipc::parseOriginFromUrl(req.url);
        if (!origin || req.registrationId == 0 || req.interceptId == 0)
            return false;
        const uint64_t pid = req.pageId != 0 ? req.pageId : activePageId();
        return m_writer.sendPhase2SwFetchIntercept(
            nextPhase2RequestId(),
            pid,
            *origin,
            req.registrationId,
            req.interceptId,
            req.method.empty() ? "GET" : req.method,
            req.url,
            req.headers,
            req.body);
    };
    MonelServiceWorkerProvider::installSharedProvider(std::move(swCallbacks));
}

MonelWebCoreHost::~MonelWebCoreHost()
{
    m_shuttingDown = true;
    cancelAllSyncFetches();
    MonelRemoteCanvasRegistry::uninstall();
    MonelWebSocketRegistry::uninstall();
    MonelMediaRegistry::uninstall();
    if (auto* sw = MonelServiceWorkerProvider::sharedProvider())
        sw->shutdown();
    m_popupPages.clear();
    m_pages.clear();
    m_corePageToId.clear();
    if (m_storageBundle)
        m_storageBundle->shutdown();
    if (m_strategies)
        m_strategies->monelLoaderStrategy().setCookieJar(nullptr);
    WebCore::setPlatformStrategies(nullptr);
}

RefPtr<WebCore::Page> MonelWebCoreHost::createPopupPage(uint64_t openerHostPageId, WebCore::LocalFrame* openerFrame, const String& frameName, const WebCore::WindowFeatures& features)
{
    if (m_shuttingDown || m_popupPages.size() >= kMaxPopupPages)
        return nullptr;

    uint32_t width = 800;
    uint32_t height = 600;
    float scale = 1.0f;
    if (auto it = m_pages.find(openerHostPageId); it != m_pages.end()) {
        width = it->second->width();
        height = it->second->height();
        scale = it->second->scale();
    }
    if (features.width && std::isfinite(*features.width) && *features.width >= 1.0f)
        width = std::clamp<uint32_t>(static_cast<uint32_t>(*features.width), 1u, Ipc::kMaxViewportDim);
    if (features.height && std::isfinite(*features.height) && *features.height >= 1.0f)
        height = std::clamp<uint32_t>(static_cast<uint32_t>(*features.height), 1u, Ipc::kMaxViewportDim);

    const uint64_t popupId = MonelWebCorePage::kPopupPageIdMask | (m_nextPopupSeq++);
    auto popup = std::make_unique<MonelWebCorePage>(*this, popupId, width, height, scale, openerHostPageId, openerFrame);
    RefPtr<WebCore::Page> corePage = popup->corePage();
    if (!corePage)
        return nullptr;

    if (!frameName.isEmpty()) {
        if (auto* frame = popup->mainFrame())
            frame->tree().setSpecifiedName(AtomString { frameName });
    }

    // Route network fetches for popup pages through the opener's active host page_id.
    m_corePageToId.emplace(corePage.get(), openerHostPageId);
    m_popupPages.emplace(popupId, std::move(popup));
    return corePage;
}

void MonelWebCoreHost::closePopupPage(uint64_t popupPageId)
{
    auto it = m_popupPages.find(popupPageId);
    if (it == m_popupPages.end())
        return;
    if (auto* corePage = it->second->corePage())
        m_corePageToId.erase(corePage);
    m_popupPages.erase(it);
}

void MonelWebCoreHost::closePopupsForOpener(uint64_t openerHostPageId)
{
    std::vector<uint64_t> toClose;
    for (const auto& [popupId, page] : m_popupPages) {
        if (page->openerHostPageId() == openerHostPageId)
            toClose.push_back(popupId);
    }
    for (uint64_t popupId : toClose)
        closePopupPage(popupId);
}

uint64_t MonelWebCoreHost::pageIdForCorePage(WebCore::Page* page) const
{
    if (!page)
        return 0;
    auto it = m_corePageToId.find(page);
    return it != m_corePageToId.end() ? it->second : 0;
}

MonelWebCorePage* MonelWebCoreHost::findPage(uint64_t pageId)
{
    auto it = m_pages.find(pageId);
    if (it == m_pages.end()) {
        m_writer.sendError(2002, "unknown page_id");
        return nullptr;
    }
    return it->second.get();
}

void MonelWebCoreHost::handleDecodeError(uint32_t code, const std::string& message)
{
    m_writer.sendError(code, message);
}

void MonelWebCoreHost::paintPageIfAlive(uint64_t pageId)
{
    auto it = m_pages.find(pageId);
    if (it != m_pages.end())
        it->second->paintNow();
}

void MonelWebCoreHost::requestShutdown()
{
    if (m_shuttingDown)
        return;
    m_shuttingDown = true;
    cancelAllSyncFetches();
    MonelWebSocketRegistry::cancelAll();
    for (const auto& [pageId, _] : m_pages)
        m_strategies->monelLoaderStrategy().cancelAllForPage(pageId);
    m_popupPages.clear();
    m_pages.clear();
    m_corePageToId.clear();
    m_writer.flush();
    WTF::RunLoop::mainSingleton().stop();
}

bool MonelWebCoreHost::tryHandleSyncFetch(const Ipc::HostMessage& message)
{
    if (MonelRemoteCanvasRegistry::tryHandleReadbackReply(message))
        return true;
    return m_strategies ? m_strategies->monelLoaderStrategy().tryHandleSyncFetch(message) : false;
}

void MonelWebCoreHost::cancelAllSyncFetches()
{
    MonelRemoteCanvasRegistry::cancelAllReadbacks();
    if (m_strategies)
        m_strategies->monelLoaderStrategy().cancelAllSyncFetches();
}

void MonelWebCoreHost::handleEnvelope(Ipc::DecodedEnvelope&& envelope)
{
    if (m_shuttingDown)
        return;

    std::visit([&](auto&& msg) {
        using T = std::decay_t<decltype(msg)>;

        if constexpr (std::is_same_v<T, Ipc::MsgShutdown>) {
            requestShutdown();
            return;
        } else if constexpr (std::is_same_v<T, Ipc::MsgHello>) {
            if (m_handshakeDone) {
                m_writer.sendError(2001, "duplicate Hello message");
                return;
            }
            m_handshakeDone = true;
            m_writer.sendReady("monel-webcore");
            return;
        } else {
            if (!m_handshakeDone) {
                m_writer.sendError(2000, "received command before Hello handshake");
                return;
            }
        }

        if constexpr (std::is_same_v<T, Ipc::MsgCreatePage>) {
            if (m_pages.contains(msg.pageId)) {
                m_writer.sendError(2003, "duplicate page_id in CreatePage");
                return;
            }
            auto page = std::make_unique<MonelWebCorePage>(*this, msg.pageId, msg.width, msg.height, msg.scale);
            if (auto* corePage = page->corePage())
                m_corePageToId.emplace(corePage, msg.pageId);
            m_pages.emplace(msg.pageId, std::move(page));
        } else if constexpr (std::is_same_v<T, Ipc::MsgClosePage>) {
            auto it = m_pages.find(msg.pageId);
            if (it == m_pages.end()) {
                m_writer.sendError(2002, "unknown page_id in ClosePage");
                return;
            }
            closePopupsForOpener(msg.pageId);
            MonelWebSocketRegistry::revokePage(msg.pageId);
            MonelRemoteCanvasRegistry::revokePage(msg.pageId);
            m_strategies->monelLoaderStrategy().cancelAllForPage(msg.pageId);
            MonelMediaRegistry::revokePage(msg.pageId);
            if (auto* sw = MonelServiceWorkerProvider::sharedProvider())
                sw->monelConnection().cancelPendingInterceptsForPage(msg.pageId);
            if (auto* corePage = it->second->corePage())
                m_corePageToId.erase(corePage);
            m_pages.erase(it);
        } else if constexpr (std::is_same_v<T, Ipc::MsgNavigate>) {
            if (auto* page = findPage(msg.pageId))
                page->navigate(msg.url);
        } else if constexpr (std::is_same_v<T, Ipc::MsgLoadHtml>) {
            if (auto* page = findPage(msg.pageId))
                page->loadHtml(msg.html, msg.baseUrl);
        } else if constexpr (std::is_same_v<T, Ipc::MsgReload>) {
            if (auto* page = findPage(msg.pageId))
                page->reload();
        } else if constexpr (std::is_same_v<T, Ipc::MsgStop>) {
            if (auto* page = findPage(msg.pageId))
                page->stop();
        } else if constexpr (std::is_same_v<T, Ipc::MsgGoBack>) {
            if (auto* page = findPage(msg.pageId))
                page->goBack();
        } else if constexpr (std::is_same_v<T, Ipc::MsgGoForward>) {
            if (auto* page = findPage(msg.pageId))
                page->goForward();
        } else if constexpr (std::is_same_v<T, Ipc::MsgResize>) {
            if (auto* page = findPage(msg.pageId))
                page->resize(msg.width, msg.height, msg.scale);
        } else if constexpr (std::is_same_v<T, Ipc::MsgPointerMove>) {
            if (auto* page = findPage(msg.pageId))
                page->pointerMove(msg.x, msg.y);
        } else if constexpr (std::is_same_v<T, Ipc::MsgPointerButton>) {
            if (auto* page = findPage(msg.pageId))
                page->pointerButton(msg.x, msg.y, msg.button, msg.pressed, msg.clickCount);
        } else if constexpr (std::is_same_v<T, Ipc::MsgWheel>) {
            if (auto* page = findPage(msg.pageId))
                page->wheel(msg.x, msg.y, msg.deltaX, msg.deltaY, msg.precise, msg.phase, msg.momentumPhase, envelope.seq);
        } else if constexpr (std::is_same_v<T, Ipc::MsgKey>) {
            if (auto* page = findPage(msg.pageId))
                page->keyEvent(msg.key, msg.code, msg.pressed, msg.modifiers);
        } else if constexpr (std::is_same_v<T, Ipc::MsgTextInput>) {
            if (auto* page = findPage(msg.pageId))
                page->textInput(msg.text);
        } else if constexpr (std::is_same_v<T, Ipc::MsgCompositionUpdate>) {
            if (auto* page = findPage(msg.pageId))
                page->compositionUpdate(msg.text);
        } else if constexpr (std::is_same_v<T, Ipc::MsgCompositionCommit>) {
            if (auto* page = findPage(msg.pageId))
                page->compositionCommit(msg.text);
        } else if constexpr (std::is_same_v<T, Ipc::MsgEvalJs>) {
            if (auto* page = findPage(msg.pageId))
                page->evalJs(msg.requestId, msg.script);
        } else if constexpr (std::is_same_v<T, Ipc::MsgFindInPage>) {
            if (auto* page = findPage(msg.pageId))
                page->findInPage(msg.query, msg.forward, msg.caseSensitive);
        } else if constexpr (std::is_same_v<T, Ipc::MsgSetZoom>) {
            if (auto* page = findPage(msg.pageId))
                page->setZoom(msg.zoom);
        } else if constexpr (std::is_same_v<T, Ipc::MsgVsyncTick>) {
            if (auto* page = findPage(msg.pageId))
                page->handleVsyncTick(msg.nominalFps);
        } else if constexpr (std::is_same_v<T, Ipc::MsgFetchResponseHead>) {
            m_strategies->monelLoaderStrategy().handleFetchResponseHead(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgFetchResponseChunk>) {
            m_strategies->monelLoaderStrategy().handleFetchResponseChunk(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgFetchResponseComplete>) {
            m_strategies->monelLoaderStrategy().handleFetchResponseComplete(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgFetchResponseFailed>) {
            m_strategies->monelLoaderStrategy().handleFetchResponseFailed(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgCanvasReadbackReply>) {
            (void)msg;
        } else if constexpr (std::is_same_v<T, Ipc::MsgCanvas2DReadbackReply>) {
            MonelRemoteCanvasRegistry::tryHandleReadbackReply(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgMediaCapabilities>) {
            MonelMediaRegistry::setCapabilities(msg.h264Hw, msg.h265Hw, msg.av1, msg.aac);
        } else if constexpr (std::is_same_v<T, Ipc::MsgMediaAppendAck>) {
            MonelMediaRegistry::handleAppendAck(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgMediaStateUpdate>) {
            MonelMediaRegistry::handleStateUpdate(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgPhase2>) {
            handlePhase2Message(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgWsOpened>) {
            MonelWebSocketRegistry::handleOpened(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgWsMessage>) {
            MonelWebSocketRegistry::handleMessage(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgWsError>) {
            MonelWebSocketRegistry::handleError(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgWsClosed>) {
            MonelWebSocketRegistry::handleClosed(msg);
        } else if constexpr (std::is_same_v<T, Ipc::MsgReleaseLease>) {
            (void)msg;
        }

        // Watermark the page with the host envelope just processed; commits
        // report it so the host can tell a grant produced before a lifecycle
        // barrier (navigation, resize, zoom) from one produced after.
        if constexpr (requires { msg.pageId; }) {
            if (auto* page = findPage(msg.pageId))
                page->noteHostEnvelopeProcessed(envelope.seq);
        }
    }, std::move(envelope.message));
}

void MonelWebCoreHost::handlePhase2Message(const Ipc::MsgPhase2& msg)
{
    std::visit([&](const auto& body) {
        using T = std::decay_t<decltype(body)>;
        if constexpr (std::is_same_v<T, Ipc::MsgPhase2SwReply>) {
            auto* sw = MonelServiceWorkerProvider::sharedProvider();
            if (!sw)
                return;
            if (body.kind == "FetchResult") {
                MonelSwFetchResponse resp;
                resp.handled = body.handledByWorker;
                resp.statusCode = body.status;
                resp.headers = body.headers;
                resp.body = body.body;
                sw->monelConnection().resolveFetchIntercept(body.fetchId, std::move(resp));
            } else if (body.kind == "Registered" && body.registrationId != 0 && !body.state.empty()) {
                WebCore::ServiceWorkerState st = WebCore::ServiceWorkerState::Activated;
                if (body.state == "Installing")
                    st = WebCore::ServiceWorkerState::Installing;
                else if (body.state == "Installed")
                    st = WebCore::ServiceWorkerState::Installed;
                else if (body.state == "Activating")
                    st = WebCore::ServiceWorkerState::Activating;
                else if (body.state == "Redundant")
                    st = WebCore::ServiceWorkerState::Redundant;
                sw->monelConnection().applyRemoteWorkerState(body.registrationId, st);
            }
        } else if constexpr (std::is_same_v<T, Ipc::MsgPhase2Gpu3dReply>) {
            if (body.kind == "FramePresented") {
                if (auto it = m_pages.find(body.pageId); it != m_pages.end())
                    it->second->schedulePaint();
            }
        } else if constexpr (std::is_same_v<T, Ipc::MsgPhase2RtcEvent>) {
            auto it = m_pages.find(body.pageId);
            if (it == m_pages.end())
                return;
            auto* rtc = it->second->webRTCProvider();
            if (!rtc)
                return;
            if (body.kind == "IceConnectionStateChanged" || body.kind == "PeerClosed") {
                MonelPeerConnectionState st = MonelPeerConnectionState::New;
                if (body.kind == "PeerClosed" || body.state == "Closed")
                    st = MonelPeerConnectionState::Closed;
                else if (body.state == "Checking")
                    st = MonelPeerConnectionState::Connecting;
                else if (body.state == "Connected" || body.state == "Completed")
                    st = MonelPeerConnectionState::Connected;
                else if (body.state == "Disconnected")
                    st = MonelPeerConnectionState::Disconnected;
                else if (body.state == "Failed")
                    st = MonelPeerConnectionState::Failed;
                rtc->handlePeerStateChanged(body.peerId, st);
            } else if (body.kind == "DataChannelMessage") {
                rtc->handleDataChannelMessage(body.peerId, body.channelId, body.isBinary, body.data);
            }
        }
    }, msg.body);
}

} // namespace Monel
