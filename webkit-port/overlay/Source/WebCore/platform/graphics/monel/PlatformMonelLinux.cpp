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

#include "config.h"

#if PLATFORM(MONEL) && OS(LINUX)

#include "AXObjectCache.h"
#include "AccessibilityObject.h"
#include "Color.h"
#include "DestinationColorSpace.h"
#include "Editor.h"
#include "FloatRect.h"
#include "FontSelectionAlgorithm.h"
#include "GraphicsLayer.h"
#include "GraphicsLayerFactory.h"
#include "Icon.h"
#include "MIMETypeRegistry.h"
#include "Pasteboard.h"
#include "PasteboardContext.h"
#include "PlatformKeyboardEvent.h"
#include "PlatformScreen.h"
#include "ResourceUsageOverlay.h"
#include "SystemFontDatabase.h"
#include <array>
#include <wtf/HashMap.h>
#include <wtf/NeverDestroyed.h>
#include <wtf/text/AtomString.h>
#include <wtf/text/StringHash.h>

namespace WebCore {

// ---- SystemFontDatabase ----

namespace {
class SystemFontDatabaseMonel final : public SystemFontDatabase {
public:
    SystemFontDatabaseMonel() = default;
};
} // namespace

SystemFontDatabase& SystemFontDatabase::singleton()
{
    static NeverDestroyed<SystemFontDatabaseMonel> database;
    return database;
}

SystemFontDatabase::SystemFontShorthandInfo SystemFontDatabase::platformSystemFontShorthandInfo(FontShorthand)
{
    return { AtomString("sans-serif"_s), 16.0f, normalWeightValue() };
}

void SystemFontDatabase::platformInvalidate()
{
}

// ---- PlatformScreen ----

int screenDepth(Widget*)
{
    return 24;
}

int screenDepthPerComponent(Widget*)
{
    return 8;
}

bool screenIsMonochrome(Widget*)
{
    return false;
}

DestinationColorSpace screenColorSpace(Widget*)
{
    return DestinationColorSpace::SRGB();
}

bool screenHasInvertedColors()
{
    return false;
}

FloatRect screenRect(Widget*)
{
    return FloatRect(0, 0, 1280, 800);
}

FloatRect screenAvailableRect(Widget*)
{
    return FloatRect(0, 0, 1280, 800);
}

bool screenSupportsExtendedColor(Widget*)
{
    return false;
}

// ---- MIMETypeRegistry ----

namespace {

struct ExtensionMimeMapping {
    ASCIILiteral extension;
    ASCIILiteral mimeType;
};

constexpr std::array<ExtensionMimeMapping, 30> kExtensionMimeMappings { {
    { "html"_s, "text/html"_s },
    { "htm"_s, "text/html"_s },
    { "xhtml"_s, "application/xhtml+xml"_s },
    { "xml"_s, "text/xml"_s },
    { "css"_s, "text/css"_s },
    { "js"_s, "text/javascript"_s },
    { "mjs"_s, "text/javascript"_s },
    { "json"_s, "application/json"_s },
    { "txt"_s, "text/plain"_s },
    { "svg"_s, "image/svg+xml"_s },
    { "png"_s, "image/png"_s },
    { "jpg"_s, "image/jpeg"_s },
    { "jpeg"_s, "image/jpeg"_s },
    { "gif"_s, "image/gif"_s },
    { "webp"_s, "image/webp"_s },
    { "avif"_s, "image/avif"_s },
    { "ico"_s, "image/x-icon"_s },
    { "bmp"_s, "image/bmp"_s },
    { "woff"_s, "font/woff"_s },
    { "woff2"_s, "font/woff2"_s },
    { "ttf"_s, "font/ttf"_s },
    { "otf"_s, "font/otf"_s },
    { "wasm"_s, "application/wasm"_s },
    { "pdf"_s, "application/pdf"_s },
    { "mp4"_s, "video/mp4"_s },
    { "webm"_s, "video/webm"_s },
    { "mp3"_s, "audio/mpeg"_s },
    { "ogg"_s, "audio/ogg"_s },
    { "wav"_s, "audio/wav"_s },
    { "m3u8"_s, "application/vnd.apple.mpegurl"_s },
} };

} // namespace

String MIMETypeRegistry::mimeTypeForExtension(StringView extension)
{
    for (const auto& entry : kExtensionMimeMappings) {
        if (equalIgnoringASCIICase(extension, entry.extension))
            return entry.mimeType;
    }
    return emptyString();
}

Vector<String> MIMETypeRegistry::extensionsForMIMEType(const String& mimeType)
{
    Vector<String> results;
    for (const auto& entry : kExtensionMimeMappings) {
        if (equalIgnoringASCIICase(mimeType, entry.mimeType))
            results.append(entry.extension);
    }
    return results;
}

String MIMETypeRegistry::preferredExtensionForMIMEType(const String& mimeType)
{
    for (const auto& entry : kExtensionMimeMappings) {
        if (equalIgnoringASCIICase(mimeType, entry.mimeType))
            return entry.extension;
    }
    return emptyString();
}

bool MIMETypeRegistry::isApplicationPluginMIMEType(const String&)
{
    return false;
}

// ---- Pasteboard (process-local clipboard store on headless Linux) ----

namespace {

struct MonelClipboardStore {
    HashMap<String, String> strings;
    String origin;
};

MonelClipboardStore& clipboardStore()
{
    static NeverDestroyed<MonelClipboardStore> store;
    return store;
}

} // namespace

Pasteboard::Pasteboard(std::unique_ptr<PasteboardContext>&& context)
    : m_context(WTF::move(context))
{
}

std::unique_ptr<Pasteboard> Pasteboard::createForCopyAndPaste(std::unique_ptr<PasteboardContext>&& context)
{
    return makeUnique<Pasteboard>(WTF::move(context));
}

bool Pasteboard::hasData()
{
    return !clipboardStore().strings.isEmpty();
}

Vector<String> Pasteboard::typesSafeForBindings(const String&)
{
    return copyToVector(clipboardStore().strings.keys());
}

Vector<String> Pasteboard::typesForLegacyUnsafeBindings()
{
    return copyToVector(clipboardStore().strings.keys());
}

String Pasteboard::readOrigin()
{
    return clipboardStore().origin;
}

String Pasteboard::readString(const String& type)
{
    return clipboardStore().strings.get(type);
}

String Pasteboard::readStringInCustomData(const String& type)
{
    return clipboardStore().strings.get(type);
}

void Pasteboard::writeString(const String& type, const String& data)
{
    if (!type.isEmpty())
        clipboardStore().strings.set(type, data);
}

void Pasteboard::clear()
{
    clipboardStore().strings.clear();
    clipboardStore().origin = { };
}

void Pasteboard::clear(const String& type)
{
    if (!type.isEmpty())
        clipboardStore().strings.remove(type);
}

void Pasteboard::read(PasteboardPlainText& text, PlainTextURLReadingPolicy, std::optional<size_t>)
{
    text.text = clipboardStore().strings.get("text/plain"_s);
}

void Pasteboard::read(PasteboardWebContentReader&, WebContentReadingPolicy, std::optional<size_t>)
{
}

void Pasteboard::read(PasteboardFileReader&, std::optional<size_t>)
{
}

void Pasteboard::write(const Color&)
{
}

void Pasteboard::write(const PasteboardURL& pasteboardURL)
{
    clipboardStore().strings.set("text/uri-list"_s, pasteboardURL.url.string());
    clipboardStore().strings.set("text/plain"_s, pasteboardURL.url.string());
}

void Pasteboard::writeTrustworthyWebURLsPboardType(const PasteboardURL& pasteboardURL)
{
    write(pasteboardURL);
}

void Pasteboard::write(const PasteboardImage&)
{
}

void Pasteboard::write(const PasteboardBuffer&)
{
}

void Pasteboard::write(const PasteboardWebContent&)
{
}

void Pasteboard::writeCustomData(const Vector<PasteboardCustomData>&)
{
}

Pasteboard::FileContentState Pasteboard::fileContentState()
{
    return FileContentState::NoFileOrImageData;
}

bool Pasteboard::canSmartReplace()
{
    return false;
}

void Pasteboard::writeMarkup(const String& markup)
{
    clipboardStore().strings.set("text/html"_s, markup);
}

void Pasteboard::writePlainText(const String& text, SmartReplaceOption)
{
    clipboardStore().strings.set("text/plain"_s, text);
}

// ---- Editor ----

void Editor::writeSelectionToPasteboard(Pasteboard& pasteboard)
{
    pasteboard.writePlainText(selectedTextForDataTransfer(), Pasteboard::CannotSmartReplace);
}

void Editor::writeImageToPasteboard(Pasteboard& pasteboard, Element&, const URL& url, const String& title)
{
    PasteboardURL pasteboardURL;
    pasteboardURL.url = url;
    pasteboardURL.title = title;
    pasteboard.write(pasteboardURL);
}

void Editor::pasteWithPasteboard(Pasteboard* pasteboard, OptionSet<PasteOption>)
{
    if (!pasteboard)
        return;
    PasteboardPlainText plainText;
    pasteboard->read(plainText);
    if (!plainText.text.isEmpty())
        insertText(plainText.text, nullptr);
}

void Editor::platformCopyFont()
{
}

void Editor::platformPasteFont()
{
}

// ---- PlatformKeyboardEvent ----

OptionSet<PlatformEvent::Modifier> PlatformKeyboardEvent::currentStateOfModifierKeys()
{
    return { };
}

void PlatformKeyboardEvent::disambiguateKeyDownEvent(Type type, bool backwardCompatibilityMode)
{
    ASSERT(m_type == Type::KeyDown);
    ASSERT(type == Type::RawKeyDown || type == Type::Char);
    m_type = type;
    if (backwardCompatibilityMode)
        return;

    if (type == Type::RawKeyDown) {
        m_text = String();
        m_unmodifiedText = String();
    } else {
        m_keyIdentifier = String();
        m_windowsVirtualKeyCode = 0;
    }
}

// ---- Icon ----

Icon::~Icon() = default;

RefPtr<Icon> Icon::createIconForFiles(const Vector<String>&)
{
    return nullptr;
}

void Icon::paint(GraphicsContext&, const FloatRect&)
{
}

// ---- GraphicsLayer ----

Ref<GraphicsLayer> GraphicsLayer::create(GraphicsLayerFactory* factory, GraphicsLayerClient& client, Type layerType)
{
    RELEASE_ASSERT_WITH_MESSAGE(factory, "Monel Linux requires a GraphicsLayerFactory when accelerated compositing is enabled");
    return factory->createGraphicsLayer(layerType, client);
}

// ---- Accessibility ----

void AccessibilityObject::detachPlatformWrapper(AccessibilityDetachmentType)
{
}

bool AccessibilityObject::accessibilityIgnoreAttachment() const
{
    return false;
}

AccessibilityObjectInclusion AccessibilityObject::accessibilityPlatformIncludesObject() const
{
    return AccessibilityObjectInclusion::DefaultBehavior;
}

void AXObjectCache::attachWrapper(AccessibilityObject&)
{
}

void AXObjectCache::handleScrolledToAnchor(const Node&)
{
}

void AXObjectCache::postPlatformNotification(AccessibilityObject&, AXNotification)
{
}

void AXObjectCache::platformHandleFocusedUIElementChanged(AccessibilityObject*, AccessibilityObject*)
{
}

void AXObjectCache::platformPerformDeferredCacheUpdate()
{
}

void AXObjectCache::nodeTextChangePlatformNotification(AccessibilityObject*, AXTextChange, unsigned, const String&)
{
}

void AXObjectCache::frameLoadingEventPlatformNotification(RenderView*, AXLoadingEvent)
{
}

// ---- ResourceUsageOverlay ----

void ResourceUsageOverlay::platformInitialize()
{
}

void ResourceUsageOverlay::platformDestroy()
{
}

} // namespace WebCore

#endif // PLATFORM(MONEL) && OS(LINUX)
