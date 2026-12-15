//! Native `WaterUI` browser chrome, multi-tab workspace, omnibox, find bar,
//! start page, and modal sheets.

use monel_waterui::SandboxMode;
use waterui::border::Border as ViewBorder;
use waterui::component::TitleLabel;
use waterui::component::label::LabelDisplayMode;
use waterui::component::menu::MenuBarView;
use waterui::component::text_field::SubmitLabel;
use waterui::layout::scroll::scroll_horizontal;
use waterui::prelude::*;
use waterui::theme::color::{
    Accent, Background, Border as BorderColor, Error as ErrorColor, Foreground, MutedForeground,
    SelectionContainer, SelectionForeground, Surface, SurfaceVariant,
};
use waterui::widget::condition::when;
use waterui_icons_lucide as lucide;

use crate::omnibox::{NEWTAB_URL, SearchEngine};
use crate::state::{BrowserState, BrowserTab};
use crate::store::{BookmarkEntry, DownloadEntry, DownloadStatus, HistoryEntry};

/// Builds the application menu bar (`File`, `Edit`, `View`, `History`,
/// `Bookmarks`, `Window`) with standard browser keyboard shortcuts.
pub fn browser_menu_bar(state: &BrowserState) -> impl MenuBarView + use<> {
    (
        file_menu(),
        edit_menu(),
        view_menu(),
        history_menu(state),
        bookmarks_menu(),
        window_menu(),
    )
}

fn file_menu() -> Menu<TitleLabel> {
    Menu::new(
        "File",
        (
            "New Tab"
                .action(|state: BrowserState| {
                    let _ = state.new_tab(None);
                })
                .shortcut(Shortcut::new('t').command()),
            "Close Tab"
                .action(|state: BrowserState| {
                    state.close_active_tab();
                })
                .shortcut(Shortcut::new('w').command()),
            "Reopen Closed Tab"
                .action(|state: BrowserState| {
                    let _ = state.reopen_closed_tab();
                })
                .shortcut(Shortcut::new('t').command().shift()),
            Divider,
            MenuItem::CloseWindow,
            MenuItem::Quit,
        ),
    )
}

fn edit_menu() -> Menu<TitleLabel> {
    Menu::new(
        "Edit",
        (
            "Find in Page..."
                .action(|state: BrowserState| state.open_find())
                .shortcut(Shortcut::new('f').command()),
            "Find Next"
                .action(|state: BrowserState| state.find_in_active(true))
                .shortcut(Shortcut::new('g').command()),
            "Find Previous"
                .action(|state: BrowserState| state.find_in_active(false))
                .shortcut(Shortcut::new('g').command().shift()),
        ),
    )
}

fn view_menu() -> Menu<TitleLabel> {
    Menu::new(
        "View",
        (
            "Reload Page"
                .action(|state: BrowserState| state.reload_or_stop())
                .shortcut(Shortcut::new('r').command()),
            Divider,
            "Zoom In"
                .action(|state: BrowserState| state.zoom_in())
                .shortcut(Shortcut::new('=').command()),
            "Zoom Out"
                .action(|state: BrowserState| state.zoom_out())
                .shortcut(Shortcut::new('-').command()),
            "Actual Size"
                .action(|state: BrowserState| state.zoom_reset())
                .shortcut(Shortcut::new('0').command()),
            Divider,
            "Toggle Dark Mode".action(|state: BrowserState| {
                state.dark_mode.toggle();
                state.persist();
            }),
        ),
    )
}

fn history_menu(state: &BrowserState) -> Menu<TitleLabel> {
    Menu::new(
        "History",
        (
            "Back"
                .action(|state: BrowserState| state.go_back())
                .disabled(state.active_can_go_back.not())
                .shortcut(Shortcut::new('[').command()),
            "Forward"
                .action(|state: BrowserState| state.go_forward())
                .disabled(state.active_can_go_forward.not())
                .shortcut(Shortcut::new(']').command()),
            "Home".action(|state: BrowserState| state.go_home()),
            Divider,
            "Show All History"
                .action(|state: BrowserState| state.show_history.set(true))
                .shortcut(Shortcut::new('y').command()),
        ),
    )
}

fn bookmarks_menu() -> Menu<TitleLabel> {
    Menu::new(
        "Bookmarks",
        (
            "Bookmark This Page"
                .action(|state: BrowserState| state.toggle_bookmark_active())
                .shortcut(Shortcut::new('d').command()),
            "Show Bookmarks"
                .action(|state: BrowserState| state.show_bookmarks.set(true))
                .shortcut(Shortcut::new('b').command().shift()),
        ),
    )
}

fn window_menu() -> Menu<TitleLabel> {
    Menu::new(
        "Window",
        (
            "Downloads"
                .action(|state: BrowserState| state.show_downloads.set(true))
                .shortcut(Shortcut::new('j').command()),
            "Settings..."
                .action(|state: BrowserState| state.show_settings.set(true))
                .shortcut(Shortcut::new(',').command()),
        ),
    )
}

/// Builds the main browser window root view over `state`.
pub fn browser_window_content(state: &BrowserState) -> impl View + use<> {
    vstack((
        tab_strip(state),
        navigation_bar(state),
        load_progress_strip(state),
        when(state.find_open.clone(), {
            let s = state.clone();
            move || find_bar(&s)
        })
        .otherwise(|| ()),
        web_workspace(state),
    ))
    .spacing(0.0)
    .background(Background)
    .sheet(bookmarks_sheet(state))
    .sheet(history_sheet(state))
    .sheet(downloads_sheet(state))
    .sheet(settings_sheet(state))
    .on_change(&state.dark_mode, |_: bool, state: BrowserState| {
        state.persist();
    })
    .on_change(
        &state.search_engine,
        |_: SearchEngine, state: BrowserState| {
            state.persist();
        },
    )
    .on_change(
        &state.sandbox_mode,
        |_: SandboxMode, state: BrowserState| {
            state.persist();
        },
    )
    .state(state)
}

fn navigation_bar(state: &BrowserState) -> impl View + use<> {
    hstack((
        toolbar_leading_controls(state),
        toolbar_omnibox(state),
        toolbar_trailing_actions(state),
    ))
    .spacing(8.0)
    .padding_horizontal(10.0)
    .padding_vertical(6.0)
    .height(42.0)
    .max_width(f32::INFINITY)
    .background(Surface)
    .border_with(ViewBorder::new(BorderColor, 1.0).edges(EdgeSet::BOTTOM))
}

fn toolbar_leading_controls(state: &BrowserState) -> impl View + use<> {
    hstack((
        button(label("Back").icon(lucide::arrow_left().icon_size(15.0)))
            .borderless()
            .label_style(LabelDisplayMode::IconOnly)
            .action(|state: BrowserState| state.go_back())
            .disabled(state.active_can_go_back.not())
            .width(28.0)
            .height(28.0)
            .a11y_id("monel.nav.back"),
        button(label("Forward").icon(lucide::arrow_right().icon_size(15.0)))
            .borderless()
            .label_style(LabelDisplayMode::IconOnly)
            .action(|state: BrowserState| state.go_forward())
            .disabled(state.active_can_go_forward.not())
            .width(28.0)
            .height(28.0)
            .a11y_id("monel.nav.forward"),
        when(state.active_is_loading.clone(), || {
            button(label("Stop").icon(lucide::x().icon_size(15.0)))
                .borderless()
                .label_style(LabelDisplayMode::IconOnly)
                .action(|state: BrowserState| state.reload_or_stop())
                .width(28.0)
                .height(28.0)
                .a11y_id("monel.nav.stop")
        })
        .otherwise(|| {
            button(label("Reload").icon(lucide::rotate_cw().icon_size(15.0)))
                .borderless()
                .label_style(LabelDisplayMode::IconOnly)
                .action(|state: BrowserState| state.reload_or_stop())
                .width(28.0)
                .height(28.0)
                .a11y_id("monel.nav.reload")
        }),
        button(label("Home").icon(lucide::house().icon_size(15.0)))
            .borderless()
            .label_style(LabelDisplayMode::IconOnly)
            .action(|state: BrowserState| state.go_home())
            .width(28.0)
            .height(28.0)
            .a11y_id("monel.nav.home"),
    ))
    .spacing(4.0)
}

fn toolbar_omnibox(state: &BrowserState) -> impl View + use<> {
    let is_bookmarked = state.is_active_bookmarked();
    let star_tint = is_bookmarked.select(Color::from(Accent), Color::from(MutedForeground));

    hstack((
        when(state.active_is_secure.clone(), || {
            lucide::lock()
                .icon_size(14.0)
                .foreground(Accent)
                .a11y_label("Secure connection")
        })
        .otherwise(|| {
            lucide::globe()
                .icon_size(14.0)
                .foreground(MutedForeground)
                .a11y_label("Unencrypted or internal page")
        }),
        TextField::new("Address or Search", &state.omnibox_text)
            .prompt("Search or enter website name")
            .hide_label()
            .autocapitalization(waterui::component::text_field::Capitalization::None)
            .autocorrect(false)
            .submit_label(SubmitLabel::Go)
            .on_submit(|state: BrowserState| state.submit_omnibox())
            .max_width(f32::INFINITY)
            .a11y_id("monel.omnibox"),
        button(label("Bookmark").icon(lucide::star().icon_size(15.0)))
            .borderless()
            .label_style(LabelDisplayMode::IconOnly)
            .action(|state: BrowserState| state.toggle_bookmark_active())
            .foreground(star_tint)
            .width(24.0)
            .height(24.0)
            .a11y_id("monel.nav.bookmark"),
    ))
    .spacing(6.0)
    .padding_horizontal(10.0)
    .height(30.0)
    .background(SurfaceVariant)
    .border_with(ViewBorder::new(BorderColor, 1.0).corner_radius(8.0))
    .min_width(240.0)
    .max_width(f32::INFINITY)
}

fn toolbar_trailing_actions(state: &BrowserState) -> impl View + use<> {
    let active_downloads = state
        .downloads
        .len_signal()
        .map(|len| u32::try_from(len).unwrap_or(u32::MAX))
        .computed();

    hstack((
        button(label("Downloads").icon(lucide::download().icon_size(15.0)))
            .borderless()
            .label_style(LabelDisplayMode::IconOnly)
            .action(|state: BrowserState| state.show_downloads.set(true))
            .badge(active_downloads)
            .width(28.0)
            .height(28.0)
            .a11y_id("monel.nav.downloads"),
        Menu::new(
            label("Browser Menu").icon(lucide::menu().icon_size(15.0)),
            (
                "Bookmarks"
                    .action(|state: BrowserState| state.show_bookmarks.set(true))
                    .shortcut(Shortcut::new('b').command().shift()),
                "History"
                    .action(|state: BrowserState| state.show_history.set(true))
                    .shortcut(Shortcut::new('y').command()),
                "Downloads"
                    .action(|state: BrowserState| state.show_downloads.set(true))
                    .shortcut(Shortcut::new('j').command()),
                "Find in Page..."
                    .action(|state: BrowserState| state.open_find())
                    .shortcut(Shortcut::new('f').command()),
                Divider,
                "Settings..."
                    .action(|state: BrowserState| state.show_settings.set(true))
                    .shortcut(Shortcut::new(',').command()),
            ),
        )
        .label_style(LabelDisplayMode::IconOnly)
        .width(28.0)
        .height(28.0)
        .a11y_id("monel.nav.menu"),
    ))
    .spacing(4.0)
}

fn tab_strip(state: &BrowserState) -> impl View + use<> {
    let active_tab_id = state.active_tab_id.clone();

    hstack((
        scroll_horizontal(
            HStack::for_each(state.tabs.clone(), move |tab| {
                tab_chip(&tab, &active_tab_id)
            })
            .spacing(6.0),
        )
        .height(28.0)
        .max_width(f32::INFINITY),
        button(label("New Tab").icon(lucide::plus().icon_size(14.0)))
            .borderless()
            .label_style(LabelDisplayMode::IconOnly)
            .action(|state: BrowserState| {
                let _ = state.new_tab(None);
            })
            .width(26.0)
            .height(26.0)
            .a11y_id("monel.tabs.new"),
    ))
    .spacing(8.0)
    .padding_horizontal(10.0)
    .padding_vertical(4.0)
    .height(36.0)
    .max_width(f32::INFINITY)
    .background(Surface)
    .border_with(ViewBorder::new(BorderColor, 1.0).edges(EdgeSet::BOTTOM))
}

fn tab_chip(tab: &BrowserTab, active_tab_id: &Binding<u64>) -> impl View + use<> {
    let tab_id = tab.id;
    let is_active = active_tab_id.equal_to(tab_id);
    let title = tab.title().map(|raw| {
        let s = raw.as_str().trim();
        let mut chars = s.chars();
        let short: String = chars.by_ref().take(18).collect();
        if chars.next().is_some() {
            Str::from(format!("{short}..."))
        } else {
            Str::from(short)
        }
    });
    let letter = tab.favicon_letter();
    let is_loading = tab.is_loading();
    let is_crashed = tab.is_crashed();
    let is_pinned = tab.is_pinned.clone();

    let tab_background =
        is_active.select(Color::from(SelectionContainer), Color::from(SurfaceVariant));
    let tab_foreground =
        is_active.select(Color::from(SelectionForeground), Color::from(Foreground));

    let badge = zstack((
        Circle.fill(Accent).size(16.0, 16.0),
        text!("{letter}")
            .caption()
            .foreground(Color::srgb(255, 255, 255)),
    ))
    .size(16.0, 16.0)
    .visible(is_loading.not());

    hstack((
        lucide::pin()
            .icon_size(12.0)
            .foreground(Accent)
            .visible(is_pinned),
        badge,
        loading().size(14.0, 14.0).visible(is_loading),
        lucide::triangle_alert()
            .icon_size(12.0)
            .foreground(ErrorColor)
            .visible(is_crashed),
        text!("{title}")
            .caption()
            .foreground(tab_foreground)
            .max_width(140.0),
        button(label("Close Tab").icon(lucide::x().icon_size(11.0)))
            .borderless()
            .label_style(LabelDisplayMode::IconOnly)
            .action(move |state: BrowserState| state.close_tab(tab_id))
            .width(18.0)
            .height(18.0)
            .a11y_id("monel.tab.close"),
    ))
    .spacing(6.0)
    .padding_horizontal(8.0)
    .height(26.0)
    .background(tab_background)
    .border_with(ViewBorder::new(BorderColor, 1.0).corner_radius(7.0))
    .selected(is_active)
    .on_tap(move |state: BrowserState| state.switch_tab(tab_id))
    .context_menu((
        "Duplicate Tab".action(move |state: BrowserState| {
            let _ = state.duplicate_tab(tab_id);
        }),
        "Pin / Unpin Tab".action(move |state: BrowserState| {
            state.toggle_pin_tab(tab_id);
        }),
        Divider,
        "Close Tab".action(move |state: BrowserState| {
            state.close_tab(tab_id);
        }),
    ))
}

fn load_progress_strip(state: &BrowserState) -> impl View + use<> {
    progress(state.active_progress.clone())
        .label("Page load progress")
        .linear()
        .height(2.0)
        .max_width(f32::INFINITY)
        .visible(state.active_is_loading.clone())
}

fn find_bar(state: &BrowserState) -> impl View + use<> {
    let match_text = state
        .active_find_matches
        .map(|(active, total)| Str::from(format!("{active}/{total}")));

    hstack((
        lucide::search().icon_size(14.0).foreground(MutedForeground),
        TextField::new("Find in page", &state.find_query)
            .prompt("Find in page...")
            .hide_label()
            .submit_label(SubmitLabel::Search)
            .on_submit(|state: BrowserState| state.find_in_active(true))
            .on_change(&state.find_query, |_: Str, state: BrowserState| {
                state.find_in_active(true);
            })
            .min_width(180.0)
            .max_width(320.0)
            .a11y_id("monel.find.input"),
        text!("{match_text}")
            .caption()
            .monospaced(true)
            .foreground(MutedForeground)
            .a11y_id("monel.find.counter"),
        button(label("Previous Match").icon(lucide::chevron_up().icon_size(14.0)))
            .borderless()
            .label_style(LabelDisplayMode::IconOnly)
            .action(|state: BrowserState| state.find_in_active(false))
            .a11y_id("monel.find.prev"),
        button(label("Next Match").icon(lucide::chevron_down().icon_size(14.0)))
            .borderless()
            .label_style(LabelDisplayMode::IconOnly)
            .action(|state: BrowserState| state.find_in_active(true))
            .a11y_id("monel.find.next"),
        spacer(),
        button(label("Close Find").icon(lucide::x().icon_size(14.0)))
            .borderless()
            .label_style(LabelDisplayMode::IconOnly)
            .action(|state: BrowserState| state.close_find())
            .a11y_id("monel.find.close"),
    ))
    .spacing(8.0)
    .padding_horizontal(12.0)
    .padding_vertical(6.0)
    .background(Surface)
    .border_with(ViewBorder::new(BorderColor, 1.0).edges(EdgeSet::BOTTOM))
    .on_key_press(|press: KeyPress, state: BrowserState| {
        if *press.key() == Key::Named(NamedKey::Escape) {
            state.close_find();
            KeyHandling::Handled
        } else {
            KeyHandling::Ignored
        }
    })
}

fn web_workspace(state: &BrowserState) -> impl View + use<> {
    let active_tab_id = state.active_tab_id.clone();
    let pinned_bookmarks = SignalCollection::new(
        state
            .bookmarks
            .map(|items| items.into_iter().filter(|b| b.pinned).collect::<Vec<_>>())
            .computed(),
    );
    let omnibox = state.omnibox_text.clone();

    ZStack::for_each(state.tabs.clone(), move |tab| {
        let is_active = active_tab_id.equal_to(tab.id);
        let is_newtab = tab.url().map(|u| u.as_str() == NEWTAB_URL);
        let surface = tab.surface;
        let show_start = is_active.clone().and(&is_newtab);

        zstack((
            surface,
            start_page(&omnibox, pinned_bookmarks.clone())
                .visible(show_start.clone())
                .hittable(show_start),
        ))
        .visible(is_active.clone())
        .hittable(is_active)
    })
    .max_width(f32::INFINITY)
    .max_height(f32::INFINITY)
}

fn start_page(
    omnibox_text: &Binding<Str>,
    pinned_bookmarks: SignalCollection<Computed<Vec<BookmarkEntry>>>,
) -> impl View + use<> {
    vstack((
        spacer(),
        vstack((
            lucide::compass()
                .icon_size(40.0)
                .foreground(Accent)
                .a11y_hidden(true),
            text("Monel").title().foreground(Foreground),
            text("Memory-safe multi-process browser")
                .subheadline()
                .foreground(MutedForeground),
            hstack((
                lucide::search().icon_size(16.0).foreground(MutedForeground),
                TextField::new("Search or enter URL", omnibox_text)
                    .prompt("Search the web or enter URL...")
                    .hide_label()
                    .submit_label(SubmitLabel::Go)
                    .on_submit(|state: BrowserState| state.submit_omnibox())
                    .max_width(f32::INFINITY)
                    .a11y_id("monel.newtab.search"),
                button("Go")
                    .bordered_prominent()
                    .action(|state: BrowserState| state.submit_omnibox()),
            ))
            .spacing(8.0)
            .padding_horizontal(14.0)
            .padding_vertical(8.0)
            .background(Surface)
            .border_with(ViewBorder::new(BorderColor, 1.0).corner_radius(12.0))
            .max_width(560.0),
            text("Pinned Bookmarks")
                .caption()
                .foreground(MutedForeground)
                .padding_on(EdgeSet::TOP, 12.0),
            scroll_horizontal(
                HStack::for_each(pinned_bookmarks, |bookmark| {
                    let target_url = bookmark.url;
                    let title = bookmark.title;
                    button(label(title).icon(lucide::bookmark().icon_size(14.0)))
                        .bordered()
                        .action(move |state: BrowserState| {
                            state.navigate_active(&target_url);
                        })
                })
                .spacing(10.0),
            )
            .height(40.0)
            .max_width(600.0),
        ))
        .spacing(12.0)
        .padding_with(24.0),
        spacer(),
    ))
    .max_width(f32::INFINITY)
    .max_height(f32::INFINITY)
    .background(Background)
    .a11y_id("monel.newtab.page")
}

fn bookmarks_sheet(state: &BrowserState) -> Sheet<impl View + use<>> {
    let filter = state.bookmark_filter.clone();
    let filtered = SignalCollection::new(state.bookmarks.zip(&filter).map(|(all, query)| {
        let q = query.as_str().trim().to_ascii_lowercase();
        if q.is_empty() {
            all
        } else {
            all.into_iter()
                .filter(|b| {
                    b.title.to_ascii_lowercase().contains(&q)
                        || b.url.to_ascii_lowercase().contains(&q)
                })
                .collect()
        }
    }));

    Sheet::new(&state.show_bookmarks, move || {
        vstack((
            hstack((
                text("Bookmarks").title().foreground(Foreground),
                spacer(),
                button("Done").action(|dismiss: Dismiss| dismiss.dismiss()),
            )),
            TextField::new("Filter bookmarks", &filter)
                .prompt("Search bookmarks...")
                .hide_label()
                .a11y_id("monel.bookmarks.filter"),
            List::for_each(filtered.clone(), |entry: BookmarkEntry| {
                let id = entry.id;
                let url = entry.url.clone();
                let open_url = entry.url;
                hstack((
                    vstack((
                        text(entry.title).headline().foreground(Foreground),
                        text(url).caption().foreground(MutedForeground),
                    ))
                    .leading(),
                    spacer(),
                    button("Open").borderless().action(
                        move |state: BrowserState, dismiss: Dismiss| {
                            state.navigate_active(&open_url);
                            dismiss.dismiss();
                        },
                    ),
                    button(label("Remove").icon(lucide::trash_2().icon_size(14.0)))
                        .borderless()
                        .label_style(LabelDisplayMode::IconOnly)
                        .action(move |state: BrowserState| {
                            state.remove_bookmark(id);
                        }),
                ))
                .spacing(8.0)
            })
            .max_height(f32::INFINITY),
        ))
        .spacing(12.0)
        .padding()
    })
    .detents([SheetDetent::Medium, SheetDetent::Large])
}

fn history_sheet(state: &BrowserState) -> Sheet<impl View + use<>> {
    let filter = state.history_filter.clone();
    let filtered = SignalCollection::new(state.history.zip(&filter).map(|(all, query)| {
        let q = query.as_str().trim().to_ascii_lowercase();
        if q.is_empty() {
            all
        } else {
            all.into_iter()
                .filter(|h| {
                    h.title.to_ascii_lowercase().contains(&q)
                        || h.url.to_ascii_lowercase().contains(&q)
                })
                .collect()
        }
    }));

    Sheet::new(&state.show_history, move || {
        vstack((
            hstack((
                text("History").title().foreground(Foreground),
                spacer(),
                button("Clear History")
                    .role(ButtonRole::Destructive)
                    .action(|state: BrowserState| state.clear_history()),
                button("Done").action(|dismiss: Dismiss| dismiss.dismiss()),
            ))
            .spacing(8.0),
            TextField::new("Filter history", &filter)
                .prompt("Search history...")
                .hide_label()
                .a11y_id("monel.history.filter"),
            List::for_each(filtered.clone(), |entry: HistoryEntry| {
                let url = entry.url.clone();
                let open_url = entry.url;
                hstack((
                    vstack((
                        text(entry.title).headline().foreground(Foreground),
                        text(url).caption().foreground(MutedForeground),
                    ))
                    .leading(),
                    spacer(),
                    button("Open").borderless().action(
                        move |state: BrowserState, dismiss: Dismiss| {
                            state.navigate_active(&open_url);
                            dismiss.dismiss();
                        },
                    ),
                ))
                .spacing(8.0)
            })
            .max_height(f32::INFINITY),
        ))
        .spacing(12.0)
        .padding()
    })
    .detents([SheetDetent::Medium, SheetDetent::Large])
}

fn downloads_sheet(state: &BrowserState) -> Sheet<impl View + use<>> {
    let downloads = state.downloads.clone();

    Sheet::new(&state.show_downloads, move || {
        vstack((
            hstack((
                text("Downloads").title().foreground(Foreground),
                spacer(),
                button("Clear Completed")
                    .borderless()
                    .action(|state: BrowserState| state.clear_completed_downloads()),
                button("Done").action(|dismiss: Dismiss| dismiss.dismiss()),
            ))
            .spacing(8.0),
            List::for_each(downloads.clone(), |entry: DownloadEntry| {
                let frac = entry.progress_fraction();
                let size_text = entry.formatted_size();
                let status_label = match &entry.status {
                    DownloadStatus::InProgress => "Downloading".to_owned(),
                    DownloadStatus::Completed => "Completed".to_owned(),
                    DownloadStatus::Failed(reason) => format!("Failed: {reason}"),
                };
                let reveal_path = entry.local_path.clone();
                let open_url = entry.url;

                vstack((
                    hstack((
                        vstack((
                            text(entry.file_name).headline().foreground(Foreground),
                            text(format!("{size_text} - {status_label}"))
                                .caption()
                                .foreground(MutedForeground),
                        ))
                        .leading(),
                        spacer(),
                        button(label("Reveal").icon(lucide::folder_open().icon_size(14.0)))
                            .borderless()
                            .action(move |state: BrowserState| {
                                let target = if reveal_path.starts_with("file://") {
                                    reveal_path.clone()
                                } else {
                                    open_url.clone()
                                };
                                state.navigate_active(&target);
                            }),
                    )),
                    progress(frac).label("Download progress").linear(),
                ))
                .spacing(6.0)
                .padding_vertical(4.0)
            })
            .max_height(f32::INFINITY),
        ))
        .spacing(12.0)
        .padding()
    })
    .detents([SheetDetent::Medium, SheetDetent::Large])
}

fn settings_sheet(state: &BrowserState) -> Sheet<impl View + use<>> {
    let homepage = state.homepage.clone();
    let search_engine = state.search_engine.clone();
    let custom_search = state.custom_search_template.clone();
    let sandbox_mode = state.sandbox_mode.clone();
    let default_zoom = state.default_zoom.clone();
    let dark_mode = state.dark_mode.clone();

    let zoom_pct = default_zoom.map(|z| Str::from(format!("{:.0}%", z * 100.0)));
    let is_custom_search = search_engine.map(|e| e == SearchEngine::Custom);

    Sheet::new(&state.show_settings, move || {
        vstack((
            hstack((
                text("Settings").title().foreground(Foreground),
                spacer(),
                button("Done").action(|state: BrowserState, dismiss: Dismiss| {
                    state.persist();
                    dismiss.dismiss();
                }),
            )),
            scroll(
                vstack((
                    text("General").headline().foreground(Foreground),
                    TextField::new("Homepage", &homepage)
                        .prompt("https://www.google.com/")
                        .on_submit(|state: BrowserState| state.persist()),
                    Picker::new(
                        "Default Search Engine",
                        vec![
                            text("Google").tag(SearchEngine::Google),
                            text("DuckDuckGo").tag(SearchEngine::DuckDuckGo),
                            text("Kagi").tag(SearchEngine::Kagi),
                            text("Custom").tag(SearchEngine::Custom),
                        ],
                        &search_engine,
                    ),
                    TextField::new("Custom Search Template", &custom_search)
                        .prompt("https://example.com/search?q={query}")
                        .visible(is_custom_search.clone()),
                    Divider,
                    text("Security & Isolation")
                        .headline()
                        .foreground(Foreground),
                    Picker::new(
                        "Sandbox Mode",
                        vec![
                            text("Per-Tab Isolated Engine").tag(SandboxMode::PerTab),
                            text("Shared Sandboxed Engine").tag(SandboxMode::SharedEngine),
                        ],
                        &sandbox_mode,
                    ),
                    Divider,
                    text("Appearance & Zoom").headline().foreground(Foreground),
                    toggle("Dark Mode", &dark_mode),
                    hstack((
                        slider("Default Zoom", &default_zoom).range(0.5..=3.0),
                        text!("{zoom_pct}").monospaced(true),
                        button("Apply").action(|state: BrowserState| {
                            let z = state.default_zoom.snapshot();
                            state.apply_zoom_from_settings(z);
                        }),
                    ))
                    .spacing(8.0),
                    Divider,
                    button("Clear Browsing Data")
                        .role(ButtonRole::Destructive)
                        .bordered()
                        .action(|state: BrowserState| state.clear_browsing_data()),
                ))
                .leading()
                .spacing(12.0),
            )
            .max_height(f32::INFINITY),
        ))
        .spacing(12.0)
        .padding()
    })
    .detents([SheetDetent::Medium, SheetDetent::Large])
}
