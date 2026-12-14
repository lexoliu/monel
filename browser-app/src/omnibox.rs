//! Omnibox URL/search normalization and display helpers.

use serde::{Deserialize, Serialize};
use url::{Host, Url, form_urlencoded};

/// Default new-tab page URL.
pub const NEWTAB_URL: &str = "monel://newtab";
/// Default homepage URL.
pub const DEFAULT_HOMEPAGE_URL: &str = "https://www.google.com/";
/// Default Google search query template.
pub const GOOGLE_SEARCH_TEMPLATE: &str = "https://www.google.com/search?q={query}";
/// `DuckDuckGo` search query template.
pub const DUCKDUCKGO_SEARCH_TEMPLATE: &str = "https://duckduckgo.com/?q={query}";
/// Kagi search query template.
pub const KAGI_SEARCH_TEMPLATE: &str = "https://kagi.com/search?q={query}";

/// Configurable default search engine used by the omnibox.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum SearchEngine {
    /// Google Search (`https://www.google.com/search?q={query}`).
    #[default]
    Google,
    /// `DuckDuckGo` (`https://duckduckgo.com/?q={query}`).
    DuckDuckGo,
    /// Kagi (`https://kagi.com/search?q={query}`).
    Kagi,
    /// User-supplied custom template containing `{query}`.
    Custom,
}

impl SearchEngine {
    /// Display name shown in Settings.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Google => "Google",
            Self::DuckDuckGo => "DuckDuckGo",
            Self::Kagi => "Kagi",
            Self::Custom => "Custom",
        }
    }

    /// Resolves the active URL template (containing `{query}`).
    #[must_use]
    pub fn template(self, custom_template: &str) -> &str {
        match self {
            Self::Google => GOOGLE_SEARCH_TEMPLATE,
            Self::DuckDuckGo => DUCKDUCKGO_SEARCH_TEMPLATE,
            Self::Kagi => KAGI_SEARCH_TEMPLATE,
            Self::Custom => {
                let trimmed = custom_template.trim();
                if trimmed.is_empty() {
                    GOOGLE_SEARCH_TEMPLATE
                } else {
                    trimmed
                }
            }
        }
    }
}

/// Normalizes omnibox text into a navigable URL, falling back to a search URL
/// for search queries.
///
/// Rules:
/// - Empty or whitespace-only input returns `monel://newtab`.
/// - Explicit schemes (`https://`, `http://`, `file://`, `about:`, `monel://`,
///   `data:`) are validated and kept when valid.
/// - `localhost` (with optional port/path), IPv4 (`127.0.0.1:8080`), or
///   bracketed IPv6 (`[::1]:8080`) without a scheme resolve to `http://...`.
/// - Plausible bare domains (e.g. `github.com`, `docs.rs/waterui`,
///   `example.org:8443/path`) resolve to `https://...`.
/// - All other inputs (multi-word queries, bare search terms) encode as a
///   search query using `engine` and `custom_template`.
#[must_use]
pub fn normalize_omnibox_input(raw: &str, engine: SearchEngine, custom_template: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return NEWTAB_URL.to_owned();
    }

    if has_explicit_scheme(trimmed)
        && let Ok(parsed) = Url::parse(trimmed)
        && is_supported_scheme(&parsed)
    {
        return parsed.as_str().to_owned();
    }

    if !trimmed.chars().any(char::is_whitespace) {
        if is_local_host_candidate(trimmed) {
            let candidate = format!("http://{trimmed}");
            if let Ok(parsed) = Url::parse(&candidate)
                && parsed.has_host()
            {
                return parsed.as_str().to_owned();
            }
        }

        if is_bare_domain_candidate(trimmed) {
            let candidate = format!("https://{trimmed}");
            if let Ok(parsed) = Url::parse(&candidate)
                && parsed.has_host()
            {
                return parsed.as_str().to_owned();
            }
        }
    }

    build_search_url(trimmed, engine, custom_template)
}

fn has_explicit_scheme(input: &str) -> bool {
    if input.starts_with("about:") || input.starts_with("data:") {
        return true;
    }
    let Some((scheme, _rest)) = input.split_once("://") else {
        return false;
    };
    !scheme.is_empty()
        && scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn is_supported_scheme(url: &Url) -> bool {
    match url.scheme() {
        "http" | "https" => url.has_host(),
        "monel" | "about" | "file" | "data" => true,
        _ => false,
    }
}

fn extract_authority_without_path(input: &str) -> &str {
    input.split(['/', '?', '#']).next().unwrap_or(input)
}

fn is_local_host_candidate(input: &str) -> bool {
    let authority = extract_authority_without_path(input);
    if authority.starts_with('[') {
        return Url::parse(&format!("http://{input}"))
            .is_ok_and(|u| matches!(u.host(), Some(Host::Ipv6(_))));
    }
    let host_only = authority.split_once(':').map_or(authority, |(host, port)| {
        if port.parse::<u16>().is_ok() {
            host
        } else {
            ""
        }
    });
    if host_only.eq_ignore_ascii_case("localhost") {
        return true;
    }
    Url::parse(&format!("http://{authority}"))
        .is_ok_and(|u| matches!(u.host(), Some(Host::Ipv4(_))))
}

fn is_bare_domain_candidate(input: &str) -> bool {
    let authority = extract_authority_without_path(input);
    let host = authority.split_once(':').map_or(authority, |(host, port)| {
        if port.parse::<u16>().is_ok() {
            host
        } else {
            ""
        }
    });
    if host.is_empty() || host.starts_with('.') || host.ends_with('.') || !host.contains('.') {
        return false;
    }
    let labels: Vec<&str> = host.split('.').collect();
    if labels.iter().any(|label| {
        label.is_empty()
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    }) {
        return false;
    }
    let Some(tld) = labels.last() else {
        return false;
    };
    tld.len() >= 2 && tld.bytes().any(|b| b.is_ascii_alphabetic())
}

fn build_search_url(query: &str, engine: SearchEngine, custom_template: &str) -> String {
    let encoded: String = form_urlencoded::byte_serialize(query.as_bytes()).collect();
    let template = engine.template(custom_template);
    if template.contains("{query}") {
        template.replace("{query}", &encoded)
    } else {
        format!("{template}{encoded}")
    }
}

/// Derives a single uppercase letter badge for a tab from its URL host or title.
#[must_use]
pub fn favicon_letter_for(url: &str, title: &str) -> String {
    if url == NEWTAB_URL {
        return "M".to_owned();
    }
    if let Ok(parsed) = Url::parse(url)
        && let Some(host) = parsed.host_str()
    {
        let stripped = host.strip_prefix("www.").unwrap_or(host);
        if let Some(ch) = stripped.chars().find(char::is_ascii_alphanumeric) {
            return ch.to_ascii_uppercase().to_string();
        }
    }
    title
        .chars()
        .find(char::is_ascii_alphanumeric)
        .map_or_else(|| "W".to_owned(), |c| c.to_ascii_uppercase().to_string())
}
