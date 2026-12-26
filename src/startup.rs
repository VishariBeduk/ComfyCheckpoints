//! Start path: the first command-line argument, else clipboard text, else a
//! native folder dialog.

use crate::network;
use std::path::PathBuf;

/// Turn clipboard text into a path candidate: first non-empty line, trimmed,
/// surrounding quotes removed (Windows "Copy as path"), leading `~` expanded.
pub fn clean_path_text(text: &str) -> Option<PathBuf> {
    let line = text.lines().map(str::trim).find(|l| !l.is_empty())?;
    let mut s = line;
    for q in ['"', '\''] {
        if s.len() >= 2 && s.starts_with(q) && s.ends_with(q) {
            s = s[1..s.len() - 1].trim();
        }
    }
    if s.is_empty() {
        return None;
    }
    if let Some(rest) = s.strip_prefix('~') {
        if rest.is_empty() || rest.starts_with(['/', '\\']) {
            if let Some(home) = home_dir() {
                return Some(PathBuf::from(format!("{}{rest}", home.display())));
            }
        }
    }
    if let Some(rest) = s.strip_prefix("smb://") {
        return Some(PathBuf::from(format!("//{}", percent_decode(rest)).replace('/', std::path::MAIN_SEPARATOR_STR)));
    }
    // `file://` URIs (e.g. copied from a Linux file manager).
    if let Some(rest) = s.strip_prefix("file://") {
        let decoded = percent_decode(rest);
        // file://server/share -> \\server\share
        if cfg!(windows) && !decoded.starts_with('/') {
            return Some(PathBuf::from(format!("\\\\{}", decoded.replace('/', "\\"))));
        }
        // file:///C:/x -> C:/x
        let b = decoded.as_bytes();
        if b.len() >= 3 && b[0] == b'/' && b[2] == b':' && b[1].is_ascii_alphabetic() {
            return Some(PathBuf::from(&decoded[1..]));
        }
        return Some(PathBuf::from(decoded));
    }
    Some(PathBuf::from(s))
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from)
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = std::str::from_utf8(&b[i + 1..i + 3]).ok();
            if let Some(v) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn existing(p: PathBuf) -> Option<PathBuf> {
    // Not `canonicalize`: it turns network paths into the `\\?\UNC\` form.
    let p = std::path::absolute(&p).unwrap_or(p);
    if network::is_server(&p) {
        let (server, _) = network::split(&p)?;
        return network::shares(&server).is_ok().then_some(p);
    }
    p.exists().then_some(p)
}

/// An existing folder or file path taken from the clipboard text.
pub fn clipboard_path() -> Option<PathBuf> {
    let text = arboard::Clipboard::new().ok()?.get_text().ok()?;
    existing(clean_path_text(&text)?)
}

/// Command-line argument → clipboard → folder dialog. `None` = dialog cancelled.
pub fn resolve_start() -> Option<PathBuf> {
    if let Some(p) = std::env::args_os().nth(1).map(PathBuf::from).and_then(existing) {
        return Some(p);
    }
    if let Some(p) = clipboard_path() {
        return Some(p);
    }
    pick_folder()
}

/// Folder dialog; Windows reopens it at the folder used last.
pub fn pick_folder() -> Option<PathBuf> {
    rfd::FileDialog::new().set_title("Select a folder with model files (local or network)").pick_folder().and_then(existing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_clipboard_text() {
        assert_eq!(clean_path_text("  \"C:\\Images\\a b.png\"\r\n"), Some(PathBuf::from("C:\\Images\\a b.png")));
        assert_eq!(clean_path_text("\n\n/home/u/pics\nsecond line"), Some(PathBuf::from("/home/u/pics")));
        assert_eq!(clean_path_text("'/tmp/x'"), Some(PathBuf::from("/tmp/x")));
        assert_eq!(clean_path_text("file:///home/u/my%20pics"), Some(PathBuf::from("/home/u/my pics")));
        if cfg!(windows) {
            for s in ["smb://nas/my%20models/sd", "file://nas/my%20models/sd", r"\\nas\my models\sd"] {
                assert_eq!(clean_path_text(s), Some(PathBuf::from(r"\\nas\my models\sd")));
            }
        }
        assert_eq!(clean_path_text("   \n  "), None);
        assert_eq!(clean_path_text("\"\""), None);
        let home = home_dir().unwrap();
        assert_eq!(clean_path_text("~/x"), Some(PathBuf::from(format!("{}/x", home.display()))));
    }
}
