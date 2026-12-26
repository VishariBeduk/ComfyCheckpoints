//! Network locations without a drive letter: `\\server\share\folder`.

use std::path::{Path, PathBuf};

/// `\\server` or `\\server\share\...` -> (server, share).
pub fn split(path: &Path) -> Option<(String, Option<String>)> {
    let s = path.to_str()?.strip_prefix("\\\\")?;
    if s.starts_with(['?', '.']) {
        return None; // \\?\ and \\.\ are local device paths
    }
    let mut parts = s.split('\\').filter(|p| !p.is_empty()).map(str::to_string);
    Some((parts.next()?, parts.next()))
}

/// A server alone; it holds shares, not files.
pub fn is_server(path: &Path) -> bool {
    matches!(split(path), Some((_, None)))
}

pub fn server_path(server: &str) -> PathBuf {
    PathBuf::from(format!("\\\\{server}"))
}

pub fn share_path(server: &str, share: &str) -> PathBuf {
    PathBuf::from(format!("\\\\{server}\\{share}\\"))
}

/// Visible folder shares of a server, or the Windows error code.
#[cfg(windows)]
pub fn shares(server: &str) -> Result<Vec<String>, u32> {
    use std::ffi::c_void;

    #[repr(C)]
    struct ShareInfo1 {
        name: *const u16,
        kind: u32,
        remark: *const u16,
    }
    #[link(name = "netapi32")]
    extern "system" {
        fn NetShareEnum(
            server: *const u16,
            level: u32,
            buffer: *mut *mut c_void,
            max_len: u32,
            read: *mut u32,
            total: *mut u32,
            resume: *mut u32,
        ) -> u32;
        fn NetApiBufferFree(buffer: *mut c_void) -> u32;
    }

    let wide: Vec<u16> = format!("\\\\{server}").encode_utf16().chain([0]).collect();
    let mut buffer: *mut c_void = std::ptr::null_mut();
    let (mut read, mut total, mut resume) = (0u32, 0u32, 0u32);
    // SAFETY: all pointers are valid for the call; u32::MAX asks for the whole list.
    let status = unsafe { NetShareEnum(wide.as_ptr(), 1, &mut buffer, u32::MAX, &mut read, &mut total, &mut resume) };
    let mut out = Vec::new();
    if !buffer.is_null() {
        if status == 0 {
            // SAFETY: on success the buffer holds `read` entries with
            // zero-terminated names, valid until it is freed below.
            for i in unsafe { std::slice::from_raw_parts(buffer as *const ShareInfo1, read as usize) } {
                // Low byte 0 = disk; the top bit marks administrative shares.
                if i.kind & 0x8000_00ff == 0 && !i.name.is_null() {
                    let len = (0..).take_while(|&n| unsafe { *i.name.add(n) } != 0).count();
                    out.push(String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(i.name, len) }));
                }
            }
        }
        // SAFETY: allocated by NetShareEnum and not used after this.
        unsafe { NetApiBufferFree(buffer) };
    }
    if status == 0 { Ok(out) } else { Err(status) }
}

#[cfg(not(windows))]
pub fn shares(_server: &str) -> Result<Vec<String>, u32> {
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_network_paths() {
        let s = |p: &str| split(Path::new(p));
        assert_eq!(s(r"\\nas"), Some(("nas".into(), None)));
        assert_eq!(s(r"\\nas\models\sd\x"), Some(("nas".into(), Some("models".into()))));
        assert_eq!(s(r"C:\x"), None);
        assert_eq!(s(r"\\?\C:\x"), None);
        assert!(is_server(Path::new(r"\\nas\")) && !is_server(Path::new(r"\\nas\models")));
    }
}
