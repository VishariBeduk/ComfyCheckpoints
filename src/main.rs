//! ComfyCheckpoints: shows what model files are (checkpoint, LoRA, VAE,
//! embedding, ...) by reading their headers.
//!
//! Layout: folder tree (left), list of all model files below the selected
//! folder (upper right), details of the selected file (lower right).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

slint::include_modules!();

mod base;
mod classify;
mod formats;
mod network;
mod report;
mod scan;
mod startup;
#[cfg(test)]
mod tests;
mod tree;

use classify::{Info, Kind};
use report::Format;
use scan::{Row, Scanner, Update};
use slint::{Color, ComponentHandle, SharedString, VecModel};
use std::cell::RefCell;
use std::cmp::Ordering as Cmp;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tree::FolderTree;

struct State {
    tree: FolderTree,
    /// Visible tree row -> node index.
    tree_rows: Vec<usize>,
    selected_node: usize,
    scanner: Scanner,
    scan_root: Option<PathBuf>,
    scanning: bool,
    scan_error: Option<String>,
    skipped: usize,
    rows: Vec<Row>,
    /// Visible list line -> index in `rows`.
    visible: Vec<usize>,
    model: Rc<VecModel<FileItem>>,
    sort_column: i32,
    sort_descending: bool,
    /// Selected file and its details (`None` while loading).
    current: Option<(PathBuf, Option<Info>)>,
    detail_generation: Arc<AtomicU64>,
    format: Format,
    toast_timer: slint::Timer,
}

type Shared = Rc<RefCell<State>>;

thread_local! {
    /// UI-thread access for background results (`Rc` can't cross threads).
    static STATE: RefCell<Option<Shared>> = const { RefCell::new(None) };
}

fn with_state(f: impl FnOnce(&mut State)) {
    let state = STATE.with(|s| s.borrow().clone());
    if let Some(s) = state {
        f(&mut s.borrow_mut());
    }
}

// ------------------------------------------------------------- tree

fn refresh_tree_model(app: &AppWindow, st: &mut State) {
    let flat = st.tree.flatten();
    st.tree_rows = flat.iter().map(|r| r.node).collect();
    let items: Vec<TreeItem> = flat
        .into_iter()
        .map(|r| TreeItem {
            name: r.name.into(),
            depth: r.depth as i32,
            expanded: r.expanded,
            expandable: r.expandable,
            hidden: r.hidden,
            is_file: r.is_file,
        })
        .collect();
    app.set_tree_items(slint::ModelRc::new(VecModel::from(items)));
    app.set_selected_tree(selected_row(st));
}

fn selected_row(st: &State) -> i32 {
    st.tree_rows.iter().position(|&n| n == st.selected_node).map_or(-1, |p| p as i32)
}

fn select_node(app: &AppWindow, st: &mut State, node: usize) {
    st.selected_node = node;
    let n = &st.tree.nodes[node];
    let (path, is_file) = (n.path.clone(), n.is_file);
    app.set_selected_path(path.display().to_string().into());
    app.set_selected_tree(selected_row(st));
    app.invoke_scroll_tree_to(selected_row(st));
    let folder = if is_file { path.parent().map(Path::to_path_buf).unwrap_or_default() } else { path.clone() };
    if st.scan_root.as_ref() != Some(&folder) {
        start_scan(app, st, folder);
    }
    if is_file {
        show_file(app, st, path);
    }
}

fn toggle_node(app: &AppWindow, st: &mut State, node: usize) {
    if st.tree.nodes[node].is_file {
        return;
    }
    if st.tree.nodes[node].expanded {
        st.tree.collapse(node);
        // Like a native tree: a selection hidden inside the collapsed branch moves up.
        if st.tree.is_ancestor(node, st.selected_node) {
            refresh_tree_model(app, st);
            select_node(app, st, node);
            return;
        }
    } else {
        st.tree.expand(node);
    }
    refresh_tree_model(app, st);
}

/// Rebuild the tree from the filesystem root and expand it to `target`.
fn rebuild_tree(app: &AppWindow, st: &mut State, target: &Path) {
    st.tree = st.tree.rebuilt();
    st.scan_root = None;
    let node = st.tree.expand_to(target);
    refresh_tree_model(app, st);
    select_node(app, st, node);
}

// ------------------------------------------------------------- list

fn start_scan(app: &AppWindow, st: &mut State, folder: PathBuf) {
    st.scanner.cancel();
    st.rows.clear();
    st.current = None;
    st.detail_generation.fetch_add(1, Ordering::SeqCst);
    app.set_busy(false);
    render_details(app, st);
    st.scan_root = Some(folder.clone());
    st.scan_error = None;
    st.skipped = 0;
    // "This PC" and network servers: scanning everything should be a choice.
    st.scanning = !is_container(&folder);
    if st.scanning {
        let weak = app.as_weak();
        st.scanner.start(folder, move |update: Update, current| {
            let _ = weak.upgrade_in_event_loop(move |app| {
                if current() {
                    with_state(|st| apply_scan(&app, st, update));
                }
            });
        });
    }
    refresh_list(app, st);
    app.invoke_scroll_list_to(0);
}

/// Holds drives or shares rather than files.
fn is_container(p: &Path) -> bool {
    p.as_os_str().is_empty() || network::is_server(p)
}

fn apply_scan(app: &AppWindow, st: &mut State, u: Update) {
    let changed = !u.rows.is_empty();
    st.rows.extend(u.rows);
    if u.done {
        st.scanning = false;
        st.scan_error = u.error;
        st.skipped = u.skipped;
    }
    if changed {
        refresh_list(app, st);
    } else {
        refresh_status(app, st);
    }
    if u.done {
        // Show the file picked in the tree, once the new rows have a size.
        let weak = app.as_weak();
        slint::Timer::single_shot(Duration::from_millis(80), move || {
            if let Some(app) = weak.upgrade() {
                app.invoke_scroll_list_to(app.get_selected_file());
            }
        });
    }
}

fn compare(a: &Row, b: &Row, column: i32) -> Cmp {
    let text = |a: &str, b: &str| a.is_empty().cmp(&b.is_empty()).then_with(|| a.to_lowercase().cmp(&b.to_lowercase()));
    match column {
        1 => a.kind.cmp(&b.kind).then_with(|| text(&a.detail, &b.detail)),
        2 => text(&a.base, &b.base),
        3 => text(a.format, b.format),
        4 => text(&a.precision, &b.precision),
        5 => a.size.cmp(&b.size),
        _ => text(&a.name, &b.name),
    }
}

/// `kind` is the position in the type box: 0 = everything except files that
/// aren't models, then `Kind::ALL`.
fn matches(r: &Row, kind: i32, words: &[String]) -> bool {
    let kind_ok = match kind {
        0 => r.kind != Kind::NotModel,
        k => Kind::ALL.get(k as usize - 1) == Some(&r.kind),
    };
    kind_ok && {
        let all = format!("{} {} {} {} {} {}", r.name, r.kind.label(), r.detail, r.base, r.format, r.precision).to_lowercase();
        words.iter().all(|w| all.contains(w))
    }
}

fn kind_color(k: Kind) -> Color {
    let (r, g, b) = match k {
        Kind::Checkpoint => (0x5b, 0x8c, 0xff),
        Kind::DiffusionModel => (0x5f, 0xd4, 0xe0),
        Kind::Lora => (0xe8, 0xb6, 0x5c),
        Kind::Vae => (0x5f, 0xd3, 0x8d),
        Kind::Embedding => (0xc7, 0x92, 0xea),
        Kind::TextEncoder => (0xf0, 0x8f, 0xb4),
        Kind::ControlNet | Kind::IpAdapter => (0xe0, 0x8a, 0x5a),
        Kind::Damaged => (0xff, 0x6b, 0x6b),
        Kind::Unknown | Kind::NotModel => (0x8d, 0x93, 0xa1),
        _ => (0xa9, 0xb8, 0xd0),
    };
    Color::from_rgb_u8(r, g, b)
}

fn refresh_list(app: &AppWindow, st: &mut State) {
    let words: Vec<String> = app.get_filter_text().to_lowercase().split_whitespace().map(str::to_string).collect();
    let kind = app.get_filter_kind();
    let mut v: Vec<usize> = (0..st.rows.len()).filter(|&i| matches(&st.rows[i], kind, &words)).collect();
    v.sort_by(|&a, &b| {
        let (a, b) = (&st.rows[a], &st.rows[b]);
        let o = compare(a, b, st.sort_column);
        (if st.sort_descending { o.reverse() } else { o }).then_with(|| compare(a, b, 0)).then_with(|| a.path.cmp(&b.path))
    });
    st.visible = v;
    let items: Vec<FileItem> = st
        .visible
        .iter()
        .map(|&i| {
            let r = &st.rows[i];
            FileItem {
                name: r.name.as_str().into(),
                folder: folder_below(st.scan_root.as_deref(), &r.path).into(),
                kind: r.kind.label().into(),
                detail: r.detail.as_str().into(),
                color: kind_color(r.kind),
                base: r.base.as_str().into(),
                format: r.format.into(),
                precision: r.precision.as_str().into(),
                size: formats::human_size(r.size).into(),
                warning: r.warning,
            }
        })
        .collect();
    st.model.set_vec(items);
    refresh_status(app, st);
    app.set_selected_file(selected_file(st));
}

/// Sub-folder of a file relative to the scanned folder.
fn folder_below(root: Option<&Path>, path: &Path) -> String {
    let parent = path.parent().unwrap_or(path);
    root.and_then(|r| parent.strip_prefix(r).ok()).unwrap_or(parent).display().to_string()
}

fn refresh_status(app: &AppWindow, st: &State) {
    let other = st.rows.iter().filter(|r| r.kind == Kind::NotModel).count();
    let mut s = format!("{} files", st.visible.len());
    if st.visible.len() + other != st.rows.len() {
        s += &format!(" of {}", st.rows.len() - other);
    }
    if app.get_filter_kind() == 0 && other > 0 {
        s += &format!(", {other} non-model files hidden");
    }
    if st.skipped > 0 {
        s += &format!(", {} folders not readable", st.skipped);
    }
    if st.scanning {
        s += " · scanning…";
    }
    app.set_scanning(st.scanning);
    app.set_list_status(s.into());
    app.set_list_message(
        if !st.visible.is_empty() {
            String::new()
        } else if st.scanning {
            "Looking for model files…".into()
        } else if let Some(e) = &st.scan_error {
            format!("This folder can't be read: {e}")
        } else if st.scan_root.as_deref().is_some_and(is_container) {
            "Select a drive, share or folder".into()
        } else if st.rows.len() > other {
            "No files match the filter".into()
        } else {
            "No model files in this folder".into()
        }
        .into(),
    );
}

fn selected_file(st: &State) -> i32 {
    let Some((path, _)) = &st.current else { return -1 };
    st.visible.iter().position(|&i| &st.rows[i].path == path).map_or(-1, |p| p as i32)
}

// ------------------------------------------------------------- details

fn show_file(app: &AppWindow, st: &mut State, path: PathBuf) {
    let my = st.detail_generation.fetch_add(1, Ordering::SeqCst) + 1;
    let generation = st.detail_generation.clone();
    st.current = Some((path.clone(), None));
    app.set_busy(true);
    app.set_selected_file(selected_file(st));
    app.invoke_scroll_list_to(selected_file(st));
    let weak = app.as_weak();
    std::thread::spawn(move || {
        // Skips files passed quickly with the arrow keys.
        std::thread::sleep(Duration::from_millis(40));
        if generation.load(Ordering::SeqCst) != my {
            return;
        }
        let info = classify::inspect(&path);
        let _ = weak.upgrade_in_event_loop(move |app| {
            if generation.load(Ordering::SeqCst) == my {
                with_state(|st| {
                    st.current = Some((path, Some(info)));
                    app.set_busy(false);
                    render_details(&app, st);
                    app.invoke_scroll_output_top();
                });
            }
        });
    });
}

fn render_details(app: &AppWindow, st: &State) {
    match &st.current {
        Some((_, Some(info))) => {
            app.set_output_text(report::format(info, st.format, report::SCREEN).into());
            app.set_has_output(true);
        }
        Some((_, None)) => {} // loading: keep the previous text
        None => {
            app.set_output_text(SharedString::new());
            app.set_has_output(false);
        }
    }
}

/// Write the report next to the model as `<file name>.md`, but never over a
/// file that this app didn't write.
fn save_markdown(info: &Info) -> String {
    let mut target = info.path.clone().into_os_string();
    target.push(".md");
    let target = PathBuf::from(target);
    if target.exists() && !std::fs::read(&target).is_ok_and(|b| b.starts_with(report::MARKER.as_bytes())) {
        return format!("Not saved: {} already exists", target.display());
    }
    match std::fs::write(&target, report::format(info, Format::Markdown, report::FULL)) {
        Ok(()) => format!("Saved {}", target.display()),
        Err(e) => format!("Could not write {}: {e}", target.display()),
    }
}

// ------------------------------------------------------------- helpers

fn show_toast(app: &AppWindow, st: &State, msg: impl Into<SharedString>) {
    app.set_toast(msg.into());
    let weak = app.as_weak();
    st.toast_timer.start(slint::TimerMode::SingleShot, Duration::from_millis(3500), move || {
        if let Some(app) = weak.upgrade() {
            app.set_toast(SharedString::new());
        }
    });
}

/// Slint needs a concrete family name for monospace text.
fn system_monospace_font() -> Option<String> {
    if cfg!(windows) {
        return Some("Consolas".into());
    }
    let out = std::process::Command::new("fc-match").args(["-f", "%{family[0]}", "monospace"]).output().ok()?;
    let name = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!name.is_empty()).then_some(name)
}

/// Show `path` in the platform file manager (files are selected on Windows).
fn open_file_manager(path: &Path, is_file: bool) -> anyhow::Result<()> {
    let mut cmd = if cfg!(windows) {
        let mut c = std::process::Command::new("explorer");
        if is_file {
            c.arg("/select,").arg(path);
        } else {
            c.arg(path);
        }
        c
    } else {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(if is_file { path.parent().unwrap_or(path) } else { path });
        c
    };
    cmd.spawn()?;
    Ok(())
}

fn path_menu(app: &AppWindow, st: &State, path: &Path, is_file: bool, action: i32) {
    if path.as_os_str().is_empty() {
        return; // virtual "This PC" root
    }
    if action == 0 {
        app.invoke_copy_to_clipboard(path.display().to_string().into());
        show_toast(app, st, "Path copied to clipboard");
    } else if let Err(e) = open_file_manager(path, is_file) {
        show_toast(app, st, e.to_string());
    }
}

/// Gets a path on another thread (an unreachable server can take long to
/// answer) and then shows it. `failed` is shown when there is none.
fn open_in_background(app: &AppWindow, get: fn() -> Option<PathBuf>, failed: &'static str) {
    let weak = app.as_weak();
    std::thread::spawn(move || {
        let path = get();
        let _ = weak.upgrade_in_event_loop(move |app| {
            with_state(|st| match path {
                Some(p) => {
                    app.set_toast(SharedString::new());
                    rebuild_tree(&app, st, &p);
                }
                None if !failed.is_empty() => show_toast(&app, st, failed),
                None => {}
            });
        });
    });
}

/// `--dump <file> [human|json|markdown]` prints one report,
/// `--dump <folder>` one tab-separated line per file.
fn dump(args: &[String]) -> anyhow::Result<()> {
    let path = PathBuf::from(args.first().ok_or_else(|| anyhow::anyhow!("usage: --dump <file or folder> [human|json|markdown]"))?);
    if !path.exists() {
        anyhow::bail!("{} does not exist", path.display());
    }
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    if path.is_dir() {
        writeln!(out, "type\tdetail\tbase model\tformat\tprecision\tsize\twarnings\tfile")?;
        let mut result = Ok(());
        let skipped = scan::walk(&path, &|| true, &mut |p| {
            let i = classify::inspect(p);
            if result.is_ok() {
                let (k, f, w) = (i.kind.label(), i.container.label(), i.warnings.join("; "));
                result = writeln!(out, "{k}\t{}\t{}\t{f}\t{}\t{}\t{w}\t{}", i.detail, i.base, i.precision, i.size, p.display());
            }
        })?;
        result?;
        if skipped > 0 {
            eprintln!("{skipped} folders could not be read");
        }
    } else {
        let fmt = match args.get(1) {
            Some(s) => Format::parse(s).ok_or_else(|| anyhow::anyhow!("unknown format {s}"))?,
            None => Format::Human,
        };
        writeln!(out, "{}", report::format(&classify::inspect(&path), fmt, report::FULL))?;
    }
    out.flush()?;
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    if args.first().map(String::as_str) == Some("--dump") {
        return dump(&args[1..]);
    }

    let Some(start) = startup::resolve_start() else {
        return Ok(()); // dialog cancelled
    };

    let app = AppWindow::new()?;
    if let Some(font) = system_monospace_font() {
        app.global::<Theme>().set_mono_font(font.into());
    }
    let kinds: Vec<SharedString> =
        std::iter::once("All model files").chain(Kind::ALL.iter().map(|k| k.label())).map(SharedString::from).collect();
    app.set_kinds(slint::ModelRc::new(VecModel::from(kinds)));
    let model = Rc::new(VecModel::<FileItem>::default());
    app.set_files(model.clone().into());

    let state: Shared = Rc::new(RefCell::new(State {
        tree: FolderTree::system(),
        tree_rows: Vec::new(),
        selected_node: tree::ROOT,
        scanner: Scanner::default(),
        scan_root: None,
        scanning: false,
        scan_error: None,
        skipped: 0,
        rows: Vec::new(),
        visible: Vec::new(),
        model,
        sort_column: 0,
        sort_descending: false,
        current: None,
        detail_generation: Arc::default(),
        format: Format::Human,
        toast_timer: slint::Timer::default(),
    }));
    STATE.with(|s| *s.borrow_mut() = Some(state.clone()));

    rebuild_tree(&app, &mut state.borrow_mut(), &start);

    /// Connects a callback to code that gets the window and the state.
    macro_rules! on {
        ($handler:ident, |$app:ident, $st:ident $(, $arg:ident)*| $body:block) => {{
            let (weak, state) = (app.as_weak(), state.clone());
            app.$handler(move |$($arg),*| {
                let $app = &weak.unwrap();
                let $st = &mut *state.borrow_mut();
                $body
            });
        }};
    }

    // --- tree ---
    on!(on_tree_select, |app, st, row| {
        if let Some(&node) = st.tree_rows.get(row as usize) {
            if node != st.selected_node || st.tree.nodes[node].is_file {
                select_node(app, st, node);
            }
        }
    });
    on!(on_tree_toggle, |app, st, row| {
        if let Some(&node) = st.tree_rows.get(row as usize) {
            toggle_node(app, st, node);
        }
    });
    on!(on_tree_left, |app, st| {
        let node = st.selected_node;
        let n = &st.tree.nodes[node];
        if n.expanded && n.expandable() {
            toggle_node(app, st, node);
        } else if let Some(parent) = n.parent {
            select_node(app, st, parent);
        }
    });
    on!(on_tree_right, |app, st| {
        let node = st.selected_node;
        if st.tree.nodes[node].is_file {
            return;
        }
        if !st.tree.nodes[node].expanded {
            toggle_node(app, st, node);
        } else if let Some(&first) = st.tree.nodes[node].children.as_ref().and_then(|c| c.first()) {
            select_node(app, st, first);
        }
    });
    on!(on_tree_menu, |app, st, row, action| {
        if let Some(&node) = st.tree_rows.get(row as usize) {
            let n = &st.tree.nodes[node];
            path_menu(app, st, &n.path, n.is_file, action);
        }
    });
    on!(on_tree_navigate, |app, st, delta| {
        if let Some(row) = moved(selected_row(st), delta, st.tree_rows.len()) {
            let node = st.tree_rows[row];
            if node != st.selected_node {
                select_node(app, st, node);
            }
        }
    });
    on!(on_tree_sort_changed, |app, st, i| {
        st.tree.set_sort(if i == 1 { tree::SortMode::Date } else { tree::SortMode::Name });
        refresh_tree_model(app, st);
        app.invoke_scroll_tree_to(selected_row(st));
    });
    on!(on_refresh, |app, st| {
        let target = st.tree.nodes[st.selected_node].path.clone();
        rebuild_tree(app, st, &target);
    });
    on!(on_paste_path, |app, st| {
        show_toast(app, st, "Opening…");
        open_in_background(app, startup::clipboard_path, "The clipboard holds no folder or file path that can be opened");
    });
    on!(on_open_folder, |app, _st| {
        open_in_background(app, startup::pick_folder, "");
    });

    // --- list ---
    on!(on_file_select, |app, st, row| {
        if let Some(&i) = st.visible.get(row as usize) {
            let path = st.rows[i].path.clone();
            show_file(app, st, path);
        }
    });
    on!(on_file_navigate, |app, st, delta| {
        if let Some(row) = moved(selected_file(st), delta, st.visible.len()) {
            let path = st.rows[st.visible[row]].path.clone();
            show_file(app, st, path);
        }
    });
    on!(on_file_menu, |app, st, row, action| {
        if let Some(&i) = st.visible.get(row as usize) {
            path_menu(app, st, &st.rows[i].path, true, action);
        }
    });
    on!(on_list_sort, |app, st, column| {
        st.sort_descending = st.sort_column == column && !st.sort_descending;
        st.sort_column = column;
        app.set_sort_column(column);
        app.set_sort_descending(st.sort_descending);
        refresh_list(app, st);
    });
    on!(on_filter_changed, |app, st| {
        refresh_list(app, st);
        app.invoke_scroll_list_to(0);
    });
    on!(on_stop_scan, |app, st| {
        st.scanner.cancel();
        st.scanning = false;
        refresh_status(app, st);
        show_toast(app, st, "Scan stopped; the list is incomplete (F5 scans again)");
    });

    // --- details ---
    on!(on_format_changed, |app, st, i| {
        st.format = Format::from_index(i);
        render_details(app, st);
        app.invoke_scroll_output_top();
    });
    on!(on_copy_output, |app, st| {
        if let Some((_, Some(info))) = &st.current {
            app.invoke_copy_to_clipboard(report::format(info, st.format, report::FULL).into());
            show_toast(app, st, "Copied");
        }
    });
    on!(on_save_markdown, |app, st| {
        if let Some((_, Some(info))) = &st.current {
            show_toast(app, st, save_markdown(info));
        }
    });
    {
        let weak = app.as_weak();
        app.on_toggle_fullscreen(move || {
            let app = weak.unwrap();
            let w = app.window();
            w.set_fullscreen(!w.is_fullscreen());
        });
    }

    // Scroll the auto-expanded selection into view once the list has a size.
    {
        let (weak, state) = (app.as_weak(), state.clone());
        slint::Timer::single_shot(Duration::from_millis(80), move || {
            if let Some(app) = weak.upgrade() {
                app.invoke_scroll_tree_to(selected_row(&state.borrow()));
            }
        });
    }

    app.run()?;
    state.borrow().scanner.cancel();
    Ok(())
}

/// Row after moving `delta` lines from `current` (-1 = nothing selected).
fn moved(current: i32, delta: i32, len: usize) -> Option<usize> {
    let last = len.checked_sub(1)? as i64;
    let from = if current < 0 && delta < 0 { len as i64 } else { current as i64 };
    Some((from + delta as i64).clamp(0, last) as usize)
}
