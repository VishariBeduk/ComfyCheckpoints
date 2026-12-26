//! Folder + model file tree (adapted from ComfyPrompt).
//!
//! Nodes are stored in a flat arena and children are read lazily from disk the
//! first time a node is expanded. Folders come first, then `.safetensors` files, which
//! are leaves. `flatten` produces the visible rows for the Slint list.
//!
//! The root is `/` on Unix. On Windows it is a virtual "This PC" node (empty
//! path) whose children are the existing drives and the network servers that
//! were opened; a server node holds its shares.

use crate::network;
use std::cmp::Ordering;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Order of the model files inside a folder (folders always sort by name).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SortMode {
    Name,
    /// Newest first.
    Date,
}

pub struct Node {
    pub path: PathBuf,
    pub name: String,
    pub depth: usize,
    pub parent: Option<usize>,
    pub expanded: bool,
    /// `None` = not read from disk yet.
    pub children: Option<Vec<usize>>,
    pub hidden: bool,
    pub is_file: bool,
    pub modified: Option<SystemTime>,
}

impl Node {
    /// Unknown children (not loaded yet) count as expandable; files never are.
    pub fn expandable(&self) -> bool {
        !self.is_file && self.children.as_ref().is_none_or(|c| !c.is_empty())
    }
}

pub struct FlatRow {
    pub node: usize,
    pub name: String,
    pub depth: usize,
    pub expanded: bool,
    pub expandable: bool,
    pub hidden: bool,
    pub is_file: bool,
}

pub struct FolderTree {
    pub nodes: Vec<Node>,
    sort: SortMode,
    /// Opened network shares or servers, kept when the tree is rebuilt.
    network: Vec<PathBuf>,
}

pub const ROOT: usize = 0;

/// File types the app lists; what is inside is decided by content.
pub const EXTENSIONS: [&str; 6] = ["safetensors", "gguf", "ckpt", "pt", "pth", "bin"];

impl FolderTree {
    /// Tree rooted at the filesystem root of this platform.
    pub fn system() -> Self {
        if cfg!(windows) {
            Self::with_root(PathBuf::new(), "This PC".into())
        } else {
            Self::new(Path::new("/"))
        }
    }

    pub fn new(root: &Path) -> Self {
        Self::with_root(root.to_path_buf(), root.display().to_string())
    }

    fn with_root(path: PathBuf, name: String) -> Self {
        FolderTree {
            nodes: vec![Node {
                path,
                name,
                depth: 0,
                parent: None,
                expanded: false,
                children: None,
                hidden: false,
                is_file: false,
                modified: None,
            }],
            sort: SortMode::Name,
            network: Vec::new(),
        }
    }

    /// A fresh tree with the sort order and network places of this one.
    pub fn rebuilt(&self) -> Self {
        let mut t = Self::system().with_sort(self.sort);
        t.network = self.network.clone();
        t
    }

    pub fn with_sort(mut self, mode: SortMode) -> Self {
        self.set_sort(mode);
        self
    }

    /// Change the file order; already loaded children are re-sorted in place,
    /// so node indices (selection, expansion) stay valid.
    pub fn set_sort(&mut self, mode: SortMode) {
        self.sort = mode;
        for idx in 0..self.nodes.len() {
            if let Some(mut ids) = self.nodes[idx].children.take() {
                self.sort_ids(&mut ids);
                self.nodes[idx].children = Some(ids);
            }
        }
    }

    /// Folders first (by name), then files by the current sort mode.
    fn sort_ids(&self, ids: &mut [usize]) {
        let n = &self.nodes;
        ids.sort_by(|&a, &b| {
            let (a, b) = (&n[a], &n[b]);
            let net = |x: &Node| x.name.starts_with("\\\\");
            a.is_file.cmp(&b.is_file).then(net(a).cmp(&net(b))).then_with(|| match (a.is_file, self.sort) {
                (true, SortMode::Date) => b.modified.cmp(&a.modified).then_with(|| compare_names(&a.name, &b.name)),
                _ => compare_names(&a.name, &b.name),
            })
        });
    }

    pub fn load_children(&mut self, idx: usize) {
        if self.nodes[idx].children.is_some() {
            return;
        }
        let depth = self.nodes[idx].depth + 1;
        let entries = if self.nodes[idx].is_file {
            Vec::new()
        } else if self.nodes[idx].path.as_os_str().is_empty() {
            let mut v = list_drives();
            v.extend(self.servers());
            v
        } else if network::is_server(&self.nodes[idx].path) {
            self.shares(&self.nodes[idx].path)
        } else {
            read_children(&self.nodes[idx].path)
        };
        let mut ids = Vec::new();
        for e in entries {
            ids.push(self.nodes.len());
            self.nodes.push(Node {
                hidden: e.name.starts_with('.'),
                path: e.path,
                name: e.name,
                depth,
                parent: Some(idx),
                expanded: false,
                children: None,
                is_file: e.is_file,
                modified: e.modified,
            });
        }
        self.sort_ids(&mut ids);
        self.nodes[idx].children = Some(ids);
    }

    fn servers(&self) -> Vec<Entry> {
        let mut out: Vec<Entry> = Vec::new();
        for (server, _) in self.network.iter().filter_map(|p| network::split(p)) {
            let path = network::server_path(&server);
            if !out.iter().any(|e| same_path(&e.path, &path)) {
                out.push(Entry { name: path.display().to_string(), path, is_file: false, modified: None });
            }
        }
        out
    }

    /// Shares the server lists, plus opened ones it doesn't list (hidden
    /// shares, or servers that refuse to give a list).
    fn shares(&self, server: &Path) -> Vec<Entry> {
        let Some((server, _)) = network::split(server) else { return Vec::new() };
        let mut names = network::shares(&server).unwrap_or_default();
        for p in &self.network {
            if let Some((s, Some(share))) = network::split(p) {
                if s.eq_ignore_ascii_case(&server) && !names.iter().any(|n| n.to_lowercase() == share.to_lowercase()) {
                    names.push(share);
                }
            }
        }
        names
            .into_iter()
            .map(|n| Entry { path: network::share_path(&server, &n), name: n, is_file: false, modified: None })
            .collect()
    }

    pub fn expand(&mut self, idx: usize) {
        if self.nodes[idx].is_file {
            return;
        }
        self.load_children(idx);
        self.nodes[idx].expanded = true;
    }

    pub fn collapse(&mut self, idx: usize) {
        self.nodes[idx].expanded = false;
    }

    fn child_matching(&mut self, idx: usize, path: &Path) -> Option<usize> {
        self.load_children(idx);
        self.nodes[idx]
            .children
            .as_ref()?
            .iter()
            .copied()
            .find(|&c| same_path(&self.nodes[c].path, path))
    }

    #[cfg(test)]
    pub fn child_named(&mut self, idx: usize, name: &OsStr) -> Option<usize> {
        self.load_children(idx);
        self.nodes[idx]
            .children
            .as_ref()?
            .iter()
            .copied()
            .find(|&c| self.nodes[c].path.file_name() == Some(name))
    }

    /// Expand every folder along `target` and return the deepest existing node.
    /// When `target` is a model file, its file node is returned.
    pub fn expand_to(&mut self, target: &Path) -> usize {
        let mut cur = ROOT;
        let net = network::split(target);
        if let Some((server, share)) = &net {
            let place = share.as_ref().map_or_else(|| network::server_path(server), |s| network::share_path(server, s));
            if !self.network.iter().any(|p| same_path(p, &place)) {
                self.network.push(place);
                self.nodes[ROOT].children = None; // list again, now with this server
            }
        }
        self.expand(cur);
        let mut chain: Vec<PathBuf> = target.ancestors().map(Path::to_path_buf).collect();
        if let Some((server, _)) = &net {
            // The share is the topmost ancestor; the server node sits above it.
            let server = network::server_path(server);
            chain.retain(|p| !same_path(p, &server));
            chain.push(server);
        }
        // A virtual root (empty path) is above everything; otherwise skip the
        // parts above the root path.
        let mut below_root = self.nodes[ROOT].path.as_os_str().is_empty();
        for part in chain.into_iter().rev() {
            if !below_root {
                below_root = same_path(&self.nodes[ROOT].path, &part);
                continue;
            }
            match self.child_matching(cur, &part) {
                Some(child) => {
                    cur = child;
                    self.expand(cur);
                }
                None => break,
            }
        }
        cur
    }

    pub fn is_ancestor(&self, ancestor: usize, mut node: usize) -> bool {
        while let Some(p) = self.nodes[node].parent {
            if p == ancestor {
                return true;
            }
            node = p;
        }
        false
    }

    pub fn flatten(&self) -> Vec<FlatRow> {
        let mut out = Vec::new();
        self.flatten_into(ROOT, &mut out);
        out
    }

    fn flatten_into(&self, idx: usize, out: &mut Vec<FlatRow>) {
        let n = &self.nodes[idx];
        out.push(FlatRow {
            node: idx,
            name: n.name.clone(),
            depth: n.depth,
            expanded: n.expanded,
            expandable: n.expandable(),
            hidden: n.hidden,
            is_file: n.is_file,
        });
        if n.expanded {
            if let Some(children) = &n.children {
                for &c in children {
                    self.flatten_into(c, out);
                }
            }
        }
    }
}

fn same_path(a: &Path, b: &Path) -> bool {
    if cfg!(windows) {
        let norm = |p: &Path| p.to_string_lossy().trim_end_matches(['\\', '/']).to_lowercase();
        norm(a) == norm(b)
    } else {
        a == b
    }
}

struct Entry {
    name: String,
    path: PathBuf,
    is_file: bool,
    modified: Option<SystemTime>,
}

pub fn is_model(path: &Path) -> bool {
    path.extension().and_then(OsStr::to_str).is_some_and(|e| EXTENSIONS.iter().any(|x| e.eq_ignore_ascii_case(x)))
}

/// Existing drive roots `A:\` … `Z:\` (Windows); empty elsewhere.
fn list_drives() -> Vec<Entry> {
    if !cfg!(windows) {
        return Vec::new();
    }
    (b'A'..=b'Z')
        .map(|l| format!("{}:\\", l as char))
        .filter(|d| std::fs::metadata(d).is_ok())
        .map(|d| Entry { name: d.trim_end_matches('\\').to_string(), path: PathBuf::from(d), is_file: false, modified: None })
        .collect()
}

/// Sub-directories, then model files of `path` (sorted later by `sort_ids`).
/// Unreadable directories yield no children.
fn read_children(path: &Path) -> Vec<Entry> {
    let Ok(rd) = std::fs::read_dir(path) else {
        return Vec::new();
    };
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        let is_dir = match e.file_type() {
            Ok(ft) if ft.is_dir() => true,
            Ok(ft) if ft.is_symlink() => p.is_dir(),
            _ => false,
        };
        let name = e.file_name().to_string_lossy().into_owned();
        if is_dir {
            dirs.push(Entry { name, path: p, is_file: false, modified: None });
        } else if is_model(&p) {
            // On Windows this comes with the folder listing: no extra network trip.
            let link = e.file_type().is_ok_and(|t| t.is_symlink());
            let Ok(md) = (if link { std::fs::metadata(&p) } else { e.metadata() }) else { continue };
            if md.is_file() {
                files.push(Entry { name, path: p, is_file: true, modified: md.modified().ok() });
            }
        }
    }
    dirs.extend(files);
    dirs
}

pub fn compare_names(a: &str, b: &str) -> Ordering {
    let ha = a.starts_with('.');
    let hb = b.starts_with('.');
    ha.cmp(&hb)
        .then_with(|| a.to_lowercase().cmp(&b.to_lowercase()))
        .then_with(|| a.cmp(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_tree(tag: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!("comfy-tree-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        for d in ["a/x/deep", "a/y", "B", ".hidden", "c"] {
            std::fs::create_dir_all(base.join(d)).unwrap();
        }
        std::fs::write(base.join("file.txt"), "hi").unwrap();
        std::fs::write(base.join("z.safetensors"), "").unwrap();
        std::fs::write(base.join("Img.CKPT"), "").unwrap();
        std::fs::write(base.join("a/x/pic.safetensors"), "").unwrap();
        base
    }

    #[test]
    fn expand_to_and_flatten() {
        let base = temp_tree("flatten");
        let mut t = FolderTree::new(&base);
        let sel = t.expand_to(&base.join("a").join("x"));
        assert_eq!(t.nodes[sel].path, base.join("a").join("x"));
        let names: Vec<_> = t.flatten().iter().map(|r| (r.name.clone(), r.depth, r.is_file)).collect();
        let expected: Vec<(String, usize, bool)> = vec![
            (base.display().to_string(), 0, false),
            ("a".into(), 1, false),
            ("x".into(), 2, false),
            ("deep".into(), 3, false),
            ("pic.safetensors".into(), 3, true),
            ("y".into(), 2, false),
            ("B".into(), 1, false),
            ("c".into(), 1, false),
            (".hidden".into(), 1, false),
            ("Img.CKPT".into(), 1, true),
            ("z.safetensors".into(), 1, true),
        ];
        assert_eq!(names, expected);
        let deep = t.child_named(sel, OsStr::new("deep")).unwrap();
        assert!(t.nodes[deep].expandable());
        t.expand(deep);
        assert!(!t.nodes[deep].expandable());
        assert!(t.is_ancestor(ROOT, deep));
        assert!(!t.is_ancestor(deep, sel));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn sort_files_by_date() {
        let base = temp_tree("date");
        let t0 = SystemTime::now();
        let set = |name: &str, secs: u64| {
            let f = std::fs::File::options().write(true).open(base.join(name)).unwrap();
            f.set_modified(t0 - std::time::Duration::from_secs(secs)).unwrap();
        };
        set("z.safetensors", 10); // newest
        set("Img.CKPT", 1000);
        let mut t = FolderTree::new(&base);
        t.expand(ROOT);
        let files = |t: &FolderTree| -> Vec<String> {
            t.flatten().into_iter().filter(|r| r.is_file && r.depth == 1).map(|r| r.name).collect()
        };
        assert_eq!(files(&t), ["Img.CKPT", "z.safetensors"]);
        let a = t.child_named(ROOT, OsStr::new("a")).unwrap();
        t.set_sort(SortMode::Date);
        assert_eq!(files(&t), ["z.safetensors", "Img.CKPT"]);
        // Folders keep their name order and node indices stay valid.
        assert_eq!(t.flatten()[1].name, "a");
        assert_eq!(t.child_named(ROOT, OsStr::new("a")), Some(a));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn expand_to_file_selects_it() {
        let base = temp_tree("file");
        let mut t = FolderTree::new(&base);
        let sel = t.expand_to(&base.join("a").join("x").join("pic.safetensors"));
        assert!(t.nodes[sel].is_file);
        assert!(!t.nodes[sel].expandable());
        assert_eq!(t.nodes[sel].name, "pic.safetensors");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn expand_to_missing_path_stops_at_deepest_existing() {
        let base = temp_tree("missing");
        let mut t = FolderTree::new(&base);
        let sel = t.expand_to(&base.join("a").join("nope").join("more"));
        assert_eq!(t.nodes[sel].path, base.join("a"));
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Uses this PC's own administrative share; skipped where it isn't available.
    #[cfg(windows)]
    #[test]
    fn network_path_without_drive_letter() {
        let base = temp_tree("unc");
        let local = std::path::absolute(&base).unwrap().display().to_string();
        let unc = PathBuf::from(format!(r"\\localhost\{}$\{}", &local[..1], &local[3..]));
        if unc.exists() {
            let mut t = FolderTree::system();
            let sel = t.expand_to(&unc.join("a").join("x").join("pic.safetensors"));
            assert!(t.nodes[sel].is_file);
            // The place stays in the tree after a refresh.
            let mut t = t.rebuilt();
            t.expand(ROOT);
            assert!(t.flatten().iter().any(|r| r.name == r"\\localhost"));
        } else {
            eprintln!("skipped: no access to {}", unc.display());
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn system_root_reaches_temp_dir() {
        let base = temp_tree("system");
        let base = std::path::absolute(&base).unwrap();
        let mut t = FolderTree::system();
        let sel = t.expand_to(&base.join("c"));
        assert!(same_path(&t.nodes[sel].path, &base.join("c")));
        let _ = std::fs::remove_dir_all(&base);
    }
}
