//! Recursive folder scan on a background thread. A newer scan (or `cancel`)
//! stops the running one. Results are remembered until a file changes.

use crate::classify::{inspect, Info, Kind};
use crate::tree::is_model;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// One line of the list: an `Info` without metadata and tensors.
#[derive(Clone, Debug)]
pub struct Row {
    pub path: PathBuf,
    pub name: String,
    pub size: u64,
    pub kind: Kind,
    pub detail: String,
    pub base: String,
    pub format: &'static str,
    pub precision: String,
    pub warning: bool,
}

impl From<&Info> for Row {
    fn from(i: &Info) -> Self {
        Row {
            name: i.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            path: i.path.clone(),
            size: i.size,
            kind: i.kind,
            detail: i.detail.clone(),
            base: i.base.clone(),
            format: i.container.label(),
            precision: i.precision.clone(),
            warning: !i.warnings.is_empty(),
        }
    }
}

pub struct Update {
    pub rows: Vec<Row>,
    pub done: bool,
    /// The folder itself could not be read.
    pub error: Option<String>,
    /// Sub-folders that could not be read.
    pub skipped: usize,
}

/// Files checked at the same time. Opening a file over a network is mostly
/// waiting, so several at once are much faster.
const WORKERS: usize = 6;

type Cache = Arc<Mutex<HashMap<PathBuf, (u64, Option<SystemTime>, Row)>>>;

#[derive(Default)]
pub struct Scanner {
    generation: Arc<AtomicU64>,
    cache: Cache,
}

impl Scanner {
    pub fn cancel(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
    }

    /// Scan `root`; `send` runs on the scan thread, with a check that tells
    /// whether this scan is still the current one.
    pub fn start(&self, root: PathBuf, send: impl Fn(Update, Box<dyn Fn() -> bool + Send>) + Send + 'static) {
        let my = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let (generation, cache) = (self.generation.clone(), self.cache.clone());
        std::thread::spawn(move || {
            let current = {
                let g = generation.clone();
                move || g.load(Ordering::SeqCst) == my
            };
            // Skips folders passed quickly with the arrow keys.
            std::thread::sleep(Duration::from_millis(150));
            let emit = |rows, done, error, skipped| {
                let g = generation.clone();
                send(Update { rows, done, error, skipped }, Box::new(move || g.load(Ordering::SeqCst) == my));
            };
            let (path_tx, path_rx) = mpsc::sync_channel::<PathBuf>(256);
            let (row_tx, row_rx) = mpsc::channel::<Row>();
            let path_rx = Mutex::new(path_rx);
            std::thread::scope(|s| {
                let (current, path_rx, cache, root) = (&current, &path_rx, &cache, &root);
                let walker = s.spawn(move || {
                    walk(root, current, &mut |p| {
                        let _ = path_tx.send(p.to_path_buf());
                    })
                });
                for _ in 0..WORKERS {
                    let row_tx = row_tx.clone();
                    s.spawn(move || loop {
                        let next = path_rx.lock().unwrap().recv();
                        let Ok(p) = next else { break };
                        // After a cancel, only empty the queue so the walker can stop.
                        if current() {
                            let _ = row_tx.send(cached(cache, &p));
                        }
                    });
                }
                drop(row_tx);
                let mut batch = Vec::new();
                let mut last = Instant::now();
                loop {
                    match row_rx.recv_timeout(Duration::from_millis(200)) {
                        Ok(r) => batch.push(r),
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                    if !batch.is_empty() && last.elapsed() > Duration::from_millis(200) {
                        emit(std::mem::take(&mut batch), false, None, 0);
                        last = Instant::now();
                    }
                }
                let (error, skipped) = match walker.join() {
                    Ok(Ok(n)) => (None, n),
                    Ok(Err(e)) => (Some(e.to_string()), 0),
                    Err(_) => (Some("The scan stopped unexpectedly".into()), 0),
                };
                if current() {
                    emit(batch, true, error, skipped);
                }
            });
        });
    }
}

fn cached(cache: &Cache, path: &Path) -> Row {
    let md = std::fs::metadata(path).ok();
    let key = (md.as_ref().map_or(0, |m| m.len()), md.and_then(|m| m.modified().ok()));
    if let Some((size, time, row)) = cache.lock().unwrap().get(path) {
        if (*size, *time) == key {
            return row.clone();
        }
    }
    let row = Row::from(&inspect(path));
    cache.lock().unwrap().insert(path.to_path_buf(), (key.0, key.1, row.clone()));
    row
}

/// Calls `found` for every model file below `root`. Linked folders are
/// followed (model folders are often links), but each folder only once.
/// Returns the number of unreadable sub-folders, or an error if `root` itself
/// can't be read.
pub fn walk(root: &Path, go_on: &dyn Fn() -> bool, found: &mut dyn FnMut(&Path)) -> std::io::Result<usize> {
    let mut skipped = 0;
    let mut todo = vec![root.to_path_buf()];
    let mut seen = HashSet::new();
    while let Some(dir) = todo.pop() {
        if !go_on() {
            return Ok(skipped);
        }
        if !seen.insert(std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone())) {
            continue;
        }
        let rd = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(e) if dir == root => return Err(e),
            Err(_) => {
                skipped += 1;
                continue;
            }
        };
        let mut dirs = Vec::new();
        for e in rd.flatten() {
            if !go_on() {
                return Ok(skipped);
            }
            let p = e.path();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() || (ft.is_symlink() && p.is_dir()) {
                let name = e.file_name();
                if name != "$RECYCLE.BIN" && name != "System Volume Information" {
                    dirs.push(p);
                }
            } else if is_model(&p) {
                found(&p);
            }
        }
        dirs.sort();
        todo.extend(dirs.into_iter().rev());
    }
    Ok(skipped)
}
