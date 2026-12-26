//! File readers. Each one returns the tensor names, types and shapes plus the
//! metadata; none of them reads the weights. The container is recognised by
//! content, not by extension.

mod gguf;
pub mod pickle;
mod safetensors;
mod torch;

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub dtype: String,
    /// PyTorch order (GGUF dimensions are reversed to match).
    pub shape: Vec<u64>,
}

impl Tensor {
    pub fn elements(&self) -> u64 {
        self.shape.iter().fold(1u64, |a, &b| a.saturating_mul(b))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    Safetensors,
    Gguf,
    TorchZip,
    TorchLegacy,
    Unknown,
}

impl Container {
    pub fn label(self) -> &'static str {
        match self {
            Container::Safetensors => "safetensors",
            Container::Gguf => "GGUF",
            Container::TorchZip => "PyTorch (zip)",
            Container::TorchLegacy => "PyTorch (old)",
            Container::Unknown => "",
        }
    }
}

#[derive(Debug)]
pub struct Contents {
    pub container: Container,
    pub tensors: Vec<Tensor>,
    pub metadata: Vec<(String, String)>,
    /// Python classes/functions a PyTorch file refers to (never called).
    pub globals: Vec<String>,
    pub warnings: Vec<String>,
}

impl Contents {
    fn new(container: Container) -> Self {
        Contents { container, tensors: Vec::new(), metadata: Vec::new(), globals: Vec::new(), warnings: Vec::new() }
    }
}

#[derive(Debug)]
pub enum ReadError {
    /// Some other kind of file that happens to use one of our extensions.
    NotModel(String),
    /// Should be a model, but it is damaged or can't be read.
    Damaged(String),
}

impl From<std::io::Error> for ReadError {
    fn from(e: std::io::Error) -> Self {
        ReadError::Damaged(match e.kind() {
            std::io::ErrorKind::UnexpectedEof => "The file is cut off".into(),
            _ => e.to_string(),
        })
    }
}

pub type Result<T> = std::result::Result<T, ReadError>;

pub fn damaged<T>(msg: impl Into<String>) -> Result<T> {
    Err(ReadError::Damaged(msg.into()))
}

pub fn read(path: &Path) -> Result<Contents> {
    let mut f = File::open(path)?;
    let size = f.metadata()?.len();
    let mut head = Vec::new();
    (&mut f).take(64).read_to_end(&mut head)?;
    f.seek(SeekFrom::Start(0))?;

    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let model_only_ext = ext == "safetensors" || ext == "gguf";

    if head.is_empty() {
        return damaged("The file is empty");
    }
    let text = String::from_utf8_lossy(&head).trim_start().to_lowercase();
    if text.starts_with("version https://git-lfs") {
        return damaged("This is only a Git LFS pointer; the real file was not downloaded");
    }
    if text.starts_with("<!doctype") || text.starts_with("<html") {
        return damaged("This is a web page, not a model; the download probably failed");
    }

    let mut c = if head.starts_with(b"GGUF") {
        gguf::read(f, size)?
    } else if head.starts_with(b"PK\x03\x04") {
        torch::read_zip(f)?
    } else if head.len() >= 9 && head[8] == b'{' {
        safetensors::read(f, size)?
    } else if head[0] == 0x80 && !model_only_ext {
        torch::read_legacy(f)?
    } else if model_only_ext {
        return damaged(format!("This is not a valid {ext} file"));
    } else {
        return Err(ReadError::NotModel("Not a PyTorch, safetensors or GGUF file".into()));
    };

    let mismatch = match c.container {
        Container::Safetensors => ext != "safetensors",
        Container::Gguf => ext != "gguf",
        _ => model_only_ext,
    };
    if mismatch {
        c.warnings.push(format!("The extension is .{ext}, but the content is {}", c.container.label()));
    }
    Ok(c)
}

pub fn human_size(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.2} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.1} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.1} KB", b / 1e3)
    } else {
        format!("{bytes} B")
    }
}

/// Warning text when the header promises more data than the file holds.
fn cut_off(expected: u64, size: u64) -> Option<String> {
    (expected > size).then(|| format!("The file is cut off: {} are missing", human_size(expected - size)))
}
