//! Reads the structure of a Python pickle WITHOUT running it: function calls
//! in the stream are only recorded, apart from the few PyTorch helpers that
//! describe a tensor, whose arguments are read as data.
//!
//! All values live in one arena and refer to each other by index, so hostile
//! nesting or cycles can't overflow the stack when values are dropped.

use super::{damaged, Contents, Result, Tensor};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Read};

type Id = u32;

const MAX_NODES: usize = 20_000_000;
const MAX_TENSORS: usize = 1_000_000;
const MAX_NAME: usize = 512;
const MAX_DEPTH: usize = 64;

#[derive(Debug)]
enum Node {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    /// Bytes and big integers; kept only for the PyTorch magic number.
    Bytes(Vec<u8>),
    /// Tuple, list or set.
    Seq(Vec<Id>),
    Dict(Vec<(Id, Id)>),
    Global(String),
    /// Result of a call we did not make.
    Obj { state: Option<Id>, items: Vec<(Id, Id)>, list: Vec<Id> },
    Persistent(Id),
    Tensor { dtype: String, shape: Vec<u64> },
}

pub struct Pickle {
    nodes: Vec<Node>,
    root: Id,
    globals: Vec<String>,
}

const TORCH_MAGIC: [u8; 10] = [0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19];

struct Machine<'a, R> {
    r: &'a mut R,
    nodes: Vec<Node>,
    stack: Vec<Id>,
    marks: Vec<usize>,
    memo: HashMap<u64, Id>,
    globals: Vec<String>,
    seen_globals: HashSet<String>,
}

fn bad<T>() -> Result<T> {
    damaged("The pickle data is damaged")
}

impl<R: BufRead> Machine<'_, R> {
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        Ok(b)
    }
    fn u8(&mut self) -> Result<u64> {
        Ok(self.arr::<1>()?[0] as u64)
    }
    fn u16(&mut self) -> Result<u64> {
        Ok(u16::from_le_bytes(self.arr()?) as u64)
    }
    fn u32(&mut self) -> Result<u64> {
        Ok(u32::from_le_bytes(self.arr()?) as u64)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn data(&mut self, n: u64) -> Result<Vec<u8>> {
        let mut b = Vec::new();
        self.r.by_ref().take(n).read_to_end(&mut b)?;
        if (b.len() as u64) < n {
            return damaged("The file is cut off");
        }
        Ok(b)
    }
    fn text(&mut self, n: u64) -> Result<Id> {
        let b = self.data(n)?;
        self.push(Node::Str(String::from_utf8_lossy(&b).into_owned()))
    }
    fn blob(&mut self, n: u64) -> Result<Id> {
        let mut b = self.data(n)?;
        b.truncate(32);
        self.push(Node::Bytes(b))
    }
    fn line(&mut self) -> Result<String> {
        let mut b = Vec::new();
        self.r.read_until(b'\n', &mut b)?;
        if b.pop() != Some(b'\n') {
            return damaged("The file is cut off");
        }
        Ok(String::from_utf8_lossy(&b).trim_end_matches('\r').to_string())
    }

    fn push(&mut self, n: Node) -> Result<Id> {
        if self.nodes.len() >= MAX_NODES {
            return damaged("The pickle data is too large");
        }
        let id = self.nodes.len() as Id;
        self.nodes.push(n);
        self.stack.push(id);
        Ok(id)
    }
    fn pop(&mut self) -> Result<Id> {
        // Values below a mark belong to an outer container.
        if self.stack.len() <= self.marks.last().copied().unwrap_or(0) {
            return bad();
        }
        self.stack.pop().map_or_else(bad, Ok)
    }
    fn top(&self) -> Result<Id> {
        self.stack.last().copied().map_or_else(bad, Ok)
    }
    fn pop_mark(&mut self) -> Result<Vec<Id>> {
        match self.marks.pop() {
            Some(m) if m <= self.stack.len() => Ok(self.stack.split_off(m)),
            _ => bad(),
        }
    }
    fn global(&mut self, name: String) -> Result<Id> {
        if self.seen_globals.insert(name.clone()) {
            self.globals.push(name.clone());
        }
        self.push(Node::Global(name))
    }
    fn get(&mut self, key: u64) -> Result<()> {
        match self.memo.get(&key) {
            Some(&id) => {
                self.stack.push(id);
                Ok(())
            }
            None => bad(),
        }
    }
    fn put(&mut self, key: u64) -> Result<()> {
        let id = self.top()?;
        self.memo.insert(key, id);
        Ok(())
    }
    fn extend(&mut self, target: Id, v: Vec<Id>) {
        match &mut self.nodes[target as usize] {
            Node::Seq(s) => s.extend(v),
            Node::Obj { list, .. } => list.extend(v),
            _ => {}
        }
    }
    fn set_items(&mut self, target: Id, v: Vec<Id>) {
        let pairs = v.chunks_exact(2).map(|p| (p[0], p[1]));
        match &mut self.nodes[target as usize] {
            Node::Dict(d) => d.extend(pairs),
            Node::Obj { items, .. } => items.extend(pairs),
            _ => {}
        }
    }

    fn seq(&self, id: Id) -> &[Id] {
        match &self.nodes[id as usize] {
            Node::Seq(s) => s,
            _ => &[],
        }
    }
    fn global_name(&self, id: Id) -> Option<&str> {
        match &self.nodes[id as usize] {
            Node::Global(g) => Some(g),
            _ => None,
        }
    }

    /// Record a call. Only tensor descriptions and dicts get a real value.
    fn call(&mut self, func: Id, args: Id, depth: usize) -> Result<Id> {
        let name = self.global_name(func).unwrap_or("").to_string();
        let a = self.seq(args);
        match name.as_str() {
            "torch._utils._rebuild_tensor_v2" | "torch._utils._rebuild_tensor" | "torch._utils._rebuild_tensor_v3" if a.len() >= 3 => {
                let dtype = a.get(6).and_then(|&d| self.global_name(d)).map(dtype_name);
                let dtype = dtype.unwrap_or_else(|| self.storage_dtype(a[0]));
                let shape = self.shape(a[2]);
                self.push(Node::Tensor { dtype, shape })
            }
            "torch._utils._rebuild_parameter" | "torch._utils._rebuild_parameter_with_state" if !a.is_empty() => {
                let id = a[0];
                self.stack.push(id);
                Ok(id)
            }
            "torch._tensor._rebuild_from_type_v2" if a.len() >= 3 && depth < 4 => {
                let (f, inner) = (a[0], a[2]);
                self.call(f, inner, depth + 1)
            }
            "collections.OrderedDict" => self.push(Node::Dict(Vec::new())),
            _ => self.push(Node::Obj { state: None, items: Vec::new(), list: Vec::new() }),
        }
    }
    fn shape(&self, id: Id) -> Vec<u64> {
        self.seq(id)
            .iter()
            .take(16)
            .map(|&d| match self.nodes[d as usize] {
                Node::Int(i) => i.max(0) as u64,
                _ => 0,
            })
            .collect()
    }
    /// Storage = persistent id ('storage', torch.FloatStorage, key, device, size).
    fn storage_dtype(&self, id: Id) -> String {
        let Node::Persistent(p) = self.nodes[id as usize] else { return "?".into() };
        self.seq(p).get(1).and_then(|&g| self.global_name(g)).map_or_else(|| "?".into(), dtype_name)
    }

    fn run(&mut self) -> Result<Id> {
        loop {
            let op = self.arr::<1>()?[0];
            match op {
                0x80 => {
                    self.u8()?;
                }
                0x95 => {
                    self.u64()?;
                }
                b'.' => return self.pop(),
                b'(' => self.marks.push(self.stack.len()),
                b'0' => {
                    // POP also removes a mark when it is on top.
                    if self.marks.last() == Some(&self.stack.len()) {
                        self.marks.pop();
                    } else {
                        self.pop()?;
                    }
                }
                b'1' => {
                    self.pop_mark()?;
                }
                b'2' => {
                    let t = self.top()?;
                    self.stack.push(t);
                }
                b'N' => {
                    self.push(Node::None)?;
                }
                0x88 | 0x89 => {
                    self.push(Node::Bool(op == 0x88))?;
                }
                b'I' => {
                    let l = self.line()?;
                    self.push(match l.as_str() {
                        "00" => Node::Bool(false),
                        "01" => Node::Bool(true),
                        s => Node::Int(s.trim().parse().unwrap_or(0)),
                    })?;
                }
                b'L' => {
                    let l = self.line()?;
                    self.push(Node::Int(l.trim_end_matches('L').parse().unwrap_or(0)))?;
                }
                b'J' => {
                    let v = i32::from_le_bytes(self.arr()?);
                    self.push(Node::Int(v as i64))?;
                }
                b'K' => {
                    let v = self.u8()?;
                    self.push(Node::Int(v as i64))?;
                }
                b'M' => {
                    let v = self.u16()?;
                    self.push(Node::Int(v as i64))?;
                }
                0x8a | 0x8b => {
                    let n = if op == 0x8a { self.u8()? } else { self.u32()? };
                    let mut b = self.data(n)?;
                    if b.len() <= 8 {
                        let fill = if b.last().is_some_and(|x| x & 0x80 != 0) { 0xff } else { 0 };
                        let mut v = [fill; 8];
                        v[..b.len()].copy_from_slice(&b);
                        self.push(Node::Int(i64::from_le_bytes(v)))?;
                    } else {
                        b.truncate(32);
                        self.push(Node::Bytes(b))?;
                    }
                }
                b'F' => {
                    let l = self.line()?;
                    self.push(Node::Float(l.trim().parse().unwrap_or(0.0)))?;
                }
                b'G' => {
                    let v = f64::from_be_bytes(self.arr()?);
                    self.push(Node::Float(v))?;
                }
                b'S' => {
                    let l = self.line()?;
                    self.push(Node::Str(l.trim_matches(['\'', '"']).to_string()))?;
                }
                b'V' => {
                    let l = self.line()?;
                    self.push(Node::Str(l))?;
                }
                b'T' | b'X' => {
                    let n = self.u32()?;
                    self.text(n)?;
                }
                b'U' | 0x8c => {
                    let n = self.u8()?;
                    self.text(n)?;
                }
                0x8d => {
                    let n = self.u64()?;
                    self.text(n)?;
                }
                b'B' => {
                    let n = self.u32()?;
                    self.blob(n)?;
                }
                b'C' => {
                    let n = self.u8()?;
                    self.blob(n)?;
                }
                0x8e | 0x96 => {
                    let n = self.u64()?;
                    self.blob(n)?;
                }
                b']' | b')' | 0x8f => {
                    self.push(Node::Seq(Vec::new()))?;
                }
                b'}' => {
                    self.push(Node::Dict(Vec::new()))?;
                }
                b't' | b'l' | 0x91 => {
                    let v = self.pop_mark()?;
                    self.push(Node::Seq(v))?;
                }
                0x85..=0x87 => {
                    let mut v = Vec::new();
                    for _ in 0..op - 0x84 {
                        v.push(self.pop()?);
                    }
                    v.reverse();
                    self.push(Node::Seq(v))?;
                }
                b'd' => {
                    let v = self.pop_mark()?;
                    let id = self.push(Node::Dict(Vec::new()))?;
                    self.set_items(id, v);
                }
                b'a' => {
                    let v = self.pop()?;
                    let t = self.top()?;
                    self.extend(t, vec![v]);
                }
                b'e' | 0x90 => {
                    let v = self.pop_mark()?;
                    let t = self.top()?;
                    self.extend(t, v);
                }
                b's' => {
                    let v = self.pop()?;
                    let k = self.pop()?;
                    let t = self.top()?;
                    self.set_items(t, vec![k, v]);
                }
                b'u' => {
                    let v = self.pop_mark()?;
                    let t = self.top()?;
                    self.set_items(t, v);
                }
                b'g' | b'p' => {
                    let Ok(k) = self.line()?.trim().parse() else { return bad() };
                    if op == b'g' { self.get(k)? } else { self.put(k)? }
                }
                b'h' => {
                    let k = self.u8()?;
                    self.get(k)?;
                }
                b'j' => {
                    let k = self.u32()?;
                    self.get(k)?;
                }
                b'q' => {
                    let k = self.u8()?;
                    self.put(k)?;
                }
                b'r' => {
                    let k = self.u32()?;
                    self.put(k)?;
                }
                0x94 => {
                    let k = self.memo.len() as u64;
                    self.put(k)?;
                }
                b'c' => {
                    let (m, n) = (self.line()?, self.line()?);
                    self.global(format!("{m}.{n}"))?;
                }
                0x93 => {
                    let n = self.pop()?;
                    let m = self.pop()?;
                    let (Node::Str(m), Node::Str(n)) = (&self.nodes[m as usize], &self.nodes[n as usize]) else {
                        return bad();
                    };
                    let name = format!("{m}.{n}");
                    self.global(name)?;
                }
                0x82..=0x84 => {
                    let code = match op {
                        0x82 => self.u8()?,
                        0x83 => self.u16()?,
                        _ => self.u32()?,
                    };
                    self.global(format!("copyreg.extension_{code}"))?;
                }
                b'P' => {
                    let l = self.line()?;
                    let s = self.push(Node::Str(l))?;
                    self.stack.pop();
                    self.push(Node::Persistent(s))?;
                }
                b'Q' => {
                    let p = self.pop()?;
                    self.push(Node::Persistent(p))?;
                }
                b'R' | 0x81 => {
                    let args = self.pop()?;
                    let f = self.pop()?;
                    self.call(f, args, 0)?;
                }
                0x92 => {
                    self.pop()?; // keyword arguments
                    let args = self.pop()?;
                    let f = self.pop()?;
                    self.call(f, args, 0)?;
                }
                b'i' => {
                    let (m, n) = (self.line()?, self.line()?);
                    self.pop_mark()?;
                    self.global(format!("{m}.{n}"))?;
                    self.stack.pop();
                    self.push(Node::Obj { state: None, items: Vec::new(), list: Vec::new() })?;
                }
                b'o' => {
                    self.pop_mark()?;
                    self.push(Node::Obj { state: None, items: Vec::new(), list: Vec::new() })?;
                }
                b'b' => {
                    let s = self.pop()?;
                    let t = self.top()?;
                    if let Node::Obj { state, .. } = &mut self.nodes[t as usize] {
                        *state = Some(s);
                    }
                }
                0x97 => {
                    self.push(Node::None)?;
                }
                0x98 => {}
                _ => return bad(),
            }
        }
    }
}

/// Read one pickle; the reader is left right after it.
pub fn load<R: BufRead>(r: &mut R) -> Result<Pickle> {
    let mut m = Machine {
        r,
        nodes: Vec::new(),
        stack: Vec::new(),
        marks: Vec::new(),
        memo: HashMap::new(),
        globals: Vec::new(),
        seen_globals: HashSet::new(),
    };
    let root = m.run()?;
    Ok(Pickle { nodes: m.nodes, root, globals: m.globals })
}

/// `torch.HalfStorage` / `torch.float16` -> `F16`
fn dtype_name(global: &str) -> String {
    let n = global.rsplit('.').next().unwrap_or(global);
    match n {
        "FloatStorage" | "float32" => "F32",
        "HalfStorage" | "float16" => "F16",
        "BFloat16Storage" | "bfloat16" => "BF16",
        "DoubleStorage" | "float64" => "F64",
        "LongStorage" | "int64" => "I64",
        "IntStorage" | "int32" => "I32",
        "ShortStorage" | "int16" => "I16",
        "CharStorage" | "int8" => "I8",
        "ByteStorage" | "uint8" => "U8",
        "BoolStorage" | "bool" => "BOOL",
        "float8_e4m3fn" => "F8_E4M3",
        "float8_e5m2" => "F8_E5M2",
        other => other,
    }
    .to_string()
}

/// Dictionaries that only wrap the real weights.
const WRAPPERS: [&str; 8] = ["state_dict", "model_state_dict", "params_ema", "params", "params-ema", "model", "module", "ema"];
/// Training leftovers, not part of the model.
const SKIPPED: [&str; 6] = ["optimizer", "optimizer_states", "optimizer_state_dict", "lr_schedulers", "loops", "callbacks"];
/// Internals of a saved `torch.nn.Module`.
const MODULE_PARTS: [&str; 3] = ["_modules", "_parameters", "_buffers"];

impl Pickle {
    pub fn is_torch_magic(&self) -> bool {
        matches!(&self.nodes[self.root as usize], Node::Bytes(b) if b.starts_with(&TORCH_MAGIC))
    }

    pub fn fill(self, c: &mut Contents) {
        let mut w = Walk { p: &self, seen: HashSet::new(), names: HashSet::new(), c };
        w.visit(self.root, "", 0);
        c.globals = self.globals;
    }

    fn key(&self, id: Id) -> String {
        match &self.nodes[id as usize] {
            Node::Str(s) => s.chars().take(MAX_NAME).collect(),
            Node::Int(i) => i.to_string(),
            _ => "?".into(),
        }
    }
}

struct Walk<'a> {
    p: &'a Pickle,
    seen: HashSet<Id>,
    names: HashSet<String>,
    c: &'a mut Contents,
}

impl Walk<'_> {
    fn visit(&mut self, id: Id, path: &str, depth: usize) {
        if depth > MAX_DEPTH || path.len() > 4 * MAX_NAME {
            return;
        }
        let p = self.p;
        let scalar = match &p.nodes[id as usize] {
            Node::Tensor { dtype, shape } => {
                // `params` and `params_ema` hold the same model twice.
                if self.c.tensors.len() < MAX_TENSORS && self.names.insert(path.to_string()) {
                    self.c.tensors.push(Tensor { name: path.to_string(), dtype: dtype.clone(), shape: shape.clone() });
                }
                return;
            }
            Node::Seq(v) => {
                if self.seen.insert(id) {
                    for (i, &x) in v.iter().enumerate() {
                        self.visit(x, &join(path, &i.to_string()), depth + 1);
                    }
                }
                return;
            }
            Node::Dict(d) => {
                if self.seen.insert(id) {
                    self.pairs(d, path, depth);
                }
                return;
            }
            Node::Obj { state, items, list } => {
                if self.seen.insert(id) {
                    if let Some(s) = state {
                        self.visit(*s, path, depth + 1);
                    }
                    self.pairs(items, path, depth);
                    for (i, &x) in list.iter().enumerate() {
                        self.visit(x, &join(path, &i.to_string()), depth + 1);
                    }
                }
                return;
            }
            Node::Str(s) => s.chars().take(100_000).collect(),
            Node::Int(i) => i.to_string(),
            Node::Float(f) => f.to_string(),
            Node::Bool(b) => b.to_string(),
            _ => return,
        };
        if !path.is_empty() && depth <= 2 && self.c.metadata.len() < 500 {
            self.c.metadata.push((path.to_string(), scalar));
        }
    }

    fn pairs(&mut self, d: &[(Id, Id)], path: &str, depth: usize) {
        for &(k, v) in d {
            let key = self.p.key(k);
            if depth <= 1 && SKIPPED.contains(&key.as_str()) {
                continue;
            }
            let container = matches!(self.p.nodes[v as usize], Node::Dict(_) | Node::Obj { .. });
            let transparent = container
                && ((path.is_empty() && WRAPPERS.contains(&key.as_str())) || MODULE_PARTS.contains(&key.as_str()));
            let next = if transparent { path.to_string() } else { join(path, &key) };
            self.visit(v, &next, depth + 1);
        }
    }
}

fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

/// Classes and functions normal PyTorch model files refer to.
pub fn is_expected(g: &str) -> bool {
    const EXACT: [&str; 29] = [
        "collections.OrderedDict",
        "collections.defaultdict",
        "collections.Counter",
        "torch.Size",
        "torch.device",
        "torch.dtype",
        "torch.Tensor",
        "torch.serialization._get_layout",
        "torch._tensor._rebuild_from_type_v2",
        "torch.nn.parameter.Parameter",
        "torch.nn.modules.container.ParameterDict",
        "torch.nn.modules.container.ParameterList",
        "numpy.dtype",
        "numpy._core.numeric._frombuffer",
        "numpy.core.numeric._frombuffer",
        "numpy.ndarray",
        "numpy.core.multiarray.scalar",
        "numpy.core.multiarray._reconstruct",
        "numpy._core.multiarray.scalar",
        "numpy._core.multiarray._reconstruct",
        "_codecs.encode",
        "argparse.Namespace",
        "pathlib.PosixPath",
        "pathlib.WindowsPath",
        "copyreg._reconstructor",
        "copy_reg._reconstructor",
        "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
        "pytorch_lightning.utilities.parsing.AttributeDict",
        "typing.Any",
    ];
    const BUILTINS: [&str; 13] =
        ["set", "frozenset", "dict", "list", "tuple", "int", "float", "bool", "str", "bytes", "bytearray", "object", "complex"];
    if EXACT.contains(&g) || g.starts_with("torch._utils._rebuild_") || g.starts_with("torch.nn.modules.") || g.starts_with("__torch__.") {
        return true;
    }
    if let Some(n) = g.strip_prefix("builtins.").or_else(|| g.strip_prefix("__builtin__.")) {
        return BUILTINS.contains(&n);
    }
    if let Some(n) = g.strip_prefix("torch.storage.").or_else(|| g.strip_prefix("torch.cuda.")).or_else(|| g.strip_prefix("torch.")) {
        const DTYPE: [&str; 7] = ["float", "bfloat", "int", "uint", "bool", "complex", "qint"];
        return !n.contains('.') && (n.ends_with("Storage") || DTYPE.iter().any(|d| n.starts_with(d)));
    }
    false
}

pub fn is_dangerous(g: &str) -> bool {
    const MODULES: [&str; 24] = [
        "os", "posix", "nt", "subprocess", "sys", "shutil", "socket", "runpy", "importlib", "pty", "ctypes", "webbrowser", "requests",
        "urllib", "http", "commands", "builtins", "__builtin__", "pickle", "code", "asyncio", "multiprocessing", "pip", "operator",
    ];
    let module = g.split('.').next().unwrap_or(g);
    MODULES.contains(&module) && !is_expected(g)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::{Container, ReadError};

    fn contents(b: &[u8]) -> Result<Contents> {
        let mut c = Contents::new(Container::TorchLegacy);
        load(&mut &b[..])?.fill(&mut c);
        Ok(c)
    }

    #[test]
    fn command_is_recorded_not_run() {
        let marker = std::env::temp_dir().join(format!("comfy-must-not-exist-{}", std::process::id()));
        let cmd = format!("echo x > \"{}\"", marker.display());
        let mut b = b"\x80\x02cos\nsystem\nX".to_vec();
        b.extend((cmd.len() as u32).to_le_bytes());
        b.extend(cmd.as_bytes());
        b.extend(b"\x85R.");
        let c = contents(&b).unwrap();
        assert_eq!(c.globals, ["os.system"]);
        assert!(is_dangerous("os.system") && is_dangerous("builtins.eval"));
        assert!(!is_dangerous("builtins.set") && is_expected("torch.FloatStorage") && !is_expected("torch.hub.load"));
        assert!(!marker.exists());
    }

    #[test]
    fn hostile_nesting_and_cycles() {
        // 1,000,000 nested tuples, then a list that contains itself.
        let mut b = b"\x80\x02N".to_vec();
        b.extend(std::iter::repeat_n(0x85, 1_000_000));
        b.push(b'.');
        assert!(contents(&b).unwrap().tensors.is_empty());
        assert!(contents(b"\x80\x02]q\x00h\x00a.").unwrap().tensors.is_empty());
    }

    #[test]
    fn damaged_input_is_an_error() {
        for b in [&b"\x80\x02"[..], b"\x80\x02.", b"\x80\x02a.", b"\x80\x02X\xff\xff\xff\xffab", b"\x80\x02h\x05.", b"\x80\x02\xff"] {
            assert!(matches!(contents(b), Err(ReadError::Damaged(_))), "{b:?}");
        }
    }
}
