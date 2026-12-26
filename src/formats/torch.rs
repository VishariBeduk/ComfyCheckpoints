//! PyTorch files (.ckpt/.pt/.pth/.bin): a zip archive holding `data.pkl`, or
//! the older layout of several pickles in a row.

use super::*;
use std::io::BufReader;

const MAX_PICKLE: u64 = 256 << 20;

pub fn read_zip(f: File) -> Result<Contents> {
    let mut zip = match zip::ZipArchive::new(BufReader::new(f)) {
        Ok(z) => z,
        Err(_) => return damaged("The zip archive is damaged or cut off"),
    };
    let Some(name) = zip.file_names().find(|n| *n == "data.pkl" || n.ends_with("/data.pkl")).map(str::to_string) else {
        return Err(ReadError::NotModel("A zip archive, but not a PyTorch file".into()));
    };
    let entry = zip.by_name(&name).map_err(|e| ReadError::Damaged(e.to_string()))?;
    let mut c = Contents::new(Container::TorchZip);
    let mut r = BufReader::new(entry.take(MAX_PICKLE));
    pickle::load(&mut r)?.fill(&mut c);
    finish(c)
}

pub fn read_legacy(f: File) -> Result<Contents> {
    let mut r = BufReader::new(f).take(MAX_PICKLE);
    let mut c = Contents::new(Container::TorchLegacy);
    let first = pickle::load(&mut r).map_err(|_| ReadError::NotModel("Not a PyTorch file".into()))?;
    if first.is_torch_magic() {
        pickle::load(&mut r)?; // protocol version
        pickle::load(&mut r)?; // system info
        pickle::load(&mut r)?.fill(&mut c);
    } else {
        first.fill(&mut c); // plain pickle
    }
    finish(c)
}

fn finish(mut c: Contents) -> Result<Contents> {
    let odd: Vec<&String> = c.globals.iter().filter(|g| !pickle::is_expected(g)).collect();
    if !odd.is_empty() {
        let risky = odd.iter().any(|g| pickle::is_dangerous(g));
        let names: Vec<&str> = odd.iter().take(12).map(|s| s.as_str()).collect();
        let more = if odd.len() > 12 { format!(" and {} more", odd.len() - 12) } else { String::new() };
        let text = if risky {
            format!("DANGER: loading this file in Python could run commands. It refers to: {}{more}", names.join(", "))
        } else {
            format!("Refers to Python code outside PyTorch: {}{more}. Only load it if you trust the source", names.join(", "))
        };
        c.warnings.push(text);
    }
    if c.tensors.is_empty() && c.globals.iter().all(|g| pickle::is_expected(g)) {
        return Err(ReadError::NotModel("A Python data file without any model weights".into()));
    }
    Ok(c)
}
