//! GGUF v2/v3: magic, counts, typed key/value metadata, tensor list, data.

use super::*;
use std::io::BufReader;

/// Far above real files; stops a damaged file from using up memory.
const MAX_HEADER: u64 = 512 << 20;
const MAX_COUNT: u64 = 1_000_000;
/// Array elements shown in the metadata (tokenizer lists have 100,000s).
const MAX_ARRAY_SHOWN: u64 = 16;

struct Reader {
    r: std::io::Take<BufReader<File>>,
}

impl Reader {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > self.r.limit() {
            return damaged("Invalid GGUF header (text too long)");
        }
        // Grows with the data really present, not with the claimed length.
        let mut b = Vec::new();
        (&mut self.r).take(n).read_to_end(&mut b)?;
        if (b.len() as u64) < n {
            return damaged("The file is cut off inside the header");
        }
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<String> {
        Ok(match ty {
            0 => self.bytes::<1>()?[0].to_string(),
            1 => i8::from_le_bytes(self.bytes()?).to_string(),
            2 => u16::from_le_bytes(self.bytes()?).to_string(),
            3 => i16::from_le_bytes(self.bytes()?).to_string(),
            4 => self.u32()?.to_string(),
            5 => i32::from_le_bytes(self.bytes()?).to_string(),
            6 => f32::from_le_bytes(self.bytes()?).to_string(),
            7 => (self.bytes::<1>()?[0] != 0).to_string(),
            8 => self.string()?,
            9 if depth < 4 => {
                let ty = self.u32()?;
                let n = self.u64()?;
                if n > self.r.limit() {
                    return damaged("Invalid GGUF header (list too long)");
                }
                let mut shown = Vec::new();
                for i in 0..n {
                    let v = self.value(ty, depth + 1)?;
                    if i < MAX_ARRAY_SHOWN {
                        shown.push(v);
                    }
                }
                let more = if n > MAX_ARRAY_SHOWN { format!(", … ({n} items)") } else { String::new() };
                format!("[{}{more}]", shown.join(", "))
            }
            10 => self.u64()?.to_string(),
            11 => i64::from_le_bytes(self.bytes()?).to_string(),
            12 => f64::from_le_bytes(self.bytes()?).to_string(),
            _ => return damaged("Invalid GGUF header (unknown value type)"),
        })
    }
}

/// Name, values per block, bytes per block (0 = size unknown to us).
fn ggml_type(t: u32) -> (String, u64, u64) {
    let (n, block, bytes) = match t {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        16 => ("IQ2_XXS", 1, 0),
        17 => ("IQ2_XS", 1, 0),
        18 => ("IQ3_XXS", 1, 0),
        19 => ("IQ1_S", 1, 0),
        20 => ("IQ4_NL", 1, 0),
        21 => ("IQ3_S", 1, 0),
        22 => ("IQ2_S", 1, 0),
        23 => ("IQ4_XS", 1, 0),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 1, 0),
        30 => ("BF16", 1, 2),
        34 => ("TQ1_0", 1, 0),
        35 => ("TQ2_0", 1, 0),
        _ => return (format!("type {t}"), 1, 0),
    };
    (n.to_string(), block, bytes)
}

fn file_type(t: &str) -> Option<&'static str> {
    Some(match t.parse::<u32>().ok()? {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        32 => "BF16",
        _ => return None,
    })
}

pub fn read(f: File, size: u64) -> Result<Contents> {
    let mut r = Reader { r: BufReader::with_capacity(1 << 16, f).take(MAX_HEADER) };
    r.u32()?; // magic
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return damaged(format!("GGUF version {version} is not supported"));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    if n_tensors > MAX_COUNT || n_kv > MAX_COUNT {
        return damaged("Invalid GGUF header (impossible counts)");
    }

    let mut c = Contents::new(Container::Gguf);
    let mut align = 32u64;
    for _ in 0..n_kv {
        let key = r.string()?;
        let ty = r.u32()?;
        let v = r.value(ty, 0)?;
        if key == "general.alignment" {
            align = v.parse().ok().filter(|&a| a > 0).unwrap_or(32);
        }
        if key == "general.file_type" {
            if let Some(q) = file_type(&v) {
                c.metadata.push(("quantisation".into(), q.into()));
            }
        }
        c.metadata.push((key, v));
    }
    let mut end = 0u64;
    for _ in 0..n_tensors {
        let name = r.string()?;
        let dims = r.u32()?;
        if dims > 8 {
            return damaged(format!("Invalid GGUF header (tensor {name})"));
        }
        let mut shape = (0..dims).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
        shape.reverse();
        let (dtype, block, bytes) = ggml_type(r.u32()?);
        let offset = r.u64()?;
        let t = Tensor { name, dtype, shape };
        end = end.max(offset.saturating_add((t.elements() / block).saturating_mul(bytes)));
        c.tensors.push(t);
    }
    let header = MAX_HEADER - r.r.limit();
    let data_start = header.div_ceil(align).saturating_mul(align);
    if n_tensors > 0 {
        c.warnings.extend(cut_off(data_start.saturating_add(end), size));
    }
    Ok(c)
}
