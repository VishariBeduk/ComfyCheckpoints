//! 8-byte little-endian header length, JSON header, tensor data.

use super::*;
use serde_json::Value;

/// Same limit as the official library.
const MAX_HEADER: u64 = 100_000_000;

pub fn read(mut f: File, size: u64) -> Result<Contents> {
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    if len > MAX_HEADER {
        return damaged("Invalid safetensors header (too large)");
    }
    if len + 8 > size {
        return damaged("The file is cut off inside the header");
    }
    let mut buf = vec![0u8; len as usize];
    f.read_exact(&mut buf)?;
    let Ok(Value::Object(map)) = serde_json::from_slice::<Value>(&buf) else {
        return damaged("Invalid safetensors header (not valid JSON)");
    };

    let mut c = Contents::new(Container::Safetensors);
    let mut end = 0u64;
    for (name, v) in map {
        if name == "__metadata__" {
            if let Value::Object(m) = v {
                for (k, v) in m {
                    let v = match v {
                        Value::String(s) => s,
                        other => other.to_string(),
                    };
                    c.metadata.push((k, v));
                }
            }
            continue;
        }
        let (Some(dtype), Some(shape)) = (v["dtype"].as_str(), v["shape"].as_array()) else {
            return damaged(format!("Invalid safetensors header (tensor {name})"));
        };
        let Some(shape) = shape.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>() else {
            return damaged(format!("Invalid safetensors header (shape of {name})"));
        };
        end = end.max(v["data_offsets"][1].as_u64().unwrap_or(0));
        c.tensors.push(Tensor { dtype: dtype.to_string(), shape, name });
    }
    c.warnings.extend(cut_off(end.saturating_add(8 + len), size));
    Ok(c)
}
