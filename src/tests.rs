//! Whole-file tests: small generated files go through `classify::inspect`.

use crate::classify::{inspect, Info, Kind};
use crate::formats::Container;
use crate::report::{self, Format, FULL, SCREEN};
use std::path::PathBuf;

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn check(name: &str, data: &[u8]) -> Info {
    use std::sync::atomic::{AtomicU32, Ordering};
    static N: AtomicU32 = AtomicU32::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let t = Temp(std::env::temp_dir().join(format!("comfy-ckpt-{}-{n}-{name}", std::process::id())));
    std::fs::write(&t.0, data).unwrap();
    inspect(&t.0)
}

/// A header without data; the reader reports that as cut off, which is fine here.
fn safetensors(tensors: &[(&str, &[u64])], meta: &str) -> Vec<u8> {
    let mut j = format!("{{\"__metadata__\":{meta}");
    for (n, s) in tensors {
        j += &format!(",\"{n}\":{{\"dtype\":\"F16\",\"shape\":{s:?},\"data_offsets\":[0,0]}}");
    }
    j.push('}');
    let mut b = (j.len() as u64).to_le_bytes().to_vec();
    b.extend(j.as_bytes());
    b
}

fn st(tensors: &[(&str, &[u64])]) -> Info {
    check("a.safetensors", &safetensors(tensors, "{}"))
}

const K: &str = "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight";

#[test]
fn main_types() {
    let i = st(&[(K, &[640, 2048]), ("first_stage_model.decoder.conv_in.weight", &[512, 4, 3, 3])]);
    assert_eq!((i.kind, i.base.as_str()), (Kind::Checkpoint, "SDXL"));
    let i = st(&[(K, &[640, 768])]);
    assert_eq!((i.kind, i.base.as_str()), (Kind::DiffusionModel, "SD 1.5"));
    let i = st(&[("decoder.conv_in.weight", &[512, 16, 3, 3]), ("encoder.conv_in.weight", &[128, 3, 3, 3])]);
    assert_eq!((i.kind, i.base.as_str()), (Kind::Vae, "Flux.1 / SD3 / Z-Image"));
    let i = st(&[("clip_l", &[4, 768]), ("clip_g", &[4, 1280])]);
    assert_eq!((i.kind, i.base.as_str(), i.detail.as_str()), (Kind::Embedding, "SDXL", "4 vectors"));
    let i = st(&[("input_hint_block.0.weight", &[16, 3, 3, 3]), ("zero_convs.0.0.weight", &[320, 320, 1, 1])]);
    assert_eq!(i.kind, Kind::ControlNet);
    let i = st(&[("shared.weight", &[32128, 4096]), ("encoder.block.0.layer.0.SelfAttention.k.weight", &[4096, 4096])]);
    assert_eq!((i.kind, i.detail.as_str()), (Kind::TextEncoder, "T5-XXL"));
    assert_eq!(st(&[("something.weight", &[3, 3])]).kind, Kind::Unknown);
}

#[test]
fn lora_spellings() {
    let kohya = "lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k";
    let (d, u) = (format!("{kohya}.lora_down.weight"), format!("{kohya}.lora_up.weight"));
    let i = st(&[(&d, &[32, 2048]), (&u, &[640, 32])]);
    assert_eq!((i.kind, i.base.as_str(), i.rank.as_str()), (Kind::Lora, "SDXL", "32"));

    let p = "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k";
    let (d, u) = (format!("{p}.lora_A.weight"), format!("{p}.lora_B.weight"));
    let i = st(&[(&d, &[8, 768]), (&u, &[640, 8])]);
    assert_eq!((i.kind, i.base.as_str()), (Kind::Lora, "SD 1.5"));

    // LoKr: input size = product of both factors
    let (a, b) = (format!("{kohya}.lokr_w1"), format!("{kohya}.lokr_w2"));
    let i = st(&[(&a, &[8, 8]), (&b, &[80, 256])]);
    assert_eq!((i.kind, i.base.as_str(), i.detail.as_str()), (Kind::Lora, "SDXL", "LoKr"));

    // XLabs
    let i = st(&[
        ("double_blocks.0.processor.qkv_lora1.down.weight", &[16, 3072]),
        ("double_blocks.0.processor.qkv_lora1.up.weight", &[9216, 16]),
    ]);
    assert_eq!((i.kind, i.base.as_str()), (Kind::Lora, "Flux.1"));

    // Flux.1 and Flux.2 Klein 4B differ only in the output size
    for (out, base) in [(21504, "Flux.1"), (27648, "Flux.2 Klein 4B")] {
        let f = "transformer.single_blocks.0.linear1";
        let (d, u) = (format!("{f}.lora_down.weight"), format!("{f}.lora_up.weight"));
        assert_eq!(st(&[(&d, &[4, 3072]), (&u, &[out, 4])]).base, base);
    }
}

#[test]
fn base_from_metadata_is_marked() {
    let b = safetensors(&[("odd.lora_down.weight", &[4, 5]), ("odd.lora_up.weight", &[5, 4])], r#"{"ss_base_model_version":"newmodel"}"#);
    assert_eq!(check("m.safetensors", &b).base, "newmodel (metadata)");
}

#[test]
fn damaged_and_foreign_files() {
    let good = safetensors(&[(K, &[640, 768])], "{}");
    assert_eq!(check("cut.safetensors", &good[..40]).kind, Kind::Damaged);
    assert_eq!(check("empty.ckpt", b"").kind, Kind::Damaged);
    assert_eq!(check("page.safetensors", b"<!DOCTYPE html>").kind, Kind::Damaged);
    assert_eq!(check("noise.bin", b"just some text").kind, Kind::NotModel);
    let mut huge = u64::MAX.to_le_bytes().to_vec();
    huge.extend(b"{}");
    assert_eq!(check("huge.safetensors", &huge).kind, Kind::Damaged);
    let mut long = good.clone();
    let p = long.windows(5).position(|w| w == b"[0,0]").unwrap();
    long.splice(p..p + 5, *b"[0,9]");
    let i = check("data.safetensors", &long);
    assert!(i.kind == Kind::DiffusionModel && i.warnings[0].contains("cut off"));
    assert!(check("m-00001-of-00002.safetensors", &good).warnings[0].contains("part 1 of 2"));
}

fn gguf(tensors: &[(&str, &[u64])]) -> Vec<u8> {
    let s = |b: &mut Vec<u8>, t: &str| {
        b.extend((t.len() as u64).to_le_bytes());
        b.extend(t.as_bytes());
    };
    let mut b = b"GGUF\x03\0\0\0".to_vec();
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend(1u64.to_le_bytes());
    s(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    s(&mut b, "flux");
    for (n, shape) in tensors {
        s(&mut b, n);
        b.extend((shape.len() as u32).to_le_bytes());
        shape.iter().rev().for_each(|d| b.extend(d.to_le_bytes()));
        b.extend(8u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
    }
    b
}

#[test]
fn gguf_files() {
    let b = gguf(&[("double_blocks.0.img_mlp.0.weight", &[12288, 3072]), ("guidance_in.in_layer.weight", &[3072, 256])]);
    let i = check("f.gguf", &b);
    assert_eq!((i.container, i.kind, i.base.as_str()), (Container::Gguf, Kind::DiffusionModel, "Flux.1 dev"));
    assert_eq!(i.precision, "Q8_0");
    for n in 4..b.len() {
        assert_eq!(check("cut.gguf", &b[..n]).kind, Kind::Damaged, "cut at {n}");
    }
}

#[test]
fn reports() {
    let meta = r#"{"ss_tag_frequency":"{\"10_x\":{\"cat\":5,\"dog\":9}}","modelspec.trigger_phrase":"zzz"}"#;
    let i = check("r.safetensors", &safetensors(&[("a.lora_down.weight", &[4, 5]), ("a.lora_up.weight", &[5, 4])], meta));
    assert_eq!(report::top_tags(&i, 9), [("dog".to_string(), 9), ("cat".to_string(), 5)]);
    assert!(report::format(&i, Format::Human, SCREEN).contains("Trigger words: zzz"));
    assert!(report::format(&i, Format::Markdown, FULL).starts_with(report::MARKER));
    let j: serde_json::Value = serde_json::from_str(&report::format(&i, Format::Json, FULL)).unwrap();
    assert_eq!((j["type"].as_str(), j["tensor_count"].as_u64()), (Some("LoRA"), Some(2)));
}
