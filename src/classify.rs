//! Decides what a file is. Rules run from specific to general; every decision
//! records why.

use crate::base::{self, Base};
use crate::formats::{self, Container, Contents, ReadError, Tensor};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Checkpoint,
    DiffusionModel,
    Lora,
    Vae,
    Embedding,
    TextEncoder,
    ControlNet,
    ClipVision,
    Upscaler,
    IpAdapter,
    Hypernetwork,
    MotionModule,
    Other,
    Unknown,
    Damaged,
    NotModel,
}

impl Kind {
    pub const ALL: [Kind; 16] = [
        Kind::Checkpoint,
        Kind::DiffusionModel,
        Kind::Lora,
        Kind::Vae,
        Kind::Embedding,
        Kind::TextEncoder,
        Kind::ControlNet,
        Kind::ClipVision,
        Kind::Upscaler,
        Kind::IpAdapter,
        Kind::Hypernetwork,
        Kind::MotionModule,
        Kind::Other,
        Kind::Unknown,
        Kind::Damaged,
        Kind::NotModel,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Kind::Checkpoint => "Checkpoint",
            Kind::DiffusionModel => "Diffusion model",
            Kind::Lora => "LoRA",
            Kind::Vae => "VAE",
            Kind::Embedding => "Embedding",
            Kind::TextEncoder => "Text encoder",
            Kind::ControlNet => "ControlNet",
            Kind::ClipVision => "CLIP Vision",
            Kind::Upscaler => "Upscaler",
            Kind::IpAdapter => "IP-Adapter",
            Kind::Hypernetwork => "Hypernetwork",
            Kind::MotionModule => "Motion module",
            Kind::Other => "Other",
            Kind::Unknown => "Unknown",
            Kind::Damaged => "Unreadable",
            Kind::NotModel => "Not a model file",
        }
    }

    /// Folder below `ComfyUI/models` where this type belongs.
    pub fn folder(self) -> Option<&'static str> {
        Some(match self {
            Kind::Checkpoint => "checkpoints",
            Kind::DiffusionModel => "diffusion_models",
            Kind::Lora => "loras",
            Kind::Vae => "vae",
            Kind::Embedding => "embeddings",
            Kind::TextEncoder => "text_encoders",
            Kind::ControlNet => "controlnet",
            Kind::ClipVision => "clip_vision",
            Kind::Upscaler => "upscale_models",
            Kind::IpAdapter => "ipadapter",
            Kind::Hypernetwork => "hypernetworks",
            _ => return None,
        })
    }
}

/// Everything known about one file.
#[derive(Debug)]
pub struct Info {
    pub path: PathBuf,
    pub size: u64,
    pub container: Container,
    pub kind: Kind,
    /// Extra description, e.g. `LoHa` or `T5-XXL`.
    pub detail: String,
    pub base: String,
    pub precision: String,
    pub rank: String,
    pub reasons: Vec<String>,
    pub warnings: Vec<String>,
    pub metadata: Vec<(String, String)>,
    pub tensors: Vec<Tensor>,
}

impl Info {
    pub fn meta(&self, key: &str) -> Option<&str> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str()).filter(|v| !v.is_empty() && *v != "None")
    }
    pub fn parameters(&self) -> u64 {
        self.tensors.iter().fold(0u64, |a, t| a.saturating_add(t.elements()))
    }
}

pub fn inspect(path: &Path) -> Info {
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let mut info = match formats::read(path) {
        Ok(c) => classify(c),
        Err(e) => {
            let (kind, msg) = match e {
                ReadError::NotModel(m) => (Kind::NotModel, m),
                ReadError::Damaged(m) => (Kind::Damaged, m),
            };
            Info {
                path: PathBuf::new(),
                size: 0,
                container: Container::Unknown,
                kind,
                detail: String::new(),
                base: String::new(),
                precision: String::new(),
                rank: String::new(),
                reasons: vec![msg],
                warnings: Vec::new(),
                metadata: Vec::new(),
                tensors: Vec::new(),
            }
        }
    };
    if let Some((part, of)) = path.file_stem().and_then(|s| shard(&s.to_string_lossy())) {
        info.warnings.push(format!("This is part {part} of {of} of a split model; the type is based on this part only"));
    }
    info.path = path.to_path_buf();
    info.size = size;
    info
}

/// `model-00001-of-00003` -> (1, 3)
fn shard(stem: &str) -> Option<(u32, u32)> {
    let (head, of) = stem.rsplit_once("-of-")?;
    let part = head.rsplit('-').next()?;
    Some((part.parse().ok()?, of.parse().ok()?))
}

struct Verdict {
    kind: Kind,
    detail: String,
    base: Option<Base>,
    reasons: Vec<String>,
    rank: String,
}

fn verdict(kind: Kind, detail: impl Into<String>, reason: impl Into<String>) -> Verdict {
    Verdict { kind, detail: detail.into(), base: None, reasons: vec![reason.into()], rank: String::new() }
}

impl Verdict {
    fn base(mut self, b: Option<Base>) -> Self {
        self.base = b;
        self
    }
    fn base_name(self, name: &str, reason: &str) -> Self {
        self.base(Some(Base { name: name.into(), reason: reason.into() }))
    }
}

fn classify(c: Contents) -> Info {
    let v = decide(&c);
    let mut reasons = v.reasons;
    let mut base = String::new();
    if let Some(b) = v.base {
        reasons.push(format!("{}: {}", b.name, b.reason));
        base = b.name;
    } else if matches!(v.kind, Kind::Lora | Kind::Checkpoint | Kind::DiffusionModel | Kind::ControlNet | Kind::Embedding | Kind::Unknown) {
        // The layers don't tell; show what the author wrote, marked as such.
        let from = ["modelspec.architecture", "ss_base_model_version", "general.architecture"];
        if let Some((k, val)) = c.metadata.iter().find(|(k, v)| from.contains(&k.as_str()) && !v.is_empty() && v != "None") {
            base = format!("{} (metadata)", short(val, 40));
            reasons.push(format!("Base model taken from the metadata field {k}; not confirmed by the layers"));
        }
    }
    Info {
        path: PathBuf::new(),
        size: 0,
        container: c.container,
        kind: v.kind,
        detail: v.detail,
        base,
        precision: precision(&c),
        rank: v.rank,
        reasons,
        warnings: c.warnings,
        metadata: c.metadata,
        tensors: c.tensors,
    }
}

pub fn short(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        s.chars().take(max).collect::<String>() + "…"
    }
}

const DIFFUSION: [&str; 5] = ["model.diffusion_model.", "diffusion_model.", "model_ema.diffusion_model.", "unet.", "transformer."];
const VAE: [&str; 3] = ["first_stage_model.", "vae.", "audio_vae."];
const TEXT: [&str; 7] =
    ["cond_stage_model.", "conditioner.embedders.", "text_encoders.", "text_encoder.", "text_encoder_2.", "text_model_te.", "te."];

fn starts(t: &Tensor, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| t.name.starts_with(p))
}

fn decide(c: &Contents) -> Verdict {
    let ts = &c.tensors;
    if ts.is_empty() {
        return verdict(Kind::Unknown, "", "The file holds no weights");
    }
    let has = |s: &str| ts.iter().any(|t| t.name.contains(s));
    let begins = |s: &str| ts.iter().any(|t| t.name.starts_with(s));
    let all: Vec<&Tensor> = ts.iter().collect();
    let base_of_all = || base::detect(&base::modules(&all), true);

    // --- add-ons that would otherwise look like LoRAs or full models ---
    if has("lllite_") {
        return verdict(Kind::ControlNet, "ControlNet-LLLite", "Contains `lllite_` layers").base(lllite_base(ts));
    }
    if begins("ip_adapter.") || begins("image_proj.") || begins("image_proj_model.") || begins("pulid_") {
        let ctx = ts.iter().find(|t| t.name.contains("to_k_ip")).and_then(|t| t.shape.get(1)).copied();
        let v = verdict(Kind::IpAdapter, "", "Contains image prompt layers (`image_proj` / `ip_adapter`)");
        return match ctx {
            Some(768) => v.base_name("SD 1.5", "image prompt size 768"),
            Some(2048) => v.base_name("SDXL", "image prompt size 2048"),
            _ => v,
        };
    }
    if begins("control_model.")
        || has("input_hint_block")
        || has("zero_convs.")
        || has("controlnet_cond_embedding")
        || has("controlnet_blocks")
        || has("controlnet_down_blocks")
        || has("control_layers.")
        || has("controlnet_x_embedder")
    {
        let detail = if begins("lora_controlnet") { "Control-LoRA" } else { "" };
        return verdict(Kind::ControlNet, detail, "Contains ControlNet input or zero layers").base(base_of_all());
    }
    if begins("adapter.body.") || begins("body.0.block1.") || (begins("body.0.resnets.") && begins("conv_in.")) {
        return verdict(Kind::ControlNet, "T2I-Adapter", "Contains T2I-Adapter body layers");
    }

    // --- LoRA family ---
    let mut algorithms: BTreeMap<&str, usize> = BTreeMap::new();
    for t in ts {
        if let Some((_, _, kind)) = base::lora_part(&t.name) {
            *algorithms.entry(kind).or_default() += 1;
        }
    }
    let lora_count: usize = algorithms.values().sum();
    if lora_count * 5 >= ts.len() {
        return lora(ts, algorithms, lora_count);
    }

    if has("motion_modules.") && !ts.iter().any(|t| t.name.contains("input_blocks.")) {
        return verdict(Kind::MotionModule, "AnimateDiff", "Contains `motion_modules` layers");
    }

    // --- complete models: which components are inside? ---
    let vae: Vec<&Tensor> = ts.iter().filter(|t| starts(t, &VAE)).collect();
    let text: Vec<&Tensor> = ts.iter().filter(|t| starts(t, &TEXT)).collect();
    let rest: Vec<&Tensor> = ts.iter().filter(|t| !starts(t, &VAE) && !starts(t, &TEXT)).collect();
    let prefixed = rest.iter().any(|t| starts(t, &DIFFUSION[..3]));
    let base = base::detect(&base::modules(&rest), true);
    if prefixed || base.is_some() {
        let mut parts = vec!["diffusion model".to_string()];
        if !vae.is_empty() {
            parts.push("VAE".into());
        }
        if !text.is_empty() {
            let names = text_parts(&text);
            parts.push(if names.is_empty() { "text encoder".into() } else { format!("text encoder ({})", names.join(", ")) });
        }
        let kind = if parts.len() > 1 { Kind::Checkpoint } else { Kind::DiffusionModel };
        let reason = if parts.len() > 1 {
            format!("Contains {}", parts.join(" + "))
        } else {
            "Contains only a diffusion model, without VAE or text encoder".into()
        };
        return verdict(kind, "", reason).base(base);
    }

    // --- single components ---
    if let Some(v) = vae_only(ts) {
        return v;
    }
    if let Some(v) = text_encoder(ts, c) {
        return v;
    }
    if let Some(v) = embedding(ts) {
        return v;
    }
    if c.container != Container::Gguf && ts.iter().all(|t| starts(t, &["320.", "640.", "768.", "1024.", "1280.", "2048."])) {
        return verdict(Kind::Hypernetwork, "", "Layers are grouped by U-Net size, as in hypernetworks");
    }
    if let Some(v) = other(ts, c) {
        return v;
    }
    let sample: Vec<&str> = ts.iter().take(3).map(|t| t.name.as_str()).collect();
    verdict(Kind::Unknown, "", format!("No known layer names. First tensors: {}", short(&sample.join(", "), 200)))
}

fn lora(ts: &[Tensor], algorithms: BTreeMap<&str, usize>, count: usize) -> Verdict {
    let modules = base::lora_modules(ts);
    // DoRA is an addition to LoRA/LoHa/LoKr, so name the main method first.
    let mut names: Vec<(&str, usize)> = algorithms.into_iter().collect();
    names.sort_by_key(|&(n, c)| (n == "DoRA", std::cmp::Reverse(c)));
    let names: Vec<&str> = names.into_iter().map(|(n, _)| n).collect();
    let detail = if names == ["LoRA"] { String::new() } else { names.join(" + ") };

    let mut v = verdict(Kind::Lora, detail, format!("{count} of {} tensors are {} weights", ts.len(), names.join(" / ")));
    let mut ranks: BTreeMap<u64, usize> = BTreeMap::new();
    for r in modules.iter().filter_map(|m| m.rank) {
        *ranks.entry(r).or_default() += 1;
    }
    v.rank = match (ranks.keys().next(), ranks.keys().last()) {
        (Some(a), Some(b)) if a == b => a.to_string(),
        (Some(a), Some(b)) => {
            let common = ranks.iter().max_by_key(|(_, c)| **c).map_or(0, |(r, _)| *r);
            format!("{a}–{b} (mostly {common})")
        }
        _ => String::new(),
    };
    let te = modules.iter().filter(|m| m.name.contains("lora_te") || m.name.contains("text_encoder") || m.name.contains("text_model")).count();
    if te == modules.len() && te > 0 {
        v.reasons.push("Changes only the text encoder".into());
    } else if te > 0 {
        v.reasons.push(format!("Changes the diffusion model and the text encoder ({te} layers)"));
    }
    v.base(base::detect(&modules, false))
}

fn lllite_base(ts: &[Tensor]) -> Option<Base> {
    // SDXL has ten transformer blocks per group, SD 1.5 only one.
    ts.iter()
        .any(|t| t.name.contains("transformer_blocks_1_"))
        .then(|| Base { name: "SDXL".into(), reason: "several transformer blocks per group".into() })
}

/// Shape of the first tensor whose name ends with `end`.
fn shape<'a>(ts: &'a [Tensor], end: &str) -> Option<&'a [u64]> {
    ts.iter().find(|t| t.name.ends_with(end)).map(|t| t.shape.as_slice())
}

fn vae_only(ts: &[Tensor]) -> Option<Verdict> {
    let has = |s: &str| ts.iter().any(|t| t.name.contains(s));
    // Wan / Qwen-Image layout
    if has("decoder.middle.0.residual.") && has("decoder.conv1.") {
        let z = shape(ts, "decoder.conv1.weight").and_then(|s| s.get(1)).copied();
        let v = verdict(Kind::Vae, "", format!("Encoder/decoder layers only, {} latent channels", z.unwrap_or(0)));
        return Some(match z {
            Some(48) => v.base_name("Wan 2.2 5B", "48 latent channels"),
            Some(16) => v.base_name("Wan 2.1 / 2.2 14B or Qwen-Image", "these share one VAE layout"),
            _ => v,
        });
    }
    let conv = |s: &str| shape(ts, &format!("{s}.weight")).or_else(|| shape(ts, &format!("{s}.conv.weight")));
    let dec = conv("decoder.conv_in");
    if (dec.is_some() || has("encoder.conv_in.")) && !has("attn2.") {
        let z = dec.and_then(|s| s.get(1)).copied();
        let video = dec.is_some_and(|s| s.len() == 5);
        let half = if dec.is_none() { " (encoder only)" } else { "" };
        let mut v = verdict(
            Kind::Vae,
            if video { "video" } else { "" },
            format!("Encoder/decoder layers only{half}{}", z.map(|z| format!(", {z} latent channels")).unwrap_or_default()),
        );
        v = match (z, video) {
            (Some(4), false) => v.base_name("SD 1.5 / SD 2 / SDXL", "4 latent channels; these VAEs have identical layers"),
            (Some(16), false) => v.base_name("Flux.1 / SD3 / Z-Image", "16 latent channels"),
            (Some(32), false) => v.base_name("Flux.2", "32 latent channels"),
            (Some(16), true) => v.base_name("HunyuanVideo", "video VAE with 16 latent channels"),
            (Some(128), true) => v.base_name("LTX-Video", "video VAE with 128 latent channels"),
            _ => v,
        };
        return Some(v);
    }
    // Tiny preview VAE: numbered layers, 64 channels
    let numbered = ts.iter().all(|t| {
        let n = t.name.trim_start_matches("taesd_").trim_start_matches("encoder.").trim_start_matches("decoder.");
        n.starts_with(|c: char| c.is_ascii_digit()) || n.starts_with("layers.") || n.starts_with("vae_")
    });
    if numbered && ts.len() < 200 && ts.iter().filter(|t| t.shape.len() == 4).all(|t| t.shape[0] == 64 || t.shape[1] == 64) {
        let fours = ts.iter().filter(|t| t.shape.len() == 4).count();
        if fours > 5 {
            return Some(verdict(Kind::Vae, "TAESD preview", "Small numbered 64-channel layers, as in TAESD"));
        }
    }
    None
}

/// Known text encoders inside a checkpoint.
fn text_parts(text: &[&Tensor]) -> Vec<String> {
    let mut groups: BTreeMap<String, Vec<Tensor>> = BTreeMap::new();
    for t in text {
        let depth = if t.name.starts_with("conditioner.embedders.") {
            3
        } else if t.name.starts_with("text_encoders.") {
            2
        } else {
            1
        };
        let mut parts = t.name.splitn(depth + 1, '.');
        let key: Vec<&str> = parts.by_ref().take(depth).collect();
        let rest = parts.next().unwrap_or("");
        groups.entry(key.join(".")).or_default().push(Tensor { name: rest.into(), ..(*t).clone() });
    }
    groups.values().filter_map(|g| language_model(g).map(|(n, _)| n)).collect()
}

/// Name of the text model and the evidence.
fn language_model(ts: &[Tensor]) -> Option<(String, String)> {
    let has = |s: &str| ts.iter().any(|t| t.name.contains(s));
    let dims = |s: Option<&[u64]>| s.filter(|s| s.len() == 2).map(|s| (s[0], s[1]));

    // CLIP
    let clip = has("text_model.encoder.layers.") || has("transformer.resblocks.") && !has("visual.") || has("token_embedding.") && has("resblocks.");
    if clip {
        let width = dims(shape(ts, "token_embedding.weight")).map(|d| d.1).or_else(|| shape(ts, "layer_norm1.weight").map(|s| s[0]));
        let name = match width {
            Some(768) => "CLIP-L",
            Some(1024) => "CLIP-H",
            Some(1280) => "CLIP-G",
            _ => "CLIP",
        };
        return Some((name.into(), format!("CLIP text layers, size {}", width.unwrap_or(0))));
    }
    // T5
    let gguf_t5 = has("enc.blk.0.");
    if has(".SelfAttention.") || gguf_t5 || (has("blocks.0.attn.q.") && has("pos_embedding.embedding.")) {
        let d = dims(shape(ts, "shared.weight"))
            .or_else(|| dims(shape(ts, "embed_tokens.weight")))
            .or_else(|| dims(shape(ts, "token_embedding.weight")))
            .or_else(|| dims(shape(ts, "token_embd.weight")));
        let name = match d {
            Some((200_000.., 4096)) => "UMT5-XXL",
            Some((200_000.., _)) => "UMT5",
            Some((_, 4096)) => "T5-XXL",
            Some((_, 2048)) => "T5-XL",
            Some((_, 768)) => "T5-Base",
            _ => "T5",
        };
        return Some((name.into(), d.map_or("T5 encoder layers".into(), |(v, w)| format!("T5 encoder layers, vocabulary {v}, size {w}"))));
    }
    // Large language models
    if (has("layers.0.self_attn.") && !has("vision_model.")) || has("blk.0.attn_q.") || has("embed_tokens.") {
        let d = dims(shape(ts, "embed_tokens.weight")).or_else(|| dims(shape(ts, "token_embd.weight")));
        let name = match d {
            Some((128_256..=128_400, 4096)) => "Llama 3 8B",
            Some((150_000..=152_100, w)) => match w {
                3584 => "Qwen2.5(-VL) 7B",
                2048 => "Qwen2.5(-VL) 3B",
                1024 => "Qwen3 0.6B",
                2560 => "Qwen3 4B",
                4096 => "Qwen3 8B",
                _ => "Qwen",
            },
            Some((255_000..=263_000, w)) => match w {
                2304 => "Gemma 2 2B",
                3840 => "Gemma 3 12B",
                2560 => "Gemma 3 4B",
                _ => "Gemma",
            },
            Some((131_072, 5120)) => "Mistral Small",
            _ => "language model",
        };
        return Some((
            name.into(),
            d.map_or("Language model layers".into(), |(v, w)| format!("Language model layers, vocabulary {v}, size {w}")),
        ));
    }
    None
}

fn text_encoder(ts: &[Tensor], c: &Contents) -> Option<Verdict> {
    let has = |s: &str| ts.iter().any(|t| t.name.contains(s));
    let vision = has("vision_model.") || has("visual.") || has("v.blk.0.") || has("vision_tower.");
    if let Some((name, why)) = language_model(ts) {
        let mut v = verdict(Kind::TextEncoder, name, why);
        if vision {
            v.reasons.push("Also contains the matching vision part".into());
        }
        return Some(v);
    }
    if vision {
        let width = shape(ts, "class_embedding").and_then(|s| s.last()).copied();
        let siglip = shape(ts, "patch_embedding.weight").map(|s| s[0]) == Some(1152);
        let name = match width {
            _ if siglip => "SigLIP",
            Some(1024) => "ViT-L",
            Some(1280) => "ViT-H",
            Some(1664) => "ViT-bigG",
            _ => "",
        };
        return Some(verdict(Kind::ClipVision, name, "Contains only image recognition layers (`vision_model` / `visual`)"));
    }
    if has("encoder.layer.0.attention.attention.query") {
        return Some(verdict(Kind::ClipVision, "DINO", "Contains DINO vision layers"));
    }
    let arch = c.metadata.iter().find(|(k, _)| k == "general.architecture")?;
    (arch.1 == "clip").then(|| verdict(Kind::ClipVision, "GGUF mmproj", "GGUF architecture `clip`"))
}

fn embedding(ts: &[Tensor]) -> Option<Verdict> {
    const SIZES: [u64; 7] = [768, 1024, 1280, 2048, 2560, 3584, 4096];
    let width = |t: &Tensor| t.shape.last().copied().unwrap_or(0);
    let small = |t: &Tensor| (1..=2).contains(&t.shape.len()) && SIZES.contains(&width(t)) && t.elements() <= 1024 * width(t);
    if ts.len() > 6 || !ts.iter().all(small) {
        return None;
    }
    let named = |t: &Tensor| {
        ["emb_params", "clip_l", "clip_g", "clip_h", "t5xxl"].contains(&t.name.as_str()) || t.name.starts_with("string_to_param") || t.name.starts_with('<')
    };
    // A single small vector is an embedding under any name; several need a known name.
    if ts.len() > 1 && !ts.iter().any(named) {
        return None;
    }
    let vectors = ts.iter().map(|t| if t.shape.len() == 2 { t.shape[0] } else { 1 }).max().unwrap_or(1);
    let sizes: Vec<u64> = ts.iter().map(width).collect();
    let v = verdict(
        Kind::Embedding,
        format!("{vectors} vector{}", if vectors == 1 { "" } else { "s" }),
        format!("Only {} small tensor{} of text vectors", ts.len(), if ts.len() == 1 { "" } else { "s" }),
    );
    Some(if sizes.contains(&4096) && sizes.len() > 1 {
        v.base_name("SD3 / Flux", "vectors for CLIP and T5")
    } else if sizes.contains(&768) && sizes.contains(&1280) {
        v.base_name("SDXL", "vectors for two text encoders (768 and 1280)")
    } else {
        match sizes[0] {
            768 => v.base_name("SD 1.5", "vector size 768"),
            1024 => v.base_name("SD 2.x", "vector size 1024"),
            1280 => v.base_name("SDXL", "vector size 1280"),
            _ => v,
        }
    })
}

fn other(ts: &[Tensor], c: &Contents) -> Option<Verdict> {
    let has = |s: &str| ts.iter().any(|t| t.name.contains(s));
    let begins = |s: &str| ts.iter().any(|t| t.name.starts_with(s));
    let compact = ts.len() > 4
        && ts.iter().all(|t| {
            let mut p = t.name.split('.');
            p.next() == Some("body") && p.next().is_some_and(|n| n.parse::<u32>().is_ok()) && p.next().is_some() && p.next().is_none()
        });
    let family = if has("stylegan_decoder") || (begins("quantize.") && begins("fuse_convs_dict.")) {
        return Some(verdict(Kind::Other, "face restoration", "Contains GFPGAN / CodeFormer layers"));
    } else if c.globals.iter().any(|g| g.starts_with("ultralytics.") || g.starts_with("models.yolo.")) {
        return Some(verdict(Kind::Other, "YOLO detector", "Saved with the Ultralytics YOLO code"));
    } else if has("mask_decoder.") {
        return Some(verdict(Kind::Other, "SAM segmentation", "Contains a SAM mask decoder"));
    } else if begins("redux_") {
        return Some(verdict(Kind::Other, "Flux Redux style model", "Contains `redux` layers"));
    } else if has(".RDB1.") || has(".rdb1.") {
        "ESRGAN"
    } else if compact {
        "Real-ESRGAN compact"
    } else if has("residual_group.blocks.") || (has("relative_position_bias_table") && begins("conv_first.")) {
        "SwinIR / HAT / DAT"
    } else if has("block_1.c1_r.") {
        "SPAN"
    } else if begins("conv_first.") && (begins("conv_last.") || begins("upsample")) {
        "super-resolution network"
    } else {
        return None;
    };
    Some(verdict(Kind::Upscaler, family, format!("Layer names match {family}")))
}

/// Main number format, or the GGUF quantisation.
fn precision(c: &Contents) -> String {
    if let Some((_, q)) = c.metadata.iter().find(|(k, _)| k == "quantisation") {
        // GGUF writers often leave this at F16; trust it only if tensors agree.
        let main = q.split("_K").next().unwrap_or(q);
        if c.tensors.iter().any(|t| t.dtype.starts_with(main)) && !(q == "F16" && c.tensors.iter().any(|t| t.dtype.starts_with('Q'))) {
            return q.clone();
        }
    }
    let ends = |s: &str| c.tensors.iter().any(|t| t.name.ends_with(s));
    let mut count: BTreeMap<&str, u64> = BTreeMap::new();
    for t in &c.tensors {
        let n = count.entry(&t.dtype).or_default();
        *n = n.saturating_add(t.elements());
    }
    let main = count.iter().max_by_key(|(_, n)| **n).map_or("", |(d, _)| *d);
    if c.tensors.iter().any(|t| t.name.contains("bitsandbytes__nf4")) {
        "NF4".into()
    } else if ends(".qweight") {
        "SVDQuant".into()
    } else if ends("scaled_fp8") || (main.starts_with("F8") && ends(".scale_weight")) {
        format!("{main} scaled")
    } else {
        main.to_string()
    }
}
