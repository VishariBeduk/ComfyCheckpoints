//! Recognises the model family (SDXL, Flux, Wan, ...) from layer names and
//! sizes. Works on full models and on LoRAs, because both are first reduced to
//! a list of modules with input and output sizes.

use crate::formats::Tensor;
use std::collections::BTreeMap;

/// One layer. `name` has every `.` replaced by `_`, so the kohya and diffusers
/// spellings of a layer look alike.
#[derive(Debug, Default, Clone)]
pub struct Module {
    pub name: String,
    pub input: Option<u64>,
    pub output: Option<u64>,
    pub rank: Option<u64>,
}

#[derive(Debug, PartialEq)]
pub struct Base {
    pub name: String,
    pub reason: String,
}

fn canon(s: &str) -> String {
    s.replace(['.', '/'], "_").replace("_processor_", "_").replace("_default", "")
}

/// Input size of a weight: columns for linear layers, channels for convolutions.
fn in_dim(s: &[u64]) -> Option<u64> {
    s.get(1).copied()
}

pub fn modules(tensors: &[&Tensor]) -> Vec<Module> {
    tensors
        .iter()
        .filter(|t| !t.name.ends_with(".bias"))
        .map(|t| Module {
            name: canon(t.name.strip_suffix(".weight").unwrap_or(&t.name)),
            input: in_dim(&t.shape),
            output: t.shape.first().copied(),
            rank: None,
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Part {
    Down,
    Up,
    HadaA,
    HadaB,
    Lokr(u8, u8), // factor 1/2, piece: 0 whole, 1 = a, 2 = b
    Diff,
    Other,
}

/// Endings of LoRA tensor names (without `.weight`).
const PARTS: [(&str, Part, &str); 31] = [
    (".lora_down", Part::Down, "LoRA"),
    (".lora_up", Part::Up, "LoRA"),
    (".lora_mid", Part::Other, "LoCon"),
    (".lora_A.default", Part::Down, "LoRA"),
    (".lora_B.default", Part::Up, "LoRA"),
    (".lora_A", Part::Down, "LoRA"),
    (".lora_B", Part::Up, "LoRA"),
    (".lora.down", Part::Down, "LoRA"),
    (".lora.up", Part::Up, "LoRA"),
    ("_lora.down", Part::Down, "LoRA"),
    ("_lora.up", Part::Up, "LoRA"),
    (".lora_linear_layer.down", Part::Down, "LoRA"),
    (".lora_linear_layer.up", Part::Up, "LoRA"),
    (".hada_w1_a", Part::HadaA, "LoHa"),
    (".hada_w1_b", Part::HadaB, "LoHa"),
    (".hada_w2_a", Part::Other, "LoHa"),
    (".hada_w2_b", Part::Other, "LoHa"),
    (".hada_t1", Part::Other, "LoHa"),
    (".hada_t2", Part::Other, "LoHa"),
    (".lokr_w1", Part::Lokr(1, 0), "LoKr"),
    (".lokr_w1_a", Part::Lokr(1, 1), "LoKr"),
    (".lokr_w1_b", Part::Lokr(1, 2), "LoKr"),
    (".lokr_w2", Part::Lokr(2, 0), "LoKr"),
    (".lokr_w2_a", Part::Lokr(2, 1), "LoKr"),
    (".lokr_w2_b", Part::Lokr(2, 2), "LoKr"),
    (".lokr_t2", Part::Other, "LoKr"),
    (".oft_blocks", Part::Other, "OFT"),
    (".oft_diag", Part::Other, "OFT"),
    (".dora_scale", Part::Other, "DoRA"),
    (".diff", Part::Diff, "full difference"),
    (".diff_b", Part::Other, "full difference"),
];

/// Splits `layer.lora_down.weight` into the layer name and its part.
pub fn lora_part(name: &str) -> Option<(&str, Part, &'static str)> {
    let n = name.strip_suffix(".weight").unwrap_or(name);
    if let Some(hit) = PARTS.iter().find_map(|&(end, part, kind)| n.strip_suffix(end).map(|base| (base, part, kind))) {
        return Some(hit);
    }
    // XLabs Flux LoRAs: `double_blocks.0.processor.qkv_lora1.down`
    let (layer, part) = match n.strip_suffix(".down") {
        Some(l) => (l, Part::Down),
        None => (n.strip_suffix(".up")?, Part::Up),
    };
    let base = layer.strip_suffix("_lora1").or_else(|| layer.strip_suffix("_lora2"))?;
    Some((base, part, "LoRA"))
}

pub fn lora_modules(tensors: &[Tensor]) -> Vec<Module> {
    #[derive(Default)]
    struct Acc {
        m: Module,
        factor_in: [Option<u64>; 2],
        factor_out: [Option<u64>; 2],
    }
    let mut map: BTreeMap<&str, Acc> = BTreeMap::new();
    for t in tensors {
        let Some((base, part, _)) = lora_part(&t.name) else { continue };
        let a = map.entry(base).or_default();
        let (first, second) = (t.shape.first().copied(), in_dim(&t.shape));
        match part {
            Part::Down | Part::HadaB => {
                a.m.input = second;
                a.m.rank = first;
            }
            Part::Up | Part::HadaA => a.m.output = first,
            Part::Diff => {
                a.m.input = second;
                a.m.output = first;
            }
            Part::Lokr(f, piece) => {
                let i = f as usize - 1;
                if piece != 1 {
                    a.factor_in[i] = second;
                }
                if piece != 2 {
                    a.factor_out[i] = first;
                }
                if piece == 2 {
                    a.m.rank = first;
                }
            }
            Part::Other => {}
        }
    }
    map.into_iter()
        .map(|(base, mut a)| {
            if let [Some(x), Some(y)] = a.factor_in {
                a.m.input = Some(x.saturating_mul(y));
            }
            if let [Some(x), Some(y)] = a.factor_out {
                a.m.output = Some(x.saturating_mul(y));
            }
            a.m.name = canon(base);
            a.m
        })
        .collect()
}

struct Names<'a>(&'a [Module]);

impl Names<'_> {
    fn has(&self, s: &str) -> bool {
        self.0.iter().any(|m| m.name.contains(s))
    }
    fn ends(&self, s: &str) -> bool {
        self.0.iter().any(|m| m.name.ends_with(s))
    }
    fn find(&self, within: &str, end: &str) -> Option<&Module> {
        self.0.iter().find(|m| m.name.ends_with(end) && m.name.contains(within) && m.input.is_some())
    }
    fn input(&self, within: &str, end: &str) -> Option<u64> {
        self.find(within, end).and_then(|m| m.input)
    }
    /// Highest block number after `s`, e.g. `double_blocks_` -> 18.
    fn last(&self, s: &str) -> Option<u64> {
        self.0
            .iter()
            .filter_map(|m| {
                let rest = &m.name[m.name.find(s)? + s.len()..];
                rest.split('_').next()?.parse().ok()
            })
            .max()
    }
}

fn is_unet(name: &str) -> bool {
    ["input_blocks_", "output_blocks_", "middle_block_", "down_blocks_", "up_blocks_", "mid_block_"].iter().any(|s| name.contains(s))
}

/// `full` = a complete model rather than a LoRA; only then is a *missing*
/// layer meaningful.
pub fn detect(modules: &[Module], full: bool) -> Option<Base> {
    let n = Names(modules);
    let found = |name: &str, reason: String| Some(Base { name: name.to_string(), reason });
    let size = |d: Option<u64>| d.map_or_else(|| "size unknown".to_string(), |d| format!("size {d}"));

    // --- transformer models with their own block names ---
    if n.has("double_stream_blocks_") && n.has("single_stream_blocks_") {
        return found("HiDream", "HiDream double/single stream blocks".into());
    }
    if n.has("double_blocks_") || n.has("single_blocks_") || n.has("single_transformer_blocks_") {
        return flux_like(&n, full);
    }
    if n.has("joint_blocks_") {
        let d = n.input("x_block", "attn_qkv").or_else(|| n.input("context_block", "attn_qkv"));
        let name = match d {
            Some(2432) => "SD3.5 Large",
            Some(1536) if n.has("x_block_attn2") => "SD3.5 Medium",
            Some(1536) if full => "SD3 Medium",
            _ => "SD3 / SD3.5",
        };
        return found(name, format!("SD3 joint blocks, {}", size(d)));
    }
    if n.has("double_layers_") && n.has("single_layers_") {
        return found("AuraFlow", "AuraFlow double/single layers".into());
    }
    if n.has("ref_image_refiner_") || n.has("ref_image_patch_embedder") {
        return found("OmniGen2", "OmniGen2 reference image layers".into());
    }
    if !n.has("self_attn") && n.has("layers_") && (n.has("_attention_") || n.has("_feed_forward_") || n.has("_refiner_")) {
        let d = n
            .input("layers_", "attention_qkv")
            .or_else(|| n.input("layers_", "attention_to_q"))
            .or_else(|| n.input("layers_", "feed_forward_w1"));
        match d {
            Some(3840) => return found("Z-Image", "single-stream layers, size 3840".into()),
            Some(2304) => return found("Lumina 2", "single-stream layers, size 2304".into()),
            _ => {}
        }
    }
    if n.has("llm_adapter_") {
        return found("Anima", "Cosmos-type blocks with an LLM adapter".into());
    }
    if n.has("adaln_modulation_cross_attn") || (n.has("blocks_") && (n.ends("cross_attn_q_proj") || n.ends("cross_attn_output_proj"))) {
        return found(if full { "Cosmos-Predict2" } else { "Cosmos-Predict2 / Anima" }, "Cosmos cross-attention blocks".into());
    }
    if n.has("t5_yproj") || n.has("attn_qkv_x") {
        return found("Mochi", "Mochi video blocks".into());
    }
    if n.has("lyric_") {
        return found("ACE-Step (audio)", "lyric layers".into());
    }
    if n.has("clip_txt_pooled_mapper") || n.has("clip_txt_mapper") || n.has("effnet_mapper") {
        return found("Stable Cascade", "Cascade condition mappers".into());
    }
    if n.ends("cross_attn_kv_linear") {
        return found("PixArt", "PixArt cross-attention layers".into());
    }

    // --- Wan (original and diffusers names) ---
    let wan_original = n.ends("cross_attn_k") && n.has("blocks_");
    let wan_self = n.ends("self_attn_q") && n.has("blocks_");
    let wan_diffusers = !n.has("transformer_blocks_") && !modules.iter().any(|m| is_unet(&m.name)) && n.has("blocks_") && n.ends("attn1_to_q");
    if wan_original || wan_self || wan_diffusers {
        let d = n
            .input("blocks_", "self_attn_q")
            .or_else(|| n.input("blocks_", "cross_attn_q"))
            .or_else(|| n.input("blocks_", "attn1_to_q"));
        let mut name = match d {
            Some(5120) => "Wan 2.1 / 2.2 14B",
            Some(3072) => "Wan 2.2 5B",
            Some(1536) => "Wan 2.1 1.3B",
            _ => "Wan",
        }
        .to_string();
        if n.has("vace_") {
            name += " VACE";
        } else if n.has("cross_attn_k_img") || n.has("add_k_proj") || n.input("", "patch_embedding") == Some(36) {
            name += " I2V";
        } else if full && d == Some(5120) && n.input("", "patch_embedding") == Some(16) {
            name += " T2V";
        }
        return found(&name, format!("Wan blocks, {}", size(d)));
    }

    // --- diffusers-style `transformer_blocks` without U-Net blocks ---
    let unet = modules.iter().any(|m| is_unet(&m.name));
    if !unet && n.has("transformer_blocks_") {
        if n.has("_img_mlp_") || n.has("_txt_mlp_") || n.has("_img_mod_") || n.has("_txt_mod_") {
            return found("Qwen-Image", "separate image and text MLP layers".into());
        }
        if n.has("attn_add_q_proj") || n.has("attn_add_k_proj") || n.has("attn_to_add_out") {
            let d = n.input("transformer_blocks_", "attn_add_q_proj").or_else(|| n.input("transformer_blocks_", "attn_add_k_proj"));
            return match (d, n.last("transformer_blocks_")) {
                (Some(3072), Some(19..)) => found("Qwen-Image", "60 joint blocks, size 3072".into()),
                (Some(3072), _) => found("Flux.1 or Qwen-Image", "joint blocks, size 3072".into()),
                (Some(2432), _) => found("SD3.5 Large", "joint blocks, size 2432".into()),
                (Some(1536), _) => found("SD3 / SD3.5 Medium", "joint blocks, size 1536".into()),
                _ => None,
            };
        }
        if n.ends("attn1_to_q") {
            let d = n.input("transformer_blocks_", "attn1_to_q");
            return match d {
                Some(4096) if n.has("audio_") => found("LTX-2", "LTX video and audio blocks, size 4096".into()),
                Some(4096) => found("LTX-Video 13B / LTX-2", "LTX video blocks, size 4096".into()),
                Some(2048) => found("LTX-Video", "LTX video blocks, size 2048".into()),
                Some(1152) => found("PixArt", "transformer blocks, size 1152".into()),
                _ => None,
            };
        }
    }

    // --- U-Nets: the text input size tells the generations apart ---
    if unet {
        let ctx = modules.iter().find(|m| is_unet(&m.name) && m.name.ends_with("attn2_to_k") && m.input.is_some()).and_then(|m| m.input);
        let reason = |d: u64| format!("U-Net with text input size {d}");
        let mut b = match ctx {
            Some(1024) if n.has("time_stack") => found("Stable Video Diffusion", "U-Net with time layers".into()),
            Some(768) => found("SD 1.5", reason(768)),
            Some(1024) => found("SD 2.x", reason(1024)),
            Some(1280) => found("SDXL Refiner", reason(1280)),
            Some(2048) => found("SDXL", reason(2048)),
            _ if n.has("lora_te2_") => found("SDXL", "trained with two text encoders".into()),
            _ => None,
        }?;
        let first = n.input("", "input_blocks_0_0").or_else(|| n.input("", "conv_in"));
        match first {
            Some(9) => b.name += " Inpainting",
            Some(8) if b.name.starts_with("SD ") => b.name += " Pix2Pix",
            _ => {}
        }
        if modules.iter().any(|m| m.name.ends_with("v_pred")) {
            b.name += " (v-prediction)";
        }
        return Some(b);
    }
    if n.has("lora_te2_") {
        return found("SDXL", "two text encoders".into());
    }
    None
}

/// Flux.1, Flux.2, Chroma and HunyuanVideo share the double/single block names.
fn flux_like(n: &Names, full: bool) -> Option<Base> {
    let found = |name: &str, reason: String| Some(Base { name: name.to_string(), reason });
    // Flux.1 has 19 double and 38 single blocks, HunyuanVideo 20 and 40.
    if n.has("individual_token_refiner") || n.last("double_blocks_") >= Some(19) || n.last("single_blocks_") == Some(39) {
        let name = if n.has("byt5_in") {
            "HunyuanVideo 1.5 / HunyuanImage 2.1"
        } else if n.has("clean_x_embedder") {
            "HunyuanVideo (FramePack)"
        } else {
            "HunyuanVideo"
        };
        return found(name, "Hunyuan double/single blocks".into());
    }
    if n.has("distilled_guidance_layer") {
        return found("Chroma", "Flux-type blocks with Chroma's guidance layer".into());
    }
    let single = n.find("single_blocks_", "_linear1");
    let mlp = n.find("double_blocks_", "img_mlp_0");
    let hidden = single
        .or(mlp)
        .and_then(|m| m.input)
        .or_else(|| n.input("double_blocks_", "img_attn_qkv"))
        .or_else(|| n.input("double_blocks_", "img_attn_proj"))
        .or_else(|| n.input("transformer_blocks_", "attn_to_q"))
        .or_else(|| n.input("single_transformer_blocks_", "attn_to_qkv_mlp_proj"))
        .or_else(|| n.input("single_transformer_blocks_", "proj_mlp"));
    let ratio = |m: Option<&Module>| m.and_then(|m| Some(m.output? / m.input?.max(1)));
    let flux2 = ratio(single) == Some(9)
        || ratio(mlp) == Some(6)
        || n.has("to_qkv_mlp_proj")
        || n.has("double_stream_modulation")
        || matches!(hidden, Some(6144 | 4096));
    if flux2 {
        let name = match hidden {
            Some(6144) => "Flux.2 dev",
            Some(4096) => "Flux.2 Klein 9B",
            Some(3072) => "Flux.2 Klein 4B",
            _ => "Flux.2",
        };
        return found(name, format!("Flux.2 blocks, size {}", hidden.unwrap_or(0)));
    }
    if hidden.is_some_and(|h| h != 3072) {
        return None;
    }
    let name = match (full, n.input("", "img_in").or_else(|| n.input("", "x_embedder"))) {
        (true, Some(384)) => "Flux.1 Fill",
        (true, Some(128)) => "Flux.1 Canny/Depth",
        (true, _) if n.has("guidance_in") || n.has("guidance_embedder") => "Flux.1 dev",
        (true, _) => "Flux.1 schnell",
        _ => "Flux.1",
    };
    found(name, "Flux double/single blocks, size 3072".into())
}
