//! Text output for one file: Human, JSON and Markdown.

use crate::classify::{short, Info};
use crate::formats::human_size;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Human,
    Json,
    Markdown,
}

impl Format {
    pub fn from_index(i: i32) -> Self {
        match i {
            1 => Format::Json,
            2 => Format::Markdown,
            _ => Format::Human,
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "human" => Format::Human,
            "json" => Format::Json,
            "markdown" | "md" => Format::Markdown,
            _ => return None,
        })
    }
}

/// How much to print: the window shows a shortened version of long lists.
#[derive(Clone, Copy)]
pub struct Limits {
    pub tensors: usize,
    pub value: usize,
}

pub const FULL: Limits = Limits { tensors: usize::MAX, value: usize::MAX };
pub const SCREEN: Limits = Limits { tensors: 300, value: 1000 };

/// First line of saved reports; only files starting with it are overwritten.
pub const MARKER: &str = "<!-- ComfyCheckpoints -->";

const TRAINING: [(&str, &str); 14] = [
    ("modelspec.title", "Title"),
    ("modelspec.author", "Author"),
    ("modelspec.date", "Date"),
    ("modelspec.description", "Description"),
    ("modelspec.trigger_phrase", "Trigger words"),
    ("modelspec.usage_hint", "Usage hint"),
    ("ss_output_name", "Training name"),
    ("ss_sd_model_name", "Trained on"),
    ("ss_base_model_version", "Base version"),
    ("ss_network_dim", "Network rank"),
    ("ss_network_alpha", "Network alpha"),
    ("ss_resolution", "Resolution"),
    ("ss_num_epochs", "Epochs"),
    ("ss_steps", "Steps"),
];

/// Most frequent caption tags stored by kohya-style trainers.
pub fn top_tags(info: &Info, max: usize) -> Vec<(String, u64)> {
    let Some(Ok(Value::Object(sets))) = info.meta("ss_tag_frequency").map(serde_json::from_str::<Value>) else {
        return Vec::new();
    };
    let mut count: BTreeMap<String, u64> = BTreeMap::new();
    for tags in sets.values().filter_map(Value::as_object) {
        for (t, n) in tags {
            *count.entry(t.trim().to_string()).or_default() += n.as_u64().unwrap_or(0);
        }
    }
    let mut v: Vec<_> = count.into_iter().filter(|(t, _)| !t.is_empty()).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v.truncate(max);
    v
}

fn parameters(n: u64) -> String {
    match n {
        1_000_000_000.. => format!("{:.2} billion", n as f64 / 1e9),
        1_000_000.. => format!("{:.1} million", n as f64 / 1e6),
        _ => n.to_string(),
    }
}

fn summary(i: &Info) -> Vec<(&'static str, String)> {
    let kind = if i.detail.is_empty() { i.kind.label().to_string() } else { format!("{} ({})", i.kind.label(), i.detail) };
    let n = i.parameters();
    vec![
        ("Type", kind),
        ("Base model", i.base.clone()),
        ("Rank", i.rank.clone()),
        ("Format", i.container.label().to_string()),
        ("Precision", i.precision.clone()),
        ("Size", human_size(i.size)),
        ("Parameters", if n > 0 { parameters(n) } else { String::new() }),
        ("ComfyUI folder", i.kind.folder().map(|f| format!("models/{f}")).unwrap_or_default()),
    ]
    .into_iter()
    .filter(|(_, v)| !v.is_empty())
    .collect()
}

fn training(i: &Info) -> Vec<(&'static str, String)> {
    let mut v: Vec<(&str, String)> = TRAINING.iter().filter_map(|&(k, l)| i.meta(k).map(|v| (l, v.to_string()))).collect();
    let tags = top_tags(i, 30);
    if !tags.is_empty() {
        v.push(("Most used training tags", tags.iter().map(|(t, n)| format!("{t} ({n})")).collect::<Vec<_>>().join(", ")));
    }
    v
}

fn shape(s: &[u64]) -> String {
    s.iter().map(u64::to_string).collect::<Vec<_>>().join(" × ")
}

pub fn format(i: &Info, f: Format, lim: Limits) -> String {
    match f {
        Format::Json => to_json(i, lim),
        _ => to_text(i, f == Format::Markdown, lim),
    }
}

fn to_text(i: &Info, md: bool, lim: Limits) -> String {
    let name = i.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut o = String::new();
    // Text from a model file may contain backticks or line breaks.
    let code = |s: &str| format!("`{}`", s.replace('`', "'").replace(['\n', '\r'], " "));
    let field = |k: &str, v: &str| {
        let v = short(v, lim.value);
        if md {
            format!("- **{k}:** {}\n", v.replace(['\n', '\r'], " "))
        } else {
            format!("{k}: {v}\n")
        }
    };
    let heading = |t: &str| if md { format!("\n## {t}\n") } else { format!("\n{}\n", t.to_uppercase()) };

    if md {
        o += &format!("{MARKER}\n# {name}\n\n");
    } else {
        o += &format!("{name}\n\n");
    }
    for (k, v) in summary(i) {
        o += &field(k, &v);
    }
    if !i.warnings.is_empty() {
        o += &heading("Warnings");
        for w in &i.warnings {
            o += &format!("{} {w}\n", if md { "-" } else { "⚠" });
        }
    }
    if !i.reasons.is_empty() {
        o += &heading("Why");
        for r in &i.reasons {
            o += &format!("{} {r}\n", if md { "-" } else { "•" });
        }
    }
    let t = training(i);
    if !t.is_empty() {
        o += &heading("Training info");
        for (k, v) in t {
            o += &field(k, &v);
        }
    }
    if !i.metadata.is_empty() {
        o += &heading(&format!("Metadata ({})", i.metadata.len()));
        for (k, v) in &i.metadata {
            let v = short(v, lim.value.min(if md { 2000 } else { 300 }));
            o += &if md { format!("- {}: {}\n", code(k), code(&v)) } else { format!("{k}: {v}\n") };
        }
    }
    if !i.tensors.is_empty() {
        o += &heading(&format!("Tensors ({})", i.tensors.len()));
        for t in i.tensors.iter().take(lim.tensors) {
            let s = format!("{}  {}  [{}]", t.name, t.dtype, shape(&t.shape));
            o += &if md { format!("- {}\n", code(&s)) } else { format!("{s}\n") };
        }
        if i.tensors.len() > lim.tensors {
            o += &format!("… {} more; Copy and Save .md include all of them\n", i.tensors.len() - lim.tensors);
        }
    }
    o
}

fn to_json(i: &Info, lim: Limits) -> String {
    let meta: Map<String, Value> = i.metadata.iter().map(|(k, v)| (k.clone(), short(v, lim.value).into())).collect();
    let tensors: Vec<Value> =
        i.tensors.iter().take(lim.tensors).map(|t| json!({"name": t.name, "dtype": t.dtype, "shape": t.shape})).collect();
    let mut v = json!({
        "file": i.path.to_string_lossy(),
        "type": i.kind.label(),
        "detail": i.detail,
        "base_model": i.base,
        "rank": i.rank,
        "format": i.container.label(),
        "precision": i.precision,
        "size_bytes": i.size,
        "parameters": i.parameters(),
        "warnings": i.warnings,
        "reasons": i.reasons,
        "metadata": meta,
        "tensor_count": i.tensors.len(),
        "tensors": tensors,
    });
    if i.tensors.len() > lim.tensors {
        v["tensors_not_shown"] = (i.tensors.len() - lim.tensors).into();
    }
    serde_json::to_string_pretty(&v).unwrap_or_default()
}
