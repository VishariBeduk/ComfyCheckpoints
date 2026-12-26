# ComfyCheckpoints

Desktop app (Rust + Slint) that shows what your model files are: checkpoint, LoRA, VAE, embedding and more, plus the
base model (SD 1.5, SDXL, Flux, Wan, ...). It runs on its own; Python and ComfyUI are not needed.

It reads only the header of each file, never the weights. It never moves, renames or deletes models and doesn't use
the internet.

| Pane | Content |
|------|---------|
| left | folder tree with model files |
| upper right | every model file in the selected folder **and its sub-folders**; click a heading to sort, use the text or type filter to narrow down |
| lower right | details: type, base model, LoRA rank, matching ComfyUI folder, the reasons, training info, metadata, tensors. Human / JSON / Markdown, **Copy**, **Save .md** (writes `<file name>.md` next to the model) |

## Network folders
A drive letter is not needed. Any of these works:
* **Open…** (or `Ctrl+O`) and pick the folder under *Network*
* copy the path, e.g. `\\server\share\models`, and click **Paste path**; `\\server` alone shows its shares
* `comfy-checkpoints \\server\share\models`, for example in a shortcut

Opened servers stay in the tree until you close the app. If a server asks for a password, open it once in Windows
Explorer first.

## Formats
`.safetensors`, `.gguf` and PyTorch `.ckpt`, `.pt`, `.pth`, `.bin`. The content decides, not the extension.

PyTorch files can contain commands that run when Python loads them. This app only decodes their structure and runs
nothing. It warns about references to code that model files don't need. **No warning is not proof that a file is safe.**

## What it can and can't tell
* The type comes from layer names and sizes, never from the file or folder name. **Why** in the details shows the evidence.
* "Checkpoint" = diffusion model plus VAE and/or text encoder. "Diffusion model" = without those; ComfyUI loads it from another folder.
* A base model marked **(metadata)** is what the author wrote, not confirmed by the layers.
* Fine-tunes have the same layers as their base: Pony, Illustrious and Turbo models show as SDXL. The same goes for SD 1.5 and SDXL VAEs, and for Wan 2.1 and 2.2 14B.
* The warning "cut off" means that the file is smaller than its header says: an incomplete download.

## Build and run
Needs Rust; on Windows also Visual Studio (or Build Tools) with **Desktop development with C++**.
```
cargo build --release            # target\release\comfy-checkpoints.exe, a single file you can copy anywhere
cargo run --release -- D:\Models
cargo test
```
Start folder: the command-line argument, else a path on the clipboard, else a folder dialog.

Without a window:
```
comfy-checkpoints --dump D:\Models > list.tsv                 # one tab-separated line per file
comfy-checkpoints --dump model.safetensors json > model.json  # human, json or markdown
```
The release version has no console on Windows, so redirect the output as shown, or use `cargo run -- --dump ...`.

## Keys
| Key | Action |
|-----|--------|
| Tab | switch between tree and list |
| ↑ ↓ PgUp PgDn Home End | move the selection |
| ← → Enter | collapse / expand folders in the tree |
| Ctrl+F, Esc | filter / clear the filter |
| 1 2 3 | Human / JSON / Markdown |
| Ctrl+O | choose a folder |
| Ctrl+V | go to the path on the clipboard |
| F5 | scan again |
| F11 | full screen |

Right-click a file or folder for **Copy path** and **Open in file manager**.

## Source
`formats/` file readers · `base.rs` model families · `classify.rs` file types · `report.rs` text output · `scan.rs`
folder scan · `tests.rs` whole-file tests. `tree.rs`, `startup.rs` and the UI widgets come from ComfyPrompt. `network.rs` lists
network shares.
