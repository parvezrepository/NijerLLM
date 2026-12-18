# NijerLLM — A From-Scratch Bangla Small Language Model

**NijerLLM** is an educational, from-scratch Bangla autoregressive Small Language Model (**13.80M parameters**) implemented in PyTorch without any pre-built Hugging Face transformer classes or LLM frameworks. Every core building block—token embeddings, learned positional embeddings, causal multi-head self-attention, residual connections, feed-forward blocks, mixed-precision training, and sampling—is written explicitly from first principles.

> **Honest Limitations:** NijerLLM is strictly a learning project and **not** a ChatGPT alternative or factual assistant. At 13.80M parameters trained for 5,000 steps on a single consumer GPU, it captures Bangla sentence rhythm and Wikipedia-style phrasing, but it cannot answer instructions, often hallucinates facts, and may repeat phrases at low sampling temperatures.

---

## Why This Project?

Modern LLM libraries make it easy to call `.from_pretrained()`, but hiding the internals makes it hard to truly understand how transformers work. NijerLLM was built step-by-step from Phase 0 to Phase 6 to understand:

1. How raw Wikipedia XML dumps are cleaned into a high-signal corpus.
2. How Byte-Level BPE tokenization handles Bangla Unicode and conjuncts without `<unk>` tokens.
3. How Query, Key, Value, causal masking, and multi-head attention work inside a decoder-only GPT block.
4. How to fit training comfortably inside **6GB VRAM** using `fp16` mixed precision and weight tying.
5. How `temperature` and `top-k` sampling trade off safety vs. creativity during CPU inference.

> **Learners Guide (English & Bengali):** All 16 core concepts (from Language Model & BPE to Attention, Backpropagation & Sampling) are explained step-by-step with examples and code links in [`CONCEPTS_EN.md`](CONCEPTS_EN.md) (English) and [`CONCEPTS_BN.md`](CONCEPTS_BN.md) (বাংলা).

---

## Model Architecture

NijerLLM is a 6-layer decoder-only GPT (`vocab_size=8000`, `context_length=256`, `n_embd=384`, `n_head=6`, `n_layer=6`, `dropout=0.1`).

```mermaid
flowchart TD
    A["Input Token IDs (B, T)"] --> B["Token Embedding (8000 x 384)"]
    P["Positions 0..T-1"] --> C["Positional Embedding (256 x 384)"]
    B --> D["Add + Dropout"]
    C --> D
    D --> E["6x Transformer Block"]
    subgraph Block["Each Transformer Block"]
        direction TB
        N1["LayerNorm"] --> ATTN["Causal Multi-Head Attention (6 heads, tril mask)"]
        ATTN --> R1["Residual Add (x + attn)"]
        R1 --> N2["LayerNorm"]
        N2 --> MLP["Feed-Forward MLP (384 -> 1536 -> 384, GELU)"]
        MLP --> R2["Residual Add (x + mlp)"]
    end
    E --> F["Final LayerNorm"]
    F --> G["Weight-Tied LM Head (384 -> 8000)"]
    G --> H["Logits (B, T, 8000)"]
```

### Exact Parameter Breakdown

| Component | Shape / Config | Parameters |
| --- | --- | ---: |
| Token Embedding (`token_emb`) | `8000 × 384` | 3,072,000 |
| Positional Embedding (`pos_emb`) | `256 × 384` | 98,304 |
| 6 × Transformer Blocks | `1,771,008` per block | 10,626,048 |
| Final LayerNorm (`ln_f`) | `384` | 768 |
| Output Head (`lm_head`) | Shared with `token_emb` (Weight Tying) | 0 (tied) |
| **Total Unique Parameters** | | **13,797,120 (13.80M)** |

---

## Dataset & Attribution

- **Source:** Official Bangla Wikipedia XML dump (`bnwiki-latest-pages-articles.xml.bz2`, 528.94 MB compressed).
- **License:** [Creative Commons Attribution-ShareAlike (CC BY-SA)](https://creativecommons.org/licenses/by-sa/4.0/) — full credit to Wikimedia / Bangla Wikipedia contributors.
- **Cleaning & Split (`src/prepare_data.py`):**
  - Stripped HTML tags, comments, `<ref>` blocks, nested `{{templates}}`, `{|tables|}`, `[[File:...]]` / category links, blank lines, short lines (`< 30` chars or `< 5` words), and English-dominant lines (`< 70%` Bangla characters).
  - Article-level **95% train / 5% validation** split to prevent data leakage.
- **Measured Corpus Statistics:**
  - Articles parsed: **193,381** (clean Bangla lines extracted from **184,773** articles)
  - Total clean size: **1010.34 MB** (`train.txt`: 958.99 MB | `val.txt`: 51.35 MB)
  - Total lines: **1,401,540** (`train`: 1,331,593 | `val`: 69,947)
  - Total words: **57,576,644** (`train`: 54,647,559 | `val`: 2,929,085)
  - Tokenized dataset (`data/train.bin`): **263,167,090 tokens** (Byte-Level BPE, vocab size **8,000**)
  - *Note:* A 20-line clean sample is included in [`data/sample_bn.txt`](data/sample_bn.txt). Full `train.txt` / `val.txt` / `.bin` files are excluded via `.gitignore`.

---

## Hardware & Training Results

- **Target Hardware:** NVIDIA GeForce GTX 1660 SUPER (6GB VRAM), AMD Ryzen 7 5700X, 16GB RAM.
- **Training Configuration (`src/train.py`):** `batch_size=32`, `context_length=256`, `fp16` mixed precision (`GradScaler`), `AdamW` (`max_lr=6e-4`, cosine decay to `6e-5`), `5,000` steps.
- **Measured GPU Usage:** Peak PyTorch VRAM **`2155.9 MB / 6144 MB`** (~2.11 GB).
- **Loss Progress:**
  - **Initial Validation Loss (Step 0):** `9.0700`
  - **Final Validation Loss (Step 5000):** **`1.8171`** (`train_loss` and `val_loss` decreased together with no overfitting)

![NijerLLM Training and Validation Loss](assets/loss.png)

---

## Repository Structure

```text
NijerLLM/
├── assets/
│   └── loss.png            # Train/validation loss curve (0–5000 steps)
├── checkpoints/            # Local model checkpoints (gitignored *.pt)
├── data/
│   ├── sample_bn.txt       # 20 clean sample Bangla lines
│   └── tokenizer.json      # Trained 8,000-vocab Byte-Level BPE tokenizer
├── src/
│   ├── verify_env.py       # Phase 0: Python, PyTorch & CUDA verification
│   ├── prepare_data.py     # Phase 1: Download, clean & split Bangla Wikipedia
│   ├── train_tokenizer.py  # Phase 2: Train & verify 8K Bangla BPE tokenizer
│   ├── model.py            # Phase 3: From-scratch NijerGPT architecture
│   ├── train.py            # Phase 4: fp16 training loop, checkpoints & loss plot
│   ├── generate.py         # Phase 5: CPU text generation & temperature comparison
│   └── app.py              # Phase 6: Streamlit web demo
├── .gitignore
├── CONCEPTS_BN.md          # Beginner-friendly Bengali guide to all 16 LLM concepts
├── CONCEPTS_EN.md          # Beginner-friendly English guide to all 16 LLM concepts
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Environment Setup
Install CUDA-enabled PyTorch first (matching your NVIDIA driver), then install dependencies:
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python src/verify_env.py
```

### 2. Data Preparation & Tokenizer
```powershell
python src/prepare_data.py
python src/train_tokenizer.py
```

### 3. Model Check & Training
```powershell
python src/model.py
python src/train.py --smoke-test        # Quick ~8 min verification run
python src/train.py --max-steps 5000    # Full GPU run (add --resume to continue)
```
Monitor GPU temperature and VRAM in a second terminal while training:
```powershell
nvidia-smi -l 2
```

### 4. Generate on CPU & Launch Web Demo
```powershell
python src/generate.py
python src/generate.py --prompt "বাংলাদেশের ইতিহাস অনেক সমৃদ্ধ" --temperature 0.7 --top-k 40
python -m streamlit run src/app.py
```

---

## Example CPU Outputs

Measured on CPU (8 PyTorch threads) from `checkpoints/ckpt_best.pt` (Step 5000):

- **Prompt:** `বাংলাদেশ দক্ষিণ এশিয়ার` (`top_k=40`)
  - **`temp = 0.3`** (`1.14s`, `87.4 tok/s`): *"বাংলাদেশ দক্ষিণ এশিয়ার মধ্যে একটি। / শাহানা বাংলাদেশের সাবেক সাবেক সাবেক সাবেক..."* — Safe, high-probability picks lead to repetition loops.
  - **`temp = 0.7`** (`0.65s`, `102.3 tok/s`): *"বাংলাদেশ দক্ষিণ এশিয়ার মধ্যে দুটি প্রশাসনিক অঞ্চল এবং দক্ষিণ আফ্রিকার পশ্চিম প্রবেশের অংশ হিসাবে প্রবেশ করা হয়েছিল।"* — Balanced fluency and grammatical Bangla structure (though factually hallucinated).
  - **`temp = 1.2`** (`1.10s`, `91.1 tok/s`): *"বাংলাদেশ দক্ষিণ এশিয়ার মধ্যে উত্তরাধিকারী জাতীয় চারজন মহারাষ্ট্র ভূমিবাজ, কুমাযোতুল্লী জাতিগত বিশিষ্ট কুমায়োতু।..."* — High creativity produces gibberish/invented words.

- **Prompt:** `বাংলাদেশের ইতিহাস অনেক সমৃদ্ধ` (`temp=0.7`, `top_k=40`, `1.26s`, `79.1 tok/s`):
  > *"বাংলাদেশের ইতিহাস অনেক সমৃদ্ধি পেয়েছিল। ২০১১৫ সালের ফেব্রুয়ারিতে, গির্জাটি জাপানের নেতৃত্বে, নির্মিত এই দিবসের কাছে দ্বিতীয় বিশ্বযুদ্ধের জন্য স্থির বিরুদ"*

---

## Pretrained Checkpoint Hosting

`checkpoints/ckpt_best.pt` is **~159.5 MB** (above GitHub's 100 MB file limit), so model checkpoints are excluded via `.gitignore` and hosted on Hugging Face Hub:

- **Hugging Face Model Repo:** https://huggingface.co/parvezrepository/NijerLLM
- **Direct Checkpoint Download (`ckpt_best.pt`):** https://huggingface.co/parvezrepository/NijerLLM/resolve/main/ckpt_best.pt

After cloning this repository, download `ckpt_best.pt` into `checkpoints/ckpt_best.pt`, then run `python src/generate.py` or `python -m streamlit run src/app.py`.

---

## Future Improvements

- Train for more steps (`20,000–50,000`) across the full 263M-token corpus so the model sees more diverse factual contexts.
- Add a **repetition penalty** during sampling to eliminate loops at low temperatures (`0.3`).
- Scale the architecture (e.g., `n_embd=512, n_layer=8`) using `--batch-size 16 --grad-accum 2` within the same 6GB VRAM budget.
- Experiment with instruction fine-tuning on curated Bangla Q&A pairs after pretraining.
