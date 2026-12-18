# NijerLLM — From-Scratch LLM Learning Guide (16 Core Concepts)

This guide is written for CSE students and beginners so anyone reading this repository can understand **how a Transformer Language Model works internally**—in plain English, with concrete examples and direct pointers to the code. *(For the Bengali version, see [`CONCEPTS_BN.md`](CONCEPTS_BN.md).)*

---

## 1. What Is a Language Model?
- **Simple Explanation:** A Language Model is a **"next-piece predictor."** Instead of looking up memorized answers, it reads the words so far and estimates the probability of every possible next piece.
- **Example:** *"Dhaka is the ___ of Bangladesh"* (in Bangla: *"ঢাকা বাংলাদেশের ___"*) — the model estimates:
  - *"রাজধানী"* (capital) → 85% probability
  - *"শহর"* (city) → 10% probability
  - *"আম"* (mango) → 0.0001% probability
- **Where in Code:** [`src/prepare_data.py`](src/prepare_data.py) (`clean_wiki_article`, `process_dump`) cleans the text corpus, and [`src/model.py`](src/model.py) (`NijerGPT.forward`) predicts next-token scores.

## 2. What Is a Token? (Why Not Characters, Why Not Whole Words?)
- **Simple Explanation:** Computers only compute with numbers, not raw text. A **token** is a small text chunk mapped to an integer ID.
  - **Why not single characters?** A single Bangla word like *"বাংলাদেশের"* breaks into many pieces, making sequences too long and forcing the model to work much harder to grasp meaning within a `256`-token context window.
  - **Why not whole words?** Bangla has rich word inflections (*"করা"*, *"করেছি"*, *"করব"*, *"করতেছিলাম"*). Treating every form as a separate entry requires a huge vocabulary (blowing up embedding memory past 6GB VRAM) and fails on any unseen word (`<unk>`).
  - **Subword Solution:** Common words stay whole; rare or complex words split into 2–3 meaningful pieces.
- **Example:** Our 8,000-vocab Byte-Level BPE tokenizer encodes `"ঢাকা বাংলাদেশের রাজধানী এবং একটি ঐতিহাসিক শহর।"` into **32 tokens**.
- **Where in Code:** [`src/train_tokenizer.py`](src/train_tokenizer.py) (`train_bpe_tokenizer`, `verify_roundtrip`).

## 3. BPE (Byte Pair Encoding) — Step-by-Step Toy Example
- **Simple Explanation:** BPE builds a vocabulary by repeatedly finding the **most frequent adjacent pair** of symbols in the training text and merging them into a new token.
- **Hand-Traced Example:** Suppose our tiny dataset has 4 words (starting as separate characters):
  - `c a t` (5 times), `c a r` (4 times), `c m t` (2 times), `s a t` (1 time)
  - **Step 1:** Count adjacent pairs → `(c, a)` appears `5 + 4 = 9` times (highest!), `(a, t)` appears `6` times. So BPE merges `(c, a)` into a new token **`ca`**. Dataset becomes: `ca t` (5), `ca r` (4), `c m t` (2), `s a t` (1).
  - **Step 2:** Count pairs again → `(ca, t)` appears `5` times (highest!) → merge into **`cat`**.
- Repeating this up to **8,000 tokens** on Bangla Wikipedia produces our Byte-Level BPE vocabulary (with zero `<unk>` tokens even for Bangla conjuncts).
- **Where in Code:** [`src/train_tokenizer.py`](src/train_tokenizer.py) (`train_bpe_tokenizer`).

## 4. Embedding (A Numerical Address for Meaning)
- **Simple Explanation:** A raw token ID like `1063` tells the model nothing about similarity. An **embedding** turns each token ID into a list of 384 numbers (a vector) so tokens with related meanings sit close together in vector space.
- **Example:** Vectors for `"ঢাকা"` and `"চট্টগ্রাম"` end up closer to each other than to `"আকাশ"`.
- **Where in Code:** [`src/model.py`](src/model.py) (`NijerGPT.token_emb`).

## 5. Positional Embedding (Understanding Word Order)
- **Simple Explanation:** Token vectors alone are order-blind. A **positional embedding** adds another 384-number vector for each position (`0, 1, ..., 255`) so word order changes the representation.
- **Example:** *"Dog bites man"* vs. *"Man bites dog"* (in Bangla: *"কুকুর মানুষকে কামড়ায়"* vs. *"মানুষ কুকুরকে কামড়ায়"*) share almost the same words, yet swapped positions invert the meaning.
- **Where in Code:** [`src/model.py`](src/model.py) (`NijerGPT.pos_emb` and `tok_vecs + pos_vecs`).

## 6. Attention — Query, Key, and Value Explained Simply
- **Simple Explanation:** Self-attention lets every token look at earlier tokens and decide whose information matters most right now.
  - **Query (Q):** What am I looking for?
  - **Key (K):** What label/identity do I advertise to others?
  - **Value (V):** What actual content do I pass along if matched?
- **Example:** In *"Rahim is playing because **he** is not tired"*, the Query of *"he"* searches for a person, matches the Key of *"Rahim"*, and pulls in *"Rahim"*'s Value.
- **Where in Code:** [`src/model.py`](src/model.py) (`CausalSelfAttention.qkv_proj` and `CausalSelfAttention.forward`).

## 7. Causal Mask (No Peeking at the Future)
- **Simple Explanation:** During training, position `t` must only see tokens `0..t`—never future tokens `t+1..T`, otherwise the model would simply copy the answer like cheating on a test.
- **Example:** At *"বাংলাদেশের"* in *"ঢাকা বাংলাদেশের রাজধানী"*, future scores are filled with `-inf` so after softmax their attention weight becomes exactly `0.0`.
- **Where in Code:** [`src/model.py`](src/model.py) (`CausalSelfAttention.causal_mask` and `scores.masked_fill(mask_slice == 0, float("-inf"))`).

## 8. Multi-Head Attention (Looking in Multiple Ways at Once)
- **Simple Explanation:** Instead of one attention pattern, we split the 384 dimensions into **6 parallel heads** (`head_dim = 64` each). One head can track grammar, another pronoun references, and another local phrasing simultaneously.
- **Where in Code:** [`src/model.py`](src/model.py) (`CausalSelfAttention`, `n_head = 6`, `head_dim = 64`).

## 9. Transformer Block (Attention + Feed-Forward + Residual + LayerNorm)
- **Simple Explanation:** Each of the 6 blocks combines four operations:
  1. `LayerNorm`: Keeps activations numerically stable.
  2. `CausalSelfAttention`: Tokens communicate with earlier tokens.
  3. `FeedForward`: Each token independently processes what it gathered (`384 → 1536 → 384`).
  4. **Why Residual Connections (`x + ...`)?** Adding the input `x` back around each sub-layer creates a direct highway so information and gradients don't vanish across deep layers.
- **Where in Code:** [`src/model.py`](src/model.py) (`TransformerBlock`, `FeedForward`).

## 10. Logits and Softmax
- **Simple Explanation:** At the end, `lm_head` produces one raw score per vocabulary token (`8,000` scores)—these are **logits**. **Softmax** turns those raw scores into probabilities between `0` and `1` that sum to `1.0`.
- **Where in Code:** [`src/model.py`](src/model.py) (`NijerGPT.lm_head`, `torch.softmax(...)`).

## 11. Loss (Cross-Entropy) — Measuring Mistakes
- **Simple Explanation:** **Cross-entropy loss** measures how surprised the model is by the true next token. Higher confidence in the right token means lower loss—so **falling loss = learning**.
- **Example:** Our model started at `9.0700` validation loss (pure random guessing across 8,000 tokens) and dropped to **`1.8171`** after 5,000 steps.
- **Where in Code:** [`src/model.py`](src/model.py) (`F.cross_entropy`).

## 12. Backpropagation and Optimizer
- **Simple Explanation:**
  - **Backpropagation (`backward()`):** Walks backward from the loss to compute how much each of the 13.80M weights contributed to the error.
  - **Optimizer (`AdamW` + `step()`):** Actually nudges every weight in the direction that reduces future error.
- **Where in Code:** [`src/train.py`](src/train.py) (`scaler.scale(loss).backward()`, `scaler.step(optimizer)`).

## 13. Batch, Epoch, and Learning Rate
- **Batch Size:** How many sequences are processed per update (`batch=32`, `context=256` = `8,192` tokens/step). If VRAM is tight, **Gradient Accumulation** sums gradients over smaller micro-batches before updating.
- **Epoch:** One complete pass over the entire training dataset.
- **Learning Rate (LR):** Step size for weight updates—we warm up linearly, then decay smoothly with a cosine schedule.
- **Where in Code:** [`src/train.py`](src/train.py) (`get_batch`, `get_lr`, `grad_accum`).

## 14. Overfitting (Memorizing vs. Learning)
- **Simple Explanation:** If `train_loss` keeps falling while unseen `val_loss` starts rising, the model is memorizing (**overfitting**) rather than generalizing. In our 5,000-step run, `train_loss` and `val_loss` fell together (`9.07 → 1.82`), showing clean learning without overfitting.
- **Where in Code:** [`src/train.py`](src/train.py) (`estimate_loss`, `assets/loss.png`).

## 15. Temperature and Sampling (Top-k)
- **Simple Explanation:** Controls creativity vs. safety at generation time:
  - **Low temperature (`0.3`):** Plays it very safe, often causing repetition loops.
  - **Medium temperature (`0.7`):** Best balance of fluency and variety.
  - **High temperature (`1.2`):** Flattens probabilities, leading to creative or gibberish words.
  - **Top-k (`40`):** Keeps only the top 40 most likely next tokens before sampling so completely implausible tokens are filtered out.
- **Where in Code:** [`src/generate.py`](src/generate.py) (`generate_text`) and [`src/app.py`](src/app.py).

## 16. Checkpointing (Pause and Resume Training)
- **Simple Explanation:** Saving model weights, optimizer state, scaler state, step number, and loss history every `N` steps (and on `Ctrl+C`) lets you stop training anytime and resume cleanly with `--resume`.
- **Where in Code:** [`src/train.py`](src/train.py) (`save_checkpoint`, `--resume`).
