"""
NijerLLM Phase 3 মডেলের আর্কিটেকচার (সম্পূর্ণ শূন্য থেকে লেখা ছোট GPT)।
কোনো Hugging Face বা তৈরি Transformer ক্লাস ছাড়াই শুধু PyTorch nn.Module দিয়ে Embedding, Causal Multi-Head Attention,
Transformer Block ও Output Head তৈরি করে এবং এলোমেলো ইনপুটে (batch, time, vocab) আকার ও প্যারামিটার সংখ্যা যাচাই করে।
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def configure_utf8_output() -> None:
    """Configure stdout and stderr to UTF-8 so Bangla text prints safely on Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


@dataclass
class GPTConfig:
    """Hyperparameters for NijerLLM small GPT model."""

    vocab_size: int = 8000
    context_length: int = 256
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention written from scratch with explicit Q, K, V and tril mask."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError(
                f"n_embd ({config.n_embd}) অবশ্যই n_head ({config.n_head}) দিয়ে নিঃশেষে বিভাজ্য হতে হবে।"
            )

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # প্রতিটি টোকেনের জন্য একসাথে Query (Q), Key (K), এবং Value (V) ভেক্টর তৈরি করা হচ্ছে
        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        # সব হেডের ফলাফল আবার একত্র করে মূল embedding আকারে ফেরত আনার প্রজেকশন
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask (নিচের ত্রিভুজ ১, উপরের ত্রিভুজ ০): ভবিষ্যতের টোকেন দেখা নিষিদ্ধ (নকল বন্ধ)
        causal_mask = torch.tril(torch.ones(config.context_length, config.context_length))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, config.context_length, config.context_length))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, emb_dim = x.shape

        # (B, T, C) -> (B, T, 3*C) এবং তারপর Q, K, V-তে ভাগ করা
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # একাধিক হেডে ভাগ করা: (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        # Attention স্কোর: Q ও K^T গুণ করে sqrt(head_dim) দিয়ে ভাগ (যাতে softmax হঠাৎ চরম না হয়ে যায়)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # ভবিষ্যতের অবস্থানগুলোতে -inf বসানো, যাতে softmax-এর পর তাদের গুরুত্ব ঠিক 0.0 হয়
        mask_slice = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(mask_slice == 0, float("-inf"))

        # Softmax দিয়ে স্কোরগুলোকে সম্ভাবনার ওজনে (যোগফল = ১) রূপান্তর
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # ওজন অনুযায়ী Value (V) মিশিয়ে প্রতিটি টোকেনের নতুন অর্থ তৈরি: (B, n_head, T, head_dim)
        out = attn_weights @ v

        # সব হেড আবার জোড়া লাগিয়ে (B, T, C) আকারে আনা
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, emb_dim)
        out = self.resid_dropout(self.out_proj(out))
        return out


class FeedForward(nn.Module):
    """Position-wise MLP block (4x expansion with GELU activation)."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        # প্রতিটি টোকেনের তথ্য আলাদাভাবে আরও গভীরভাবে প্রক্রিয়া করতে ৪ গুণ বড় হিডেন লেয়ার
        self.fc_in = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc_in(x)
        x = self.act(x)
        x = self.fc_out(x)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """Single Pre-Norm Transformer block: LayerNorm + Attention + Residual, then LayerNorm + MLP + Residual."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual connection (x + ...): পুরনো তথ্য সরাসরি সামনে পাঠায়, যাতে গভীর নেটওয়ার্কে শেখার সিগন্যাল হারিয়ে না যায়
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class NijerGPT(nn.Module):
    """From-scratch GPT-style autoregressive Bangla language model."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        # ১. Token Embedding: প্রতিটি token ID-কে n_embd সংখ্যার একটি ভেক্টরে রূপান্তর
        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        # ২. Positional Embedding: বাক্যে token-টি কত নম্বর অবস্থানে আছে তা শেখানো
        self.pos_emb = nn.Embedding(config.context_length, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

        # ৩. Nটি Transformer Block পরপর সাজানো
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        # ৪. চূড়ান্ত LayerNorm ও Output Head (ভোকাবুলারির সব শব্দের ওপর logits)
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: ইনপুট token_emb আর আউটপুট lm_head একই ওজন শেয়ার করে (প্যারামিটার বাঁচে ও শেখা দ্রুত হয়)
        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize Linear and Embedding weights for stable early training."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_len = idx.shape
        if seq_len > self.config.context_length:
            raise ValueError(
                f"ইনপুট দৈর্ঘ্য ({seq_len}) মডেলের সর্বোচ্চ context_length ({self.config.context_length})-এর চেয়ে বড় হতে পারবে না।"
            )

        # ০ থেকে seq_len - 1 পর্যন্ত অবস্থানের সূচক (0, 1, 2, ..., T-1)
        positions = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)

        tok_vecs = self.token_emb(idx)       # (B, T, C)
        pos_vecs = self.pos_emb(positions) # (T, C)
        x = self.drop(tok_vecs + pos_vecs) # (B, T, C)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        # Logits: প্রতিটি অবস্থানের জন্য ভোকাবুলারির ৮,০০০ টোকেনের কাঁচা স্কোর -> (B, T, vocab_size)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    def count_parameters(self) -> dict[str, int]:
        """Compute exact parameter counts per component (counting shared weights once)."""
        # যেহেতু lm_head.weight এবং token_emb.weight একই টেনসর, তাই unique প্যারামিটার আলাদাভাবে গোনা হচ্ছে
        unique_total = sum(p.numel() for p in self.parameters())
        token_emb_params = self.token_emb.weight.numel()
        pos_emb_params = self.pos_emb.weight.numel()
        blocks_params = sum(p.numel() for p in self.blocks.parameters())
        ln_f_params = sum(p.numel() for p in self.ln_f.parameters())

        return {
            "token_emb": token_emb_params,
            "pos_emb": pos_emb_params,
            "blocks_total": blocks_params,
            "per_block": blocks_params // len(self.blocks),
            "ln_f": ln_f_params,
            "unique_total": unique_total,
        }


def run_phase3_verification() -> int:
    """Instantiate NijerGPT, print exact parameter math, and verify output shape on random input."""
    configure_utf8_output()

    config = GPTConfig()
    model = NijerGPT(config)
    counts = model.count_parameters()

    print("=== NijerLLM Phase 3 Model Architecture & Parameter Report ===")
    print(
        f"Config: vocab={config.vocab_size}, context={config.context_length}, "
        f"dim={config.n_embd}, heads={config.n_head}, layers={config.n_layer}"
    )
    print("\n--- অংশভিত্তিক আসল Parameter হিসাব ---")
    print(f"Token Embedding  ({config.vocab_size} x {config.n_embd})  : {counts['token_emb']:,}")
    print(f"Positional Emb   ({config.context_length} x {config.n_embd})   : {counts['pos_emb']:,}")
    print(f"১টি Transformer Block        : {counts['per_block']:,}")
    print(f"{config.n_layer}টি Transformer Block মোট    : {counts['blocks_total']:,}")
    print(f"Final LayerNorm              : {counts['ln_f']:,}")
    print("Output Head (lm_head)        : token_emb-এর সাথে শেয়ার্ড (Weight Tying)")
    print(f"মোট Unique Parameters        : {counts['unique_total']:,} ({counts['unique_total'] / 1e6:.2f} M)")

    # এলোমেলো ইনপুট (random token IDs) দিয়ে আকার পরীক্ষা
    batch_size = 2
    seq_len = 32
    dummy_input = torch.randint(0, config.vocab_size, (batch_size, seq_len), dtype=torch.long)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    dummy_input = dummy_input.to(device)

    model.eval()
    with torch.no_grad():
        logits, _ = model(dummy_input)
        probs = torch.softmax(logits[0, -1], dim=-1)

    expected_shape = (batch_size, seq_len, config.vocab_size)
    shape_ok = tuple(logits.shape) == expected_shape
    prob_sum = float(probs.sum().item())

    print("\n--- এলোমেলো Input দিয়ে আকার যাচাই ---")
    print(f"ডিভাইস           : {device}")
    print(f"Input shape      : {tuple(dummy_input.shape)}  (batch={batch_size}, time={seq_len})")
    print(f"Output shape     : {tuple(logits.shape)}  (প্রত্যাশিত: {expected_shape})")
    print(f"শেষ টোকেনের Softmax সম্ভাবনার যোগফল: {prob_sum:.6f}")
    print(f"ফলাফল           : {'PASS — আকার একদম ঠিক আছে!' if shape_ok else 'FAIL'}")

    return 0 if shape_ok else 1


if __name__ == "__main__":
    raise SystemExit(run_phase3_verification())
