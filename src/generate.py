"""
NijerLLM Phase 5 বাংলা টেক্সট জেনারেশন স্ক্রিপ্ট (CPU-তে চলে)।
সেভ করা checkpoint (ckpt_best.pt) ও tokenizer.json লোড করে prompt অনুযায়ী temperature ও top-k sampling দিয়ে
বাংলা লেখা তৈরি করে এবং temperature 0.3, 0.7, 1.2-এর আউটপুট ও সময় (সেকেন্ড) পাশাপাশি তুলনা করে দেখায়।
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

# সরাসরি `python src/generate.py` চালালেও যেন `src.model` ইমপোর্ট করা যায়
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import GPTConfig, NijerGPT  # noqa: E402


def configure_utf8_output() -> None:
    """Configure stdout and stderr to UTF-8 so Bangla text prints safely on Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_model_for_cpu(ckpt_path: Path) -> tuple[NijerGPT, int]:
    """Load trained model weights onto CPU from a checkpoint file."""
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"মূল কারণ: চেকপয়েন্ট ফাইল পাওয়া যায়নি ({ckpt_path})। আগে Phase 4 (train.py) চালিয়ে মডেল ট্রেন করুন।"
        )

    device = torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = NijerGPT(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, int(ckpt.get("step", 0))


@torch.no_grad()
def generate_text(
    model: NijerGPT,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int = 40,
    seed: int | None = None,
) -> tuple[str, int, float]:
    """Generate Bangla text autoregressively on CPU and return (text, new_tokens_count, elapsed_sec)."""
    if seed is not None:
        torch.manual_seed(seed)

    encoded = tokenizer.encode(prompt)
    if not encoded.ids:
        raise ValueError("মূল কারণ: প্রম্পটটি খালি—অন্তত একটি বাংলা শব্দ বা অক্ষর দিন।")

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    idx = torch.tensor([encoded.ids], dtype=torch.long, device=torch.device("cpu"))
    context_limit = model.config.context_length
    generated_ids: list[int] = []

    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        # প্রম্পট ও তৈরি হওয়া লেখা context_length-এর বেশি হলে শুধু শেষ অংশটুকু দেখা হবে
        idx_cond = idx[:, -context_limit:]
        logits, _ = model(idx_cond)
        next_logits = logits[:, -1, :]

        if temperature <= 0.0:
            # Temperature 0 হলে কোনো এলোমেলো নির্বাচন নয়—সবচেয়ে বেশি স্কোরের টোকেনই নেওয়া হয় (Greedy)
            next_id = int(torch.argmax(next_logits, dim=-1).item())
        else:
            # Temperature দিয়ে ভাগ করে সম্ভাবনার বণ্টন ধারালো (কম temp) বা সমতল (বেশি temp) করা
            scaled_logits = next_logits / temperature

            # Top-k: শুধু সবচেয়ে সম্ভাবনাময় k-টি টোকেন রেখে বাকিগুলোকে -inf করে বাদ দেওয়া
            if top_k > 0 and top_k < scaled_logits.size(-1):
                top_vals, _ = torch.topk(scaled_logits, top_k)
                cutoff = top_vals[:, [-1]]
                scaled_logits = scaled_logits.masked_fill(scaled_logits < cutoff, float("-inf"))

            probs = torch.softmax(scaled_logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        if eos_id is not None and next_id == eos_id:
            # অন্তত ২০টি টোকেন তৈরি হয়ে থাকলে বাক্য শেষে থামা, নইলে নতুন লাইন দিয়ে পরের বাক্য চালু রাখা
            if len(generated_ids) >= 20:
                break
            generated_ids.append(next_id)
            idx = torch.cat([idx, torch.tensor([[next_id]], dtype=torch.long)], dim=1)
            continue

        generated_ids.append(next_id)
        idx = torch.cat([idx, torch.tensor([[next_id]], dtype=torch.long)], dim=1)

    elapsed = time.perf_counter() - t0
    full_ids = encoded.ids + generated_ids
    # প্রতিটি <|endoftext|> টোকেনকে নতুন লাইনে রূপান্তর করা, যাতে দুটি বাক্য গায়ে-গায়ে লেগে না যায়
    if eos_id is not None and eos_id in full_ids:
        segments: list[list[int]] = [[]]
        for tid in full_ids:
            if tid == eos_id:
                segments.append([])
            else:
                segments[-1].append(tid)
        full_text = "\n".join(tokenizer.decode(seg, skip_special_tokens=True) for seg in segments if seg)
    else:
        full_text = tokenizer.decode(full_ids, skip_special_tokens=True)
    return full_text, len(generated_ids), elapsed


def main() -> int:
    """Run CPU text generation, either comparing temperatures [0.3, 0.7, 1.2] or using one setting."""
    configure_utf8_output()

    parser = argparse.ArgumentParser(description="NijerLLM Phase 5: CPU Bangla text generation")
    parser.add_argument("--prompt", type=str, default="বাংলাদেশ দক্ষিণ এশিয়ার", help="Bangla starting prompt")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ckpt_best.pt"), help="Checkpoint path")
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"), help="Tokenizer JSON path")
    parser.add_argument("--max-tokens", type=int, default=100, help="Maximum new tokens to generate")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k filtering (0 disables)")
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Single temperature value; omit to compare 0.3, 0.7, and 1.2 side by side",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible comparison")
    args = parser.parse_args()

    if not args.tokenizer.exists():
        print(f"মূল কারণ: টোকেনাইজার ফাইল পাওয়া যায়নি ({args.tokenizer})। আগে Phase 2 চালান।")
        return 1

    try:
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        model, trained_step = load_model_for_cpu(args.checkpoint)
    except Exception as exc:
        print(f"সমস্যা হয়েছে ({type(exc).__name__}): {exc}")
        return 1

    temps = [args.temperature] if args.temperature is not None else [0.3, 0.7, 1.2]

    print("=== NijerLLM Phase 5 Text Generation (CPU Mode) ===")
    print(f"ডিভাইস      : CPU (PyTorch threads={torch.get_num_threads()})")
    print(f"চেকপয়েন্ট   : {args.checkpoint} (Step {trained_step})")
    print(f"Prompt      : {args.prompt}")
    print(f"Settings    : top_k={args.top_k}, max_new_tokens={args.max_tokens}")

    for temp in temps:
        text, n_tokens, elapsed = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=temp,
            top_k=args.top_k,
            seed=args.seed,
        )
        tok_per_sec = n_tokens / elapsed if elapsed > 0 else 0.0
        print("\n" + "-" * 65)
        print(f"Temperature = {temp} | তৈরি টোকেন = {n_tokens} | সময় = {elapsed:.2f} সেকেন্ড ({tok_per_sec:.1f} tok/s)")
        print("-" * 65)
        print(text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
