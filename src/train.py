"""
NijerLLM Phase 4 ট্রেনিং পাইপলাইন স্ক্রিপ্ট।
বাংলা লেখাকে token-এ রূপান্তর করে (256 দৈর্ঘ্যের input ও ১ ধাপ সরানো target), GTX 1660 SUPER (6GB VRAM)-এ
fp16 mixed precision ও gradient accumulation ব্যবহার করে মডেল ট্রেন করে, checkpoint সেভ/resume করে এবং assets/loss.png আঁকে।
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
from tokenizers import Tokenizer
from tqdm import tqdm

# GUI উইন্ডো ছাড়াই ব্যাকগ্রাউন্ডে গ্রাফ সেভ করার জন্য Agg ব্যাকএন্ড ব্যবহার করা হচ্ছে
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# সরাসরি `python src/train.py` চালালেও যেন `src.model` ইমপোর্ট করা যায়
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


def prepare_token_bin(
    txt_path: Path,
    bin_path: Path,
    tokenizer: Tokenizer,
    max_mb: float | None = None,
) -> int:
    """Encode text file into a uint16 binary token file in chunks so RAM usage stays minimal."""
    if bin_path.exists():
        token_count = bin_path.stat().st_size // 2
        if token_count > 1024:
            print(f"আগের টোকেন ফাইল পাওয়া গেছে: {bin_path} ({token_count:,} tokens)")
            return token_count

    if not txt_path.exists():
        raise FileNotFoundError(
            f"মূল কারণ: টেক্সট ফাইল পাওয়া যায়নি ({txt_path})। আগে Phase 1 (prepare_data.py) চালান।"
        )

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bin_path.with_suffix(".bin.part")

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    max_bytes = int(max_mb * 1024 * 1024) if max_mb is not None else None
    bytes_read = 0
    total_tokens = 0
    batch_lines: list[str] = []
    chunk_size = 5000

    # Rust-ভিত্তিক encode_batch ব্যবহার করে ধাপে ধাপে uint16 বাইনারিতে লেখা হচ্ছে (vocab=8000 < 65535)
    with (
        open(txt_path, "r", encoding="utf-8") as in_f,
        open(tmp_path, "wb") as out_f,
        tqdm(desc=f"Tokenizing {txt_path.name}", unit=" lines") as pbar,
    ):
        for line in in_f:
            bytes_read += len(line.encode("utf-8"))
            stripped = line.strip()
            if stripped:
                batch_lines.append(stripped)

            if len(batch_lines) >= chunk_size:
                encoded_list = tokenizer.encode_batch(batch_lines)
                flat_ids: list[int] = []
                for enc in encoded_list:
                    flat_ids.extend(enc.ids)
                    if eos_id is not None:
                        flat_ids.append(eos_id)
                arr = np.array(flat_ids, dtype=np.uint16)
                arr.tofile(out_f)
                total_tokens += len(arr)
                pbar.update(len(batch_lines))
                batch_lines.clear()

            if max_bytes is not None and bytes_read >= max_bytes:
                break

        if batch_lines:
            encoded_list = tokenizer.encode_batch(batch_lines)
            flat_ids = []
            for enc in encoded_list:
                flat_ids.extend(enc.ids)
                if eos_id is not None:
                    flat_ids.append(eos_id)
            arr = np.array(flat_ids, dtype=np.uint16)
            arr.tofile(out_f)
            total_tokens += len(arr)
            pbar.update(len(batch_lines))

    tmp_path.replace(bin_path)
    print(f"টোকেন ফাইল তৈরি সম্পন্ন: {bin_path} ({total_tokens:,} tokens, {bin_path.stat().st_size / (1024 ** 2):.2f} MB)")
    return total_tokens


def get_batch(
    memmap_data: np.memmap,
    batch_size: int,
    context_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (input, next-token target) pairs shifted by 1 position."""
    max_start = len(memmap_data) - context_length - 1
    if max_start <= 0:
        raise ValueError(
            f"ডেটা ({len(memmap_data)} tokens) context_length ({context_length}) থেকে ছোট।"
        )

    starts = torch.randint(0, max_start, (batch_size,))
    # input হলো [i : i+T], আর target হলো ঠিক ১ ধাপ ডানে সরানো [i+1 : i+1+T]
    x_list = [torch.from_numpy(memmap_data[i : i + context_length].astype(np.int64)) for i in starts.tolist()]
    y_list = [torch.from_numpy(memmap_data[i + 1 : i + 1 + context_length].astype(np.int64)) for i in starts.tolist()]

    x = torch.stack(x_list)
    y = torch.stack(y_list)
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Compute learning rate using linear warmup followed by cosine decay."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine_decay * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(
    model: NijerGPT,
    train_data: np.memmap,
    val_data: np.memmap,
    batch_size: int,
    context_length: int,
    eval_batches: int,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    """Evaluate average train and validation loss over multiple batches without gradient tracking."""
    model.eval()
    results: dict[str, float] = {}
    for split_name, split_data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(eval_batches):
            xb, yb = get_batch(split_data, batch_size, context_length, device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                _, loss = model(xb, yb)
            losses.append(float(loss.item()))
        results[split_name] = sum(losses) / len(losses)
    model.train()
    return results["train"], results["val"]


def save_loss_plot(history: list[dict[str, float]], out_path: Path) -> None:
    """Save train and validation loss curves to assets/loss.png."""
    if not history:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [item["step"] for item in history]
    train_losses = [item["train_loss"] for item in history]
    val_losses = [item["val_loss"] for item in history]

    plt.figure(figsize=(8, 5))
    plt.plot(steps, train_losses, label="Train Loss", marker="o", linewidth=2)
    plt.plot(steps, val_losses, label="Validation Loss", marker="s", linewidth=2)
    plt.xlabel("Training Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("NijerLLM Training & Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_checkpoint(
    path: Path,
    model: NijerGPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_val_loss: float,
    history: list[dict[str, float]],
) -> None:
    """Persist full training state so training can resume safely after any interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.part")
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "config": model.config.__dict__,
        "step": step,
        "best_val_loss": best_val_loss,
        "history": history,
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def main() -> int:
    """Run NijerLLM Phase 4 training (smoke test or full GPU training)."""
    configure_utf8_output()

    parser = argparse.ArgumentParser(description="NijerLLM Phase 4: Train GPT model on Bangla corpus")
    parser.add_argument("--smoke-test", action="store_true", help="Run a short ~2 min test on a small slice")
    parser.add_argument("--max-steps", type=int, default=None, help="Total optimizer steps")
    parser.add_argument("--batch-size", type=int, default=32, help="Micro-batch size per forward pass")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--max-lr", type=float, default=6e-4, help="Peak learning rate")
    parser.add_argument("--min-lr", type=float, default=6e-5, help="Minimum cosine-decayed learning rate")
    parser.add_argument("--eval-interval", type=int, default=None, help="Evaluate train/val loss every N steps")
    parser.add_argument("--save-interval", type=int, default=None, help="Save latest checkpoint every N steps")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/ckpt_latest.pt")
    parser.add_argument("--plot-path", type=Path, default=Path("assets/loss.png"), help="Loss plot path")
    args = parser.parse_args()

    # স্মোক টেস্টের জন্য ছোট ডেটা ও কম ধাপ, আর পূর্ণ ট্রেনিংয়ের জন্য পুরো কর্পাস
    if args.smoke_test:
        max_steps = args.max_steps if args.max_steps is not None else 250
        eval_interval = args.eval_interval if args.eval_interval is not None else 25
        save_interval = args.save_interval if args.save_interval is not None else 100
        train_bin = Path("data/train_smoke.bin")
        val_bin = Path("data/val_smoke.bin")
        smoke_train_mb = 5.0
        smoke_val_mb = 0.5
        ckpt_dir = Path("checkpoints/smoke")
    else:
        max_steps = args.max_steps if args.max_steps is not None else 5000
        eval_interval = args.eval_interval if args.eval_interval is not None else 200
        save_interval = args.save_interval if args.save_interval is not None else 250
        train_bin = Path("data/train.bin")
        val_bin = Path("data/val.bin")
        smoke_train_mb = None
        smoke_val_mb = None
        ckpt_dir = Path("checkpoints")

    tokenizer_path = Path("data/tokenizer.json")
    if not tokenizer_path.exists():
        print("মূল কারণ: data/tokenizer.json পাওয়া যায়নি। আগে Phase 2 (train_tokenizer.py) চালান।")
        return 1

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()

    print("১. ডেটা টোকেন ফাইলে (.bin) প্রস্তুত করা হচ্ছে...")
    train_tokens = prepare_token_bin(Path("data/train.txt"), train_bin, tokenizer, max_mb=smoke_train_mb)
    val_tokens = prepare_token_bin(Path("data/val.txt"), val_bin, tokenizer, max_mb=smoke_val_mb)

    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    config = GPTConfig(vocab_size=vocab_size)
    model = NijerGPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr, betas=(0.9, 0.95), weight_decay=0.1)
    # GTX 1660 SUPER-এ bf16 নেই, তাই fp16 mixed precision + GradScaler ব্যবহার করা হচ্ছে
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_step = 0
    best_val_loss = float("inf")
    history: list[dict[str, float]] = []

    latest_ckpt = ckpt_dir / "ckpt_latest.pt"
    best_ckpt = ckpt_dir / "ckpt_best.pt"

    if args.resume:
        if not latest_ckpt.exists():
            print(f"মূল কারণ: resume করার জন্য {latest_ckpt} পাওয়া যায়নি।")
            return 1
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scaler_state" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_step = int(ckpt["step"])
        best_val_loss = float(ckpt["best_val_loss"])
        history = list(ckpt.get("history", []))
        print(f"আগের checkpoint থেকে resume করা হলো: step {start_step}, best_val_loss={best_val_loss:.4f}")

    warmup_steps = max(10, int(0.05 * max_steps))
    tokens_per_step = args.batch_size * args.grad_accum * config.context_length
    eval_batches = 10 if args.smoke_test else 20

    print("\n=== NijerLLM Phase 4 Training Config ===")
    print(f"মোড             : {'Smoke Test (ছোট ডেটা)' if args.smoke_test else 'Full Training'}")
    print(f"ডিভাইস / Precision: {device} ({'fp16 mixed precision' if use_amp else 'fp32'})")
    print(f"Train / Val টোকেন: {train_tokens:,} / {val_tokens:,}")
    print(
        f"Batch config     : micro_batch={args.batch_size}, grad_accum={args.grad_accum} "
        f"(কার্যকর batch={args.batch_size * args.grad_accum}, প্রতি step={tokens_per_step:,} tokens)"
    )
    print(f"মোট Steps        : {start_step} -> {max_steps} (warmup={warmup_steps})")

    model.train()
    t0 = time.time()

    try:
        for step in range(start_step, max_steps):
            # শুরুতে (step 0) এবং প্রতি eval_interval পরপর train ও val loss মাপা
            if step % eval_interval == 0:
                tr_loss, va_loss = estimate_loss(
                    model,
                    train_data,
                    val_data,
                    args.batch_size,
                    config.context_length,
                    eval_batches,
                    device,
                    use_amp,
                )
                history.append({"step": step, "train_loss": tr_loss, "val_loss": va_loss})
                save_loss_plot(history, args.plot_path)
                elapsed = time.time() - t0
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
                print(
                    f"[Step {step:5d}/{max_steps}] train_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | "
                    f"VRAM peak={peak_mb:.0f} MB | elapsed={elapsed:.1f}s"
                )
                if va_loss < best_val_loss:
                    best_val_loss = va_loss
                    save_checkpoint(best_ckpt, model, optimizer, scaler, step, best_val_loss, history)

            lr = get_lr(step, warmup_steps, max_steps, args.max_lr, args.min_lr)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            # Gradient accumulation: মেমরি বাঁচাতে ছোট ছোট batch চালিয়ে gradient জমা করা
            for _micro in range(args.grad_accum):
                xb, yb = get_batch(train_data, args.batch_size, config.context_length, device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    _, loss = model(xb, yb)
                    loss = loss / args.grad_accum
                scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            if (step + 1) % save_interval == 0:
                save_checkpoint(latest_ckpt, model, optimizer, scaler, step + 1, best_val_loss, history)

        # একদম শেষ step-এর মূল্যায়ন ও সেভ
        tr_loss, va_loss = estimate_loss(
            model,
            train_data,
            val_data,
            args.batch_size,
            config.context_length,
            eval_batches,
            device,
            use_amp,
        )
        history.append({"step": max_steps, "train_loss": tr_loss, "val_loss": va_loss})
        save_loss_plot(history, args.plot_path)
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            save_checkpoint(best_ckpt, model, optimizer, scaler, max_steps, best_val_loss, history)
        save_checkpoint(latest_ckpt, model, optimizer, scaler, max_steps, best_val_loss, history)

    except torch.cuda.OutOfMemoryError as exc:
        print("\nসমস্যা হয়েছে: GPU-র 6GB VRAM ভরে গেছে (CUDA OutOfMemoryError)!")
        print(f"মূল কারণ: micro_batch={args.batch_size} ও context={config.context_length}-এ অ্যাক্টিভেশন মেমরি 6GB ছাড়িয়ে গেছে ({exc}).")
        print("সমাধান: batch_size কমিয়ে gradient accumulation ব্যবহার করুন (যেমন --batch-size 16 --grad-accum 2 বা --batch-size 8 --grad-accum 4)।")
        return 1
    except KeyboardInterrupt:
        print(f"\nব্যবহারকারী থামিয়েছেন — বর্তমান অবস্থা ({step} step) {latest_ckpt}-এ সেভ করা হচ্ছে...")
        save_checkpoint(latest_ckpt, model, optimizer, scaler, step, best_val_loss, history)
        save_loss_plot(history, args.plot_path)
        print("সেভ সম্পন্ন! পরে `--resume` দিয়ে এখান থেকেই আবার চালাতে পারবেন।")
        return 0

    total_time = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
    steps_done = max(1, max_steps - start_step)
    ms_per_step = (total_time * 1000) / steps_done

    print("\n=== NijerLLM Phase 4 Training Summary ===")
    print(f"মোট সময়          : {total_time:.1f} সেকেন্ড ({ms_per_step:.1f} ms/step)")
    print(f"সর্বোচ্চ GPU VRAM : {peak_mb:.1f} MB / 6144 MB")
    print(f"শুরুর Val Loss   : {history[0]['val_loss']:.4f}")
    print(f"শেষের Val Loss   : {history[-1]['val_loss']:.4f} (Best: {best_val_loss:.4f})")
    print(f"Loss গ্রাফ সেভ    : {args.plot_path}")
    print(f"Checkpoint সেভ    : {latest_ckpt} এবং {best_ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
