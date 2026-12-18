"""
NijerLLM Phase 2 BPE টোকেনাইজার ট্রেনিং ও যাচাইকরণ স্ক্রিপ্ট।
data/train.txt থেকে ৮,০০০ ভোকাবুলারির নিজস্ব Byte-Level BPE টোকেনাইজার ট্রেন করে data/tokenizer.json-এ সেভ করে।
শেষে ৩টি বাংলা বাক্যকে টোকেন করে ও আবার জোড়া দিয়ে হুবহু মিলেছে কি না পরীক্ষা করে দেখায়।
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>"]

TEST_SENTENCES = [
    "ঢাকা বাংলাদেশের রাজধানী এবং একটি ঐতিহাসিক শহর।",
    "আমি পাইথন দিয়ে শূন্য থেকে নিজের বাংলা ল্যাঙ্গুয়েজ মডেল বানাচ্ছি।",
    "বিজ্ঞান ও প্রযুক্তির উন্নতির ফলে মানুষের জীবনযাত্রা অনেক সহজ হয়েছে।",
]


def configure_utf8_output() -> None:
    """Configure stdout and stderr to UTF-8 so Bangla text prints safely on Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def train_bpe_tokenizer(
    train_file: Path,
    output_path: Path,
    vocab_size: int = 8000,
) -> Tokenizer:
    """Train a Byte-Level BPE tokenizer from scratch on the cleaned Bangla corpus."""
    if not train_file.exists():
        raise FileNotFoundError(
            f"মূল কারণ: ট্রেনিং ডেটা ফাইল পাওয়া যায়নি ({train_file})। আগে Phase 1 (prepare_data.py) চালান।"
        )

    # Byte-Level BPE ব্যবহার করা হয়েছে যাতে বাংলা যুক্তবর্ণ, দাঁড়ি, বা বিরল অক্ষরের জন্য কখনো <unk> না আসে।
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    # initial_alphabet=ByteLevel.alphabet() দিলে ২৫৬টি বেস বাইট শুরু থেকেই ভোকাবুলারিতে থাকবে।
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train(files=[str(train_file)], trainer=trainer)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))
    return tokenizer


def verify_roundtrip(tokenizer: Tokenizer, sentences: list[str]) -> bool:
    """Encode each Bangla sentence into tokens, decode back, and verify exact match."""
    all_matched = True
    print("\n--- ৩টি বাংলা বাক্য দিয়ে Round-Trip পরীক্ষা ---")

    for idx, sentence in enumerate(sentences, start=1):
        encoded = tokenizer.encode(sentence)
        decoded = tokenizer.decode(encoded.ids, skip_special_tokens=True)
        matched = decoded == sentence
        if not matched:
            all_matched = False

        print(f"\nবাক্য {idx}: {sentence}")
        print(f"মোট token সংখ্যা : {len(encoded.ids)}")
        print(f"Token IDs (প্রথম ১২টি): {encoded.ids[:12]}{' ...' if len(encoded.ids) > 12 else ''}")
        print(f"আবার জোড়া দেওয়া  : {decoded}")
        print(f"হুবহু মিলেছে?     : {'হ্যাঁ (PASS)' if matched else 'না (FAIL)'}")

    return all_matched


def main() -> int:
    """Train the 8000-vocab Bangla BPE tokenizer, save it, and run round-trip verification."""
    configure_utf8_output()

    parser = argparse.ArgumentParser(description="NijerLLM Phase 2: Train 8000-vocab BPE tokenizer")
    parser.add_argument("--train-file", type=Path, default=Path("data/train.txt"), help="Cleaned training corpus")
    parser.add_argument("--output", type=Path, default=Path("data/tokenizer.json"), help="Output tokenizer JSON")
    parser.add_argument("--vocab-size", type=int, default=8000, help="Target vocabulary size")
    args = parser.parse_args()

    start_time = time.time()
    try:
        print(f"১. {args.train_file} থেকে {args.vocab_size} vocab সাইজের BPE টোকেনাইজার ট্রেন শুরু হচ্ছে...")
        tokenizer = train_bpe_tokenizer(args.train_file, args.output, vocab_size=args.vocab_size)
    except Exception as exc:
        print(f"\nসমস্যা হয়েছে ({type(exc).__name__}): {exc}")
        return 1

    elapsed = time.time() - start_time
    file_kb = args.output.stat().st_size / 1024

    print("\n=== NijerLLM Phase 2 Tokenizer Report ===")
    print(f"Tokenizer ফাইল  : {args.output} ({file_kb:.2f} KB)")
    print(f"আসল Vocab সংখ্যা : {tokenizer.get_vocab_size():,}")
    print(f"সময় লেগেছে       : {elapsed:.1f} সেকেন্ড")

    passed = verify_roundtrip(tokenizer, TEST_SENTENCES)
    if not passed:
        print("\nমূল কারণ: অন্তত একটি বাক্য টোকেন করে জোড়া দেওয়ার পর মূল বাক্যের সাথে হুবহু মেলেনি।")
        return 1

    print("\nসবগুলো পরীক্ষা সফলভাবে পাস করেছে — Phase 2 সম্পন্ন!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
