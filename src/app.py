"""
NijerLLM Phase 6 ওয়েব ডেমো অ্যাপ (Streamlit-এ তৈরি, CPU-তে চলে)।
ব্রাউজারে বাংলা প্রম্পট বক্স, Temperature ও Top-k স্লাইডার দিয়ে সরাসরি NijerLLM থেকে বাংলা লেখা তৈরি করে দেখায়।
আগের লেখা generate.py ফাংশনগুলো পুনঃব্যবহার করে, তাই কোনো কোড ডুপ্লিকেশন নেই।
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from tokenizers import Tokenizer

# সরাসরি `python -m streamlit run src/app.py` চালালেও যেন `src.generate` ইমপোর্ট করা যায়
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generate import generate_text, load_model_for_cpu  # noqa: E402

CKPT_PATH = Path("checkpoints/ckpt_best.pt")
TOKENIZER_PATH = Path("data/tokenizer.json")


@st.cache_resource
def load_assets():
    """Load tokenizer and CPU model once and cache across UI interactions."""
    # প্রতিবার বাটন চাপলে যেন ১৬৭ MB মডেল নতুন করে লোড না হয়, তাই cache_resource ব্যবহার করা হয়েছে
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    model, step = load_model_for_cpu(CKPT_PATH)
    return tokenizer, model, step


def main() -> None:
    st.set_page_config(page_title="NijerLLM — Bangla SLM Demo", page_icon="🇧🇩", layout="centered")

    st.title("NijerLLM — From-Scratch Bangla Language Model")
    st.caption(
        "13.80M-parameter GPT built from scratch in PyTorch | Trained on Bangla Wikipedia (CC BY-SA) | Running on CPU"
    )

    if not TOKENIZER_PATH.exists() or not CKPT_PATH.exists():
        st.error(
            f"মডেল বা টোকেনাইজার ফাইল পাওয়া যায়নি (`{TOKENIZER_PATH}` / `{CKPT_PATH}`)। "
            "আগে Phase 2 ও Phase 4 সম্পন্ন করুন।"
        )
        return

    tokenizer, model, trained_step = load_assets()

    prompt = st.text_area(
        "বাংলা প্রম্পট লিখুন (Bangla Prompt):",
        value="বাংলাদেশের ইতিহাস অনেক সমৃদ্ধ",
        height=100,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        temperature = st.slider(
            "Temperature",
            min_value=0.1,
            max_value=1.5,
            value=0.7,
            step=0.1,
            help="কম = নিরাপদ (repetition হতে পারে), বেশি = সৃজনশীল/এলোমেলো",
        )
    with col2:
        top_k = st.slider("Top-k", min_value=5, max_value=100, value=40, step=5)
    with col3:
        max_tokens = st.slider("Max New Tokens", min_value=20, max_value=200, value=100, step=10)

    if st.button("Generate Bangla Text", type="primary"):
        if not prompt.strip():
            st.warning("অনুগ্রহ করে অন্তত একটি বাংলা শব্দ বা বাক্যাংশ লিখুন।")
        else:
            with st.spinner("CPU-তে লেখা তৈরি হচ্ছে..."):
                output_text, n_tokens, elapsed = generate_text(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt.strip(),
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    seed=None,
                )
            tok_per_sec = n_tokens / elapsed if elapsed > 0 else 0.0
            st.subheader("Generated Output")
            st.write(output_text)
            st.info(
                f"Model checkpoint: Step {trained_step} | Generated {n_tokens} tokens in {elapsed:.2f}s "
                f"({tok_per_sec:.1f} tok/s on CPU)"
            )

    st.divider()
    st.caption(
        "Honest Note: NijerLLM is an educational 13.8M-parameter project trained on a GTX 1660 SUPER (6GB VRAM). "
        "It demonstrates transformer mechanics from scratch and is not a replacement for ChatGPT or factual assistants."
    )


if __name__ == "__main__":
    main()
