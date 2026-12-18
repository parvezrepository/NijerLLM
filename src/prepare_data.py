"""
NijerLLM Phase 1 ডেটা প্রস্তুতি স্ক্রিপ্ট।
অফিসিয়াল বাংলা উইকিপিডিয়া ডাম্প (CC BY-SA) নামিয়ে HTML/উইকি মার্কআপ, ফাঁকা ও ইংরেজি-প্রধান লাইন পরিষ্কার করে।
সবশেষে ৯৫% train (data/train.txt) এবং ৫% validation (data/val.txt) ফাইলে ভাগ করে সঠিক পরিসংখ্যান ও নমুনা দেখায়।
"""

from __future__ import annotations

import argparse
import bz2
import html
import random
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TextIO

from tqdm import tqdm

DUMP_URL = "https://dumps.wikimedia.org/bnwiki/latest/bnwiki-latest-pages-articles.xml.bz2"
USER_AGENT = "NijerLLM/0.1 (Educational Bangla LLM project; CC BY-SA Wikipedia corpus)"

# উইকিপিডিয়ার অপ্রয়োজনীয় শেষের সেকশনগুলো এখান থেকে বাদ দেওয়া হবে
STOP_SECTION_TITLES = {
    "তথ্যসূত্র",
    "বহিঃসংযোগ",
    "আরও দেখুন",
    "আরও পড়ুন",
    "পাদটীকা",
    "উৎস",
    "গ্রন্থপঞ্জি",
    "গ্যালারি",
}

# ফাইল, ছবি বা ক্যাটাগরি লিংক চেনার জন্য প্রেফিক্স তালিকা
DROP_LINK_PREFIXES = (
    "file:",
    "image:",
    "category:",
    "wikipedia:",
    "template:",
    "help:",
    "portal:",
    "media:",
    "special:",
    "চিত্র:",
    "বিষয়শ্রেণী:",
    "উইকিপিডিয়া:",
    "টেমপ্লেট:",
    "সাহায্য:",
    "প্রবেশদ্বার:",
)

# আগে থেকে কম্পাইল করা regex প্যাটার্ন যাতে লাখ লাখ লাইন দ্রুত পরিষ্কার হয়
RE_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
RE_BLOCK_TAGS = re.compile(
    r"<(ref|math|gallery|syntaxhighlight|source|code|nowiki|table|style|script)\b[^>]*>.*?</\1>",
    re.DOTALL | re.IGNORECASE,
)
RE_SELF_CLOSING_TAG = re.compile(r"<[^>]+/?>")
RE_EXTERNAL_LINK_LABELED = re.compile(r"\[https?://[^\s\]]+\s+([^\]]+)\]")
RE_EXTERNAL_LINK_BARE = re.compile(r"\[?https?://\S+\]?")
RE_HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$")
RE_BOLD_ITALIC = re.compile(r"'{2,5}")
RE_LIST_PREFIX = re.compile(r"^[*#:;]+\s*")
RE_WHITESPACE = re.compile(r"\s+")
RE_BANGLA_CHAR = re.compile(r"[\u0980-\u09FF]")
RE_ASCII_ALPHA = re.compile(r"[A-Za-z]")
RE_BAD_SYMBOLS = re.compile(r"[{}\[\]|<>]")


def configure_utf8_output() -> None:
    """Configure stdout and stderr to UTF-8 so Bangla text prints safely on Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _strip_nested_delimiters(text: str, open_tok: str, close_tok: str) -> str:
    """Remove nested blocks like {{...}} or {|...|} without failing on inner braces."""
    # সাধারণ regex ভেতরে-ভেতরে থাকা {{ {{...}} }} ঠিকমতো কাটতে পারে না, তাই গভীরতা গুনে (depth counter) কাটা হচ্ছে।
    result: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    olen = len(open_tok)
    clen = len(close_tok)

    while i < n:
        if text.startswith(open_tok, i):
            depth += 1
            i += olen
        elif depth > 0 and text.startswith(close_tok, i):
            depth -= 1
            i += clen
        elif depth == 0:
            result.append(text[i])
            i += 1
        else:
            i += 1
    return "".join(result)


def _clean_wikilinks(text: str) -> str:
    """Convert [[target|label]] to label and drop [[File:...]] / [[বিষয়শ্রেণী:...]] links."""
    # [[...]]-এর ভেতরেও কখনো [[...]] থাকতে পারে (যেমন ছবির ক্যাপশন), তাই ব্র্যাকেট গভীরতা গুনে প্রসেস করা হচ্ছে।
    result: list[str] = []
    i = 0
    n = len(text)

    while i < n:
        if text.startswith("[[", i):
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if text.startswith("[[", j):
                    depth += 1
                    j += 2
                elif text.startswith("]]", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1

            inner = text[i + 2 : j - 2] if depth == 0 else text[i + 2 :]
            lower_inner = inner.lstrip().lower()

            # ছবি, ক্যাটাগরি বা ইন্টারউইকি লিংক (যেমন [[en:...]]) পুরোপুরি বাদ দেওয়া
            is_interwiki = bool(re.match(r"^[a-z]{2,3}(-[a-z]+)?:", lower_inner))
            if lower_inner.startswith(DROP_LINK_PREFIXES) or is_interwiki:
                pass
            else:
                # [[মূল পাতা|প্রদর্শিত শব্দ]] থাকলে পরের অংশ রাখা, নইলে পুরোটা রাখা
                if "|" in inner:
                    label = inner.split("|")[-1].strip()
                else:
                    label = inner.strip()
                if label:
                    result.append(label)
            i = j
        else:
            result.append(text[i])
            i += 1

    return "".join(result)


def is_clean_bangla_line(line: str, min_chars: int = 30, min_words: int = 5) -> bool:
    """Keep only meaningful, predominantly Bangla lines."""
    if len(line) < min_chars:
        return False

    words = line.split()
    if len(words) < min_words:
        return False

    # অবশিষ্ট মার্কআপ চিহ্ন বা কেবল সংখ্যা/বিরামচিহ্নের লাইন বাদ দেওয়া
    if RE_BAD_SYMBOLS.search(line):
        return False

    bangla_count = len(RE_BANGLA_CHAR.findall(line))
    english_count = len(RE_ASCII_ALPHA.findall(line))
    total_alpha = bangla_count + english_count

    # অন্তত ১৫টি বাংলা অক্ষর থাকতে হবে এবং মোট বর্ণের কমপক্ষে ৭০% বাংলা হতে হবে (English-প্রধান লাইন বাদ)
    if bangla_count < 15 or total_alpha == 0:
        return False
    if (bangla_count / total_alpha) < 0.70:
        return False

    return True


def clean_wiki_article(raw_wikitext: str) -> list[str]:
    """Clean raw Wikipedia article wikitext into a list of clean Bangla lines."""
    if not raw_wikitext:
        return []

    text = html.unescape(raw_wikitext)
    text = RE_HTML_COMMENT.sub(" ", text)
    text = RE_BLOCK_TAGS.sub(" ", text)
    text = _strip_nested_delimiters(text, "{|", "|}")
    text = _strip_nested_delimiters(text, "{{", "}}")
    text = _clean_wikilinks(text)
    text = RE_EXTERNAL_LINK_LABELED.sub(r"\1", text)
    text = RE_EXTERNAL_LINK_BARE.sub(" ", text)
    text = RE_SELF_CLOSING_TAG.sub(" ", text)
    text = RE_BOLD_ITALIC.sub("", text)

    clean_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # "তথ্যসূত্র" বা "বহিঃসংযোগ"-এর মতো সেকশন শুরু হলে নিবন্ধের বাকি অংশ আর না নেওয়া
        heading_match = RE_HEADING.match(line)
        if heading_match:
            heading_title = heading_match.group(2).strip()
            if heading_title in STOP_SECTION_TITLES:
                break
            continue

        line = RE_LIST_PREFIX.sub("", line)
        line = RE_WHITESPACE.sub(" ", line).strip()

        if is_clean_bangla_line(line):
            clean_lines.append(line)

    return clean_lines


def download_dump(url: str, dest_path: Path) -> None:
    """Download the compressed Bangla Wikipedia XML dump with progress bar and resume check."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})

    expected_size: int | None = None
    try:
        with urllib.request.urlopen(head_req, timeout=30) as resp:
            cl = resp.headers.get("Content-Length")
            if cl is not None:
                expected_size = int(cl)
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"মূল কারণ: বাংলা উইকিপিডিয়ার সার্ভারে সংযোগ করা যায়নি ({exc}). ইন্টারনেট সংযোগ পরীক্ষা করুন।"
        ) from exc

    if dest_path.exists() and expected_size is not None and dest_path.stat().st_size == expected_size:
        print(f"ডাম্প ফাইলটি আগেই নামানো আছে ({expected_size / (1024 ** 2):.2f} MB), নতুন করে নামানো হচ্ছে না।")
        return

    # ডাউনলোড মাঝপথে থেমে গেলে অসমাপ্ত ফাইল যেন নষ্ট ডেটা হিসেবে না থাকে, তাই আগে .part ফাইলে নামানো
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    existing_bytes = part_path.stat().st_size if part_path.exists() else 0

    headers = {"User-Agent": USER_AGENT}
    mode = "wb"
    if existing_bytes > 0 and (expected_size is None or existing_bytes < expected_size):
        headers["Range"] = f"bytes={existing_bytes}-"
        mode = "ab"
    else:
        existing_bytes = 0

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            # সার্ভার Range সাপোর্ট না করে ২০০ দিলে শুরু থেকে লিখতে হবে
            if mode == "ab" and resp.status != 206:
                existing_bytes = 0
                mode = "wb"

            total_bytes = expected_size
            with (
                open(part_path, mode) as out_f,
                tqdm(
                    total=total_bytes,
                    initial=existing_bytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc="Bangla Wiki ডাউনলোড",
                ) as pbar,
            ):
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    pbar.update(len(chunk))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"মূল কারণ: ডাউনলোডের সময় নেটওয়ার্ক সমস্যা হয়েছে ({exc}). আবার চালালে অসমাপ্ত অংশ থেকে শুরু হবে।"
        ) from exc

    part_path.replace(dest_path)


def _strip_xml_ns(tag: str) -> str:
    """Remove XML namespace prefix such as '{http://www.mediawiki.org/xml/export-0.11/}page'."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def process_dump(
    dump_path: Path,
    train_path: Path,
    val_path: Path,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, object]:
    """Stream-parse bz2 XML dump, clean articles, split 95/5, and compute exact corpus stats."""
    rng = random.Random(seed)
    train_path.parent.mkdir(parents=True, exist_ok=True)

    article_count = 0
    kept_article_count = 0
    train_lines = 0
    val_lines = 0
    train_words = 0
    val_words = 0
    sample_reservoir: list[str] = []
    reservoir_seen = 0

    def _write_lines(fh: TextIO, lines: list[str]) -> tuple[int, int]:
        w_count = 0
        for line in lines:
            fh.write(line + "\n")
            w_count += len(line.split())
        return len(lines), w_count

    with (
        bz2.open(dump_path, mode="rb") as bz_file,
        open(train_path, "w", encoding="utf-8") as train_fh,
        open(val_path, "w", encoding="utf-8") as val_fh,
        tqdm(desc="আর্টিকেল পরিষ্কার ও ভাগ", unit=" art") as pbar,
    ):
        # পুরো XML ফাইলের বদলে একটি করে <page> পড়ে elem.clear() করা হচ্ছে, যেন ১৬ জিবি RAM-এ খুব কম মেমোরি লাগে।
        context = ET.iterparse(bz_file, events=("end",))
        for _event, elem in context:
            if _strip_xml_ns(elem.tag) != "page":
                continue

            ns_text = ""
            is_redirect = False
            raw_text = ""

            for child in elem:
                cname = _strip_xml_ns(child.tag)
                if cname == "ns" and child.text:
                    ns_text = child.text.strip()
                elif cname == "redirect":
                    is_redirect = True
                elif cname == "revision":
                    for rev_child in child:
                        if _strip_xml_ns(rev_child.tag) == "text" and rev_child.text:
                            raw_text = rev_child.text
                            break

            # কেবল আসল নিবন্ধ (ns == "0") নেওয়া এবং redirect পাতা বাদ দেওয়া
            if ns_text == "0" and not is_redirect and raw_text:
                article_count += 1
                cleaned = clean_wiki_article(raw_text)
                if cleaned:
                    kept_article_count += 1
                    # আর্টিকেল-লেভেলে ৯৫/৫ ভাগ করা হচ্ছে যাতে একই নিবন্ধের লাইন train ও val দুই জায়গায় না যায় (data leakage রোধ)।
                    if rng.random() < val_ratio:
                        lc, wc = _write_lines(val_fh, cleaned)
                        val_lines += lc
                        val_words += wc
                    else:
                        lc, wc = _write_lines(train_fh, cleaned)
                        train_lines += lc
                        train_words += wc

                    # পুরো ডেটাসেটের বিভিন্ন অংশ থেকে ৫টি নিরপেক্ষ নমুনা লাইন নেওয়া (Reservoir Sampling)
                    for line in cleaned:
                        reservoir_seen += 1
                        if len(sample_reservoir) < 5:
                            sample_reservoir.append(line)
                        else:
                            j = rng.randint(0, reservoir_seen - 1)
                            if j < 5:
                                sample_reservoir[j] = line

                if article_count % 500 == 0:
                    pbar.update(500)

            elem.clear()

        remainder = article_count % 500
        if remainder:
            pbar.update(remainder)

    train_mb = train_path.stat().st_size / (1024 ** 2)
    val_mb = val_path.stat().st_size / (1024 ** 2)

    return {
        "article_count": article_count,
        "kept_article_count": kept_article_count,
        "train_lines": train_lines,
        "val_lines": val_lines,
        "total_lines": train_lines + val_lines,
        "train_words": train_words,
        "val_words": val_words,
        "total_words": train_words + val_words,
        "train_mb": train_mb,
        "val_mb": val_mb,
        "total_mb": train_mb + val_mb,
        "samples": sample_reservoir,
    }


def main() -> int:
    """Run Phase 1 data download, cleaning, 95/5 splitting, and report exact metrics."""
    configure_utf8_output()

    parser = argparse.ArgumentParser(description="NijerLLM Phase 1: Bangla Wikipedia data preparation")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory for data files")
    parser.add_argument("--skip-download", action="store_true", help="Use already downloaded dump file")
    args = parser.parse_args()

    dump_path = args.data_dir / "bnwiki-latest-pages-articles.xml.bz2"
    train_path = args.data_dir / "train.txt"
    val_path = args.data_dir / "val.txt"

    start_time = time.time()
    try:
        if not args.skip_download:
            print("১. বাংলা উইকিপিডিয়া ডাম্প (CC BY-SA) পরীক্ষা ও ডাউনলোড শুরু হচ্ছে...")
            download_dump(DUMP_URL, dump_path)
        elif not dump_path.exists():
            print(f"ত্রুটি: --skip-download দেওয়া হয়েছে কিন্তু {dump_path} পাওয়া যায়নি।")
            return 1

        print("\n২. নিবন্ধগুলো পরিষ্কার করে 95% train ও 5% val ফাইলে ভাগ করা হচ্ছে...")
        stats = process_dump(dump_path, train_path, val_path)
    except RuntimeError as exc:
        print(f"\nসমস্যা হয়েছে: {exc}")
        return 1
    except Exception as exc:
        print(f"\nমূল কারণ ({type(exc).__name__}): ডেটা প্রক্রিয়াকরণের সময় অপ্রত্যাশিত ত্রুটি হয়েছে: {exc}")
        return 1

    elapsed = time.time() - start_time
    print("\n=== NijerLLM Phase 1 Data Report (CC BY-SA: Bangla Wikipedia) ===")
    print(f"মোট পড়া আর্টিকেল   : {stats['article_count']:,} (পরিষ্কার লাইন পাওয়া গেছে: {stats['kept_article_count']:,})")
    print(f"মোট ফাইল সাইজ      : {stats['total_mb']:.2f} MB (train: {stats['train_mb']:.2f} MB | val: {stats['val_mb']:.2f} MB)")
    print(f"মোট লাইন সংখ্যা     : {stats['total_lines']:,} (train: {stats['train_lines']:,} | val: {stats['val_lines']:,})")
    print(f"মোট শব্দ সংখ্যা      : {stats['total_words']:,} (train: {stats['train_words']:,} | val: {stats['val_words']:,})")
    print(f"সময় লেগেছে          : {elapsed:.1f} সেকেন্ড")
    print("\n--- ৫টি নমুনা লাইন (পরিষ্কার হয়েছে কি না পড়ে দেখুন) ---")
    for idx, line in enumerate(stats["samples"], start=1):
        print(f"{idx}. {line}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
