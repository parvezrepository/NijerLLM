"""
NijerLLM Phase 0 পরিবেশ ও GPU যাচাইকরণ স্ক্রিপ্ট।
Python সংস্করণ, PyTorch ইন্সটলেশন এবং GTX 1660 SUPER CUDA সাপোর্ট রিয়েল-টাইমে পরীক্ষা করে।
সঠিক CUDA ড্রাইভার বা প্যাকেজ না থাকলে সহজ বাংলায় সমাধানের নির্দেশনা দেখায়।
"""

from __future__ import annotations

import platform
import sys
from typing import Any

# টেস্টে torch=None আর আর্গুমেন্ট বাদ দেওয়া—এই দুই অবস্থা আলাদা করতে বিশেষ সেন্টিনেল ব্যবহার করা হয়েছে।
_UNSET: Any = object()


def configure_utf8_output() -> None:
    """Configure stdout and stderr to use UTF-8 on Windows consoles."""
    # Windows PowerShell বা cp1252 কনসোলে বাংলা লেখা প্রিন্ট করলে যেন UnicodeEncodeError না হয়, তাই UTF-8 সেট করা।
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                # মক করা বা কাস্টম স্ট্রিমে reconfigure সমর্থিত না হলে নীরবে এড়িয়ে যাওয়া।
                pass


def collect_env_info(torch_module: Any = _UNSET) -> dict[str, Any]:
    """Collect runtime Python, PyTorch, and CUDA device information dynamically."""
    python_version = platform.python_version()
    python_full_version = sys.version.splitlines()[0] if sys.version else python_version
    python_executable = sys.executable

    import_error: str | None = None
    torch_mod: Any = None

    # আসল রানটাইমে ডাইনামিকভাবে torch ইমপোর্ট করার চেষ্টা করা, আর টেস্টের জন্য ইনজেক্টেড মডিউল ব্যবহার করা।
    if torch_module is _UNSET:
        try:
            import torch as imported_torch  # noqa: PLC0415

            torch_mod = imported_torch
        except (ImportError, OSError) as exc:
            # প্যাকেজ না থাকা (ImportError) বা Windows DLL লোড না হওয়ার (OSError) আসল কারণ ধরে রাখা।
            import_error = f"{type(exc).__name__}: {exc}"
            torch_mod = None
    elif torch_module is not None:
        torch_mod = torch_module

    torch_installed = torch_mod is not None
    if torch_installed:
        torch_version: str | None = str(getattr(torch_mod, "__version__", "unknown"))
        version_ns = getattr(torch_mod, "version", None)
        raw_cuda_ver = getattr(version_ns, "cuda", None) if version_ns is not None else None
        cuda_version: str | None = str(raw_cuda_ver) if raw_cuda_ver is not None else None

        cuda_ns = getattr(torch_mod, "cuda", None)
        cuda_available = bool(cuda_ns.is_available()) if cuda_ns is not None else False
    else:
        torch_version = None
        cuda_version = None
        cuda_available = False

    device_count = 0
    device_name: str | None = None
    vram_gb: float | None = None

    # CUDA সক্রিয় থাকলে প্রথম GPU-এর নাম ও মোট VRAM বাইট থেকে GB-তে হিসাব করা।
    if cuda_available and torch_mod is not None:
        device_count = int(torch_mod.cuda.device_count())
        if device_count > 0:
            device_name = str(torch_mod.cuda.get_device_name(0))
            props = torch_mod.cuda.get_device_properties(0)
            total_memory = getattr(props, "total_memory", None)
            if total_memory is not None:
                vram_gb = float(total_memory) / (1024 ** 3)

    return {
        "python_version": python_version,
        "python_full_version": python_full_version,
        "python_executable": python_executable,
        "torch_installed": torch_installed,
        "torch_version": torch_version,
        "import_error": import_error,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "device_count": device_count,
        "device_name": device_name,
        "vram_gb": vram_gb,
    }


def _format_cuda_install_guide(torch_installed: bool) -> list[str]:
    """Return step-by-step CUDA PyTorch setup instructions in simple Bengali."""
    lines = [
        "",
        "CUDA সাপোর্টসহ PyTorch ইন্সটল করার নির্দেশনা (GTX 1660 SUPER / NVIDIA GPU):",
        "১. প্রথমে টার্মিনালে `nvidia-smi` চালিয়ে আপনার NVIDIA ড্রাইভার ও সর্বোচ্চ সমর্থিত CUDA সংস্করণ দেখে নিন।",
    ]
    if torch_installed:
        lines.append(
            "২. বর্তমানে CPU-only বা CUDA-বিহীন torch ইন্সটল থাকলে সেটি আগে সরিয়ে নিন: `pip uninstall -y torch`"
        )
    else:
        lines.append(
            "২. যদি আগে CPU-only torch ইন্সটল করা থাকে তবে সেটি সরিয়ে নিন: `pip uninstall -y torch`"
        )
    lines.extend(
        [
            "৩. Python 3.14 এবং আধুনিক ড্রাইভারের জন্য অফিসিয়াল CUDA হুইল ইন্সটল করুন:",
            "   pip install torch --index-url https://download.pytorch.org/whl/cu132",
            "   (আপনার `nvidia-smi` অনুযায়ী অন্য CUDA সংস্করণ লাগলে https://pytorch.org/get-started/locally/ থেকে ড্রাইভার-ম্যাচিং cu128 / cu130 / cu132 URL ব্যবহার করুন।)",
            "৪. ইন্সটল শেষে আবার `python src/verify_env.py` চালিয়ে নিশ্চিত করুন যে `torch.cuda.is_available()` এর মান `True` হয়েছে।",
        ]
    )
    return lines


def format_env_report(info: dict[str, Any]) -> str:
    """Format the collected environment diagnostics into a human-readable report."""
    lines = [
        "=== NijerLLM Phase 0 Environment Verification ===",
        f"Python version   : {info['python_version']} ({info['python_executable']})",
    ]

    torch_installed = bool(info.get("torch_installed"))
    cuda_available = bool(info.get("cuda_available"))
    import_error = info.get("import_error")

    if torch_installed:
        lines.append(f"PyTorch (torch)  : Installed (version {info.get('torch_version')})")
    else:
        lines.append("PyTorch (torch)  : Not installed (ইন্সটল করা নেই বা লোড করা যায়নি)")
        if import_error:
            # Windows-এ DLL লোডিং (OSError) ও মিসিং প্যাকেজ (ImportError) আলাদা করে মূল কারণ দেখানো।
            if import_error.startswith("OSError"):
                lines.append(
                    f"মূল কারণ (DLL/সিস্টেম ত্রুটি): {import_error}"
                )
            else:
                lines.append(
                    f"মূল কারণ (প্যাকেজ লোড হয়নি): {import_error}"
                )

    lines.append(f"torch.cuda.is_available(): {cuda_available}")

    if torch_installed and cuda_available:
        device_name = info.get("device_name") or "Unknown GPU"
        cuda_version = info.get("cuda_version") or "Unknown"
        device_count = info.get("device_count", 0)
        vram_gb = info.get("vram_gb")
        vram_text = f"{vram_gb:.2f} GB" if isinstance(vram_gb, (int, float)) else "Unknown"

        lines.extend(
            [
                f"CUDA version     : {cuda_version}",
                f"GPU count        : {device_count}",
                f"GPU device       : {device_name}",
                f"GPU VRAM         : {vram_text}",
                "",
                "অভিনন্দন! আপনার পরিবেশ ও GPU সঠিকভাবে কনফিগার করা আছে — Phase 1 শুরু করার জন্য প্রস্তুত।",
            ]
        )
    else:
        lines.extend(_format_cuda_install_guide(torch_installed=torch_installed))

    return "\n".join(lines)


def main(torch_module: Any = _UNSET) -> int:
    """Run environment verification, print the report, and return exit status."""
    configure_utf8_output()
    info = collect_env_info(torch_module=torch_module)
    print(format_env_report(info))
    if info["torch_installed"] and info["cuda_available"]:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
