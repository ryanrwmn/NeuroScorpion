"""Idempotently wire NeuroScorpion's /dev/shm eval callback into llama.cpp."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMON_CPP = REPO_ROOT / "third_party" / "llama.cpp" / "common" / "common.cpp"
HEADER_PATH = REPO_ROOT / "neuroscorpion" / "proxy" / "neuroscorpion_ggml_cb.hpp"

MARKER = "NEUROSCORPION_SHM_TAP_PATCH"
ANCHOR = "cparams.cb_eval_user_data = params.cb_eval_user_data;"

text = COMMON_CPP.read_text(encoding="utf-8")

if MARKER in text:
    print("Already patched:", COMMON_CPP)
    sys.exit(0)

if ANCHOR not in text:
    print(f"ERROR: Could not find anchor '{ANCHOR}' in {COMMON_CPP}")
    sys.exit(1)

include_block = (
    f'// {MARKER}\n'
    f'#include "{HEADER_PATH}"\n'
)

hook_block = f"""{ANCHOR}
    // {MARKER}
    if (cparams.cb_eval == nullptr && neuroscorpion::is_shm_tap_enabled()) {{
        cparams.cb_eval = neuroscorpion::ggml_eval_tap_callback;
        cparams.cb_eval_user_data = nullptr;
    }}"""

text = include_block + text.replace(ANCHOR, hook_block, 1)
COMMON_CPP.write_text(text, encoding="utf-8")
print("Patched successfully:", COMMON_CPP)
