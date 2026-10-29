# Model presets shared by download_llm.sh and start_llm_server.sh. Source this file.
#
#   name            Hugging Face repo                       notes
#   qwen3.5-2b      unsloth/Qwen3.5-2B-GGUF                 DEFAULT since Oct 26 2026. 1.28 GB + 0.67 GB encoder
#   qwen3.5-4b      unsloth/Qwen3.5-4B-GGUF                 best benchmarks that fit; tight next to V0.2
#   qwen3-vl-2b     Qwen/Qwen3-VL-2B-Instruct-GGUF          official Qwen files
#   qwen3-vl-4b     Qwen/Qwen3-VL-4B-Instruct-GGUF          official Qwen files
#   qwen2.5-vl-3b   ggml-org/Qwen2.5-VL-3B-Instruct-GGUF    tested Oct 25 (docs/RESULTS.md); fallback
#   lfm3-vl-2b      LiquidAI/LFM3-VL-2B-GGUF                Liquid AI, Oct 2026. 1.10 GB + 0.38 GB encoder.
#                                                           Needs llama.cpp b11960 (Oct 28 2026) or newer.
#
# Qwen3.5 thinks before answering by default in some sizes; --reasoning off turns that off
# (it would add seconds). Sampling flags follow Qwen's model cards for image questions; the
# assistant still sends its own temperature (0, see config.yaml).

DEFAULT_MODEL="lfm3-vl-2b"  # lfm3 branch; qwen3.5-2b on local-llm
QWEN_VL_SAMPLING=(--top-k 20 --top-p 0.8)  # no presence penalty: it hurt short answers (docs/RESULTS.md)

# Sets MODEL_REPO and MODEL_FLAGS (array) for preset $1. Returns 1 for unknown names.
model_preset() {
  MODEL_FLAGS=()
  case "$1" in
    qwen3.5-2b)    MODEL_REPO="unsloth/Qwen3.5-2B-GGUF";   MODEL_FLAGS=(--reasoning off "${QWEN_VL_SAMPLING[@]}") ;;
    qwen3.5-4b)    MODEL_REPO="unsloth/Qwen3.5-4B-GGUF";   MODEL_FLAGS=(--reasoning off "${QWEN_VL_SAMPLING[@]}") ;;
    qwen3-vl-2b)   MODEL_REPO="Qwen/Qwen3-VL-2B-Instruct-GGUF"; MODEL_FLAGS=("${QWEN_VL_SAMPLING[@]}") ;;
    qwen3-vl-4b)   MODEL_REPO="Qwen/Qwen3-VL-4B-Instruct-GGUF"; MODEL_FLAGS=("${QWEN_VL_SAMPLING[@]}") ;;
    qwen2.5-vl-3b) MODEL_REPO="ggml-org/Qwen2.5-VL-3B-Instruct-GGUF" ;;
    # Liquid's card recommends repeat penalty 1.1 (the assistant sends temperature 0 itself).
    # LFM3 reasons before answering by default; without --reasoning off its whole 120-token
    # budget went to hidden thinking and most answers came back empty (Mac, Oct 29).
    # --swa-full: LFM3 has sliding-window attention layers; by default llama.cpp trims their
    # cache, which stopped the early photo read from being reused (516 of 714 tokens read
    # again after release, Mac Oct 29). Keeping the full window costs a little memory at 4K.
    lfm3-vl-2b)    MODEL_REPO="LiquidAI/LFM3-VL-2B-GGUF"; MODEL_FLAGS=(--reasoning off --repeat-penalty 1.1 --swa-full) ;;
    *) return 1 ;;
  esac
}

model_names() { echo "qwen3.5-2b qwen3.5-4b qwen3-vl-2b qwen3-vl-4b qwen2.5-vl-3b lfm3-vl-2b"; }

# Picks the files a preset needs from a list of file names on stdin (one per line):
# the Q4_K_M language model and the image encoder (F16 preferred, then Q8_0, then any).
# Prints two lines: weights, mmproj (either may be empty).
pick_files() {
  python3 -c '
import sys
names = [l.strip() for l in sys.stdin if l.strip().endswith(".gguf")]
mm = [n for n in names if "mmproj" in n.lower()]
lm = [n for n in names if n not in mm and "Q4_K_M" in n and "UD-" not in n]
lm.sort(key=len)
def pref(n):
    u = n.upper()
    return (0 if "F16" in u and "BF16" not in u else 1 if "Q8_0" in u else 2 if "BF16" in u else 3, len(n))
mm.sort(key=pref)
print(lm[0] if lm else "")
print(mm[0] if mm else "")
'
}

# Finds downloaded files for a preset. Sets WEIGHTS and MMPROJ (empty if not found).
find_local_files() {
  local preset="$1" dir="$2/$1"
  WEIGHTS=""; MMPROJ=""
  if [ -d "$dir" ]; then
    WEIGHTS="$(ls "$dir"/*.gguf 2>/dev/null | grep -vi mmproj | head -1 || true)"
    MMPROJ="$(ls "$dir"/*.gguf 2>/dev/null | grep -i mmproj | head -1 || true)"
  fi
  # Oct 25 Jetson setup put the Qwen2.5 files straight into ~/models.
  if [ -z "$WEIGHTS" ] && [ "$preset" = "qwen2.5-vl-3b" ]; then
    WEIGHTS="$(ls "$2"/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf 2>/dev/null | head -1 || true)"
    MMPROJ="$(ls "$2"/mmproj-Qwen2.5-VL-3B-Instruct-*.gguf 2>/dev/null | head -1 || true)"
  fi
}
