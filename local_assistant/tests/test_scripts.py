"""The model download/start shell scripts, run with a fake curl and a fake llama-server."""

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

# Real file list of unsloth/Qwen3.5-2B-GGUF (Hugging Face, Oct 26 2026).
QWEN35_2B_FILES = [
    ".gitattributes", "Qwen3.5-2B-BF16.gguf", "Qwen3.5-2B-IQ4_NL.gguf", "Qwen3.5-2B-IQ4_XS.gguf",
    "Qwen3.5-2B-Q3_K_M.gguf", "Qwen3.5-2B-Q3_K_S.gguf", "Qwen3.5-2B-Q4_0.gguf", "Qwen3.5-2B-Q4_1.gguf",
    "Qwen3.5-2B-Q4_K_M.gguf", "Qwen3.5-2B-Q4_K_S.gguf", "Qwen3.5-2B-Q5_K_M.gguf", "Qwen3.5-2B-Q8_0.gguf",
    "Qwen3.5-2B-UD-Q4_K_XL.gguf", "README.md", "imatrix_unsloth.gguf_file",
    "mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf",
]

needs_bash = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("python3") is None,
                                reason="needs bash and python3")


def _exe(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def fakes(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    listing = tmp_path / "listing.json"
    listing.write_text(json.dumps([{"type": "file", "path": p} for p in QWEN35_2B_FILES]))
    log = tmp_path / "curl.log"
    # Fake curl: API calls print the listing; downloads create the -o file and log the URL.
    _exe(bin_dir / "curl", f'''
out=""; url=""
while [ $# -gt 0 ]; do
  case "$1" in -o) out="$2"; shift 2;; -C|--retry) shift 2;; -*) shift;; *) url="$1"; shift;; esac
done
case "$url" in */api/models/*) cat "{listing}";; *) echo "$url" >> "{log}"; echo fake > "$out";; esac
''')
    _exe(bin_dir / "llama-server", 'echo "ARGS: $*"\n')
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", MODEL_DIR=str(tmp_path / "models"),
               HOME=str(tmp_path))
    return env, tmp_path, log


def run(script, env, *args):
    return subprocess.run(["bash", str(SCRIPTS / script), *args], env=env, capture_output=True, text=True)


@needs_bash
def test_download_default_picks_q4km_and_f16_encoder(fakes):
    env, tmp, log = fakes
    r = run("download_llm.sh", env, "qwen3.5-2b")
    assert r.returncode == 0, r.stderr
    got = sorted(p.name for p in (tmp / "models" / "qwen3.5-2b").iterdir())
    assert got == ["Qwen3.5-2B-Q4_K_M.gguf", "mmproj-F16.gguf"]
    urls = log.read_text().split()
    assert urls == ["https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
                    "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf"]


@needs_bash
def test_start_uses_downloaded_files_with_thinking_off(fakes):
    env, tmp, _ = fakes
    run("download_llm.sh", env, "qwen3.5-2b")
    r = subprocess.run(["bash", str(SCRIPTS / "start_llm_server.sh")],
                       env=dict(env, MODEL="qwen3.5-2b"), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "Qwen3.5-2B-Q4_K_M.gguf --mmproj" in r.stdout and "mmproj-F16.gguf" in r.stdout
    assert "--reasoning off" in r.stdout and "--top-k 20" in r.stdout and "-c 4096" in r.stdout


@needs_bash
def test_start_old_model_from_jetson_flat_layout(fakes):
    env, tmp, _ = fakes
    models = tmp / "models"
    models.mkdir()
    (models / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf").write_text("x")
    (models / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf").write_text("x")
    r = subprocess.run(["bash", str(SCRIPTS / "start_llm_server.sh")],
                       env=dict(env, MODEL="qwen2.5-vl-3b"), capture_output=True, text=True)
    assert "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj" in r.stdout
    assert "--reasoning" not in r.stdout


@needs_bash
def test_start_old_model_falls_back_to_hf_download(fakes):
    env, _, _ = fakes
    r = subprocess.run(["bash", str(SCRIPTS / "start_llm_server.sh")],
                       env=dict(env, MODEL="qwen2.5-vl-3b"), capture_output=True, text=True)
    assert "-hf ggml-org/Qwen2.5-VL-3B-Instruct-GGUF" in r.stdout


@needs_bash
def test_missing_model_says_how_to_download(fakes):
    env, _, _ = fakes
    r = subprocess.run(["bash", str(SCRIPTS / "start_llm_server.sh")],
                       env=dict(env, MODEL="qwen3-vl-4b"), capture_output=True, text=True)
    assert r.returncode == 1 and "download_llm.sh qwen3-vl-4b" in r.stderr


@needs_bash
def test_unknown_model_lists_choices(fakes):
    env, _, _ = fakes
    r = run("download_llm.sh", env, "qwen9")
    assert r.returncode == 1 and "qwen3.5-2b" in r.stderr


@needs_bash
def test_pick_files_variants():
    def pick(names):
        out = subprocess.run(["bash", "-c", f"source {SCRIPTS / 'models.sh'}; pick_files"],
                             input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
        return out
    # Qwen's official naming style
    assert pick(["Qwen3VL-2B-Instruct-Q4_K_M.gguf", "Qwen3VL-2B-Instruct-Q8_0.gguf",
                 "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf", "mmproj-Qwen3VL-2B-Instruct-F16.gguf"]) == \
        ["Qwen3VL-2B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-2B-Instruct-F16.gguf"]
    # ggml-org naming (only a Q8_0 encoder)
    assert pick(["Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"]) == \
        ["Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"]
    assert pick(["README.md"]) == ["", ""]
