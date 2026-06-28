#!/usr/bin/env bash
# Capture V0.1 verification evidence to the goal scratch directory.
# Usage: ./scripts/capture_verification_evidence.sh <SCRATCH_DIR> [GIT_BASE_REF]

set -euo pipefail

SCRATCH="${1:?scratch directory required}"
GIT_BASE="${2:-5b2bfe81^}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V0_1_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${V0_1_ROOT}/.." && pwd)"
BUS_JPG="${V0_1_ROOT}/tests/fixtures/bus.jpg"
BUS_MP4="${SCRATCH}/bus_verification.mp4"
MAKE_BUS_VIDEO="${V0_1_ROOT}/scripts/make_bus_video.py"
VERIFICATION_STAMP="${V0_1_ROOT}/scripts/verification_stamp.txt"

mkdir -p "${SCRATCH}"

cd "${V0_1_ROOT}"
if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

EVIDENCE_ROUND="$(python3 -c "import re; from pathlib import Path; text=Path('${MAKE_BUS_VIDEO}').read_text(); m=re.search(r'^EVIDENCE_ROUND\\s*=\\s*(\\d+)', text, re.M); print(m.group(1) if m else 'unknown')")"

echo "=== capture_verification_evidence ===" | tee "${SCRATCH}/capture_meta.log"
echo "evidence_round=${EVIDENCE_ROUND}" | tee -a "${SCRATCH}/capture_meta.log"
echo "captured_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "${SCRATCH}/capture_meta.log"
echo "scratch=${SCRATCH}" | tee -a "${SCRATCH}/capture_meta.log"
echo "repo=${REPO_ROOT}" | tee -a "${SCRATCH}/capture_meta.log"
echo "head=$(git -C "${REPO_ROOT}" rev-parse --short HEAD)" | tee -a "${SCRATCH}/capture_meta.log"
echo "image_fixture=${BUS_JPG}" | tee -a "${SCRATCH}/capture_meta.log"
echo "make_bus_video=${MAKE_BUS_VIDEO}" | tee -a "${SCRATCH}/capture_meta.log"
if [[ -f "${VERIFICATION_STAMP}" ]]; then
  echo "verification_stamp=$(cat "${VERIFICATION_STAMP}")" | tee -a "${SCRATCH}/capture_meta.log"
fi

test -f "${BUS_JPG}"
test -f "${MAKE_BUS_VIDEO}"

python3 scripts/make_bus_video.py "${BUS_MP4}" | tee -a "${SCRATCH}/capture_meta.log"
test -f "${BUS_MP4}"

pytest tests/ -v 2>&1 | tee "${SCRATCH}/v01_pytest.log"

python3 scripts/verify_logic.py "${SCRATCH}/v01_annotated_bus.jpg" 2>&1 | tee "${SCRATCH}/v01_logic_test.log"

COMMON_ARGS=(
  --max-frames 15
  --device cpu
  --log-every 0.1
)

echo "launch_1_source=image" | tee -a "${SCRATCH}/capture_meta.log"
python3 src/main.py \
  "${COMMON_ARGS[@]}" \
  --source "${BUS_JPG}" \
  --save-frame "${SCRATCH}/v01_launch_1_annotated.jpg" \
  2>&1 | tee "${SCRATCH}/v01_launch_1.log"

echo "launch_2_source=video" | tee -a "${SCRATCH}/capture_meta.log"
python3 src/main.py \
  "${COMMON_ARGS[@]}" \
  --source "${BUS_MP4}" \
  --save-frame "${SCRATCH}/v01_launch_2_annotated.jpg" \
  2>&1 | tee "${SCRATCH}/v01_launch_2.log"

{
  echo "=== Grep evidence $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  rg -n "make_bus_video|video_frame_|82%|under each|DisplayPort|TensorRT|V4L2|MJPG|fullscreen|overlay_rendered|Display window opened" \
    "${V0_1_ROOT}/src" "${V0_1_ROOT}/scripts" "${V0_1_ROOT}/README.md" "${V0_1_ROOT}/tests" || true
} | tee "${SCRATCH}/v01_grep_evidence.txt"

{
  echo "=== Repo layout $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  ls -la "${REPO_ROOT}"
  echo "=== HEAD commit ==="
  git -C "${REPO_ROOT}" log -1 --oneline
  echo "=== V0.1 tracked files (git ls-tree HEAD) ==="
  git -C "${REPO_ROOT}" ls-tree -r --name-only HEAD V0.1 docs shared
  echo "=== On-disk V0.1/scripts ==="
  ls -la "${V0_1_ROOT}/scripts"
  echo "=== On-disk V0.1/src ==="
  ls -la "${V0_1_ROOT}/src"
  echo "=== On-disk tests/fixtures ==="
  ls -la "${V0_1_ROOT}/tests/fixtures"
} | tee "${SCRATCH}/v01_layout.log"

{
  echo "=== git diff --name-only ${GIT_BASE}..HEAD ==="
  git -C "${REPO_ROOT}" diff --name-only "${GIT_BASE}..HEAD"
  echo "=== git log -5 --oneline ==="
  git -C "${REPO_ROOT}" log -5 --oneline
  echo "=== required V0.1 paths ==="
  for path in \
    V0.1/scripts/make_bus_video.py \
    V0.1/scripts/capture_verification_evidence.sh \
    V0.1/src/main.py \
    V0.1/src/camera.py \
    V0.1/src/detector.py \
    V0.1/src/overlay.py \
    V0.1/src/display.py \
    V0.1/tests/fixtures/bus.jpg; do
    test -e "${REPO_ROOT}/${path}" && echo "ok ${path}" || echo "MISSING ${path}"
  done
  echo "=== assert all diff paths exist ==="
  while IFS= read -r path; do
    [[ -z "${path}" ]] && continue
    test -e "${REPO_ROOT}/${path}" || { echo "MISSING: ${path}" >&2; exit 1; }
    echo "ok ${path}"
  done < <(git -C "${REPO_ROOT}" diff --name-only "${GIT_BASE}..HEAD")
} | tee "${SCRATCH}/CHANGED_FILES.txt"

cp "${SCRATCH}/CHANGED_FILES.txt" "${SCRATCH}/v01_changed_files_manifest.log"

echo "Evidence capture complete." | tee -a "${SCRATCH}/capture_meta.log"