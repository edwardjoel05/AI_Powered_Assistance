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

mkdir -p "${SCRATCH}"

cd "${V0_1_ROOT}"
if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

echo "=== capture_verification_evidence ===" | tee "${SCRATCH}/capture_meta.log"
echo "scratch=${SCRATCH}" | tee -a "${SCRATCH}/capture_meta.log"
echo "repo=${REPO_ROOT}" | tee -a "${SCRATCH}/capture_meta.log"
echo "image_fixture=${BUS_JPG}" | tee -a "${SCRATCH}/capture_meta.log"

test -f "${BUS_JPG}"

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
  rg -n "82%|under each|DisplayPort|TensorRT|V4L2|MJPG|fullscreen|overlay_rendered|Display window opened|video_frame_" \
    "${V0_1_ROOT}/src" "${V0_1_ROOT}/scripts" "${V0_1_ROOT}/README.md" "${V0_1_ROOT}/tests" || true
} | tee "${SCRATCH}/v01_grep_evidence.txt"

{
  echo "=== Repo layout $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  ls -la "${REPO_ROOT}"
  echo "=== V0.1 tracked files (git ls-tree HEAD V0.1) ==="
  git -C "${REPO_ROOT}" ls-tree -r --name-only HEAD V0.1 docs shared
  echo "=== On-disk V0.1/src ==="
  ls -la "${V0_1_ROOT}/src"
  echo "=== On-disk tests/fixtures ==="
  ls -la "${V0_1_ROOT}/tests/fixtures"
} | tee "${SCRATCH}/v01_layout.log"

{
  echo "=== git diff --name-only ${GIT_BASE}..HEAD ==="
  git -C "${REPO_ROOT}" diff --name-only "${GIT_BASE}..HEAD"
  echo "=== git log -3 --oneline ==="
  git -C "${REPO_ROOT}" log -3 --oneline
  echo "=== assert tracked paths exist on disk ==="
  while IFS= read -r path; do
    [[ -z "${path}" ]] && continue
    test -e "${REPO_ROOT}/${path}" || { echo "MISSING: ${path}" >&2; exit 1; }
    echo "ok ${path}"
  done < <(git -C "${REPO_ROOT}" diff --name-only "${GIT_BASE}..HEAD")
} | tee "${SCRATCH}/CHANGED_FILES.txt"

cp "${SCRATCH}/CHANGED_FILES.txt" "${SCRATCH}/v01_changed_files_manifest.log"

echo "Evidence capture complete." | tee -a "${SCRATCH}/capture_meta.log"