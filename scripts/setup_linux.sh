#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
    printf '%s\n' 'This setup script requires Linux.' >&2
    exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
    printf '%s\n' 'uv is required. Install it for your user, then run this script again.' >&2
    exit 1
fi

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root_dir"

python_bin="${PYTHON_BIN:-}"
if [[ -z "$python_bin" ]]; then
    if ! python_bin="$(uv python find --no-python-downloads 3.11)"; then
        printf '%s\n' 'Python 3.11 is required. Run uv python install 3.11 or set PYTHON_BIN.' >&2
        exit 1
    fi
fi
if ! "$python_bin" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))'; then
    printf 'Select a working Python 3.11 executable with PYTHON_BIN (found %s).\n' "$python_bin" >&2
    exit 1
fi

UV_PROJECT_ENVIRONMENT="$root_dir/.venv" uv sync --locked --python "$python_bin" --group dev \
    --extra media --extra tracking --extra dataset
env -u VIDEO_LOGO_MASKER_CONFIG "$root_dir/.venv/bin/video-logo-masker" --profile development doctor
