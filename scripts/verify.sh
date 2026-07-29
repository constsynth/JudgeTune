#!/usr/bin/env bash

set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repository_root}"

if [[ -x ".venv/bin/python" ]]; then
  python_executable=".venv/bin/python"
else
  python_executable="python3"
fi

"${python_executable}" -m pytest
