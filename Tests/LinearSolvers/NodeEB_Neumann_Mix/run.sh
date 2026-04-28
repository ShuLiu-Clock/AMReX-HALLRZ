#!/usr/bin/env bash
set -euo pipefail

NPROC="${1:-1}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

make DIM=2 -j4
exe="$(ls -1 *.ex | head -n1)"
mpiexec -n "${NPROC}" "./${exe}" inputs.2d
