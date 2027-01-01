#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONOPTIMIZE
make -s -C AutoPrize_Round3_Lab build/{bench,guard,paired-check,sparse,bands,ladder,irregular,stripes,cancelrank,sparse16,grain64,oscillate,opposed,signs,patchy,varied}
python3 lab/qa.py "$1" "$2"
