#!/bin/bash

set -eou pipefail
set -x

ENDPOINT="$1"
LOG="$2"

run() {
	echo -e "\n\nendpoint=$ENDPOINT jobs=$1 dataset=$2 limit=${3:-all}"
	uv run send_requests.py --reasoning-effort low -j "$1" --endpoint "$ENDPOINT" ${3:+--limit "$3"} "$2"
}

{
	run 1 datasets/gpqa_stack16.jsonl
	run 32 datasets/gpqa_stack16.jsonl
	run 1 datasets/gpqa_main.jsonl 4
	run 32 datasets/gpqa_main.jsonl 64
} | (trap '' INT; tee "$LOG")
