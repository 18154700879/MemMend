#!/usr/bin/env bash
set -euo pipefail
set +x

ROOT=/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway
KEYS_FILE=/Users/ss/projects_0915/LongMemEval-V2_old/keys_pool/set_keys.sh
cd "$ROOT"

set -a
# The key file is local and its contents are never written to logs.
source "$KEYS_FILE" >/dev/null 2>&1
set +a
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_$$"
OUTPUT="$ROOT/runs/gateway_50rpm_continuous_${RUN_ID}.jsonl"
printf 'Starting both models at 50 RPM each; result log: %s\n' "$OUTPUT"
exec /opt/homebrew/bin/python3 -B "$ROOT/send_gateway_50rpm.py" \
  --model both --continuous --output "$OUTPUT"
