#!/usr/bin/env bash
# candidate_rollout_service.sh — durable, supervised candidate-rollout service.
# Samples SAPO candidates round after round into per-round dirs until STOP_FILE.
#
# AI/ML correctness (the objective is qhe 139 + hard 139):
#   * Base is derived from results/BEST.json EACH round (tag -> adapter path) and
#     its matching results/sapo_round_<tag>_problems.json. No stale hard-coded
#     adapter/style/problem-list, so we always roll out from the current best.
#   * Prompt style ALTERNATES per round (hard_instruction / qhe_completion),
#     because each batch must be single-style (trainer rejects mixed batches) yet
#     qhe_completion must also receive rollout->train signal. Hard-only rollout is
#     what kept qhe flat for many rounds.
# Detached-safe: launch with `setsid bash candidate_rollout_service.sh >/dev/null 2>&1 &`
set -u
REPO=/root/work/quantum-gpt2
VENV=/root/work/venvs/ms-swift-npu/bin/python
MODEL=/root/work/filestorage/Qwen2.5-14B
BEST=${BEST:-results/BEST.json}
NPU=${NPU:-0}
NGEN=${NGEN:-5}
ROOT_OUT=${ROOT_OUT:-sapo_rollouts/service_dual_npu${NPU}}
STOP_FILE=${STOP_FILE:-/root/work/quantum-gpt2/sapo_rollouts/.STOP_dual_npu${NPU}}
LOG=${LOG:-/root/work/quantum-gpt2/logs/candidate_rollout_service_dual_npu${NPU}.log}
STATUS=${STATUS:-/root/work/quantum-gpt2/logs/candidate_rollout_service_dual_npu${NPU}.status.json}
PIDFILE=${PIDFILE:-/root/work/quantum-gpt2/logs/candidate_rollout_service_dual_npu${NPU}.pid}
SLEEP_BETWEEN=${SLEEP_BETWEEN:-30}
STYLES=(hard_instruction qhe_completion)
cd "$REPO" || exit 1
mkdir -p "$ROOT_OUT" "$(dirname "$LOG")"
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
  echo "already running pid=$(cat "$PIDFILE")" >&2; exit 0
fi
echo $$ > "$PIDFILE"
log(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "service start pid=$$ best=$BEST npu=$NPU ngen=$NGEN styles=${STYLES[*]}"
rnd=0
while :; do
  if [ -f "$STOP_FILE" ]; then log "STOP_FILE present -> exit"; break; fi
  # --- resolve BEST adapter + tag + problem list (fresh every round) --------- #
  best_line=$("$VENV" - "$BEST" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print(d.get("tag", "-"), d.get("adapter_path", "-"))
except Exception:
    print("- -")
PY
)
  tag=$(echo "$best_line" | awk '{print $1}')
  adapter=$(echo "$best_line" | awk '{print $2}')
  if [ "$tag" = "-" ] || [ "$adapter" = "-" ] || [ ! -d "$adapter" ]; then
    log "no usable BEST ($BEST tag=$tag adapter=$adapter) -> wait"
    sleep "$SLEEP_BETWEEN"; continue
  fi
  plist="results/sapo_round_${tag}_problems.json"
  if [ ! -f "$plist" ]; then
    log "no problem list for BEST tag=$tag ($plist) -> wait"
    sleep "$SLEEP_BETWEEN"; continue
  fi
  style=${STYLES[$((rnd % ${#STYLES[@]}))]}
  rnd=$((rnd+1))
  rdir="$ROOT_OUT/round_$(printf '%04d' "$rnd")_$(date -u +%Y%m%dT%H%M%SZ)"
  log "round $rnd start style=$style tag=$tag -> $rdir"
  "$VENV" train/sapo_rollout_harness.py \
    --model "$MODEL" --adapter "$adapter" \
    --problem-list "$plist" --restrict heldout --style "$style" \
    --npu "$NPU" --num-generations "$NGEN" --rounds 1 \
    --output-dir "$rdir" >>"$LOG" 2>&1
  rc=$?
  lines=$(wc -l < "$rdir/candidates.jsonl" 2>/dev/null || echo 0)
  man="no"; [ -f "$rdir/manifest.json" ] && man="yes"
  log "round $rnd done style=$style rc=$rc candidates=$lines manifest=$man"
  printf '{"round":%d,"ts":"%s","style":"%s","tag":"%s","rc":%d,"candidates":%s,"manifest":"%s","dir":"%s"}\n' \
    "$rnd" "$(date -u +%FT%TZ)" "$style" "$tag" "$rc" "${lines:-0}" "$man" "$rdir" > "$STATUS"
  if [ -f "$STOP_FILE" ]; then log "STOP after round $rnd"; break; fi
  sleep "$SLEEP_BETWEEN"
done
log "service exiting (pid $$)"
rm -f "$PIDFILE"
