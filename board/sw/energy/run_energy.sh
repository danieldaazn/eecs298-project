#!/bin/sh
# run_energy.sh — energy per inference on the KR260, per sparsity level, skip on vs off.
#
#   sudo ./board/sw/energy/run_energy.sh [REPS] [OUTDIR]
#
# Stops dsc-demo (so only one process drives the FPGA), logs INA260 power and AMS
# temperatures at 20 Hz, runs dsc_bringup's self-test once, then one long run with
# --reps REPS: 12 points (0..100% pruned, stride 1 and 2) x skip on/off = 24 steady
# phases that energy_report.py lines up with the power log. Idle gaps around it give
# the baseline. Then a short run of Hank's real CIFAR-10 exports for correctness.
# Restarts dsc-demo at the end, even on failure.
set -u
REPS=${1:-50000}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=${2:-$ROOT/results_energy/$(date +%Y%m%d_%H%M%S)}
BIN=$ROOT/board/sw/dsc_bringup
EXPORT=$ROOT/demo/model/export
IDLE_S=20
mkdir -p "$OUT"

mark() { echo "$(date +%s.%N) $*" >> "$OUT/marks.txt"; echo "[$(date +%T)] $*"; }

restore() {
    [ -n "${LOGGER:-}" ] && kill "$LOGGER" 2>/dev/null
    mark "restart dsc-demo"
    systemctl start dsc-demo
}
trap restore EXIT

mark "stop dsc-demo"
systemctl stop dsc-demo
sleep 2

python3 "$ROOT/board/sw/energy/power_log.py" "$OUT/power.csv" &
LOGGER=$!
sleep 1

mark "selftest start"
"$BIN" --reps 10 > "$OUT/selftest.txt" 2>&1
rc=$?
mark "selftest end rc=$rc"
if [ $rc -ne 0 ] || ! grep -q "BRING-UP PASSED" "$OUT/selftest.txt"; then
    mark "ABORT: self-test failed, see selftest.txt"
    exit 1
fi

mark "idle start"; sleep $IDLE_S; mark "idle end"
# dsc_bringup always runs its 12 synthetic points (0..100% pruned, stride 1 and 2), each
# REPS calls skip on then REPS skip off, back to back. Those 24 steady phases are the
# energy measurement; their lengths come from the latency table this run prints.
mark "energy start"
"$BIN" --reps "$REPS" > "$OUT/energy_run.txt" 2>&1
mark "energy end rc=$?"
mark "idle start"; sleep $IDLE_S; mark "idle end"
# Hank's real CIFAR-10 block-1 exports at each level: correctness on hardware vs
# expected_pw_out.bin, plus latency (short run, not part of the energy measurement).
mark "cases start"
"$BIN" --reps 200 --case "$EXPORT/s0/b1" --case "$EXPORT/s50/b1" --case "$EXPORT/s75/b1" \
    --case "$EXPORT/s90/b1" > "$OUT/cases.txt" 2>&1
mark "cases end rc=$?"
mark "done"
