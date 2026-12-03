# Energy per inference and the power governor (KR260, measured)

Measured on the KR260 on 2026-12-02 with the bitstream from #2 (`a50c1b2`) + #4. Power is the
whole K26 SOM (PS + PL + DDR) from the INA260; temperature is the AMS PL sensor.

| File | What |
|---|---|
| `run_energy.sh` | On the board: stops `dsc-demo`, logs power, runs `dsc_bringup` (self-test, then `--reps 50000`, then Hank's CIFAR-10 cases), restarts `dsc-demo` |
| `power_log.py` | 20 Hz INA260 power + AMS temperatures to CSV (no root needed) |
| `energy_report.py` | Lines the power log up with `dsc_bringup`'s 24 phases and computes energy per call |
| `../../../demo/board/governor.py` | The power/temperature-cap governor (#3, option B) |
| `results/run1/` | Raw energy run: `power.csv`, `marks.txt`, `energy_run.txt`, `cases.txt`, `energy.csv` |
| `results/gov/` | Governor runs: calibration (`cal_r0/r3.csv`), governor on, governor off (one row per 0.5 s control step) |

```sh
sudo ./board/sw/energy/run_energy.sh 50000 results_energy/run1     # board, ~5 min
python3 board/sw/energy/energy_report.py results_energy/run1 --csv energy.csv
```

**Don't use the dashboard's Benchmark button (`POST /api/bench`) for this.** On 12/1 the
board froze about a minute after it was started and needed a power cycle. No log survived, so
the cause isn't proven, but this path (`dsc_bringup`, demo stopped) ran cleanly.

## Energy per inference

Stride-1 block (16×16×32 → 64), 50,000 calls per phase, all outputs bit-exact. Idle 3.227 W
(sd 0.056 W).

| Blocks pruned | `sched_len` | Time per call, skip on | Board energy, skip on | Board energy, skip off | Less energy |
|---|---|---|---|---|---|
| 0% | 256 | 363 µs | 1,196 µJ | 1,199 µJ | 1.00× |
| 36% | 166 | 245 µs | 815 µJ | 1,197 µJ | 1.47× |
| 57% | 116 | 179 µs | 601 µJ | 1,196 µJ | 1.99× |
| 65% | 104 | 163 µs | 564 µJ | 1,200 µJ | 2.13× |
| 90% | 65 | 112 µs | 377 µJ | 1,194 µJ | 3.16× |
| 100% | 64 | 111 µs | 372 µJ | 1,219 µJ | 3.28× |

Stride 2 levels off at about 1.6× (231 vs 369 µJ at 88–100%). Full table: `results/run1/energy.csv`.

- **Energy per inference falls in step with latency.** Board power hardly changes: 3.30–3.46 W
  while running vs 3.23 W idle.
- **The accelerator's own share isn't resolvable.** The power above idle per call is about
  10–50 µJ, scattered by sensor noise and drift. The table therefore reports whole-board
  energy (busy power × time per call).
- Time per call includes the driver's per-call overhead; it matches Daniel's `dsc_bringup`
  numbers from #5 within about 3%.

## Governor (#3, option B)

`governor.py` runs the real CIFAR-10 pipeline (ARM stem → FPGA block 1 → ARM proj → FPGA
block 2 → ARM head) on test images, using the demo's own code with the CPU cross-check off.
Every 0.5 s it reads mean power over the last 1 s and the PL temperature. Over either cap, it
steps down one rung. Under both caps by a margin for 2 s, it steps back up one rung.

| Rung | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Blocks pruned | 0% | 50% | 75% | 90% | 90% | 90% | 90% |
| Frame rate | target | target | target | target | ¾ | ½ | ¼ |

Pipeline depth and clock are fixed in this bitstream, so the knobs are sparsity level and
frame pacing.

**Calibration** (as fast as possible): 137 fps at 0% pruned and 142 fps at 90%, both at about
3.47 W. The ARM layers take about 7 ms per frame and the FPGA blocks under 0.5 ms, so pruning
barely moves full-pipeline power. Frame rate is the knob that does.

**Run:** target 120 fps, 3.33 W power cap from 25 s to 55 s, 80 s per run.

| Cap on (30–55 s) | Avg power | Steps over cap | Frame rate | Accuracy (whole run) |
|---|---|---|---|---|
| Governor on | 3.297 W | 4 / 50 (8%) | 41 fps | 69.9% |
| Governor off | 3.427 W | 50 / 50 | 120 fps | 72.4% |

Within about 2.5 s of the cap starting, the governor stepped through 50, 75 and 90% pruning
and then cut the frame rate. It then alternated between rungs 5 and 6, just under the cap.
After the cap ended, it was back at rung 0 by 65.5 s. Outside the cap window, both runs were
identical (3.43 W, 120 fps).

**Temperature cap:** implemented, but no run reached it. The PL stayed at about 26 °C under
full load.
