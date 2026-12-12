#!/usr/bin/env python3
"""Energy per inference from a run_energy.sh result folder.

    python3 energy_report.py RESULTS_DIR [--csv OUT.csv]

Inputs (written by run_energy.sh): power.csv (20 Hz INA260 + AMS), marks.txt (phase
timestamps), energy_run.txt (dsc_bringup --reps N output, incl. its latency table).

Method:
- Idle power = mean over the idle windows (first 3 s of each dropped to let it settle).
- dsc_bringup runs 12 points back to back, each N calls skip on then N calls skip off.
  Phase i lasts about N x median call time; those predicted lengths are scaled to fit
  the measured run (energy start..end marks), and only the middle 50 % of each phase is
  averaged, so boundary errors don't leak between phases.
- Per phase: busy power, delta = busy - idle, wall time per call = phase length / N.
  Incremental energy per call = delta x time per call (what running the block adds).
  Whole-board energy per call = busy x time per call (includes the board's idle draw).
Power is the whole K26 SOM (PS + PL + DDR), not the accelerator alone.
"""
import argparse
import csv
import re
import statistics
import sys

ROW = re.compile(r'^(random, \d+% blocks pruned)\s+s(\d)\s+(\d+)%\s+(\d+)\s+([\d.]+)\s+([\d.]+)')
REPS = re.compile(r'median of (\d+) calls')


def load(d):
    power = []
    with open(f'{d}/power.csv') as f:
        for r in csv.DictReader(f):
            power.append((float(r['t']), float(r['power_w']),
                          float(r['pl_temp_c']) if r['pl_temp_c'] else float('nan')))
    marks = []
    with open(f'{d}/marks.txt') as f:
        for line in f:
            t, msg = line.split(' ', 1)
            marks.append((float(t), msg.strip()))
    text = open(f'{d}/energy_run.txt').read()
    reps = int(REPS.search(text).group(1))
    rows = []
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            rows.append(dict(name=m.group(1), stride=int(m.group(2)), sparsity=int(m.group(3)),
                             sched_len=int(m.group(4)), skip_us=float(m.group(5)), dense_us=float(m.group(6))))
    return power, marks, reps, rows


def mean_between(power, t0, t1, col=1):
    v = [p[col] for p in power if t0 <= p[0] <= t1]
    return (statistics.fmean(v), statistics.pstdev(v), len(v)) if v else (float('nan'), 0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--csv')
    a = ap.parse_args()
    power, marks, reps, rows = load(a.dir)
    if not rows:
        sys.exit('no latency table in energy_run.txt (did the run finish?)')

    # Idle baseline.
    idle = []
    for (t0, m0), (t1, m1) in zip(marks, marks[1:]):
        if m0 == 'idle start' and m1 == 'idle end':
            idle += [p[1] for p in power if t0 + 3 <= p[0] <= t1]
    idle_w, idle_sd = statistics.fmean(idle), statistics.pstdev(idle)

    t_start = next(t for t, m in marks if m == 'energy start')
    t_end = next(t for t, m in marks if m.startswith('energy end'))
    phases = []
    for r in rows:
        phases.append((r, 'skip', reps * r['skip_us'] * 1e-6))
        phases.append((r, 'dense', reps * r['dense_us'] * 1e-6))
    predicted = sum(p[2] for p in phases)
    # Process start-up (open UIO, map DMA) is tiny next to minutes of calls; any
    # per-call loop overhead is spread proportionally by the scale factor.
    scale = (t_end - t_start) / predicted

    out = []
    t = t_start
    for r, mode, dur in phases:
        d = dur * scale
        lo, hi = t + 0.25 * d, t + 0.75 * d
        busy, sd, n = mean_between(power, lo, hi)
        pl_temp = mean_between(power, lo, hi, col=2)[0]
        call_s = d / reps
        out.append(dict(stride=r['stride'], sparsity_pct=r['sparsity'], sched_len=r['sched_len'],
                        skip_en=1 if mode == 'skip' else 0,
                        call_us=round(call_s * 1e6, 1),
                        fps=round(1 / call_s, 1),
                        busy_w=round(busy, 3), delta_w=round(busy - idle_w, 3), samples=n,
                        energy_incr_uj=round((busy - idle_w) * call_s * 1e6, 1),
                        energy_board_uj=round(busy * call_s * 1e6, 1),
                        pl_temp_c=round(pl_temp, 1)))
        t += d

    print(f'reps per phase: {reps}   run: {t_end - t_start:.1f} s (predicted {predicted:.1f} s, '
          f'scale {scale:.3f})')
    print(f'idle power: {idle_w:.3f} W (sd {idle_sd:.3f}, n={len(idle)})\n')
    hdr = f"{'s':>2} {'pruned':>6} {'len':>4} {'skip':>4} {'call_us':>8} {'calls/s':>8} " \
          f"{'busy_W':>7} {'dW':>6} {'E_incr_uJ':>9} {'E_board_uJ':>10} {'PL_C':>5}"
    print(hdr)
    for o in out:
        print(f"{o['stride']:>2} {o['sparsity_pct']:>5}% {o['sched_len']:>4} {'on' if o['skip_en'] else 'off':>4} "
              f"{o['call_us']:>8.1f} {o['fps']:>8.0f} {o['busy_w']:>7.3f} {o['delta_w']:>6.3f} "
              f"{o['energy_incr_uj']:>9.1f} {o['energy_board_uj']:>10.1f} {o['pl_temp_c']:>5.1f}")

    print('\nskip on vs off, same weights (energy per call, whole board):')
    for i in range(0, len(out), 2):
        on, off = out[i], out[i + 1]
        print(f"  s{on['stride']} {on['sparsity_pct']:>3}% pruned: {on['energy_board_uj']:7.1f} vs "
              f"{off['energy_board_uj']:7.1f} uJ  -> {off['energy_board_uj'] / on['energy_board_uj']:.2f}x less "
              f"(incremental {on['energy_incr_uj']:.1f} vs {off['energy_incr_uj']:.1f} uJ)")

    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f'\nwrote {a.csv}')


if __name__ == '__main__':
    main()
