#!/usr/bin/env python3
"""Energy-adaptive governor (PR #3, option B): hold a board-power and a PL-temperature cap
by stepping between operating points, on the real CIFAR-10 pipeline on the KR260.

    sudo systemctl stop dsc-demo                 # the governor needs the FPGA to itself
    sudo python3 governor.py --duration 90 --fps 200 --power-cap 3.6 --temp-cap 70 \
        --cap-schedule 0:9,30:3.6,60:9 --csv gov.csv
    sudo python3 governor.py --fixed 0 ...       # governor off: hold rung 0, for comparison
    sudo systemctl start dsc-demo

Operating points ("rungs"), best quality first. Stepping down trades accuracy first
(more pruned pointwise blocks: same frame rate, less FPGA time per frame, less energy per
frame), then throughput (frame rate), which is the knob that moves power most:

    rung 0..3:  0 / 50 / 75 / 90 % pruned at the target fps
    rung 4..6:  90 % pruned at 3/4, 1/2, 1/4 of the target fps

Control loop, every --period s, on the mean of the last --window s of INA260 samples:
  - over either cap            -> step down one rung (at most once per --period)
  - under both caps minus a hysteresis margin for --hold s -> step up one rung
Pipeline depth and clock are fixed in this bitstream (see docs/energy-adaptive-scoping.md),
so the knobs are sparsity level and frame pacing.

Power is the whole K26 SOM (PS + PL + DDR) from the INA260; temperature is the AMS PL
sensor. Each frame is a real test image through ARM stem -> FPGA block 1 -> ARM proj ->
FPGA block 2 -> ARM head; accuracy is tracked against the labels.
"""
import argparse
import csv
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import server  # noqa: E402  (the demo's libdsc bindings, model levels and sensors)

LEVELS = (0, 50, 75, 90)
FPS_SCALE = (1.0, 1.0, 1.0, 1.0, 0.75, 0.5, 0.25)


def rung_point(rung, fps):
    return LEVELS[min(rung, 3)], fps * FPS_SCALE[rung]


def parse_schedule(s, default):
    """'0:9,30:3.6,60:9' -> [(0, 9.0), (30, 3.6), (60, 9.0)]: cap value from time t on."""
    if not s:
        return [(0.0, default)]
    out = []
    for part in s.split(','):
        t, v = part.split(':')
        out.append((float(t), float(v)))
    return sorted(out)


def cap_at(schedule, t):
    v = schedule[0][1]
    for t0, c in schedule:
        if t >= t0:
            v = c
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--export', default=os.path.join(HERE, '..', 'model', 'export'))
    ap.add_argument('--duration', type=float, default=90.0, help='seconds')
    ap.add_argument('--fps', type=float, default=200.0, help='target frame rate at rungs 0..3')
    ap.add_argument('--power-cap', type=float, default=9.0, help='W, whole SOM (INA260)')
    ap.add_argument('--temp-cap', type=float, default=85.0, help='deg C, PL (AMS)')
    ap.add_argument('--cap-schedule', default='', help="power cap over time, e.g. '0:9,30:3.6,60:9'")
    ap.add_argument('--hyst-w', type=float, default=0.08, help='W below the power cap to step back up')
    ap.add_argument('--hyst-c', type=float, default=2.0, help='deg C below the temp cap to step back up')
    ap.add_argument('--period', type=float, default=0.5, help='control period, s')
    ap.add_argument('--window', type=float, default=1.0, help='power averaging window, s')
    ap.add_argument('--hold', type=float, default=2.0, help='s under the caps before stepping up')
    ap.add_argument('--fixed', type=int, default=None, help='governor off: hold this rung')
    ap.add_argument('--skip', type=int, default=1, help='skip_en for the FPGA blocks')
    ap.add_argument('--csv', default='governor.csv')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    demo = server.Demo(argparse.Namespace(export=a.export, cache=os.path.expanduser('~/.cache/dsc-demo')))
    print(f'governor: {demo.mode}', flush=True)
    if not demo.fpga:
        print('governor: WARNING: not on the FPGA (SIM mode); power numbers are meaningless', flush=True)
    sens = demo.sensors
    sched = parse_schedule(a.cap_schedule, a.power_cap)
    rng = random.Random(a.seed)

    rung = a.fixed if a.fixed is not None else 0
    t_start = time.time()
    next_ctl = t_start + a.period
    under_since = None
    frames = correct = 0
    win_frames, win_t0 = 0, t_start
    fpga_us_win = []
    rows = []
    next_frame = t_start

    while True:
        now = time.time()
        t = now - t_start
        if t >= a.duration:
            break
        lv, fps = rung_point(rung, a.fps)
        L = demo.level(lv)

        # one frame, paced
        if now >= next_frame:
            idx = rng.randrange(len(demo.y))
            r = demo.infer(L, idx, skip=a.skip, check=False)
            frames += 1
            win_frames += 1
            correct += int(r['pred'] == int(demo.y[idx]))
            fpga_us_win.append(r['b1']['us'] + r['b2']['us'])
            next_frame = max(next_frame + 1.0 / fps, time.time() - 0.5 / fps)
        else:
            time.sleep(min(next_frame - now, max(0.0, next_ctl - now), 0.01))

        # control step
        now = time.time()
        if now >= next_ctl:
            next_ctl += a.period
            t = now - t_start
            p = sens.mean_power_between(now - a.window, now)
            pl = sens.temp('temp2_pl_temp')
            pcap = cap_at(sched, t)
            over = (p is not None and p > pcap) or (pl is not None and pl > a.temp_cap)
            under = (p is not None and p < pcap - a.hyst_w) and (pl is None or pl < a.temp_cap - a.hyst_c)
            action = ''
            if a.fixed is None:
                if over and rung < len(FPS_SCALE) - 1:
                    rung += 1
                    action = 'down'
                    under_since = None
                elif under:
                    under_since = under_since or now
                    if now - under_since >= a.hold and rung > 0:
                        rung -= 1
                        action = 'up'
                        under_since = now
                else:
                    under_since = None
            dt = now - win_t0
            lv2, fps2 = rung_point(rung, a.fps)
            row = dict(t=round(t, 2), rung=rung, level=lv2, target_fps=round(fps2, 1),
                       fps=round(win_frames / dt, 1) if dt > 0 else 0,
                       power_w=round(p, 3) if p is not None else '', power_cap_w=pcap,
                       pl_temp_c=round(pl, 2) if pl is not None else '', temp_cap_c=a.temp_cap,
                       fpga_us=round(sum(fpga_us_win) / len(fpga_us_win), 1) if fpga_us_win else '',
                       acc=round(correct / frames, 4) if frames else '', action=action)
            rows.append(row)
            print(f"t={row['t']:6.1f}s rung {rung} ({lv2:2d}% @ {fps2:5.1f} fps)  fps {row['fps']:6.1f}  "
                  f"P {row['power_w']} W (cap {pcap})  PL {row['pl_temp_c']} C  {action}", flush=True)
            win_frames, win_t0, fpga_us_win = 0, now, []

    with open(a.csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    dur = time.time() - t_start
    print(f'governor: {frames} frames in {dur:.1f} s ({frames / dur:.1f} fps), accuracy '
          f'{correct / max(frames, 1):.4f}; wrote {a.csv}', flush=True)


if __name__ == '__main__':
    main()
