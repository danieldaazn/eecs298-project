#!/usr/bin/env python3
"""Log KR260 board power (INA260, whole SOM) and AMS PS/PL temperature at ~20 Hz.

    python3 power_log.py OUT.csv        (runs until killed; no root needed)

Columns: t (unix s), power_w, ps_temp_c, pl_temp_c.
"""
import glob
import os
import sys
import time


def find_ina260():
    for h in glob.glob('/sys/class/hwmon/hwmon*'):
        try:
            if open(f'{h}/name').read().strip().startswith('ina260'):
                return f'{h}/power1_input'
        except OSError:
            pass
    return None


def find_ams():
    for d in glob.glob('/sys/bus/iio/devices/iio:device*'):
        try:
            if open(f'{d}/name').read().strip() == 'ams':
                return d
        except OSError:
            pass
    return None


def temp(d, chan):
    try:
        r = float(open(f'{d}/in_{chan}_raw').read())
        o = float(open(f'{d}/in_{chan}_offset').read())
        s = float(open(f'{d}/in_{chan}_scale').read())
        return (r + o) * s / 1000.0
    except (OSError, TypeError, ValueError):
        return float('nan')


def main():
    pw, ams = find_ina260(), find_ams()
    if not pw:
        sys.exit('power_log: no INA260 hwmon node')
    with open(sys.argv[1], 'w', buffering=1) as f:
        f.write('t,power_w,ps_temp_c,pl_temp_c\n')
        n = 0
        while True:
            t = time.time()
            w = int(open(pw).read()) / 1e6
            if n % 10 == 0 and ams:          # temperatures move slowly: 2 Hz is plenty
                ps, pl = temp(ams, 'temp0_ps_temp'), temp(ams, 'temp2_pl_temp')
            f.write(f'{t:.3f},{w:.3f},{ps:.2f},{pl:.2f}\n' if ams else f'{t:.3f},{w:.3f},,\n')
            n += 1
            time.sleep(max(0.0, 0.05 - (time.time() - t)))


if __name__ == '__main__':
    main()
