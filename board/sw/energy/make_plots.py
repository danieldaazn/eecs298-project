#!/usr/bin/env python3
"""Report figures from the KR260 energy and governor runs.

    python3 board/sw/energy/make_plots.py      (writes board/sw/energy/results/fig_*.png)

fig_energy.png    energy per inference vs blocks pruned, skip on vs off (stride 1 and 2)
fig_governor.png  board power and frame rate over time, governor on vs off, with the cap
"""
import csv
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')

# Reference palette (dataviz skill), light mode; validated: blue/orange pass CVD
# separation. Orange is under 3:1 on white, so every series is also direct-labeled and
# carries a second encoding (line style + marker).
BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
CAP_FILL = '#f4f4f4'

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 10, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
    'axes.titlecolor': INK, 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'legend.labelcolor': INK2, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.dpi': 200,
})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fig_energy():
    rows = read(os.path.join(RES, 'run1', 'energy.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={'width_ratios': [1, 1]})
    for ax, stride in zip(axes, (1, 2)):
        r = [x for x in rows if int(x['stride']) == stride]
        on = sorted((int(x['sparsity_pct']), float(x['energy_board_uj'])) for x in r if x['skip_en'] == '1')
        off = sorted((int(x['sparsity_pct']), float(x['energy_board_uj'])) for x in r if x['skip_en'] == '0')
        ax.plot(*zip(*off), color=ORANGE, lw=2, ls='--', marker='s', ms=6, label='Skip off (dense bypass)')
        ax.plot(*zip(*on), color=BLUE, lw=2, marker='o', ms=7, label='Skip on')
        ax.set_ylim(0, max(e for _, e in off) * 1.18)
        ax.set_xlim(-4, 104)
        ax.set_xlabel('Pointwise blocks pruned (%)')
        ax.set_ylabel('Energy per inference, whole board (µJ)')
        title = 'Stride 1 (16×16×32 → 64)' if stride == 1 else 'Stride 2 (16×16×32 → 8×8×64)'
        ax.set_title(title)
        # Direct labels at the right end, in ink (identity carried by the mark beside it).
        ax.annotate('skip off', xy=off[-1], xytext=(-4, 8), textcoords='offset points', ha='right',
                    color=INK2, fontsize=9)
        ax.annotate('skip on', xy=on[-1], xytext=(-4, -14), textcoords='offset points', ha='right',
                    color=INK2, fontsize=9)
        # One headline callout: the biggest saving.
        best = max(range(len(on)), key=lambda i: off[i][1] / on[i][1])
        x, e_on = on[best]
        ratio = off[best][1] / e_on
        ax.annotate(f'{ratio:.2f}× less energy\n({off[best][1]:,.0f} → {e_on:,.0f} µJ)', xy=(x, e_on),
                    xytext=(x - 40, e_on + (off[best][1] - e_on) * 0.45), textcoords='data', ha='center',
                    color=INK, fontsize=9, arrowprops=dict(arrowstyle='-', color=AXIS, lw=1))
    axes[0].legend(loc='lower left')
    fig.suptitle('Energy per inference on the KR260: zero-block skipping vs dense bypass, same bitstream',
                 x=0.01, ha='left', color=INK, fontsize=12, fontweight='bold')
    fig.text(0.01, 0.005, 'INA260 whole-SOM power × measured time per call; 50,000 calls per point; '
             'idle 3.23 W, busy 3.30–3.46 W. All outputs bit-exact.', color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out = os.path.join(RES, 'fig_energy.png')
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_governor():
    on = read(os.path.join(RES, 'gov', 'governor_on.csv'))
    off = read(os.path.join(RES, 'gov', 'governor_off.csv'))
    t = lambda rows: [float(x['t']) for x in rows]  # noqa: E731
    col = lambda rows, k: [float(x[k]) for x in rows]  # noqa: E731

    # Cap window from the schedule actually logged.
    capped = [float(x['t']) for x in on if float(x['power_cap_w']) < 5]
    c0, c1 = min(capped), max(capped)
    cap = float(next(x['power_cap_w'] for x in on if float(x['power_cap_w']) < 5))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True,
                                 gridspec_kw={'height_ratios': [1.3, 1]})
    for ax in (a1, a2):
        ax.axvspan(c0, c1, color=CAP_FILL, zorder=0, lw=0)

    a1.plot(t(off), col(off, 'power_w'), color=ORANGE, lw=2, ls='--', label='Governor off')
    a1.plot(t(on), col(on, 'power_w'), color=BLUE, lw=2, label='Governor on')
    a1.hlines(cap, c0, c1, colors=INK, linestyles=':', lw=1.2, label=f'Power cap ({cap:.2f} W)')
    a1.set_ylim(3.235, 3.49)
    a1.set_ylabel('Board power (W)')
    a1.set_title('Board power (INA260, 1 s mean)')
    a1.text(c0 + 0.6, 3.487, 'cap on', va='top', color=INK2, fontsize=9)
    a1.text(79.5, 3.487, 'governor off', va='top', ha='right', color=INK2, fontsize=9)
    a1.text(40, 3.245, 'governor on', ha='center', color=INK2, fontsize=9)
    a1.legend(loc='lower left')

    a2.plot(t(off), col(off, 'fps'), color=ORANGE, lw=2, ls='--', label='Governor off')
    a2.plot(t(on), col(on, 'fps'), color=BLUE, lw=2, label='Governor on')
    a2.set_ylim(0, 140)
    a2.set_ylabel('Frames per second')
    a2.set_xlabel('Time (s)')
    a2.set_title('Throughput (real CIFAR-10 pipeline, target 120 fps)')
    a2.text(c0 + 0.6, 10, '50 → 75 → 90% pruned, then ¾ → ½ → ¼ frame rate', color=INK2, fontsize=9)
    a2.annotate('back to 0% pruned, 120 fps', xy=(65.5, 120), xytext=(58, 70), color=INK2, fontsize=9,
                arrowprops=dict(arrowstyle='-', color=AXIS, lw=1))
    a2.set_xlim(0, 80)

    fig.suptitle('Energy-adaptive governor on the KR260: holding a power cap', x=0.01, ha='left', color=INK,
                 fontsize=12, fontweight='bold')
    p_on = sum(float(x['power_w']) for x in on if c0 + 5 <= float(x['t']) <= c1) / \
        sum(1 for x in on if c0 + 5 <= float(x['t']) <= c1)
    p_off = sum(float(x['power_w']) for x in off if c0 + 5 <= float(x['t']) <= c1) / \
        sum(1 for x in off if c0 + 5 <= float(x['t']) <= c1)
    fig.text(0.01, 0.005, f'Cap window (shaded), after settling: governor on {p_on:.3f} W, governor off '
             f'{p_off:.3f} W. Idle 3.23 W. PL temperature ~26 °C throughout.', color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out = os.path.join(RES, 'fig_governor.png')
    fig.savefig(out)
    plt.close(fig)
    return out


if __name__ == '__main__':
    for f in (fig_energy(), fig_governor()):
        print('wrote', f)
