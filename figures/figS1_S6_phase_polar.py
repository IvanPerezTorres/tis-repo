"""Reconstruct Supplementary Figures S1–S6 from the archived steady-state phases."""
import argparse

import numpy as np

from common import MULTS, ca, config, plt, save

TYPES = ("L1 NGC-DA", "L2/3 PC", "L2/3 ChC", "L2/3 LBC",
         "L4 LBC", "L5 TTPC1", "L5 TTPC2", "L6 TPC (L4)")
EDGES = np.linspace(-np.pi, np.pi, 37)
ANGLES = (EDGES[1:] + EDGES[:-1]) / 2
RATES = (5, 10, 30)


def mean_density(rows, phases):
    """Normalize each neuron separately so a high firing rate gives no extra weight."""
    densities = []
    for row in rows.itertuples():
        values = phases[f"r{row.rid}"]
        counts = np.histogram(values, bins=EDGES)[0]
        if counts.sum() != len(values) or not len(values) or len(values) != row.n_spikes_steady:
            raise ValueError(f"Missing or invalid steady-state phases for recording {row.rid}")
        densities.append(counts / counts.sum() * len(counts))
    return np.mean(densities, axis=0)


def draw(number, records, phases):
    fixed = number <= 3
    hz = RATES[(number - 1) % 3]
    levels = config.FIXED_TIS_PEAKS_V_PER_M if fixed else MULTS
    limit = 2.25 if fixed else 20
    field = "tis_peak_V_per_m" if fixed else "multiplier"
    data = records[(records.target_hz == hz) & (records.scaled == (not fixed))]
    fig, axes = plt.subplots(len(levels), len(TYPES), figsize=(13, 1.9 * len(levels) + 1.4),
                             subplot_kw={"projection": "polar"})
    for j, cell_type in enumerate(TYPES):
        group = data[data.cell_type == cell_type]
        expected = set(records.loc[records.cell_type == cell_type, "cell_id"])
        for k, level in enumerate(levels):
            ax = axes[k, j]
            subset = group[np.isclose(group[field], level)]
            ax.set(ylim=(0, np.sqrt(limit)), xticks=np.arange(4) * np.pi / 2, xticklabels=[],
                   yticks=np.sqrt([1, 2] if fixed else [1, 4, 16]), yticklabels=[])
            ax.grid(color=".86", lw=.5)
            ax.plot(np.linspace(0, 2*np.pi, 200), np.ones(200), ":", color=".35", lw=1)
            if k == 0:
                ax.set_title(f"{cell_type}\n(n = {len(expected)})", fontsize=10, pad=7)
            if j == 0:
                label = f"{level:g} V/m" if fixed else f"{level:g}× threshold"
                ax.set_ylabel(label, labelpad=12, fontsize=10)
            for cond, color in (("TIS", "#e0662a"), ("HFS", "#2a6bb0")):
                rows = subset[subset.condition == cond]
                if not expected or set(rows.cell_id) != expected or rows.cell_id.duplicated().any():
                    raise ValueError(f"Incomplete or duplicated group S{number}, {cell_type}, {level}, {cond}")
                radius = np.sqrt(mean_density(rows, phases))
                if cond == "TIS":
                    ax.fill(ANGLES, radius, color=color, alpha=.32)
                ax.plot(np.r_[ANGLES, ANGLES[0]], np.r_[radius, radius[0]], color=color,
                        lw=1.3, label="TIS" if cond == "TIS" else "HFS (RMS-matched)")
    fig.suptitle(f"S{number}   |   Spike phase relative to the 20 Hz envelope at the {hz} Hz target",
                 x=.04, ha="left", fontsize=14)
    fig.subplots_adjust(left=.055, right=.99, top=.83, bottom=.15, hspace=.32, wspace=.15)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower right", ncol=2,
               frameon=False, bbox_to_anchor=(.98, .04), fontsize=9)
    fig.text(.04, .065, "0° at right = envelope maximum     •     Dotted circle = uniform density"
             f"     •     Radius = √density     •     Outer density = {limit}", fontsize=9)
    save(fig, f"figureS{number}_phase_polar_{hz}Hz")


def main(numbers=range(1, 7)):
    records = ca.load_records()
    with np.load(ca.phases_path(), allow_pickle=False) as phases:
        for number in numbers:
            draw(number, records, phases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=int, choices=range(1, 7), help="Supplement number (default all six)")
    args = parser.parse_args()
    main([args.figure] if args.figure else range(1, 7))
