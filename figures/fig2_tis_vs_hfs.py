"""Figure 2: TIS and RMS-matched HFS across all neurons: rate change, PLV and 20 Hz Vm amplitude."""
import numpy as np

from common import COND_COLOR, MULTS, TARGETS, band, ca, matrix, plt, save

ROWS = [("delta_rate_hz", "Δ firing rate (Hz)"), ("plv", "PLV (20 Hz envelope)"), ("vm_mV", "20 Hz Vm amplitude (mV)")]


def main():
    d = ca.load_records()
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.6), sharex=True)
    for j, fr in enumerate(TARGETS):
        q = d[d.target_hz == fr]
        base = q[q.condition == "baseline"].set_index("cell_id")
        for i, (col, label) in enumerate(ROWS):
            ax = axes[i, j]
            b = 0.0 if col == "delta_rate_hz" else base[col]
            for cond in ("HFS", "TIS"):
                Y = matrix(q, cond, col).reindex(base.index).to_numpy(float)
                m = band(ax, MULTS, Y, COND_COLOR[cond], cond)
                ax.plot([0, MULTS[0]], [np.mean(b), m[0]], ls=":", color=COND_COLOR[cond], lw=1)
            ax.plot(0, np.mean(b), "s", color=COND_COLOR["baseline"], ms=4)
            ax.axvspan(0.92, 1.08, color="0.9", zorder=0, lw=0)
            if i == 0:
                ax.set_title(f"{fr:g} Hz target")
            if j == 0:
                ax.set_ylabel(label)
            if i == 2:
                ax.set_xlabel("Amplitude (x threshold)")
            ax.set_xticks([0] + MULTS)
            ax.set_xticklabels(["B", "0.25", "0.5", "0.8", "1.0"])
    axes[0, 0].legend(frameon=False)
    for i in range(3):
        lo = min(a.get_ylim()[0] for a in axes[i])
        hi = max(a.get_ylim()[1] for a in axes[i])
        for a in axes[i]:
            a.set_ylim(lo, hi)
    for i, letter in enumerate("ABC"):
        axes[i, 0].text(-0.35, 1.05, letter, transform=axes[i, 0].transAxes, fontsize=11, weight="bold")
    fig.tight_layout()
    save(fig, "figure2_tis_vs_hfs")


if __name__ == "__main__":
    main()
