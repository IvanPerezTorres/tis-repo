"""Figure 3: distribution of spikes over beat cycles; ISIs at beat multiples; PLV drop near threshold."""
import numpy as np

from common import COND_COLOR, MULTS, TARGETS, TYPE_COLOR, band, ca, is_pyramidal, matrix, plt, save

STACK = [("frac_cycles_0", "no spike", "0.85"), ("frac_cycles_1", "1 spike", "#E69F00"), ("frac_cycles_2plus", "≥2 spikes", "#6a3d9a")]


def panel_occupancy(ax, q):
    labels, parts = ["B"], [q[q.condition == "baseline"]]
    for cond in ("HFS", "TIS"):
        for m in MULTS:
            labels.append(f"{cond[0]}{m:g}")
            parts.append(q[(q.condition == cond) & np.isclose(q.multiplier, m)])
    bottom = np.zeros(len(parts))
    for col, lab, color in STACK:
        v = np.array([p[col].mean() for p in parts])
        ax.bar(range(len(parts)), v, bottom=bottom, color=color, label=lab, width=0.8)
        bottom += v
    ax.set_xticks(range(len(parts)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_ylim(0, 1)


def panel_isi(ax, q):
    base = q[q.condition == "baseline"].set_index("cell_id")
    for cond in ("HFS", "TIS"):
        Y = matrix(q, cond, "isi_beat_multiple_fraction").reindex(base.index).to_numpy(float)
        band(ax, MULTS, Y, COND_COLOR[cond], cond)
    ax.plot(0, base.isi_beat_multiple_fraction.mean(), "s", color=COND_COLOR["baseline"], ms=4)
    ax.axhline(0.2, color="k", ls=":", lw=0.8)
    ax.set_xticks([0] + MULTS)
    ax.set_xticklabels(["B", "0.25", "0.5", "0.8", "1.0"])
    ax.set_ylim(0, 1)


def panel_drop(ax, d):
    for fr, marker in ((5.0, "o"), (10.0, "s")):
        q = d[(d.target_hz == fr) & (d.condition == "TIS")]
        plv, two = matrix(q, "TIS", "plv"), matrix(q, "TIS", "frac_cycles_2plus")
        dx, dy = two[1.0] - two[0.8], plv[1.0] - plv[0.8]
        types = q.groupby("cell_id").cell_type.first().reindex(dx.index)
        for ct in ca.TYPE_ORDER:
            k = types == ct
            ax.scatter(dx[k], dy[k], marker=marker, s=16, color=TYPE_COLOR[ct] if is_pyramidal(ct) else "white",
                       edgecolors=TYPE_COLOR[ct], lw=0.8, label=ct if fr == 5.0 else None)
        r = np.corrcoef(dx, dy)[0, 1]
        ax.text(0.98, 0.95 if fr == 5.0 else 0.87, f"{fr:g} Hz ({marker}): r = {r:.2f}, n = {dx.notna().sum()}",
                transform=ax.transAxes, ha="right", fontsize=7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Δ fraction of cycles with ≥2 spikes (1.0x - 0.8x)")
    ax.set_ylabel("Δ PLV (1.0x - 0.8x)")
    ax.legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))


def main():
    d = ca.load_records()
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 0.9, 1.2], hspace=0.6, wspace=0.3)
    for j, fr in enumerate(TARGETS):
        q = d[d.target_hz == fr]
        a = fig.add_subplot(gs[0, j])
        panel_occupancy(a, q)
        a.set_title(f"{fr:g} Hz target")
        b = fig.add_subplot(gs[1, j])
        panel_isi(b, q)
        b.set_xlabel("Amplitude (x threshold)")
        if j == 0:
            a.set_ylabel("Fraction of beat cycles")
            b.set_ylabel("ISIs at beat multiples")
            a.legend(fontsize=6, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=3)
            b.legend(fontsize=6, frameon=False)
    panel_drop(fig.add_subplot(gs[2, :2]), d)
    for y, letter in ((0.9, "A"), (0.62, "B"), (0.33, "C")):
        fig.text(0.04, y, letter, fontsize=11, weight="bold")
    save(fig, "figure3_beat_cycles")


if __name__ == "__main__":
    main()
