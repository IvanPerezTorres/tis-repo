"""Figure 6: locking-onset field vs activation threshold (A) and onset fraction by type (B)."""
import numpy as np

from common import TARGETS, TARGET_COLOR, TYPE_COLOR, ca, is_pyramidal, plt, save


def main():
    d = ca.load_records()
    o = ca.onsets(d)
    fig = plt.figure(figsize=(7.4, 5.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9], hspace=0.45, wspace=0.3)
    lim = o.threshold.max() * 1.05
    for j, fr in enumerate(TARGETS):
        ax = fig.add_subplot(gs[0, j])
        q = o[(o.target_hz == fr) & o.onset_field.notna()]
        for ct in ca.TYPE_ORDER:
            g = q[q.cell_type == ct]
            ax.scatter(g.threshold, g.onset_field, s=16, color=TYPE_COLOR[ct] if is_pyramidal(ct) else "white",
                       edgecolors=TYPE_COLOR[ct], lw=0.8, label=ct)
        frac = q.onset_fraction.mean()
        r = ca.pearson_ci(q.threshold.to_numpy(), q.onset_fraction.to_numpy())[0]
        ax.plot([0, lim], [0, lim], color="0.6", lw=0.8)
        ax.plot([0, lim], [0, frac * lim], "k--", lw=0.8)
        ax.text(0.04, 0.96, f"n = {len(q)}\nfraction = {frac:.2f}\nr = {r:.2f}", transform=ax.transAxes, va="top", fontsize=7)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(f"{fr:g} Hz target")
        ax.set_xlabel("Activation threshold (V/m)")
        if j == 0:
            ax.set_ylabel("Locking-onset field (V/m)")
    ax.legend(fontsize=5.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))

    ax = fig.add_subplot(gs[1, :])
    for k, fr in enumerate(TARGETS):
        for i, ct in enumerate(ca.TYPE_ORDER):
            v = o[(o.target_hz == fr) & (o.cell_type == ct)].onset_fraction.dropna()
            if len(v) < ca.MIN_CELLS:
                continue
            x = i + (k - 1) * 0.22
            ax.scatter(np.full(len(v), x), v, s=6, color=TARGET_COLOR[fr], alpha=0.6)
            ax.plot(x, v.mean(), "o", ms=7, color=TARGET_COLOR[fr], label=f"{fr:g} Hz" if i == 0 else None)
    ax.set_xticks(range(len(ca.TYPE_ORDER)))
    ax.set_xticklabels(ca.TYPE_ORDER)
    ax.set_ylabel("Onset fraction (onset / threshold)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7)
    fig.text(0.05, 0.92, "A", fontsize=11, weight="bold")
    fig.text(0.05, 0.46, "B", fontsize=11, weight="bold")
    save(fig, "figure6_onset")


if __name__ == "__main__":
    main()
