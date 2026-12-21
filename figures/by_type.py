"""Per-neuron-type curves on an absolute-field axis (Figures 4 and S7)."""
import numpy as np

from common import MULTS, TARGET_COLOR, TARGETS, ca, config, field_axis

FIXED = config.FIXED_TIS_PEAKS_V_PER_M
TOP, BOTTOM = ca.PYRAMIDAL, ca.INTERNEURON


def type_curve(d, cell_type, target, measure):
    """Type means: (fixed-field x, y) incl. baseline at 0, and (threshold-scaled x, y)."""
    q = d[(d.cell_type == cell_type) & (d.target_hz == target)]
    base = q[q.condition == "baseline"].set_index("cell_id")

    def value(rows):
        r = rows.set_index("cell_id")
        v = r.rate_hz - base.rate_hz.reindex(r.index) if measure == "delta_rate_hz" else r[measure]
        return v.mean()

    tis = q[q.condition == "TIS"]
    fx = [0.0] + list(FIXED)
    fy = [0.0 if measure == "delta_rate_hz" else base[measure].mean()]
    fy += [value(tis[~tis.scaled & np.isclose(tis.tis_peak_V_per_m, f)]) for f in FIXED]
    sx, sy = [], []
    for m in MULTS:
        rows = tis[tis.scaled & np.isclose(tis.multiplier, m)]
        sx.append((rows.threshold_V_per_m * m).mean())
        sy.append(value(rows))
    return np.array(fx), np.array(fy), np.array(sx), np.array(sy)


def draw(ax, d, cell_type, measure, baseline_line=False):
    for other in ca.TYPE_ORDER:
        if other != cell_type:
            fx, fy, sx, sy = type_curve(d, other, 5.0, measure)
            ax.plot(np.r_[fx, sx], np.r_[fy, sy], color="0.75", lw=0.5, zorder=1)
    for fr in TARGETS:
        c = TARGET_COLOR[fr]
        fx, fy, sx, sy = type_curve(d, cell_type, fr, measure)
        ax.plot(fx, fy, color=c, lw=1.2, zorder=3)
        ax.plot(fx[[0, -1]], fy[[0, -1]], "o", color=c, ms=3, zorder=3)
        ax.plot([fx[-1], sx[0]], [fy[-1], sy[0]], ":", color=c, lw=1, zorder=3)
        ax.plot(sx, sy, color=c, marker="o", ms=5, lw=1.4, zorder=4, label=f"{fr:g} Hz")
        ax.plot(sx[-1], sy[-1], "o", ms=6, mfc=c, mec="red", mew=1.2, zorder=5)
    if baseline_line:
        b = d[d.condition == "baseline"][measure].mean()
        ax.axhline(b, color="0.5", ls=":", lw=0.8)
    field_axis(ax)
    ax.set_title(cell_type)


def grid(fig, gs, d, measure, ylabel, baseline_line=False, ylim=None):
    axes = []
    for r, types in enumerate((TOP, BOTTOM)):
        for c, ct in enumerate(types):
            ax = fig.add_subplot(gs[r, c])
            draw(ax, d, ct, measure, baseline_line)
            if ylim:
                ax.set_ylim(*ylim)
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 1:
                ax.set_xlabel("TIS peak field (V/m)")
            axes.append(ax)
    if not ylim:
        lo = min(a.get_ylim()[0] for a in axes)
        hi = max(a.get_ylim()[1] for a in axes)
        for a in axes:
            a.set_ylim(lo, hi)
    axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    return axes
