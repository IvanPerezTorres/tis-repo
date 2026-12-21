"""Figure 5: spike phase relative to the 20 Hz envelope in individual neurons (5, 10 and 30 Hz targets)."""
import numpy as np

from common import COND_COLOR, TYPE_COLOR, ca, plt, save

COLUMNS = [("baseline", None, "Baseline"), ("HFS", 0.8, "HFS 0.8x"), ("TIS", 0.25, "TIS 0.25x"),
           ("TIS", 0.5, "TIS 0.5x"), ("TIS", 0.8, "TIS 0.8x"), ("TIS", 1.0, "TIS 1.0x")]
N_BINS, CLIP = 24, 3.2
TOP_MAX = 6.0  # y-limit of the mean-density panels (heatmap colours are clipped at CLIP)
EDGES = np.linspace(-np.pi, np.pi, N_BINS + 1)


def record(d, cell, fr, cond, mult):
    q = d[(d.cell_id == cell) & (d.target_hz == fr) & (d.condition == cond)]
    if mult is not None:
        q = q[np.isclose(q.multiplier, mult)]
    return q.iloc[0] if len(q) else None


def density(phases):
    if phases is None or len(phases) == 0:
        return np.full(N_BINS, np.nan)
    h, _ = np.histogram(phases, bins=EDGES)
    return h / h.sum() * N_BINS


def neuron_order(d):
    q = d[(d.target_hz == 5.0) & (d.condition == "TIS") & np.isclose(d.multiplier, 0.5)]
    q = q.assign(_t=q.cell_type.map(ca.TYPE_ORDER.index)).sort_values(["_t", "plv"], ascending=[True, False])
    return list(q.cell_id), list(q.cell_type)


def block(fig, gs, d, phases, fr, cells, types, first):
    sub = gs.subgridspec(2, len(COLUMNS) + 2, height_ratios=[0.25, 1],
                         width_ratios=[0.12] + [1] * len(COLUMNS) + [0.5], wspace=0.08, hspace=0.05)
    two = np.full((len(cells), len(COLUMNS)), np.nan)
    for j, (cond, mult, title) in enumerate(COLUMNS):
        M = np.full((len(cells), N_BINS), np.nan)
        for i, c in enumerate(cells):
            r = record(d, c, fr, cond, mult)
            if r is not None:
                M[i] = density(phases.get(f"r{int(r.rid)}"))
                two[i, j] = r.frac_cycles_2plus
        ax = fig.add_subplot(sub[1, j + 1])
        im = ax.imshow(np.clip(M, 0, CLIP), aspect="auto", cmap="magma", vmin=0, vmax=CLIP,
                       extent=[-180, 180, len(cells), 0], interpolation="nearest")
        ax.set_yticks([])
        ax.set_xticks([-180, 0, 180])
        if j == 0:
            ax.set_xticklabels(["-180", "0", "180"], fontsize=6)
            ax.set_xlabel("Phase (deg; 0 = envelope max)", fontsize=7, loc="left")
        else:
            ax.set_xticklabels([])
        top = fig.add_subplot(sub[0, j + 1])
        centers = np.degrees((EDGES[:-1] + EDGES[1:]) / 2)
        top.plot(centers, np.nanmean(M, axis=0), color=COND_COLOR[cond], lw=1.2)
        top.axhline(1, color="k", ls=":", lw=0.5)
        top.set_xlim(-180, 180)
        top.set_ylim(0, TOP_MAX)
        top.set_xticks([])
        top.set_title(title, fontsize=7)
        if j:
            top.set_yticks([])
    strip = fig.add_subplot(sub[1, 0])
    strip.imshow([[i] for i in range(len(cells))], aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(
        [TYPE_COLOR[t] for t in types]), extent=[0, 1, len(cells), 0])
    strip.set_xticks([])
    if first:
        bounds = [i for i in range(len(types)) if i == 0 or types[i] != types[i - 1]]
        strip.set_yticks([b + 0.5 for b in bounds])
        strip.set_yticklabels([types[b] for b in bounds], fontsize=6)
    else:
        strip.set_yticks([])
    side = fig.add_subplot(sub[1, -1])
    side.imshow(two, aspect="auto", cmap="Greys", vmin=0, vmax=1, extent=[0, len(COLUMNS), len(cells), 0])
    side.set_yticks([])
    side.set_xticks([])
    side.set_title("≥2/cycle", fontsize=5, pad=12)
    return im


def main():
    d = ca.load_records()
    phases = dict(np.load(ca.phases_path()))
    cells, types = neuron_order(d)
    fig = plt.figure(figsize=(16.5, 7.2))
    gs = fig.add_gridspec(1, 3, wspace=0.10)
    for k, fr in enumerate((5.0, 10.0, 30.0)):
        im = block(fig, gs[k], d, phases, fr, cells, types, k == 0)
        fig.text(0.245 + 0.255 * k, 0.93, f"{fr:g} Hz target", ha="center", fontsize=10)
    cb = fig.colorbar(im, ax=fig.axes, shrink=0.4, pad=0.01, fraction=0.04)
    cb.set_label("Spike density (uniform = 1)")
    save(fig, "figure5_phase_distributions")


if __name__ == "__main__":
    main()
