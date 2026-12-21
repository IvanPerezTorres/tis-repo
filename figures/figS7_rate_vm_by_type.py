"""Figure S7: firing-rate change (A) and 20 Hz Vm amplitude (B) under TIS vs absolute field, per type."""
from by_type import grid
from common import ca, plt, save


def main():
    d = ca.load_records()
    fig = plt.figure(figsize=(9.0, 9.4))
    gs = fig.add_gridspec(4, 4, hspace=0.5, wspace=0.3)
    grid(fig, gs[0:2, :].subgridspec(2, 4, hspace=0.45, wspace=0.3), d, "delta_rate_hz", "Δ firing rate (Hz)")
    grid(fig, gs[2:4, :].subgridspec(2, 4, hspace=0.45, wspace=0.3), d, "vm_mV", "20 Hz Vm amplitude (mV)",
         baseline_line=True)
    fig.text(0.05, 0.9, "A", fontsize=11, weight="bold")
    fig.text(0.05, 0.49, "B", fontsize=11, weight="bold")
    save(fig, "figureS7_rate_vm_by_type")


if __name__ == "__main__":
    main()
