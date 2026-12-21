"""Figure 4: phase locking under TIS as a function of absolute field strength, per neuron type."""
from by_type import grid
from common import ca, plt, save


def main():
    d = ca.load_records()
    fig = plt.figure(figsize=(9.0, 4.8))
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.3)
    grid(fig, gs, d, "plv", "PLV", ylim=(0, 1.02))
    save(fig, "figure4_plv_by_type")


if __name__ == "__main__":
    main()
