"""Diagnostic plots of the surrogate optimization (PCA projections, candidate quality)."""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Required for 3D plots
from matplotlib import cm

from surrogate_optimizer_opt2 import PCAMapper


# rotating 3D PCA animation
import matplotlib.animation as animation

def animate_pca_3d(
    optimizer,
    param_space,
    save_path="pca_rotation.gif",
    title="PCA Trajectory (Rotation)",
    n_frames=120,
    fps=20
):
    params_list = optimizer.history_params
    scores = np.array(optimizer.history_scores)

    if len(params_list) < 5:
        print("Not enough samples (<5) for PCA visualization.")
        return

    # Fit PCA
    pca = PCAMapper(n_components=3)
    pca.fit(params_list, param_space)
    coords = pca.transform(params_list, param_space)

    # Colors & sizes
    colors = cm.viridis(1 - _normalize(scores))
    sizes = 30 + 120 * _normalize(np.arange(len(params_list)))

    # Set up figure
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Initial scatter
    sc = ax.scatter(
        coords[:, 0], coords[:, 1], coords[:, 2],
        c=colors, s=sizes, edgecolor="k", alpha=0.9,
        linewidths=0.3
    )

    best_idx = np.argmin(scores)
    ax.scatter(
        coords[best_idx, 0], coords[best_idx, 1], coords[best_idx, 2],
        s=400, c="red", marker="*", edgecolor="black", linewidths=1.2
    )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(title)

    # Make rotation function
    def update(frame):
        ax.view_init(elev=30, azim=frame)
        return fig,

    # Create animation
    ani = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=1000/fps, blit=False
    )

    # Save animation
    ani.save(save_path, writer="pillow", fps=fps)
    plt.close(fig)

    print(f"Saved rotating PCA GIF to: {save_path}")


def _normalize(arr):
    # scale to [0, 1] for the colour map
    arr = np.array(arr)
    amin, amax = arr.min(), arr.max()
    if amax == amin:
        return np.zeros_like(arr)
    return (arr - amin) / (amax - amin)


# 3D PCA trajectory
def plot_pca_3d_trajectory(
    optimizer,
    param_space,
    save_path=None,
    title="Surrogate Optimization PCA Trajectory"
):
    """
    3D PCA projection of all evaluated parameter sets.
    Colour = bio score (lower is better), size = evaluation order.
    """

    # Extract history
    params_list = optimizer.history_params
    scores = np.array(optimizer.history_scores)

    if len(params_list) < 5:
        print("Not enough samples (<5) for PCA visualization.")
        return

    # Fit PCA mapper
    pca = PCAMapper(n_components=3)
    pca.fit(params_list, param_space)
    coords = pca.transform(params_list, param_space)  # Nx3 projection

    # Visualization Setup
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Colors: invert score so best is bright
    colors = cm.viridis(1 - _normalize(scores))

    # Sizes: larger for later iterations
    sizes = 30 + 120 * _normalize(np.arange(len(params_list)))

    # trajectory line
    ax.plot(
        coords[:, 0],
        coords[:, 1],
        coords[:, 2],
        color="gray",
        linewidth=1.0,
        alpha=0.3
    )

    # Scatter points
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        coords[:, 2],
        c=colors,
        s=sizes,
        alpha=0.9,
        edgecolor="k",
        linewidths=0.3
    )

    # best point
    best_idx = np.argmin(scores)

    ax.scatter(
        coords[best_idx, 0],
        coords[best_idx, 1],
        coords[best_idx, 2],
        s=400,
        c="red",
        marker="*",
        edgecolor="black",
        linewidths=1.2,
        label="Best (lowest bio_score)"
    )
    ax.legend()

    # Axis labels and styling
    ax.set_xlabel("PC1", fontsize=12)
    ax.set_ylabel("PC2", fontsize=12)
    ax.set_zlabel("PC3", fontsize=12)
    ax.set_title(title, fontsize=15)

    plt.tight_layout()

    # Output
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"PCA trajectory saved to {save_path}")
    else:
        plt.show()

    plt.close(fig)



# 2D PCA score landscape
def plot_pca_score_landscape(
    optimizer,
    param_space,
    save_path=None,
    title="PCA Score Landscape"
):
    """2D PCA projection coloured by bio score."""

    params_list = optimizer.history_params
    scores = np.array(optimizer.history_scores)

    if len(params_list) < 5:
        print("Not enough samples (<5) for PCA visualization.")
        return

    # Fit PCA
    pca = PCAMapper(n_components=3)
    pca.fit(params_list, param_space)
    coords = pca.transform(params_list, param_space)

    # Plotting
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    normalized = _normalize(scores)
    colors = cm.plasma(1 - normalized)

    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        coords[:, 2],
        c=colors,
        s=80,
        alpha=0.9,
        edgecolor="k",
        linewidths=0.3
    )

    ax.set_xlabel("PC1", fontsize=12)
    ax.set_ylabel("PC2", fontsize=12)
    ax.set_zlabel("PC3", fontsize=12)
    ax.set_title(title, fontsize=15)

    cbar = plt.colorbar(sc)
    cbar.set_label("Biological Score (lower = better)")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"PCA score landscape saved to {save_path}")
    else:
        plt.show()

    plt.close(fig)

def plot_local_bioscore_map(
    best_params,
    optimizer,
    param_space,
    validate_fn,
    cell_id,
    target_rate,
    save_path=None,
    grid_size=30,
    focus_params=("weight_exc", "weight_inh"),
    span_factor=0.3
):
    """
    Surrogate-predicted bio score around the best point, varying two parameters.
    span_factor = fraction of each parameter range covered.
    """

    p1, p2 = focus_params

    # Bounds
    low1, high1 = param_space.bounds[p1]
    low2, high2 = param_space.bounds[p2]

    # Range around the best
    span1 = (high1 - low1) * span_factor
    span2 = (high2 - low2) * span_factor

    p1_vals = np.linspace(best_params[p1] - span1, best_params[p1] + span1, grid_size)
    p2_vals = np.linspace(best_params[p2] - span2, best_params[p2] + span2, grid_size)

    bioscore_map = np.zeros((grid_size, grid_size))

    for i, v1 in enumerate(p1_vals):
        for j, v2 in enumerate(p2_vals):

            param_set = best_params.copy()
            param_set[p1] = float(np.clip(v1, low1, high1))
            param_set[p2] = float(np.clip(v2, low2, high2))

            # surrogate prediction
            score = optimizer.surrogate.predict([param_set])[0]
            bioscore_map[i, j] = score

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(bioscore_map.T, origin='lower', aspect='auto', cmap='viridis')
    ax.set_title(f"Bioscore landscape around optimum ({p1} vs {p2})")
    ax.set_xlabel(p1)
    ax.set_ylabel(p2)
    fig.colorbar(im, ax=ax, label="Predicted bioscore")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Local bioscore map saved to {save_path}")
    else:
        plt.show()

    plt.close(fig)

def plot_surrogate_candidate_quality(optimizer, save_path=None):
    """Mean predicted bio score of the suggested batch per iteration
    (optimizer.history_predicted_batch_scores)."""
    import matplotlib.pyplot as plt
    import numpy as np

    scores = optimizer.history_predicted_batch_scores
    
    if len(scores) == 0:
        print("No surrogate-predicted candidate scores to plot.")
        return

    iters = np.arange(1, len(scores) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(iters, scores, marker="o", linewidth=2, label="Predicted bioscore of selected batch")
    plt.xlabel("Iteration")
    plt.ylabel("Predicted bioscore (lower = better)")
    plt.title("Surrogate-Selected Candidate Quality Over Iterations")
    plt.grid(True)
    plt.legend()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Surrogate candidate quality plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()