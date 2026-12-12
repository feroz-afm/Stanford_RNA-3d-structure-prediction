"""3D views of predicted C1' traces."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_trace(coords, title="RNA C1' trace", path=None):
    """Backbone line coloured from 5' (purple) to 3' (yellow)."""
    c = np.asarray(coords, float)
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    ax.plot(*c.T, color="grey", lw=0.8, alpha=0.6)
    ax.scatter(*c.T, c=np.arange(len(c)), cmap="viridis", s=12)
    ax.set_title(title)
    ax.set_xlabel("X (Å)")
    ax.set_ylabel("Y (Å)")
    ax.set_zlabel("Z (Å)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def plot_ensemble(models, target_id="", path=None):
    """All models of one target in a row of 3D panels."""
    n = len(models)
    fig = plt.figure(figsize=(4 * n, 4))
    for k, c in enumerate(models):
        ax = fig.add_subplot(1, n, k + 1, projection="3d")
        ax.plot(*np.asarray(c).T, lw=1)
        ax.set_title(f"model {k + 1}")
    fig.suptitle(f"{target_id} · {len(models[0])} nt")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=100)
    return fig


def plotly_trace(coords, title="3D Scatter Plot"):
    """Interactive version used in the notebook (requires plotly)."""
    import plotly.graph_objects as go

    x, y, z = np.asarray(coords, float).T
    fig = go.Figure(go.Scatter3d(x=x, y=y, z=z, mode="markers",
                                 marker=dict(size=5, color=z, colorscale="Viridis", opacity=0.8)))
    fig.update_layout(title=title, scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z"))
    return fig
