"""
Visualization utilities for 2D Heat Diffusion simulations.

Provides functions to:
- Plot 2D heatmaps of temperature distributions
- Create animations showing heat diffusion over time
- Compare CPU vs GPU results
- Save figures and animations
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap


def create_temperature_colormap():
    """
    Create a custom colormap for temperature visualization.
    Blue (cold) -> Cyan -> Green -> Yellow -> Red (hot)
    """
    colors = ['#000033', '#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF0000', '#FFFFFF']
    n_bins = 256
    cmap = LinearSegmentedColormap.from_list('temperature', colors, N=n_bins)
    return cmap


def plot_temperature_2d(u, title="Temperature Distribution", filename=None, vmin=None, vmax=None):
    """
    Plot 2D temperature distribution as a heatmap.

    Parameters:
    -----------
    u : ndarray (nx, ny)
        Temperature distribution
    title : str
        Plot title
    filename : str, optional
        If provided, save figure to this file
    vmin, vmax : float, optional
        Temperature range for colormap
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    cmap = create_temperature_colormap()

    if vmin is None:
        vmin = u.min()
    if vmax is None:
        vmax = u.max()

    im = ax.imshow(u.T, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=[0, 1, 0, 1], interpolation='bilinear')

    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Temperature', fontsize=12)

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")

    plt.close()


def plot_comparison(u_cpu, u_gpu, filename=None):
    """
    Plot side-by-side comparison of CPU and GPU results.

    Parameters:
    -----------
    u_cpu : ndarray (nx, ny)
        CPU result
    u_gpu : ndarray (nx, ny)
        GPU result
    filename : str, optional
        If provided, save figure to this file
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    cmap = create_temperature_colormap()
    vmin = min(u_cpu.min(), u_gpu.min())
    vmax = max(u_cpu.max(), u_gpu.max())

    # CPU result
    im1 = axes[0].imshow(u_cpu.T, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                         extent=[0, 1, 0, 1], interpolation='bilinear')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    axes[0].set_title('CPU Result', fontweight='bold')
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # GPU result
    im2 = axes[1].imshow(u_gpu.T, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                         extent=[0, 1, 0, 1], interpolation='bilinear')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('y')
    axes[1].set_title('GPU Result', fontweight='bold')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    # Difference
    diff = np.abs(u_cpu - u_gpu)
    im3 = axes[2].imshow(diff.T, origin='lower', cmap='hot', extent=[0, 1, 0, 1],
                         interpolation='bilinear')
    axes[2].set_xlabel('x')
    axes[2].set_ylabel('y')
    axes[2].set_title(f'Absolute Difference\nMax: {diff.max():.2e}', fontweight='bold')
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")

    plt.close()


def create_animation(snapshots, dt, filename='heat_diffusion.gif', fps=10):
    """
    Create animation from simulation snapshots.

    Parameters:
    -----------
    snapshots : list of ndarray
        Temperature snapshots at different times
    dt : float
        Time step between snapshots
    filename : str
        Output filename for animation
    fps : int
        Frames per second for animation
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    cmap = create_temperature_colormap()
    vmin = min(snap.min() for snap in snapshots)
    vmax = max(snap.max() for snap in snapshots)

    # Initial frame
    im = ax.imshow(snapshots[0].T, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=[0, 1, 0, 1], interpolation='bilinear', animated=True)

    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    title = ax.text(0.5, 1.05, '', transform=ax.transAxes,
                    ha='center', fontsize=14, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Temperature', fontsize=12)

    def update(frame):
        im.set_array(snapshots[frame].T)
        time = frame * dt * (len(snapshots) - 1)
        title.set_text(f'Heat Diffusion - Time: {time:.4f}')
        return [im, title]

    anim = FuncAnimation(fig, update, frames=len(snapshots),
                        interval=1000/fps, blit=True, repeat=True)

    writer = PillowWriter(fps=fps)
    anim.save(filename, writer=writer)
    print(f"Saved animation: {filename}")

    plt.close()


def plot_temperature_profile(snapshots, dt, x_pos=0.5, filename=None):
    """
    Plot temperature profile along a line over time.

    Parameters:
    -----------
    snapshots : list of ndarray
        Temperature snapshots at different times
    dt : float
        Time step between snapshots
    x_pos : float
        x position for the profile (0 to 1)
    filename : str, optional
        If provided, save figure to this file
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    nx, ny = snapshots[0].shape
    idx = int(x_pos * (nx - 1))

    # Plot profiles at different times
    times = [0, len(snapshots)//4, len(snapshots)//2, 3*len(snapshots)//4, len(snapshots)-1]
    y_coords = np.linspace(0, 1, ny)

    for t_idx in times:
        time = t_idx * dt * (len(snapshots) - 1)
        profile = snapshots[t_idx][idx, :]
        ax1.plot(y_coords, profile, label=f't = {time:.4f}', linewidth=2)

    ax1.set_xlabel('y position', fontsize=12)
    ax1.set_ylabel('Temperature', fontsize=12)
    ax1.set_title(f'Temperature Profile at x = {x_pos:.2f}', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot temperature evolution at center
    center_temp = [snap[nx//2, ny//2] for snap in snapshots]
    time_array = np.arange(len(snapshots)) * dt * (len(snapshots) - 1)

    ax2.plot(time_array, center_temp, linewidth=2, color='red')
    ax2.set_xlabel('Time', fontsize=12)
    ax2.set_ylabel('Temperature', fontsize=12)
    ax2.set_title('Temperature Evolution at Center', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")

    plt.close()


def demonstrate_visualization():
    """
    Demonstrate visualization capabilities using synthetic data.
    """
    print("Heat Diffusion Visualization Demo")
    print("=" * 70)

    # Create synthetic data
    nx, ny = 128, 128
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition: Gaussian hot spot
    u_init = 100.0 * np.exp(-((X - 0.5)**2 + (Y - 0.5)**2) / (2 * 0.1**2))

    # Simulate decay (simple exponential for demo)
    num_frames = 11
    snapshots = []
    for i in range(num_frames):
        decay = np.exp(-i * 0.3)
        spread = 0.1 + i * 0.02
        u = 100.0 * decay * np.exp(-((X - 0.5)**2 + (Y - 0.5)**2) / (2 * spread**2))
        snapshots.append(u)

    # Create visualizations
    print("\nCreating visualizations...")

    # 1. Initial and final states
    plot_temperature_2d(snapshots[0], title="Initial Temperature",
                       filename="heat_initial.png")
    plot_temperature_2d(snapshots[-1], title="Final Temperature",
                       filename="heat_final.png")

    # 2. Temperature profiles
    plot_temperature_profile(snapshots, dt=0.01, filename="heat_profiles.png")

    # 3. Animation
    create_animation(snapshots, dt=0.01, filename="heat_animation.gif", fps=2)

    # 4. Comparison (using same data for demo)
    plot_comparison(snapshots[-1], snapshots[-1] + np.random.randn(nx, ny) * 0.01,
                   filename="heat_comparison.png")

    print("\nVisualization complete!")
    print("Generated files:")
    print("  - heat_initial.png")
    print("  - heat_final.png")
    print("  - heat_profiles.png")
    print("  - heat_animation.gif")
    print("  - heat_comparison.png")


if __name__ == "__main__":
    # Check dependencies
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter
        print("All dependencies available!")
        print()
        demonstrate_visualization()
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("\nTo use visualization features, install:")
        print("  pip install matplotlib pillow")
