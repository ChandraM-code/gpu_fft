"""
2D Heat Diffusion PDE Solver using PyCUDA

Solves the 2D heat equation:
    ∂u/∂t = α(∂²u/∂x² + ∂²u/∂y²)

Using explicit finite difference method (Forward Euler in time, centered differences in space):
    u[i,j]^(n+1) = u[i,j]^n + α*dt/dx² * (u[i+1,j] + u[i-1,j] + u[i,j+1] + u[i,j-1] - 4*u[i,j])

Boundary conditions: Dirichlet (fixed temperature at boundaries)
"""

import numpy as np
import time
import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule
import pycuda.gpuarray as gpuarray

# CUDA kernel for heat diffusion step
heat_diffusion_kernel_code = """
__global__ void heat_step(double* u_current, double* u_next,
                          int nx, int ny, double factor)
{
    // 2D grid indexing
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    // Check bounds (skip boundary points)
    if (i > 0 && i < nx-1 && j > 0 && j < ny-1) {
        int idx = i * ny + j;
        int idx_left = (i-1) * ny + j;
        int idx_right = (i+1) * ny + j;
        int idx_down = i * ny + (j-1);
        int idx_up = i * ny + (j+1);

        // 5-point stencil for Laplacian
        double laplacian = u_current[idx_left] + u_current[idx_right] +
                          u_current[idx_down] + u_current[idx_up] -
                          4.0 * u_current[idx];

        // Forward Euler time step
        u_next[idx] = u_current[idx] + factor * laplacian;
    }

    // Copy boundary conditions (Dirichlet - fixed at 0)
    if (i == 0 || i == nx-1 || j == 0 || j == ny-1) {
        int idx = i * ny + j;
        u_next[idx] = u_current[idx];
    }
}
"""

# Compile the CUDA kernel
mod = SourceModule(heat_diffusion_kernel_code)
heat_step_kernel = mod.get_function("heat_step")


def create_initial_condition(nx, ny, pattern="gaussian"):
    """
    Create initial temperature distribution.

    Parameters:
    -----------
    nx, ny : int
        Grid dimensions
    pattern : str
        Type of initial condition:
        - "gaussian": Single Gaussian hot spot in center
        - "four_spots": Four hot spots in quadrants
        - "ring": Hot ring pattern
        - "random": Random hot spots

    Returns:
    --------
    u : ndarray (nx, ny)
        Initial temperature distribution
    """
    u = np.zeros((nx, ny), dtype=np.float64)
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    if pattern == "gaussian":
        # Single Gaussian hot spot at center
        cx, cy = 0.5, 0.5
        sigma = 0.1
        u = 100.0 * np.exp(-((X - cx)**2 + (Y - cy)**2) / (2 * sigma**2))

    elif pattern == "four_spots":
        # Four hot spots in quadrants
        spots = [(0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)]
        sigma = 0.05
        for cx, cy in spots:
            u += 100.0 * np.exp(-((X - cx)**2 + (Y - cy)**2) / (2 * sigma**2))

    elif pattern == "ring":
        # Hot ring pattern
        cx, cy = 0.5, 0.5
        radius = 0.3
        width = 0.05
        r = np.sqrt((X - cx)**2 + (Y - cy)**2)
        u = 100.0 * np.exp(-((r - radius)**2) / (2 * width**2))

    elif pattern == "random":
        # Random hot spots
        np.random.seed(42)
        num_spots = 10
        sigma = 0.03
        for _ in range(num_spots):
            cx = np.random.uniform(0.2, 0.8)
            cy = np.random.uniform(0.2, 0.8)
            temp = np.random.uniform(50, 100)
            u += temp * np.exp(-((X - cx)**2 + (Y - cy)**2) / (2 * sigma**2))

    return u


def heat_diffusion_gpu(u_init, alpha, dx, dt, num_steps, block_size=(16, 16)):
    """
    Solve 2D heat diffusion equation on GPU.

    Parameters:
    -----------
    u_init : ndarray (nx, ny)
        Initial temperature distribution
    alpha : float
        Thermal diffusivity constant
    dx : float
        Spatial step size
    dt : float
        Time step size
    num_steps : int
        Number of time steps to simulate
    block_size : tuple
        CUDA block dimensions (threads per block in x and y)

    Returns:
    --------
    u_final : ndarray (nx, ny)
        Final temperature distribution
    snapshots : list
        Temperature snapshots at regular intervals
    """
    nx, ny = u_init.shape

    # Stability check for explicit method
    # CFL condition: dt <= dx²/(4*alpha)
    dt_max = dx**2 / (4 * alpha)
    if dt > dt_max:
        print(f"Warning: dt={dt:.2e} exceeds stability limit {dt_max:.2e}")
        print(f"         Simulation may be unstable!")

    # Precompute factor: α*dt/dx²
    factor = alpha * dt / (dx**2)

    # Allocate device memory
    u_current = gpuarray.to_gpu(u_init.astype(np.float64))
    u_next = gpuarray.empty((nx, ny), dtype=np.float64)

    # Calculate grid dimensions
    grid_x = (nx + block_size[0] - 1) // block_size[0]
    grid_y = (ny + block_size[1] - 1) // block_size[1]
    grid_dims = (grid_x, grid_y)

    # Store snapshots for visualization
    snapshot_interval = max(num_steps // 10, 1)
    snapshots = [u_init.copy()]

    # Time integration loop
    for step in range(num_steps):
        # Launch kernel
        heat_step_kernel(
            u_current.gpudata,
            u_next.gpudata,
            np.int32(nx),
            np.int32(ny),
            np.float64(factor),
            block=(*block_size, 1),
            grid=grid_dims
        )

        # Swap buffers
        u_current, u_next = u_next, u_current

        # Save snapshots
        if (step + 1) % snapshot_interval == 0:
            snapshots.append(u_current.get())

    # Copy final result back to host
    u_final = u_current.get()

    return u_final, snapshots


def run_heat_diffusion():
    """
    Run heat diffusion benchmarks and tests.
    """
    print("CUDA Device:", cuda.Device(0).name())
    print("=" * 70)
    print("")

    # Physical parameters
    alpha = 0.01        # Thermal diffusivity
    length = 1.0        # Domain size [0, 1] x [0, 1]

    # Test different grid sizes
    test_configs = [
        {"nx": 128, "ny": 128, "num_steps": 500},
        {"nx": 512, "ny": 512, "num_steps": 1000},
        {"nx": 1024, "ny": 1024, "num_steps": 1000},
    ]

    for config in test_configs:
        nx = config["nx"]
        ny = config["ny"]
        num_steps = config["num_steps"]

        print(f"2D Heat Diffusion - Grid {nx}×{ny}, {num_steps} time steps")
        print("=" * 70)

        # Grid spacing
        dx = length / (nx - 1)

        # Time step (conservative for stability)
        dt_stable = 0.24 * dx**2 / alpha  # 0.24 < 0.25 for safety margin
        dt = dt_stable

        print(f"  Grid spacing (dx):     {dx:.6f}")
        print(f"  Time step (dt):        {dt:.6e}")
        print(f"  Stability factor:      {alpha * dt / dx**2:.4f} (must be ≤ 0.25)")
        print(f"  Total simulation time: {dt * num_steps:.4f}")
        print()

        # Create initial condition
        u_init = create_initial_condition(nx, ny, pattern="gaussian")

        print(f"  Initial temperature - min: {u_init.min():.2f}, max: {u_init.max():.2f}")

        # GPU simulation
        start = time.time()
        u_final_gpu, snapshots = heat_diffusion_gpu(u_init, alpha, dx, dt, num_steps)
        cuda.Context.synchronize()
        time_gpu = time.time() - start

        print(f"  Final temperature   - min: {u_final_gpu.min():.2f}, max: {u_final_gpu.max():.2f}")
        print(f"  GPU execution time:   {time_gpu:.4f} seconds")
        print(f"  Time steps per second: {num_steps / time_gpu:.1f}")

        # Calculate total heat (should be conserved in isolated system)
        # Note: We have fixed boundaries, so heat is lost
        total_heat_init = np.sum(u_init)
        total_heat_final = np.sum(u_final_gpu)
        heat_loss = (total_heat_init - total_heat_final) / total_heat_init * 100
        print(f"  Total heat loss:      {heat_loss:.2f}% (expected due to fixed boundaries)")
        print()

    # Demonstrate different initial conditions
    print("\n" + "=" * 70)
    print("Testing Different Initial Conditions")
    print("=" * 70)

    nx, ny = 256, 256
    dx = length / (nx - 1)
    dt = 0.24 * dx**2 / alpha
    num_steps = 500

    patterns = ["gaussian", "four_spots", "ring", "random"]

    for pattern in patterns:
        print(f"\nPattern: {pattern}")
        u_init = create_initial_condition(nx, ny, pattern=pattern)

        start = time.time()
        u_final, snapshots = heat_diffusion_gpu(u_init, alpha, dx, dt, num_steps)
        cuda.Context.synchronize()
        elapsed = time.time() - start

        print(f"  Initial: min={u_init.min():.2f}, max={u_init.max():.2f}")
        print(f"  Final:   min={u_final.min():.2f}, max={u_final.max():.2f}")
        print(f"  Time:    {elapsed:.4f} seconds")
        print(f"  Snapshots collected: {len(snapshots)}")


if __name__ == "__main__":
    run_heat_diffusion()

    print("\n" + "=" * 70)
    print("Example: Small visualization-ready simulation")
    print("=" * 70)

    # Small example for quick testing
    nx, ny = 128, 128
    alpha = 0.01
    dx = 1.0 / (nx - 1)
    dt = 0.24 * dx**2 / alpha
    num_steps = 200

    u_init = create_initial_condition(nx, ny, pattern="four_spots")
    u_final, snapshots = heat_diffusion_gpu(u_init, alpha, dx, dt, num_steps)

    print(f"Simulation complete!")
    print(f"  Grid size: {nx}×{ny}")
    print(f"  Time steps: {num_steps}")
    print(f"  Snapshots: {len(snapshots)}")
    print(f"  Temperature range: [{u_final.min():.2f}, {u_final.max():.2f}]")
    print("\nUse heat_diffusion_viz.py to create animations from snapshots.")
