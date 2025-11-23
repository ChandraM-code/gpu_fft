"""
2D Heat Diffusion PDE Solver - CPU Reference Implementation

Solves the 2D heat equation:
    ∂u/∂t = α(∂²u/∂x² + ∂²u/∂y²)

Using explicit finite difference method (Forward Euler in time, centered differences in space).
This is a reference implementation for validating the GPU version.
"""

import numpy as np
import time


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


def heat_step_cpu(u_current, alpha, dx, dt):
    """
    Perform one time step of heat diffusion on CPU.

    Parameters:
    -----------
    u_current : ndarray (nx, ny)
        Current temperature distribution
    alpha : float
        Thermal diffusivity constant
    dx : float
        Spatial step size
    dt : float
        Time step size

    Returns:
    --------
    u_next : ndarray (nx, ny)
        Temperature distribution after one time step
    """
    nx, ny = u_current.shape
    u_next = u_current.copy()

    # Precompute factor
    factor = alpha * dt / (dx**2)

    # Interior points using vectorized operations
    # 5-point stencil for Laplacian
    laplacian = (u_current[:-2, 1:-1] +   # left
                 u_current[2:, 1:-1] +     # right
                 u_current[1:-1, :-2] +    # down
                 u_current[1:-1, 2:] -     # up
                 4 * u_current[1:-1, 1:-1])  # center

    # Forward Euler update
    u_next[1:-1, 1:-1] = u_current[1:-1, 1:-1] + factor * laplacian

    # Boundary conditions remain unchanged (Dirichlet - fixed at initial values)
    # Boundaries are already copied via u_current.copy()

    return u_next


def heat_diffusion_cpu(u_init, alpha, dx, dt, num_steps):
    """
    Solve 2D heat diffusion equation on CPU.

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

    Returns:
    --------
    u_final : ndarray (nx, ny)
        Final temperature distribution
    snapshots : list
        Temperature snapshots at regular intervals
    """
    # Stability check for explicit method
    dt_max = dx**2 / (4 * alpha)
    if dt > dt_max:
        print(f"Warning: dt={dt:.2e} exceeds stability limit {dt_max:.2e}")
        print(f"         Simulation may be unstable!")

    u_current = u_init.copy()

    # Store snapshots for visualization
    snapshot_interval = max(num_steps // 10, 1)
    snapshots = [u_init.copy()]

    # Time integration loop
    for step in range(num_steps):
        u_current = heat_step_cpu(u_current, alpha, dx, dt)

        # Save snapshots
        if (step + 1) % snapshot_interval == 0:
            snapshots.append(u_current.copy())

    return u_current, snapshots


def run_heat_diffusion():
    """
    Run heat diffusion benchmarks and tests on CPU.
    """
    print("CPU Heat Diffusion Solver")
    print("=" * 70)
    print("")

    # Physical parameters
    alpha = 0.01        # Thermal diffusivity
    length = 1.0        # Domain size [0, 1] x [0, 1]

    # Test different grid sizes
    test_configs = [
        {"nx": 128, "ny": 128, "num_steps": 500},
        {"nx": 256, "ny": 256, "num_steps": 500},
        {"nx": 512, "ny": 512, "num_steps": 1000},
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

        # CPU simulation
        start = time.time()
        u_final_cpu, snapshots = heat_diffusion_cpu(u_init, alpha, dx, dt, num_steps)
        time_cpu = time.time() - start

        print(f"  Final temperature   - min: {u_final_cpu.min():.2f}, max: {u_final_cpu.max():.2f}")
        print(f"  CPU execution time:   {time_cpu:.4f} seconds")
        print(f"  Time steps per second: {num_steps / time_cpu:.1f}")

        # Calculate total heat
        total_heat_init = np.sum(u_init)
        total_heat_final = np.sum(u_final_cpu)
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
        u_final, snapshots = heat_diffusion_cpu(u_init, alpha, dx, dt, num_steps)
        elapsed = time.time() - start

        print(f"  Initial: min={u_init.min():.2f}, max={u_init.max():.2f}")
        print(f"  Final:   min={u_final.min():.2f}, max={u_final.max():.2f}")
        print(f"  Time:    {elapsed:.4f} seconds")
        print(f"  Snapshots collected: {len(snapshots)}")


def verify_against_analytical():
    """
    Verify numerical solution against analytical solution for simple case.

    For a 1D Gaussian initial condition in infinite domain:
    u(x, t) = (1/sqrt(1 + 4αt/σ²)) * exp(-x²/(σ² + 4αt))

    We approximate this in 2D with a large domain.
    """
    print("\n" + "=" * 70)
    print("Verification Against Analytical Solution")
    print("=" * 70)

    # Parameters for verification
    nx, ny = 256, 256
    alpha = 0.01
    length = 2.0  # Larger domain to approximate infinite
    dx = length / (nx - 1)
    dt = 0.24 * dx**2 / alpha

    # Gaussian initial condition at center
    x = np.linspace(-length/2, length/2, nx)
    y = np.linspace(-length/2, length/2, ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    sigma = 0.2
    u_init = np.exp(-(X**2 + Y**2) / (2 * sigma**2))

    # Simulate for a short time
    num_steps = 100
    t_final = dt * num_steps

    print(f"Grid: {nx}×{ny}")
    print(f"Time steps: {num_steps}")
    print(f"Final time: {t_final:.4f}")
    print()

    # Numerical solution
    start = time.time()
    u_numerical, _ = heat_diffusion_cpu(u_init, alpha, dx, dt, num_steps)
    elapsed = time.time() - start

    # Analytical solution (2D Gaussian)
    sigma_t = np.sqrt(sigma**2 + 4 * alpha * t_final)
    u_analytical = (sigma / sigma_t) * np.exp(-(X**2 + Y**2) / (2 * sigma_t**2))

    # Compare
    error = np.abs(u_numerical - u_analytical)
    max_error = np.max(error)
    mean_error = np.mean(error)
    rel_error = max_error / np.max(u_analytical)

    print(f"Execution time: {elapsed:.4f} seconds")
    print(f"Maximum error:  {max_error:.6e}")
    print(f"Mean error:     {mean_error:.6e}")
    print(f"Relative error: {rel_error:.6e}")
    print()

    if rel_error < 0.01:
        print("✓ Verification PASSED - Solution matches analytical result")
    else:
        print("✗ Verification FAILED - Large discrepancy from analytical result")


if __name__ == "__main__":
    run_heat_diffusion()
    verify_against_analytical()

    print("\n" + "=" * 70)
    print("Example: Small simulation for comparison")
    print("=" * 70)

    # Small example for quick testing
    nx, ny = 128, 128
    alpha = 0.01
    dx = 1.0 / (nx - 1)
    dt = 0.24 * dx**2 / alpha
    num_steps = 200

    u_init = create_initial_condition(nx, ny, pattern="four_spots")

    start = time.time()
    u_final, snapshots = heat_diffusion_cpu(u_init, alpha, dx, dt, num_steps)
    elapsed = time.time() - start

    print(f"Simulation complete!")
    print(f"  Grid size: {nx}×{ny}")
    print(f"  Time steps: {num_steps}")
    print(f"  Execution time: {elapsed:.4f} seconds")
    print(f"  Snapshots: {len(snapshots)}")
    print(f"  Temperature range: [{u_final.min():.2f}, {u_final.max():.2f}]")
