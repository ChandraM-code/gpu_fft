"""
Compare CPU and GPU implementations of 2D Heat Diffusion solver.

This script runs both implementations with the same parameters and verifies
that they produce identical results.
"""

import numpy as np
import time

# Import CPU implementation
from heat_diffusion_cpu import create_initial_condition as create_ic_cpu
from heat_diffusion_cpu import heat_diffusion_cpu

# Import GPU implementation (will fail if PyCUDA not available)
try:
    from heat_diffusion_gpu import create_initial_condition as create_ic_gpu
    from heat_diffusion_gpu import heat_diffusion_gpu
    GPU_AVAILABLE = True
except Exception as e:
    print(f"GPU implementation not available: {e}")
    GPU_AVAILABLE = False


def compare_implementations():
    """
    Run both CPU and GPU implementations and compare results.
    """
    if not GPU_AVAILABLE:
        print("Cannot compare - GPU implementation not available")
        print("Make sure CUDA and PyCUDA are properly installed")
        return

    print("=" * 70)
    print("Comparing CPU and GPU Heat Diffusion Implementations")
    print("=" * 70)
    print()

    # Physical parameters
    alpha = 0.01
    length = 1.0

    # Test configurations
    test_configs = [
        {"nx": 128, "ny": 128, "num_steps": 100, "pattern": "gaussian"},
        {"nx": 256, "ny": 256, "num_steps": 200, "pattern": "four_spots"},
        {"nx": 512, "ny": 512, "num_steps": 500, "pattern": "ring"},
    ]

    for i, config in enumerate(test_configs):
        nx = config["nx"]
        ny = config["ny"]
        num_steps = config["num_steps"]
        pattern = config["pattern"]

        print(f"Test {i+1}: Grid {nx}×{ny}, {num_steps} steps, pattern='{pattern}'")
        print("-" * 70)

        # Grid spacing and time step
        dx = length / (nx - 1)
        dt = 0.24 * dx**2 / alpha

        # Create identical initial conditions
        u_init = create_ic_cpu(nx, ny, pattern=pattern)

        # CPU simulation
        print("  Running CPU simulation...")
        start_cpu = time.time()
        u_final_cpu, snapshots_cpu = heat_diffusion_cpu(u_init.copy(), alpha, dx, dt, num_steps)
        time_cpu = time.time() - start_cpu

        # GPU simulation
        print("  Running GPU simulation...")
        start_gpu = time.time()
        u_final_gpu, snapshots_gpu = heat_diffusion_gpu(u_init.copy(), alpha, dx, dt, num_steps)
        time_gpu = time.time() - start_gpu

        # Compare results
        diff = np.abs(u_final_cpu - u_final_gpu)
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        rel_error = max_diff / np.max(np.abs(u_final_cpu))

        print()
        print(f"  CPU time:       {time_cpu:.4f} seconds ({num_steps/time_cpu:.1f} steps/sec)")
        print(f"  GPU time:       {time_gpu:.4f} seconds ({num_steps/time_gpu:.1f} steps/sec)")
        print(f"  Speedup:        {time_cpu/time_gpu:.2f}x")
        print()
        print(f"  Max difference:  {max_diff:.2e}")
        print(f"  Mean difference: {mean_diff:.2e}")
        print(f"  Relative error:  {rel_error:.2e}")
        print()

        # Verification
        tolerance = 1e-10
        if max_diff < tolerance:
            print(f"  ✓ PASS - Results match within tolerance ({tolerance:.0e})")
        else:
            print(f"  ✗ FAIL - Results differ by more than tolerance ({tolerance:.0e})")

        print()

    print("=" * 70)
    print("Comparison Complete")
    print("=" * 70)


def benchmark_performance():
    """
    Benchmark GPU performance with different grid sizes.
    """
    if not GPU_AVAILABLE:
        print("GPU not available for benchmarking")
        return

    print("\n" + "=" * 70)
    print("GPU Performance Benchmark")
    print("=" * 70)
    print()

    alpha = 0.01
    length = 1.0
    pattern = "gaussian"

    grid_sizes = [64, 128, 256, 512, 1024]
    num_steps = 1000

    print(f"Running {num_steps} time steps for each grid size...")
    print()
    print(f"{'Grid Size':<12} {'Time (s)':<12} {'Steps/sec':<12} {'GFlops':<12}")
    print("-" * 70)

    for nx in grid_sizes:
        ny = nx
        dx = length / (nx - 1)
        dt = 0.24 * dx**2 / alpha

        u_init = create_ic_gpu(nx, ny, pattern=pattern)

        # Warmup run
        heat_diffusion_gpu(u_init.copy(), alpha, dx, dt, 10)

        # Timed run
        start = time.time()
        u_final, _ = heat_diffusion_gpu(u_init.copy(), alpha, dx, dt, num_steps)
        elapsed = time.time() - start

        steps_per_sec = num_steps / elapsed

        # Estimate FLOPs: each grid point does ~10 FLOPs per time step
        # (5 reads, 1 multiply, 4 adds, 1 write ≈ 10 ops)
        flops_per_step = nx * ny * 10
        total_flops = flops_per_step * num_steps
        gflops = (total_flops / elapsed) / 1e9

        print(f"{nx}×{ny:<7} {elapsed:<12.4f} {steps_per_sec:<12.1f} {gflops:<12.2f}")

    print()


if __name__ == "__main__":
    compare_implementations()

    if GPU_AVAILABLE:
        benchmark_performance()
    else:
        print("\nTo enable GPU comparison:")
        print("  1. Install CUDA toolkit")
        print("  2. Install PyCUDA: pip install pycuda")
        print("  3. Ensure GPU is available and drivers are loaded")
