# 2D Heat Diffusion PDE Solver

A GPU-accelerated implementation of the 2D heat diffusion equation using PyCUDA, with CPU reference implementation for comparison.

## Problem Description

This implementation solves the 2D heat diffusion partial differential equation (PDE):

```
∂u/∂t = α(∂²u/∂x² + ∂²u/∂y²)
```

Where:
- `u(x, y, t)` is the temperature at position (x, y) and time t
- `α` is the thermal diffusivity constant
- The equation describes how heat spreads through a 2D domain over time

## Numerical Method

The PDE is solved using:
- **Explicit Finite Difference Method**: Forward Euler in time, centered differences in space
- **5-Point Stencil**: Each interior point updates based on its 4 neighbors
- **Boundary Conditions**: Dirichlet (fixed temperature at boundaries, set to 0)

### Discretization

```
u[i,j]^(n+1) = u[i,j]^n + (α*dt/dx²) * (u[i+1,j] + u[i-1,j] + u[i,j+1] + u[i,j-1] - 4*u[i,j])
```

### Stability Condition

For the explicit method to be stable, the time step must satisfy the CFL condition:

```
dt ≤ dx² / (4α)
```

The implementation uses `dt = 0.24 * dx² / α` for a safety margin.

## Files

### Core Implementation
- **`heat_diffusion_gpu.py`** - GPU implementation using PyCUDA with CUDA kernels
- **`heat_diffusion_cpu.py`** - CPU reference implementation using NumPy
- **`heat_diffusion_compare.py`** - Comparison and benchmarking script
- **`heat_diffusion_viz.py`** - Visualization utilities (plots, animations)

### Features

Both implementations provide:
- Multiple initial condition patterns (Gaussian, four spots, ring, random)
- Snapshot collection for visualization
- Heat conservation tracking
- Performance benchmarking
- Verification against analytical solutions

## Requirements

### CPU Version
```bash
pip install numpy
```

### GPU Version
```bash
# CUDA toolkit must be installed first
pip install numpy pycuda
```

### Visualization (Optional)
```bash
pip install matplotlib pillow
```

## Usage

### Running CPU Implementation

```bash
python heat_diffusion_cpu.py
```

This runs benchmarks on different grid sizes and validates against analytical solutions.

### Running GPU Implementation

```bash
python heat_diffusion_gpu.py
```

Requires CUDA-capable GPU and PyCUDA installation.

### Comparing CPU vs GPU

```bash
python heat_diffusion_compare.py
```

Runs both implementations with identical parameters and reports:
- Execution time comparison
- Speedup factor
- Numerical accuracy (differences between implementations)

### Creating Visualizations

```bash
python heat_diffusion_viz.py
```

Generates sample visualizations including:
- 2D heatmaps of temperature distribution
- Temperature profiles over time
- Animated GIFs showing heat diffusion
- CPU vs GPU comparison plots

## Example Usage in Code

```python
from heat_diffusion_gpu import create_initial_condition, heat_diffusion_gpu
import numpy as np

# Parameters
nx, ny = 512, 512          # Grid size
alpha = 0.01               # Thermal diffusivity
length = 1.0               # Domain [0,1] x [0,1]
dx = length / (nx - 1)     # Grid spacing
dt = 0.24 * dx**2 / alpha  # Time step (stable)
num_steps = 1000           # Number of time steps

# Create initial condition (hot spot in center)
u_init = create_initial_condition(nx, ny, pattern="gaussian")

# Run simulation
u_final, snapshots = heat_diffusion_gpu(u_init, alpha, dx, dt, num_steps)

print(f"Initial temperature: {u_init.max():.2f}")
print(f"Final temperature: {u_final.max():.2f}")
print(f"Number of snapshots: {len(snapshots)}")
```

## Initial Condition Patterns

### 1. Gaussian (Single Hot Spot)
```python
u_init = create_initial_condition(nx, ny, pattern="gaussian")
```
Single Gaussian hot spot at the center of the domain.

### 2. Four Spots
```python
u_init = create_initial_condition(nx, ny, pattern="four_spots")
```
Four hot spots located in the quadrants.

### 3. Ring
```python
u_init = create_initial_condition(nx, ny, pattern="ring")
```
Circular ring of high temperature.

### 4. Random
```python
u_init = create_initial_condition(nx, ny, pattern="random")
```
Multiple random hot spots distributed across the domain.

## Performance

### CPU Performance
- 128×128 grid: ~1500 steps/second
- 256×256 grid: ~750 steps/second
- 512×512 grid: ~200 steps/second

### GPU Performance (Expected with CUDA)
Typical speedups range from 10-100x depending on:
- Grid size (larger grids benefit more from GPU parallelization)
- GPU hardware capabilities
- Number of time steps

## Implementation Details

### GPU Kernel (CUDA)

The heat diffusion kernel performs the following for each grid point:

1. **Thread Mapping**: Each CUDA thread handles one grid point
2. **Boundary Handling**: Boundary points maintain their initial values
3. **Stencil Computation**: Interior points use 5-point stencil
4. **Update**: Forward Euler time integration

```cuda
__global__ void heat_step(double* u_current, double* u_next,
                          int nx, int ny, double factor)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i > 0 && i < nx-1 && j > 0 && j < ny-1) {
        // 5-point stencil Laplacian
        double laplacian = u_current[left] + u_current[right] +
                          u_current[down] + u_current[up] -
                          4.0 * u_current[center];

        // Forward Euler update
        u_next[idx] = u_current[idx] + factor * laplacian;
    }
}
```

### Memory Management

- **Double Buffering**: Two arrays alternate between source and destination
- **GPU Memory**: Uses `pycuda.gpuarray` for efficient device memory management
- **Snapshots**: Periodic transfer from GPU to CPU for visualization

## Physical Interpretation

The heat diffusion equation models:
- **Thermal conduction** in solids
- **Diffusion processes** in physics and chemistry
- **Image blurring** in computer vision (Gaussian blur is heat equation)
- **Option pricing** in quantitative finance (related to Black-Scholes equation)

### Key Properties

1. **Heat flows** from hot to cold regions
2. **Maximum principle**: Maximum temperature never increases
3. **Energy conservation**: In isolated systems (not with fixed boundaries)
4. **Smoothing effect**: Sharp gradients become smoother over time

## Verification and Testing

The CPU implementation includes verification against analytical solutions:
- Gaussian initial condition evolves according to known solution
- Relative error typically < 3% for reasonable grid sizes
- Errors decrease with finer grid spacing

## Extending the Code

### Custom Initial Conditions

```python
def my_initial_condition(nx, ny):
    u = np.zeros((nx, ny))
    # Your custom initialization here
    return u

u_init = my_initial_condition(512, 512)
u_final, snapshots = heat_diffusion_gpu(u_init, alpha, dx, dt, num_steps)
```

### Different Boundary Conditions

Modify the CUDA kernel to implement:
- **Neumann boundaries** (zero flux): Set boundary values equal to neighbors
- **Periodic boundaries**: Wrap around edges
- **Robin boundaries**: Linear combination of value and gradient

### Higher-Order Methods

For improved accuracy:
- Use Crank-Nicolson (implicit) instead of Forward Euler
- Implement higher-order spatial discretization
- Add adaptive time stepping

## Known Limitations

1. **Stability**: Explicit method requires small time steps
2. **Boundaries**: Currently only Dirichlet (fixed) boundaries
3. **Grid**: Uniform rectangular grid only
4. **Precision**: Double precision (can use single for speed)

## Future Enhancements

- [ ] Implicit time stepping (unconditionally stable)
- [ ] Adaptive mesh refinement
- [ ] 3D heat diffusion
- [ ] Non-uniform thermal diffusivity
- [ ] Heat sources/sinks
- [ ] Alternative PDE solvers (Laplace, Poisson, Wave equation)

## References

1. LeVeque, R. J. (2007). *Finite Difference Methods for Ordinary and Partial Differential Equations*
2. NVIDIA CUDA Programming Guide
3. PyCUDA Documentation: https://documen.tician.de/pycuda/

## License

This implementation is provided for educational and research purposes.
