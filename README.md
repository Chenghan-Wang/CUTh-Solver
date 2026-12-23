# CUTh-Solver
 
## Developer Information

- Main Developer: Chenghan Wang

- Email: chenghanwang@link.cuhk.edu.hk

- Institution: The JC STEM Lab of Intelligent Design Automation (IDEA Lab), the Chinese University of Hong Kong (CUHK).

## Overview

CUTh-Solver is a **GPU-accelerated Preconditioned Conjugate Gradient (PCG)** sparse linear solver designed for **symmetric positive definite (SPD) band matrices with 7 diagonals** arising from large-scale steady-state and transient thermal simulation of 3D ICs discretized by the **standard 7-point finite difference/volume stencil**. 

## Publication: IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems

 The journal paper includes the detailed optimization techniques of CUTh-Solver. The link is as follows:
 
 [*CUTh-Solver: GPU-Accelerated Sparse Matrix Solver for High-Resolution Thermal Simulation of 3D ICs*](https://ieeexplore.ieee.org/document/11856906), 2026.

### Solving Steady-State Thermal Simulation (One RHS Solving):

$$\mathbf{A \cdot T = b}$$

where $A$, $T$, and $b$ are the coefficient matirx, temperature solution vector, and right-hand side (RHS) vector, respectively.

### Solving Transient Thermal Simulation (Multiple RHS Solving):

$$\mathbf{(A + C/\Delta t) \cdot T_{n+1} = b + (C/\Delta t) \cdot T_n}$$

where $C$ and $\Delta t$ are a diagonal matrix and temporal step length within Implicit Euler method, respectively. $T_n$ and $T_{n+1}$ are temperature solution vectors of the current and next moment.

### Key Features

- **Redundancy-Free Storage Format**: Quad-Diag stores 4 out of 7 diagonals of $A$ and eliminates padding.
- **Efficient SpMV**: Diagonal-wise SpMV ($y=Ax$) computation where entries of $x$ are accessed continuously, achieving coalesced memory transactions.
- **Torch Compile Acceleration**: SpMV kernels are JIT-compiled for maximum GPU throughput.
- **Polynomial Preconditioner**: Chebyshev polynomial preconditioner $A^{-1} \approx p(A)$ with element-wise parallelism and significant synergistic effects.
- **Adaptive Mixed-Precision Strategy**: Diverse floating-point precisions for different convergence stages and operations according to their precision sensitivity. 
- **Steady-State and Transient Solution**: Both $A \cdot T = b$ (steady-state) and $(A + C/\Delta t) \cdot T_{n+1} = b + (C/\Delta t) \cdot T_n$ (implicit Euler transient) are supported.

---

## File Structure

```
CUTh-Solver/
├── CUTh-Solver/
│   ├── quad_diag.py         # QuadDiag_sparse_matrix class: SpMV kernels, Lanczos, spectrum estimation
│   ├── pcg.py               # Chebyshev preconditioner and PCG solvers
│   ├── ss_solver.py         # Entry point: steady-state solver
│   └── tran_solver.py       # Entry point: transient solver (implicit Euler time-stepping)
├── benchmarks/
│   └── benchmarks.md        # Benchmark matrix info and Zenodo download link
├── LICENSE
├── README.md
└── requirements.txt
```

## Input File Format

> ⚠️ **Development Notice:** The file-based I/O (reading matrices and vectors from plain-text files on disk) is provided **for development and testing purposes only**. For production use, we strongly recommend bypassing disk I/O entirely and passing matrix data directly in memory. For example, it is recommended to construct the diagonal arrays as NumPy arrays or PyTorch tensors within your simulation pipeline and call `diagonals_populating()` directly. Reading and writing large matrices to disk is a significant performance bottleneck and should be avoided in real workloads.

The reference file format used in the provided entry-point scripts is plain-text and space-separated:

| File | Format | Description |
|---|---|---|
| `coefficient_matrix` | `row  col  value` (1-based COO) | coefficient matrix $A$ |
| `capacity_matrix` | `row  col  value` (1-based COO) | Capacity matrix $C$ (transient solver only) |
| `rhs_vector` | one value per line | RHS vector $b$ |

---

## Usage

### 1. Steady-State Solver

Solves $A \cdot T = b$ once only and saves the solution to `ss_solution`.

Edit the following parameters at the top of `ss_solver.py`:

```python
# File paths
# TODO: Set these paths to your own files.
coo_file = ""   # Path to the coefficient matrix file (plain-text COO format, 1-based)
rhs_file = ""   # Path to the RHS vector file (one value per line)

# Grid structure
# TODO: Set these values to match your 3D grid dimensions.
#       Total matrix size = cells_per_col * cells_per_row * cells_per_stack
cells_per_col   =  0 # Number of cells per column
cells_per_row   =  0 # Number of cells per row
cells_per_stack =  0 # Number of cells per stack (layers)

# Solver hyperparameters
atol                  = 1e-6   # Absolute convergence tolerance: ||r||_2 < atol
switch_interval       = 20     # Run precision diagnostic every N CG iterations
alpha_threshold       = 0.5    # Switch to FP64 if ||r_true - r_low|| / ||r_true|| > this
alpha_ratio_threshold = 0.9    # Switch to FP64 if true residual barely shrinks between diagnostics
norm_r_low_threshold  = 1e-3   # Switch to FP64 if low-precision residual falls below this
```

Then run:

```bash
python ss_solver.py
```

Output: `ss_solution` (plain-text, one temperature value per line).

---

### 2. Transient Solver

Solves $(A + C/\Delta t) \cdot T_{n+1} = b + (C/\Delta t) \cdot T_n$ multiple times:

Edit the parameters at the top of `tran_solver.py`:

```python
# File paths
# TODO: Set these paths to your own files.
coo_file      = ""   # Path to the coefficient matrix file (plain-text COO format, 1-based)
rhs_file      = ""   # Path to the RHS vector file (one value per line)
capacity_file = ""   # Path to the capacity matrix file (plain-text COO format, diagonal only)

# Grid structure
# TODO: Set these values to match your 3D grid dimensions.
#       Total matrix size = cells_per_col * cells_per_row * cells_per_stack
cells_per_col   =   # Number of cells per column
cells_per_row   =   # Number of cells per row
cells_per_stack =   # Number of cells per stack (layers)

# Time-stepping
dt      = 0.5e-3   # Time step size [s]
n_steps = 100      # Number of time steps
T_init  = 298.15   # Uniform initial temperature [K]

# Solver configuration (same parameters as steady-state)
atol                  = 1e-6
switch_interval       = 5
alpha_threshold       = 0.5
alpha_ratio_threshold = 0.9
norm_r_low_threshold  = 1e-3
```

Then run:

```bash
python tran_solver.py
```

Output: `tran_solution` (plain-text, temperature field at the final time step).

---

## Output

| File | Content |
|---|---|
| `ss_solution` | Steady-state solution vector $T$ |
| `tran_solution` | Transient solution $T_{final}$ at the final time step |
