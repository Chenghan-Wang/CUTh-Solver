# Main Developer: Chenghan Wang
# Contact: chenghanwang@link.cuhk.edu.hk
# Institution: The JC STEM Lab of Intelligent Design Automation (IDEA Lab), the Chinese University of Hong Kong (CUHK)
#
# Transient solver using fixed-step implicit Euler time discretization.
#
# Governing equation (semi-discrete):
#   C * dT/dt + A * T = b
#
# Implicit Euler discretization:
#   (C/dt + A) * T^{n+1} = b + (C/dt) * T^n
#
# Let A_eff = C/dt + A  (constant across all time steps, assembled once).
# The effective RHS is updated each step: b_eff^n = b + (C/dt) * T^n.
#
# Mixed-precision strategy (adaptive, identical to ss_solver):
#   - A_fp16 : FP16 storage  -> Chebyshev preconditioner SpMV
#   - A_fp32 : FP32 storage  -> Lanczos spectrum estimation + low-precision CG SpMV
#   - A_fp64 : FP64 storage  -> true-residual diagnostics + high-precision CG SpMV
#
# Each time step uses adaptive_conjugate_gradient_gpu:
#   starts with FP32 SpMV, monitors ||r_true - r_low|| / ||r_true|| every N iterations,
#   and automatically hot-restarts with FP64 SpMV when accuracy degrades or stagnates.
#
# Spectral bounds and preconditioner parameters are computed once from A_eff.
# Functions are imported from:
#   - quad_diag.py       : QuadDiag_sparse_matrix
#   - pcg.py             : read_rhs_vector, adaptive_conjugate_gradient_gpu

import torch
import time
import numpy as np

from quad_diag import QuadDiag_sparse_matrix
from pcg import read_rhs_vector, adaptive_conjugate_gradient_gpu


if __name__ == "__main__":

    # ----------------------------------------------------------------
    # File paths
    # ----------------------------------------------------------------
    # TODO: Set these paths to your own files before running.
    coo_file      = ""   # Path to the coefficient matrix file (plain-text COO format, 1-based)
    rhs_file      = ""   # Path to the RHS vector file (one value per line)
    capacity_file = ""   # Path to the capacity matrix file (plain-text COO format, diagonal only)

    # ----------------------------------------------------------------
    # Grid structure parameters 
    # ----------------------------------------------------------------
    # TODO: Set these values to match your 3D grid dimensions.
    #       Total matrix size = cells_per_col * cells_per_row * cells_per_stack
    cells_per_col   =  0 # Number of cells per column
    cells_per_row   =  0 # Number of cells per row
    cells_per_stack =  0 # Number of cells per stack (layers)

    # ----------------------------------------------------------------
    # Time-stepping parameters
    # ----------------------------------------------------------------
    dt      = 0.5e-3    # Time step size [s]
    n_steps = 100     # Number of time steps
    T_init  = 298.15  # Uniform initial temperature [K]

    # Adaptive mixed-precision solver configuration
    atol                  = 1e-6   # Absolute tolerance for final convergence
    switch_interval       = 5     # Run precision diagnostic every N CG iterations
    alpha_threshold       = 0.5    # Switch if ||r_true - r_low|| / ||r_true|| > this
    alpha_ratio_threshold = 0.9    # Switch if alpha_n / alpha_{n-1} > this
    norm_r_low_threshold  = 1e-3   # Switch if ||r_low||_2 falls at or below this

    # ----------------------------------------------------------------
    # Read stiffness matrix A (all three precision variants share diagonals)
    # ----------------------------------------------------------------
    start = time.time()

    A_fp64 = QuadDiag_sparse_matrix(coo_file, cells_per_col, cells_per_row, cells_per_stack, storage_dtype=torch.float64)
    diags  = QuadDiag_sparse_matrix.read_diagonals_from_file(coo_file, A_fp64.matrix_size, A_fp64.offsets)
    A_fp64.diagonals_populating(diags)

    A_fp32 = QuadDiag_sparse_matrix(coo_file, cells_per_col, cells_per_row, cells_per_stack, storage_dtype=torch.float32)
    A_fp32.diagonals_populating(diags)

    A_fp16 = QuadDiag_sparse_matrix(coo_file, cells_per_col, cells_per_row, cells_per_stack, storage_dtype=torch.float16)
    A_fp16.diagonals_populating(diags)

    del diags


    # ----------------------------------------------------------------
    # Read capacity COO file, compute C/dt, assemble A_eff = A + C/dt
    # COO file format: row  col  val  (1-based, diagonal matrix)
    # ----------------------------------------------------------------
    coo_cap = np.loadtxt(capacity_file, dtype=np.float64)   # shape (n, 3)
    c_diag  = coo_cap[:, 2]                                  # capacity values ordered by node index
    c_dt    = c_diag / dt                                    # C/dt as FP64 numpy array
    del coo_cap, c_diag

    # Add C/dt to the main diagonal of each precision variant to form A_eff
    A_fp64.main_diagonal += torch.tensor(c_dt, dtype=torch.float64)
    A_fp32.main_diagonal += torch.tensor(c_dt, dtype=torch.float32)
    A_fp16.main_diagonal += torch.tensor(c_dt, dtype=torch.float16)

    b = read_rhs_vector(rhs_file)

    end = time.time()
    print(f"Runtime of Constructing the Linear System: {end - start:.3f} s")


    # ----------------------------------------------------------------
    # Move data to GPU
    # ----------------------------------------------------------------
    start_event = torch.cuda.Event(enable_timing=True)
    end_event   = torch.cuda.Event(enable_timing=True)

    start_event.record()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    A_fp16.move_to_gpu()
    A_fp32.move_to_gpu()
    A_fp64.move_to_gpu()
    b         = b.to(device)
    c_dt_gpu  = torch.tensor(c_dt, dtype=torch.float64, device=device)   # for RHS update each step
    del c_dt

    end_event.record()
    torch.cuda.synchronize()
    print(f"Runtime of Moving Data to GPU: {start_event.elapsed_time(end_event):.1f} ms")


    # ----------------------------------------------------------------
    # Warm-up (trigger torch.compile JIT before timing)
    # ----------------------------------------------------------------
    x_warmup = torch.full(b.size(), T_init, dtype=torch.float32, device=device)

    x64 = x_warmup.double()
    y64 = torch.zeros(b.size(), dtype=torch.float64, device=device)
    A_fp64.quad_diag_spmv_uniform(x64, y64)
    torch.cuda.synchronize()
    del x64, y64

    x64 = x_warmup.double()
    y64 = torch.zeros(b.size(), dtype=torch.float64, device=device)
    A_fp32.quad_diag_spmv_uniform(x64, y64)
    torch.cuda.synchronize()
    del x64, y64

    y32 = torch.zeros(b.size(), dtype=torch.float32, device=device)
    A_fp16.quad_diag_spmv_non_uniform(x_warmup, y32)
    torch.cuda.synchronize()
    del y32, x_warmup


    # ----------------------------------------------------------------
    # Estimate spectral bounds of A_eff via Lanczos (once only)
    # ----------------------------------------------------------------
    start_event.record()

    alpha, beta            = A_fp32.quad_diag_lanczos(num_iterations=50)
    lambda_min, lambda_max = A_fp32.quad_diag_spectrum_bounds(alpha, beta)
    lambda_max = lambda_max * 1.1   # Slight overestimate for stability
    lambda_min = lambda_min * 0.9   # Slight underestimate for stability

    end_event.record()
    torch.cuda.synchronize()
    print(f"Runtime of Lanczos: {start_event.elapsed_time(end_event):.1f} ms")
    print(f"Spectrum of A_eff : lambda_min = {lambda_min:.4e},  lambda_max = {lambda_max:.4e}")
    print(f"Condition Number Estimate: {lambda_max / lambda_min:.2e}")


    # ----------------------------------------------------------------
    # Time-stepping loop  (implicit Euler)
    # T^{n+1} = A_eff^{-1} * (b + (C/dt) * T^n)
    # ----------------------------------------------------------------
    T_current        = torch.full(b.size(), T_init, dtype=torch.float64, device=device)
    total_time       = 0.0
    total_iters_low  = 0
    total_iters_high = 0

    for step in range(1, n_steps + 1):
        start_event.record()

        # Update effective RHS: b_eff = b + (C/dt) * T^n
        b_eff = b + c_dt_gpu * T_current

        # Adaptive mixed-precision PCG (warm-started from previous step's solution)
        T_new, iters_low, iters_high = adaptive_conjugate_gradient_gpu(
            A_fp32, A_fp64, A_fp16, b_eff, x0=T_current,
            lambda_min=lambda_min, lambda_max=lambda_max,
            atol=atol,
            switch_interval=switch_interval,
            alpha_threshold=alpha_threshold,
            alpha_ratio_threshold=alpha_ratio_threshold,
            norm_r_low_threshold=norm_r_low_threshold,
            verbose=False
        )

        # Advance solution
        T_current = T_new

        end_event.record()
        torch.cuda.synchronize()
        step_wall_time    = start_event.elapsed_time(end_event)   # ms
        total_time       += step_wall_time
        total_iters_low  += iters_low
        total_iters_high += iters_high
        print(f"Time step {step}/{n_steps}  (t = {step * dt:.4f} s): LOW iters={iters_low}, HIGH iters={iters_high}, Runtime: {step_wall_time:.1f} ms.")

    print(f"\nTotal transient solve time : {total_time:.1f} ms  ({n_steps} steps)")
    print(f"Total Low-precision iters  : {total_iters_low}  (avg {total_iters_low / n_steps:.1f} / step)")
    print(f"Total High-precision iters : {total_iters_high}  (avg {total_iters_high / n_steps:.1f} / step)")
    print(f"Total Iterations           : {total_iters_low + total_iters_high}")


    # ----------------------------------------------------------------
    # Export final solution
    # ----------------------------------------------------------------
    np.savetxt("tran_solution", T_current.cpu().numpy())
    print("Saved -> tran_solution")
