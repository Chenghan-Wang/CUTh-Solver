# Main Developer: Chenghan Wang
# Contact: chenghanwang@link.cuhk.edu.hk
# Institution: The JC STEM Lab of Intelligent Design Automation (IDEA Lab), the Chinese University of Hong Kong (CUHK)
#
# Steady-state solver entry point.
# Reads the linear system, estimates spectral bounds, and runs the adaptive mixed-precision PCG solver.
# Functions are imported from:
#   - quad_diag.py       : QuadDiag_sparse_matrix (SpMV, Lanczos, spectrum bounds)
#   - pcg.py             : read_rhs_vector, adaptive_conjugate_gradient_gpu

import torch
import time
import numpy as np

from quad_diag import QuadDiag_sparse_matrix
from pcg import read_rhs_vector, adaptive_conjugate_gradient_gpu

MY_DATA_TYPE = torch.float32  # dtype for x_initial


if __name__ == "__main__":
    # Filename of the COO matrix and RHS vector
    # TODO: Set these paths to your own files before running.
    coo_file = ""   # Path to the coefficient matrix file (plain-text COO format, 1-based)
    rhs_file = ""   # Path to the RHS vector file (one value per line)

    # Grid structure parameters (set according to your specific problem)
    # TODO: Set these values to match your 3D grid dimensions.
    #       Total matrix size = cells_per_col * cells_per_row * cells_per_stack
    cells_per_col   =  0 # Number of cells per column
    cells_per_row   =  0 # Number of cells per row
    cells_per_stack =  0 # Number of cells per stack (layers)


    # ----------------------------------------------------------------
    # Read the matrix
    # 3 precision variants: FP16 (preconditioner), FP32 (Lanczos + stage-1 CG), FP64 (stage-2 CG)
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

    b = read_rhs_vector(rhs_file)

    end = time.time()
    print(f"Runtime of Constructing the Linear System: {end - start} seconds")


    # ----------------------------------------------------------------
    # GPU events for timing
    # ----------------------------------------------------------------
    start_event = torch.cuda.Event(enable_timing=True)
    end_event   = torch.cuda.Event(enable_timing=True)

    # Solver configuration
    atol                  = 1e-6   # Absolute tolerance for final convergence
    switch_interval       = 20     # Run precision diagnostic every N CG iterations
    alpha_threshold       = 0.5    # Switch if ||r_true - r_low|| / ||r_true|| > this
    alpha_ratio_threshold = 0.9    # Switch if alpha_n / alpha_{n-1} > this
    norm_r_low_threshold  = 1e-3   # Switch if ||r_low||_2 falls at or below this
    x_initial = torch.zeros(b.size(), dtype=MY_DATA_TYPE) + 298.15   # Initial guess


    # ----------------------------------------------------------------
    # Move data to GPU
    # ----------------------------------------------------------------
    start_event.record()

    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    A_fp16.move_to_gpu()      # FP16 Quad-Diag matrix for Chebyshev preconditioner
    A_fp32.move_to_gpu()      # FP32 Quad-Diag matrix for Lanczos spectrum estimation + stage-1 CG
    A_fp64.move_to_gpu()      # FP64 Quad-Diag matrix for stage-2 CG
    b         = b.to(device)
    x_initial = x_initial.to(device)

    end_event.record()
    torch.cuda.synchronize()
    print(f"Runtime of Moving Data to GPU: {start_event.elapsed_time(end_event)} ms")


    # ----------------------------------------------------------------
    # Warm-up (trigger torch.compile JIT before timing)
    # ----------------------------------------------------------------
    # quad_diag_spmv_uniform: A_fp64 (FP64 storage) + FP64 vectors
    x64 = x_initial.double()
    y64 = torch.zeros(b.size(), dtype=torch.float64, device=device)
    A_fp64.quad_diag_spmv_uniform(x64, y64)
    torch.cuda.synchronize()
    del x64, y64

    # quad_diag_spmv_uniform: A_fp32 (FP32 storage) + FP64 vectors (FP64 arithmetic decoupling)
    x64 = x_initial.double()
    y64 = torch.zeros(b.size(), dtype=torch.float64, device=device)
    A_fp32.quad_diag_spmv_uniform(x64, y64)
    torch.cuda.synchronize()
    del x64, y64

    # quad_diag_spmv_non_uniform: A_fp16 (FP16 storage) + FP32 vectors
    y32 = torch.zeros(b.size(), dtype=torch.float32, device=device)
    A_fp16.quad_diag_spmv_non_uniform(x_initial, y32)
    torch.cuda.synchronize()
    del y32


    # ----------------------------------------------------------------
    # Estimate spectral bounds via FP32 Lanczos
    # ----------------------------------------------------------------
    start_event.record()

    alpha, beta         = A_fp32.quad_diag_lanczos(num_iterations=50)
    lambda_min, lambda_max = A_fp32.quad_diag_spectrum_bounds(alpha, beta)

    lambda_max = lambda_max * 1.1   # Slightly overestimate for stability
    lambda_min = lambda_min * 0.9   # Slightly underestimate for stability

    end_event.record()
    torch.cuda.synchronize()
    setup_time = start_event.elapsed_time(end_event)
    print(f"Runtime of Lanczos Spectrum Estimation: {setup_time:.2f} ms")
    print(f"Estimated Spectrum Bounds: lambda_min = {lambda_min}, lambda_max = {lambda_max}")
    print(f"Condition Number Estimate: {lambda_max / lambda_min:.2e}")


    # ----------------------------------------------------------------
    # Adaptive mixed-precision PCG
    # Starts with low-precision SpMV (FP32 storage, FP64 arithmetic).
    # Every `switch_interval` iterations, computes the true FP64 residual and
    # checks whether low-precision accuracy has degraded or stagnated.
    # Automatically hot-restarts with high-precision SpMV (pure FP64) when either
    # condition is triggered.
    # ----------------------------------------------------------------
    start_event.record()

    print("=== Adaptive Mixed-Precision PCG ===")
    x_refined, iter_low, iter_high = adaptive_conjugate_gradient_gpu(
        A_fp32, A_fp64, A_fp16, b, x0=x_initial,
        lambda_min=lambda_min, lambda_max=lambda_max,
        atol=atol,
        switch_interval=switch_interval,
        alpha_threshold=alpha_threshold,
        alpha_ratio_threshold=alpha_ratio_threshold,
        norm_r_low_threshold=norm_r_low_threshold,
    )

    end_event.record()
    torch.cuda.synchronize()
    solve_time = start_event.elapsed_time(end_event)
    print(f"Runtime of Adaptive PCG: {solve_time:.2f} ms")
    print(f"Low-precision iterations : {iter_low}")
    print(f"High-precision iterations: {iter_high}")


    # ----------------------------------------------------------------
    # Export solutions
    # ----------------------------------------------------------------
    np.savetxt("ss_solution",        x_refined.cpu().numpy())


    # ----------------------------------------------------------------
    # Runtime summary
    # ----------------------------------------------------------------
    print("================================================================")
    print(f"Setup Time   : {setup_time:.2f} ms")
    print(f"Solve Time   : {solve_time:.2f} ms")
    print(f"Total Runtime: {setup_time + solve_time:.2f} ms")
    print("================================================================")
