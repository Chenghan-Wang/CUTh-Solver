# Main Developer: Chenghan Wang
# Contact: chenghanwang@link.cuhk.edu.hk
# Institution: The JC STEM Lab of Intelligent Design Automation (IDEA Lab), the Chinese University of Hong Kong (CUHK)

import torch
import numpy as np
from quad_diag import QuadDiag_sparse_matrix

# np datatype
NP_DATA_TYPE = np.float64 # FP64 for reading data from file

def read_rhs_vector(file_path):
    """
    Reads the right-hand side vector from a file.

    Parameters:
    file_path (str): Path to the file containing the RHS vector data.

    Returns:
    torch.Tensor: A PyTorch tensor containing the RHS vector.
    """
    # Load data from file using NumPy data type
    data = np.loadtxt(file_path, dtype=NP_DATA_TYPE)

    # Convert to PyTorch tensor (FP64 to avoid precision loss)
    rhs_vector = torch.tensor(data, dtype=torch.float64)

    return rhs_vector


def chebyshev_preconditioner(A, r, theta, delta):
    """
    Applies Chebyshev polynomial preconditioner to the residual vector r and returns the preconditioned vector z.
    z ≈ p(A) * r, where p is a Chebyshev polynomial designed to approximate A^{-1}
    
    Mixed-precision strategy:
    - SpMV: FP16 storage, FP32 arithmetic (decoupled)
    - Vectors: FP32 storage & arithmetic

    Parameters:
    A (QuadDiag_sparse_matrix): The Quad-Diag sparse matrix.
    r (torch.Tensor): The residual vector.
    theta (float): Center of the spectral interval.
    delta (float): Half the width of the spectral interval.
    degree (int): Degree of the Chebyshev polynomial.

    Returns:
    torch.Tensor: Preconditioned vector z.
    """
    
    degree = 30  # Degree of the Chebyshev polynomial
    
    sigma = theta / delta
    rho_old = 1.0 / sigma
    d = (1.0 / theta) * r
    r_che = r.clone()

    # Initialize z and Ad
    z = torch.zeros_like(r)
    Ad = torch.zeros_like(r)

    for i in range(degree):
        # One SAXPY operation
        z = z + d
        
        # One SpMV operation (mixed-precision: main/upper3 FP32 decoupled, upper1/upper2 pure FP16)
        A.quad_diag_spmv_non_uniform(d, Ad)
        
        # Update the residual (one SAXPY operation)
        r_che = r_che - Ad

        # Update rho: rho_new = 1 / (2 * sigma - rho_old)
        rho_new = 1.0 / (2.0 * sigma - rho_old)
        
        # Update d: d = (2 * rho_new * r_che) / delta + (rho_new * rho_old) * d (two SAXPY operations)
        d = (2.0 * rho_new * r_che) / delta + ( rho_new * rho_old) * d

        # Update rho_old for the next iteration
        rho_old = rho_new

    return z

def conjugate_gradient_gpu(A_spmv, A_fp16, b, x0, lambda_min, lambda_max, atol=1e-8, max_iter=10000, verbose=True):
    """
    Solves the linear system Ax = b using CG preconditioned by Chebyshev polynomial on GPUs.

    Mixed-precision strategy:
    - Chebyshev preconditioner: A_fp16 matrix with quad_diag_spmv_non_uniform, FP32 vectors
    - CG SpMV (for computing Ap): A_spmv with quad_diag_spmv_uniform, FP64 vectors
    - CG vectors (x, r, p, z, Ap) storage & arithmetic: FP64

    Parameters:
    A_spmv (QuadDiag_sparse_matrix): Quad-Diag sparse matrix for CG SpMV (can be FP32 or FP64 storage).
    A_fp16 (QuadDiag_sparse_matrix): FP16 Quad-Diag sparse matrix for Chebyshev preconditioner.
    b (torch.Tensor): Right-hand side vector.
    x0 (torch.Tensor): Initial guess for the solution.
    lambda_min (float): Estimated minimum eigenvalue of A.
    lambda_max (float): Estimated maximum eigenvalue of A.
    atol (float): Absolute tolerance for convergence.
    max_iter (int): Maximum number of iterations.
    verbose (bool): If True, print per-iteration residual info.

    Returns:
    tuple: (x, num_iterations)  —  solution vector and number of CG iterations performed.
    """
    # Parameters for Chebyshev preconditioner
    theta = (lambda_max + lambda_min) / 2.0
    delta = (lambda_max - lambda_min) / 2.0
    
    # Initial guess (FP64)
    x = x0.double()

    # FP64 buffers for CG SpMV
    spmv_in_64 = torch.zeros(b.size(0), dtype=torch.float64, device=b.device)
    spmv_out_64 = torch.zeros(b.size(0), dtype=torch.float64, device=b.device)

    # Ap = A * x (SpMV with FP64 vectors)
    spmv_in_64.copy_(x)
    A_spmv.quad_diag_spmv_uniform(spmv_in_64, spmv_out_64)
    
    # Initial residual r = b - Ap (FP64)
    r = b.double() - spmv_out_64

    # Apply Chebyshev preconditioner (A_fp16 matrix, FP32 vectors internally, output promoted to FP64)
    z = chebyshev_preconditioner(A_fp16, r.float(), theta, delta).double()
    
    # Initial search direction (FP64)
    p = z.clone()
    
    # rz = rTz (FP64)
    inner_product_rz_old = torch.dot(r, z)
    
    for i in range(max_iter):
        # Ap = A * p (SpMV with FP64 vectors)
        spmv_in_64.copy_(p)
        A_spmv.quad_diag_spmv_uniform(spmv_in_64, spmv_out_64)
        Ap = spmv_out_64.clone()
        
        # Compute step size: alpha = (r^T * z) / (p^T * Ap) (FP64)
        alpha = inner_product_rz_old / torch.dot(p, Ap)

        # Update the solution: x = x + alpha * p (FP64)
        x = x + alpha * p
        
        # Update residual: r = r - alpha * Ap (FP64)
        r = r - alpha * Ap
        
        # Compute residual norm (FP64)
        norm_r = torch.norm(r)

        if verbose:
            print(f"  Iteration = {i}; Residual Norm = {norm_r:e}")

        # Check for convergence
        if norm_r < atol:
            return x, i + 1
        
        # Apply Chebyshev preconditioning (A_fp16 matrix, FP32 vectors internally, output promoted to FP64)
        z = chebyshev_preconditioner(A_fp16, r.float(), theta, delta).double()
        
        # Compute new inner product (FP64)
        inner_product_rz_new = torch.dot(r, z)

        # Update search direction (FP64)
        beta = inner_product_rz_new / inner_product_rz_old
        p = z + beta * p

        # Update inner product of r for the next iteration
        inner_product_rz_old = inner_product_rz_new

    return x, max_iter


def adaptive_conjugate_gradient_gpu(
    A_low, A_high, A_fp16, b, x0,
    lambda_min, lambda_max,
    atol=1e-8,
    switch_interval=50,
    alpha_threshold=0.5,
    alpha_ratio_threshold=0.9,
    norm_r_low_threshold=1e-3,
    max_iter=10000,
    verbose=True
):
    """
    Adaptive mixed-precision PCG solver with automatic precision switching.

    Runs CG with low-precision SpMV (A_low) by default. Every `switch_interval`
    iterations, the true residual r_true = b - A_high * x is computed in FP64.
    The accuracy ratio alpha_n = ||r_true - r_low||_2 / ||r_true||_2 is monitored.
    Switching to high-precision SpMV (A_high) occurs when ANY of the following holds:
      1. alpha_n > alpha_threshold                          (absolute accuracy degraded)
      2. ||r_true(k)||_2 / ||r_true(k-1)||_2 > alpha_ratio_threshold
         (true residual barely shrinks between diagnostics — low-precision CG has stagnated)
         [condition 2 is only checked from the 2nd diagnostic onward]
      3. ||r_low||_2 <= norm_r_low_threshold                (low-precision residual small enough
         that rounding errors may dominate; switch for final accurate convergence)

    After switching, CG is hot-restarted from the current x using r_true as the
    corrected initial residual, and continues until ||r||_2 < atol.

    Parameters:
    A_low  (QuadDiag_sparse_matrix): Low-precision Quad-Diag matrix (e.g. FP32) for stage-1 SpMV.
    A_high (QuadDiag_sparse_matrix): High-precision Quad-Diag matrix (FP64) for diagnostics & stage-2 SpMV.
    A_fp16 (QuadDiag_sparse_matrix): FP16 Quad-Diag matrix for Chebyshev preconditioner.
    b      (torch.Tensor): RHS vector (FP64, on GPU).
    x0     (torch.Tensor): Initial guess.
    lambda_min (float): Estimated minimum eigenvalue of A.
    lambda_max (float): Estimated maximum eigenvalue of A.
    atol   (float): Absolute tolerance for final convergence (||r||_2 < atol).
    switch_interval (int): Number of CG iterations between consecutive precision diagnostics.
    alpha_threshold (float): Switch if alpha_n exceeds this value (default 0.5).
    alpha_ratio_threshold (float): Switch if ||r_true(k)||/||r_true(k-1)|| exceeds this value (default 0.9).
    norm_r_low_threshold (float): Switch if ||r_low||_2 falls at or below this value (default 1e-3).
    max_iter (int): Maximum total CG iterations (low + high phases combined).
    verbose (bool): Print per-iteration residual and diagnostic info.

    Returns:
    tuple: (x, iter_low, iter_high)
           x         -- solution vector (FP64)
           iter_low  -- number of low-precision CG iterations performed
           iter_high -- number of high-precision CG iterations performed
    """
    # Chebyshev preconditioner parameters
    theta = (lambda_max + lambda_min) / 2.0
    delta = (lambda_max - lambda_min) / 2.0

    # Shared FP64 SpMV buffers
    spmv_in_64  = torch.zeros(b.size(0), dtype=torch.float64, device=b.device)
    spmv_out_64 = torch.zeros(b.size(0), dtype=torch.float64, device=b.device)

    # Initial guess (FP64)
    x = x0.double()

    # Initial residual using low-precision SpMV
    spmv_in_64.copy_(x)
    A_low.quad_diag_spmv_uniform(spmv_in_64, spmv_out_64)
    r = b.double() - spmv_out_64

    # Initial preconditioner application
    z      = chebyshev_preconditioner(A_fp16, r.float(), theta, delta).double()
    p      = z.clone()
    rz_old = torch.dot(r, z)

    # State tracking
    A_spmv           = A_low   # Active SpMV matrix (A_low initially, switches to A_high)
    switched         = False
    iter_low         = 0       # Iteration index at the moment of switching
    norm_r_true_prev = None    # ||r_true|| from the previous diagnostic check

    for i in range(max_iter):

        # ----------------------------------------------------------------
        # Precision diagnostic (low-precision phase only, every N iterations)
        # ----------------------------------------------------------------
        if not switched and (i > 0) and (i % switch_interval == 0):

            # Compute true residual: r_true = b - A_high * x  (FP64)
            spmv_in_64.copy_(x)
            A_high.quad_diag_spmv_uniform(spmv_in_64, spmv_out_64)
            r_true = b.double() - spmv_out_64.clone()

            norm_r_true = torch.norm(r_true).item()
            alpha_n     = (torch.norm(r_true - r) / norm_r_true).item()

            # Evaluate switching conditions
            do_switch = False
            reason    = ""
            if alpha_n > alpha_threshold:
                do_switch = True
                reason    = f"alpha={alpha_n:.4f} > threshold={alpha_threshold}"
            elif norm_r_true_prev is not None and (norm_r_true / norm_r_true_prev) > alpha_ratio_threshold:
                do_switch = True
                reason    = f"r_true_ratio={norm_r_true / norm_r_true_prev:.4f} > threshold={alpha_ratio_threshold}"

            if verbose:
                ratio_str = f", r_true_ratio={norm_r_true / norm_r_true_prev:.4f}" if norm_r_true_prev is not None else ""
                print(f"  [Diagnostic @ iter {i}] alpha={alpha_n:.4e}, ||r_true||={norm_r_true:.4e}{ratio_str}  switch={do_switch}")

            norm_r_true_prev = norm_r_true

            if do_switch:
                print(f"  >>> Switching to high-precision CG at iteration {i} ({reason})")
                switched = True
                iter_low = i
                A_spmv   = A_high

                # Hot-restart: replace accumulated low-precision residual with exact r_true
                r      = r_true
                z      = chebyshev_preconditioner(A_fp16, r.float(), theta, delta).double()
                p      = z.clone()
                rz_old = torch.dot(r, z)
                continue   # Skip the CG step this iteration; begin fresh high-precision step next

        # ----------------------------------------------------------------
        # Standard PCG step
        # ----------------------------------------------------------------
        spmv_in_64.copy_(p)
        A_spmv.quad_diag_spmv_uniform(spmv_in_64, spmv_out_64)
        Ap = spmv_out_64.clone()

        alpha_step = rz_old / torch.dot(p, Ap)
        x = x + alpha_step * p
        r = r - alpha_step * Ap

        norm_r = torch.norm(r)

        if verbose:
            phase = "HIGH" if switched else "LOW "
            print(f"  [{phase}] Iteration = {i}; Residual Norm = {norm_r:e}")

        # Convergence check
        if norm_r < atol:
            if switched:
                iter_high = i - iter_low   # steps executed after hot-restart
            else:
                iter_low  = i + 1
                iter_high = 0
            return x, iter_low, iter_high

        # Low-precision residual norm threshold switch (condition 3)
        if not switched and norm_r <= norm_r_low_threshold:
            # Compute exact FP64 residual for hot-restart
            spmv_in_64.copy_(x)
            A_high.quad_diag_spmv_uniform(spmv_in_64, spmv_out_64)
            r_true = b.double() - spmv_out_64.clone()
            reason = f"||r_low||={norm_r:.4e} <= threshold={norm_r_low_threshold}"
            print(f"  >>> Switching to high-precision CG at iteration {i} ({reason})")
            switched = True
            iter_low = i + 1
            A_spmv   = A_high
            r      = r_true
            z      = chebyshev_preconditioner(A_fp16, r.float(), theta, delta).double()
            p      = z.clone()
            rz_old = torch.dot(r, z)
            continue   # Skip preconditioner update; begin high-precision step next iteration

        # Preconditioner + search direction update
        z      = chebyshev_preconditioner(A_fp16, r.float(), theta, delta).double()
        rz_new = torch.dot(r, z)
        beta   = rz_new / rz_old
        p      = z + beta * p
        rz_old = rz_new

    # Max iterations reached without convergence
    if not switched:
        iter_low  = max_iter
        iter_high = 0
    else:
        iter_high = max_iter - iter_low
    return x, iter_low, iter_high
