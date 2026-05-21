# CUTh Benchmarks

The benchmark files are too large to be hosted on GitHub. They have been uploaded to Zenodo and can be downloaded from the link below:

> 📦 **Download:** [https://doi.org/10.5281/zenodo.20267740](https://doi.org/10.5281/zenodo.20267740)

---

## Overview

The benchmark are **symmetric positive definite (SPD) band matrices with 7 diagonals** arising from large-scale steady-state and transient thermal simulation of 3D ICs discretized by the **standard 7-point finite difference/volume stencil**.

Each subfolder contains:
- `coefficient_matrix` — coefficient matrix $A$ in plain-text COO format (1-based)
- `capacity_matrix` — thermal capacity matrix $C$ in plain-text COO format (1-based, diagonal entries only)
- `rhs_vector` — right-hand side vector $b$ (one value per line)

> These files are intended for development and test use. For large-scale production runs, we recommend passing data directly in memory rather than reading from disk.

The **NNZ** values below refer to the total number of entries in the full symmetric COO file (both upper and lower triangular).

---

## Matrix Sizes

| Name | Matrix Size (n × n) | NNZ (full symmetric) | `cells_per_col` | `cells_per_row` | `cells_per_stack` |
|---|---|---|---|---|---|
| CUTh_1 (≈ 5.06M)  | 5,057,500 × 5,057,500   | 33,933,700  | 850  | 850  | 7 |
| CUTh_2 (≈ 8.4M)   | 8,393,175 × 8,393,175   | 56,323,515  | 1095 | 1095 | 7 |
| CUTh_3 (≈ 14M)    | 13,995,772 × 13,995,772 | 93,932,020  | 1414 | 1414 | 7 |
| CUTh_4 (≈ 18M)    | 17,964,828 × 17,964,828 | 120,576,132 | 1602 | 1602 | 7 |
| CUTh_5 (≈ 24M)    | 24,000,000 × 24,000,000 | 159,952,000 | 2000 | 2000 | 6 |
| CUTh_6 (≈ 28M)    | 28,000,000 × 28,000,000 | 187,944,000 | 2000 | 2000 | 7 |
| CUTh_7 (≈ 35M)    | 34,997,872 × 34,997,872 | 234,923,104 | 2236 | 2236 | 7 |