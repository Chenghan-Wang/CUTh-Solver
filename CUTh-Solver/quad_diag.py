# Main Developer: Chenghan Wang
# Contact: chenghanwang@link.cuhk.edu.hk
# Institution: The JC STEM Lab of Intelligent Design Automation (IDEA Lab), the Chinese University of Hong Kong (CUHK)
#
# This is a kernel for symmetric positive definite (SPD) band matrix discretized from 3D finite difference/volume method using uniform grid.
# The matrix is stored in Quad-Diag format with 4 diagonals. (1 main diagonal + 3 upper off-diagonals).
# The lower off-diagonals are not stored since the matrix is symmetric.
# The kernel performs sparse matrix-vector multiplication (SpMV) on GPU using PyTorch.
import torch
import numpy as np
from scipy.sparse import coo_matrix
from scipy.linalg import eigh_tridiagonal

NP_DATA_TYPE = np.float64

class QuadDiag_sparse_matrix:
    # Data structure for Quad-Diag sparse matrix
    # filename: path to the file containing the COO data of the matrix
    # cells_per_col: number of cells per column in the 3D grid
    # cells_per_row: number of cells per row in the 3D grid
    # cells_per_stack: number of cells per stack in the 3D grid
    # storage_dtype: torch dtype for storing the diagonals (torch.float16, torch.float32, or torch.float64)
    def __init__(self, filename, cells_per_col, cells_per_row, cells_per_stack, storage_dtype=torch.float32):
        self.filename = filename  # coo_data of the matrix
        self.matrix_size = cells_per_col * cells_per_row * cells_per_stack  # total number of rows/cols in the matrix
        self.storage_dtype = storage_dtype
        
        # Using python list to store for torch.compile compatibility
        self.grid_structure = [cells_per_col, cells_per_row, cells_per_stack]  # grid structure
        self.offsets = [0, 1, cells_per_col, cells_per_col * cells_per_row]  # 4 offsets for the diagonals

        # 4 diagonals using pytorch tensors (initialized with storage_dtype)
        self.main_diagonal = torch.zeros(self.matrix_size, dtype=self.storage_dtype) # the main diagonal. Size: The total cell numbers
        self.upper1_diagonal = torch.zeros(self.matrix_size - 1, dtype=self.storage_dtype) # the first upper diagonal. Size: The total cell numbers - 1
        self.upper2_diagonal = torch.zeros(self.matrix_size - cells_per_col, dtype=self.storage_dtype) # the second upper diagonal. Size: The total cell numbers - cells_per_col
        self.upper3_diagonal = torch.zeros(self.matrix_size - cells_per_col * cells_per_row, dtype=self.storage_dtype) # the third upper diagonal. Size: The total cell numbers - cells_per_col * cells_per_row

    # Read COO file once and extract diagonals as FP64 numpy arrays (class-level utility)
    @staticmethod
    def read_diagonals_from_file(filename, matrix_size, offsets):
        coo_data = np.loadtxt(filename, dtype=NP_DATA_TYPE)  # shape: (nnz, 3), 1-based indexing
        A = coo_matrix((coo_data[:, 2].astype(NP_DATA_TYPE), (coo_data[:, 0].astype(np.int32) - 1, coo_data[:, 1].astype(np.int32) - 1)), shape=(matrix_size, matrix_size))
        del coo_data
        diags = {}
        for offset in offsets:
            diags[offset] = A.diagonal(offset)
        return diags

    # Populate the 4 diagonals from pre-read diagonal data (avoids redundant file I/O)
    def diagonals_populating(self, diags):
        for offset in self.offsets:
            diag_values = diags[offset]
            if offset == 0:
                self.main_diagonal = torch.tensor(diag_values, dtype=self.storage_dtype)
            elif offset == 1:
                self.upper1_diagonal = torch.tensor(diag_values, dtype=self.storage_dtype)
            elif offset == self.grid_structure[0]:
                self.upper2_diagonal = torch.tensor(diag_values, dtype=self.storage_dtype)
            elif offset == self.grid_structure[0] * self.grid_structure[1]:
                self.upper3_diagonal = torch.tensor(diag_values, dtype=self.storage_dtype)
            else:
                raise ValueError("Unexpected offset value")
        
        # Sanity check for the lengths of the diagonals
        assert len(self.main_diagonal) == self.matrix_size
        assert len(self.upper1_diagonal) == self.matrix_size - 1
        assert len(self.upper2_diagonal) == self.matrix_size - self.grid_structure[0]
        assert len(self.upper3_diagonal) == self.matrix_size - self.grid_structure[0] * self.grid_structure[1]

    # Moving data to GPU
    def move_to_gpu(self):
        self.main_diagonal = self.main_diagonal.to('cuda')
        self.upper1_diagonal = self.upper1_diagonal.to('cuda')
        self.upper2_diagonal = self.upper2_diagonal.to('cuda')
        self.upper3_diagonal = self.upper3_diagonal.to('cuda')

    # Quad-Diag SpMV kernel on GPU:  y = A * x
    # Using y transferred from outside to avoid multiple allocations with no return.
    # Use in-place operations.
    @torch.compile
    def quad_diag_spmv_uniform(self, x, y):
        """
        Perform uniform-precision sparse matrix-vector multiplication (SpMV) using Quad-Diag format on GPU.
        
        What does "uniform-precision" mean?
        It means that the arithmetic preisions for all of the 4 diagonals are the same. For example:
        The arithmetic precision is contolled by the dtype of both diagonals and input x, whichever is more precise.

        Parameters:
        x (torch.Tensor): Input vector.
        y (torch.Tensor): Output vector, whose dtype controls the precision of the output.
        """

        # Check if x is on GPU
        if not x.is_cuda:
            raise ValueError("Input vector x must be on GPU")
        
        # Zero out y
        y.zero_()

        # In-place operations to avoid multiple allocations

        # Part 1: Main diagonal
        y.addcmul_(self.main_diagonal, x)

        # Part 2: Upper1 diagonal and its symmetric lower part
        y[:-1].addcmul_(self.upper1_diagonal, x[1:])
        y[1:].addcmul_(self.upper1_diagonal, x[:-1])

        # Part 3: Upper2 diagonal and its symmetric lower part
        offset2 = self.offsets[2]
        y[:-offset2].addcmul_(self.upper2_diagonal, x[offset2:])
        y[offset2:].addcmul_(self.upper2_diagonal, x[:-offset2])

        # Part 4: Upper3 diagonal and its symmetric lower part
        offset3 = self.offsets[3]
        y[:-offset3].addcmul_(self.upper3_diagonal, x[offset3:])
        y[offset3:].addcmul_(self.upper3_diagonal, x[:-offset3])

    # Quad-Diag SpMV kernel on GPU: y = A * x
    # Using y transferred from outside to avoid multiple allocations with no return.
    # Use in-place operations.
    @torch.compile
    def quad_diag_spmv_non_uniform(self, x, y):
        """
        Perform non-uniform-precision sparse matrix-vector multiplication (SpMV) using Quad-Diag format on GPU.
        
        What does "non-uniform-precision" mean?
        It means that the arithmetic precisions for the 4 diagonals are different.
        Because the values magnitudes of main_diagonal and upper3_diagonal are much larger than upper_1 and upper_2, 
        hence we can use low precision for upper_1 and upper_2, and high precision for main_diagonal and upper3_diagonal.

        Parameters:
        x (torch.Tensor): Input vector, whose dtype controls the arithmetic precision for main_diagonal and upper3_diagonal.
        y (torch.Tensor): Output vector, whose dtype controls the precision of the output.
        """

        if not x.is_cuda:
            raise ValueError("Input vector x must be on GPU")
        
        y.zero_()

        # Part 1: Main diagonal — high precision arithmetic
        y.addcmul_(self.main_diagonal, x)

        # Pre-cast x to low precision for Part 2 & Part 3
        if x.dtype == torch.float32:
            x_truncated = x.half()
        elif x.dtype == torch.float64:
            x_truncated = x.float()
        else:
            raise ValueError("Input vector x must be FP32 or FP64")

        # Part 2: Upper1 diagonal — FP16 memory, FP32 arithmetic
        y[:-1].addcmul_(self.upper1_diagonal, x_truncated[1:])
        y[1:].addcmul_(self.upper1_diagonal, x_truncated[:-1])

        # Part 3: Upper2 diagonal — FP16 memory, FP32 arithmetic
        offset2 = self.offsets[2]
        y[:-offset2].addcmul_(self.upper2_diagonal, x_truncated[offset2:])
        y[offset2:].addcmul_(self.upper2_diagonal, x_truncated[:-offset2])

        # Part 4: Upper3 diagonal — high precision arithmetic
        offset3 = self.offsets[3]
        y[:-offset3].addcmul_(self.upper3_diagonal, x[offset3:])
        y[offset3:].addcmul_(self.upper3_diagonal, x[:-offset3])

    # Lanczos algorithm to obtain the Hessenberg tridiagonal matrix
    def quad_diag_lanczos(self, num_iterations=50):
        """
        To obtain the Hessenberg tridiagonal matrix using Lanczos algorithm.

        Parameters:
        num_iterations (int): Number of iterations for the Lanczos method.

        Returns:
        alpha (torch.Tensor): Diagonal elements of the tridiagonal matrix.
        beta (torch.Tensor): Upper diagonal elements of the tridiagonal matrix.
        """
        # Step 1: Initialization
        n = self.matrix_size
        v_prev = torch.zeros(n, dtype=self.storage_dtype).to('cuda') # previous Lanczos vector
        v = torch.randn(n, dtype=self.storage_dtype).to('cuda') # current Lanczos vector
        v = v / torch.norm(v, p=2) # normalize v to unit norm
        
        # Step 2: Lanczos iterations
        alpha = torch.zeros(num_iterations, dtype=self.storage_dtype).to('cuda') # alpha array for diagonal elements
        beta = torch.zeros(num_iterations - 1, dtype=self.storage_dtype).to('cuda') # beta array for upper diagonal elements
        w = torch.zeros(n, dtype=self.storage_dtype).to('cuda') # temporary vector for SpMV
        
        for i in range(num_iterations):
            # Matrix-vector multiplication
            self.quad_diag_spmv_uniform(v, w)
            
            # Adjust w by subtracting the previous vector contribution
            if i > 0:
                w = w - beta[i - 1] * v_prev

            # Compute alpha
            alpha[i] = torch.dot(v, w)

            # Orthogonalization
            w = w - alpha[i] * v

            # Compute beta
            if i < num_iterations - 1:
                beta[i] = torch.norm(w, p=2)
                if beta[i] > 1e-12: #continue iteration (beta is not zero)
                    v_prev = v.clone()
                    v = w / beta[i]
                else: # stop iteration (beta is zero)
                    break
                
        return alpha, beta
        
    # Estimate the spectrum of the Hessenberg tridiagonal matrix
    def quad_diag_spectrum_bounds(self, alpha, beta):
        """
        To estimate the spectrum bounds of the Hessenberg tridiagonal matrix.

        Parameters:
        alpha (torch.Tensor): Diagonal elements of the tridiagonal matrix.
        beta (torch.Tensor): Upper diagonal elements of the tridiagonal matrix.

        Returns:
        lamdba_min (float): Minimum eigenvalue of the tridiagonal matrix.
        lamdba_max (float): Maximum eigenvalue of the tridiagonal matrix.
        """
        # Step 1: Transferring the two diagonal arrays back to CPU
        alpha_cpu = alpha.cpu().numpy()
        beta_cpu = beta.cpu().numpy()
        
        # Step 2: Construct the symmetric tridiagonal matrix T using Scipy
        eigenvalues = eigh_tridiagonal(alpha_cpu, beta_cpu, eigvals_only=True)
        lamdba_min = eigenvalues[0]
        lamdba_max = eigenvalues[-1]
        
        return lamdba_min, lamdba_max