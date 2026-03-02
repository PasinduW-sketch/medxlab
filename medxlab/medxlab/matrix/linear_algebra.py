"""
Linear algebra operations with robust error handling.
"""

import numpy as np
from scipy import linalg
import warnings


def solve_linear_system(A, b):
    """
    Solve a linear system Ax = b.
    
    Parameters:
    -----------
    A : array_like
        Coefficient matrix (n x n)
    b : array_like
        Right-hand side vector or matrix (n,) or (n, m)
        
    Returns:
    --------
    ndarray
        Solution vector or matrix
        
    Raises:
    -------
    ValueError
        If matrix is singular or dimensions don't match
    """
    A = np.asarray(A)
    b = np.asarray(b)
    
    if A.size == 0:
        raise ValueError("Coefficient matrix A is empty")
    
    if b.size == 0:
        raise ValueError("Right-hand side b is empty")
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    b = np.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got {A.ndim}D")
    
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square, got shape {A.shape}")
    
    if b.ndim == 1:
        if b.shape[0] != A.shape[0]:
            raise ValueError(f"Dimension mismatch: A is {A.shape}, b is {b.shape}")
    else:
        if b.shape[0] != A.shape[0]:
            raise ValueError(f"Dimension mismatch: A is {A.shape}, b is {b.shape}")
    
    # Check condition number
    cond = np.linalg.cond(A)
    if cond > 1e12:
        warnings.warn(f"Matrix is ill-conditioned (cond={cond:.2e}). Results may be inaccurate.", RuntimeWarning)
    
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError as e:
        raise ValueError(f"Failed to solve linear system: {e}")


def matrix_inverse(A):
    """
    Compute the inverse of a matrix.
    
    Parameters:
    -----------
    A : array_like
        Square matrix to invert
        
    Returns:
    --------
    ndarray
        Inverse of A
        
    Raises:
    -------
    ValueError
        If matrix is singular or not square
    """
    A = np.asarray(A)
    
    if A.size == 0:
        raise ValueError("Matrix is empty")
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"Matrix must be 2-D, got {A.ndim}D")
    
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix must be square, got shape {A.shape}")
    
    # Check if singular
    det = np.linalg.det(A)
    if abs(det) < 1e-12:
        raise ValueError("Matrix is singular (determinant is zero)")
    
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError as e:
        raise ValueError(f"Failed to invert matrix: {e}")


def eigen_decomposition(A):
    """
    Compute eigenvalues and eigenvectors of a matrix.
    
    Parameters:
    -----------
    A : array_like
        Square matrix
        
    Returns:
    --------
    eigenvalues : ndarray
        Eigenvalues
    eigenvectors : ndarray
        Eigenvectors as columns
        
    Raises:
    -------
    ValueError
        If matrix is not square
    """
    A = np.asarray(A)
    
    if A.size == 0:
        raise ValueError("Matrix is empty")
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"Matrix must be 2-D, got {A.ndim}D")
    
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix must be square, got shape {A.shape}")
    
    try:
        eigenvalues, eigenvectors = np.linalg.eig(A)
        return eigenvalues, eigenvectors
    except np.linalg.LinAlgError as e:
        raise ValueError(f"Failed to compute eigen decomposition: {e}")


def svd_decomposition(A, full_matrices=False):
    """
    Compute Singular Value Decomposition.
    
    Parameters:
    -----------
    A : array_like
        Input matrix (m x n)
    full_matrices : bool, optional
        If True, return full U and Vh matrices. Default is False
        
    Returns:
    --------
    U : ndarray
        Left singular vectors
    s : ndarray
        Singular values
    Vh : ndarray
        Right singular vectors (transposed)
    """
    A = np.asarray(A)
    
    if A.size == 0:
        raise ValueError("Matrix is empty")
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"Matrix must be 2-D, got {A.ndim}D")
    
    try:
        U, s, Vh = np.linalg.svd(A, full_matrices=full_matrices)
        return U, s, Vh
    except np.linalg.LinAlgError as e:
        raise ValueError(f"Failed to compute SVD: {e}")


def matrix_power(A, n):
    """
    Raise a matrix to a power.
    
    Parameters:
    -----------
    A : array_like
        Square matrix
    n : int
        Power to raise the matrix to
        
    Returns:
    --------
    ndarray
        A raised to power n
    """
    A = np.asarray(A)
    
    if A.size == 0:
        raise ValueError("Matrix is empty")
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"Matrix must be 2-D, got {A.ndim}D")
    
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix must be square, got shape {A.shape}")
    
    if not isinstance(n, int):
        raise TypeError(f"Power must be an integer, got {type(n)}")
    
    try:
        return np.linalg.matrix_power(A, n)
    except np.linalg.LinAlgError as e:
        raise ValueError(f"Failed to compute matrix power: {e}")


def condition_number(A, p=2):
    """
    Compute the condition number of a matrix.
    
    Parameters:
    -----------
    A : array_like
        Input matrix
    p : {None, 1, -1, 2, -2, inf, -inf, 'fro'}, optional
        Order of the norm. Default is 2
        
    Returns:
    --------
    float
        Condition number
    """
    A = np.asarray(A)
    
    if A.size == 0:
        raise ValueError("Matrix is empty")
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"Matrix must be 2-D, got {A.ndim}D")
    
    return np.linalg.cond(A, p)


def determinant(A):
    """
    Compute the determinant of a matrix.
    
    Parameters:
    -----------
    A : array_like
        Square matrix
        
    Returns:
    --------
    float
        Determinant of A
    """
    A = np.asarray(A)
    
    if A.size == 0:
        raise ValueError("Matrix is empty")
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"Matrix must be 2-D, got {A.ndim}D")
    
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix must be square, got shape {A.shape}")
    
    return np.linalg.det(A)


def rank(A, tol=None):
    """
    Compute the rank of a matrix.
    
    Parameters:
    -----------
    A : array_like
        Input matrix
    tol : float, optional
        Threshold below which SVD values are considered zero.
        If None, uses SVD machine precision.
        
    Returns:
    --------
    int
        Rank of the matrix
    """
    A = np.asarray(A)
    
    if A.size == 0:
        return 0
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"Matrix must be 2-D, got {A.ndim}D")
    
    return np.linalg.matrix_rank(A, tol=tol)


def null_space(A, rcond=None):
    """
    Compute the null space of a matrix.
    
    Parameters:
    -----------
    A : array_like
        Input matrix (m x n)
    rcond : float, optional
        Relative condition number for determining rank
        
    Returns:
    --------
    ndarray
        Orthonormal basis for the null space
    """
    A = np.asarray(A)
    
    if A.size == 0:
        raise ValueError("Matrix is empty")
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"Matrix must be 2-D, got {A.ndim}D")
    
    return linalg.null_space(A, rcond=rcond)


def least_squares(A, b, rcond=None):
    """
    Solve a least-squares problem min ||Ax - b||^2.
    
    Parameters:
    -----------
    A : array_like
        Design matrix (m x n)
    b : array_like
        Target vector (m,)
    rcond : float, optional
        Cutoff for small singular values
        
    Returns:
    --------
    x : ndarray
        Least-squares solution
    residuals : ndarray
        Sum of residuals
    rank : int
        Rank of A
    s : ndarray
        Singular values of A
    """
    A = np.asarray(A)
    b = np.asarray(b)
    
    if A.size == 0:
        raise ValueError("Matrix A is empty")
    
    if b.size == 0:
        raise ValueError("Vector b is empty")
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    b = np.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got {A.ndim}D")
    
    if b.ndim != 1:
        raise ValueError(f"b must be 1-D, got {b.ndim}D")
    
    if b.shape[0] != A.shape[0]:
        raise ValueError(f"Dimension mismatch: A is {A.shape}, b is {b.shape}")
    
    return np.linalg.lstsq(A, b, rcond=rcond)


def cholesky_decomposition(A):
    """
    Compute the Cholesky decomposition of a positive definite matrix.
    
    Parameters:
    -----------
    A : array_like
        Positive definite matrix
        
    Returns:
    --------
    L : ndarray
        Lower triangular matrix such that A = L @ L.T
    """
    A = np.asarray(A)
    
    if A.size == 0:
        raise ValueError("Matrix is empty")
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"Matrix must be 2-D, got {A.ndim}D")
    
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix must be square, got shape {A.shape}")
    
    # Check if symmetric
    if not np.allclose(A, A.T):
        raise ValueError("Matrix must be symmetric for Cholesky decomposition")
    
    try:
        return np.linalg.cholesky(A)
    except np.linalg.LinAlgError as e:
        raise ValueError(f"Matrix is not positive definite: {e}")


def qr_decomposition(A):
    """
    Compute the QR decomposition of a matrix.
    
    Parameters:
    -----------
    A : array_like
        Input matrix (m x n)
        
    Returns:
    --------
    Q : ndarray
        Orthogonal matrix
    R : ndarray
        Upper triangular matrix
    """
    A = np.asarray(A)
    
    if A.size == 0:
        raise ValueError("Matrix is empty")
    
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    
    if A.ndim != 2:
        raise ValueError(f"Matrix must be 2-D, got {A.ndim}D")
    
    return np.linalg.qr(A)
