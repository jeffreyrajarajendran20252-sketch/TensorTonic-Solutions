import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    r=len(A)
    c=len(A[0])
    re=[[A[i][j] for i in range(r)] for j in range(c)]
    return np.array(re)
    pass
