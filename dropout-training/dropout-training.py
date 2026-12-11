import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    x_arr = np.asarray(x, dtype=float)
    
    if p == 1.0:
        dropout_pattern = np.zeros_like(x_arr)
        return np.zeros_like(x_arr), dropout_pattern

    rand_vals = rng.random(x_arr.shape) if rng is not None else np.random.random(x_arr.shape)
    
    keep_mask = (rand_vals >= p).astype(float)
    dropout_pattern = keep_mask / (1.0 - p)
    output = x_arr * dropout_pattern
    
    return output, dropout_pattern