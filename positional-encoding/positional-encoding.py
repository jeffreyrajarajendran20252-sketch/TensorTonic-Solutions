import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    pe = np.zeros((seq_len, d_model), dtype=np.float64)
    pos = np.arange(seq_len, dtype=np.float64)[:, np.newaxis]
    two_i = np.arange(0, d_model, 2, dtype=np.float64)
    angles = pos / np.power(base, two_i / d_model)
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles[:, :d_model // 2])
    return pe
    