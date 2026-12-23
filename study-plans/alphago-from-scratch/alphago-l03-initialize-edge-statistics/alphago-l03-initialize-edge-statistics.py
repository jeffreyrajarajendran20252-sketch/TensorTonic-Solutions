import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict:
    logits = np.asarray(policy_logits, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)
    n = logits.shape[0]

    N = np.zeros(n, dtype=np.int64)
    W = np.zeros(n, dtype=np.float64)
    Q = np.zeros(n, dtype=np.float64)
    P = np.zeros(n, dtype=np.float64)

    if np.any(mask):
        legal_logits = logits[mask]
        m = np.max(legal_logits)
        exp_logits = np.exp(legal_logits - m)
        P[mask] = exp_logits / np.sum(exp_logits)

    return {"N": N, "W": W, "Q": Q, "P": P}