import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    arr = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(arr, size=(n_bootstrap, len(arr)), replace=True)
    means = samples.mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "bootstrap_mean": float(means.mean()),
        "lower": float(lower),
        "upper": float(upper),
    }
