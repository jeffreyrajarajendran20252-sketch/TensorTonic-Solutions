import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    pts = np.asarray(points, dtype=float)
    
    is_single = (pts.ndim == 1)
    if is_single:
        pts = pts.reshape(1, 3)
        
    ones = np.ones((pts.shape[0], 1), dtype=float)
    pts_h = np.hstack([pts, ones])
    
    transformed = (pts_h @ T.T)[:, :3]
    
    return transformed[0] if is_single else transformed