import math

def gaussian_kernel(size: int, sigma: float) -> list:
    center = size // 2
    kernel = []
    total = 0.0
    two_sigma_sq = 2.0 * (sigma ** 2)

    for i in range(size):
        row = []
        y = i - center
        for j in range(size):
            x = j - center
            val = math.exp(-(x ** 2 + y ** 2) / two_sigma_sq)
            row.append(val)
            total += val
        kernel.append(row)

    for i in range(size):
        for j in range(size):
            kernel[i][j] /= total

    return kernel
