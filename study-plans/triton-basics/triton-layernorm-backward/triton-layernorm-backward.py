import torch
import triton
import triton.language as tl


@triton.jit
def layernorm_bwd_kernel(
    x_ptr, gamma_ptr, dy_ptr,
    dx_ptr, dgamma_ptr, dbeta_ptr,
    stride_x_row, stride_dy_row, stride_dx_row,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # Pointers for the current row
    x_row_ptr = x_ptr + row * stride_x_row
    dy_row_ptr = dy_ptr + row * stride_dy_row
    dx_row_ptr = dx_ptr + row * stride_dx_row

    # Load in float32 for numerical stability
    x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    gamma = tl.load(gamma_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # Row mean, population variance, and inverse std
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = tl.rsqrt(var + eps)

    # Normalized input and scaled gradient
    x_hat = diff * rstd
    g = dy * gamma

    # Row averages of g and (g * x_hat)
    a = tl.sum(g, axis=0) / N
    b = tl.sum(g * x_hat, axis=0) / N

    # Input gradient dx
    dx = rstd * (g - a - x_hat * b)
    tl.store(dx_row_ptr + cols, dx, mask=mask)

    # Atomic reductions for dgamma and dbeta
    tl.atomic_add(dgamma_ptr + cols, dy * x_hat, mask=mask)
    tl.atomic_add(dbeta_ptr + cols, dy, mask=mask)


def solve(
    x: torch.Tensor, gamma: torch.Tensor, dy: torch.Tensor,
    dx_out: torch.Tensor, dgamma_out: torch.Tensor, dbeta_out: torch.Tensor,
    eps: float,
) -> None:
    """
    Launch the LayerNorm backward kernel: one program per row, atomic reductions for dgamma and dbeta.
    """
    M, N = x.shape

    # Zero out accumulators before atomic_add
    dgamma_out.zero_()
    dbeta_out.zero_()

    BLOCK_SIZE = triton.next_power_of_2(N)

    layernorm_bwd_kernel[(M,)](
        x, gamma, dy,
        dx_out, dgamma_out, dbeta_out,
        x.stride(0), dy.stride(0), dx_out.stride(0),
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
