# okc: problem=muse_bf16_proj
"""Starter: the projections in plain PyTorch, correct but slow.

Implement kernel_fn, and prepare to repack the weights (called once, untimed)."""

from typing import TypedDict

import torch


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


# Above this many tokens the router runs as two BF16 GEMMs on a hi/lo split of its FP32 weight,
# as SGLang's MuseSpark1xRouter.forward_split2 does above 8. Measured on the judge (238e03ebc97440fe):
# hi/lo is ~14 µs at m=1 and m=8; FP32 is 10.4 µs at m=1 (cuBLAS gemv) but 26.2 µs at m=8.
ROUTER_FP32_MAX_TOKENS = 1


def prepare(weights: Weights) -> dict:
    """Called once, untimed, before any case. Repack the weights as you like."""
    state = dict(weights)
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [K, N] so torch.mm(x, w) needs no transpose.
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    return state


def kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    """Return x @ W[:n].T, where W is weights[config["layer"]]: bfloat16, or float32 for the router."""
    x, layer = data["x"], data["config"]["layer"]
    if layer == "router" and x.shape[0] > ROUTER_FP32_MAX_TOKENS:
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    w = state[layer][: data["config"]["n"]]
    if w.dtype == torch.float32:
        return x.float() @ w.T
    return x @ w.T
