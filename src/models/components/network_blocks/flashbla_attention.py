# Copyright (c) 2024 Songlin Yang
# Modified to use (B, L, H, D) layout instead of (B, H, L, D)
import functools
from typing import Optional

import torch
import triton
import triton.language as tl
from packaging import version


def contiguous(fn):
    @functools.wraps(fn)
    def wrapper(ctx, *args, **kwargs):
        return fn(ctx,
                  *(i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args),
                  **{k: (v if not isinstance(v, torch.Tensor) else v.contiguous()) for k, v in kwargs.items()})
    return wrapper


def require_version(version, hint):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(ctx, *args, **kwargs):
            from transformers.utils.versions import require_version
            require_version(version, hint)
            return fn(ctx,
                      *(i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args),
                      **{k: (v if not isinstance(v, torch.Tensor) else v.contiguous()) for k, v in kwargs.items()})
        return wrapper
    return decorator


def checkpoint(func):
    def wrapper(*args, **kwargs):
        return torch.utils.checkpoint.checkpoint(func, *args, **kwargs)
    return wrapper


if version.parse(torch.__version__) >= version.parse("2.4"):
    autocast_custom_fwd = functools.partial(torch.amp.custom_fwd, device_type="cuda")
    autocast_custom_bwd = functools.partial(torch.amp.custom_bwd, device_type="cuda")
else:
    autocast_custom_fwd = torch.cuda.amp.custom_fwd
    autocast_custom_bwd = torch.cuda.amp.custom_bwd


@triton.autotune(
    configs=[
        triton.Config({'BL': BL, 'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BL in [32, 64, 128]
        for BK in [64]
        for BV in [64]
        for num_warps in [2, 4, 8]
        for num_stages in [2]
    ],
    key=['L']
)
@triton.jit
def fused_fwd_kernel_s_km(
    K, V, S, KM,
    stride_qk_b, stride_qk_l, stride_qk_h, stride_qk_d,
    stride_vo_b, stride_vo_l, stride_vo_h, stride_vo_d,
    stride_s_bh, stride_s_dk, stride_s_dv,
    stride_km_bh,
    scale,
    H: tl.constexpr,
    L: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BL: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    """
    The fused kernel computes both S = K^T @ V and the mean of K (along the L dimension).
    """
    start_v, start_k, off_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)

    # Decompose off_bh into batch and head indices
    off_b = off_bh // H
    off_h = off_bh % H

    K_block_ptr = tl.make_block_ptr(
        base=K + off_b * stride_qk_b + off_h * stride_qk_h,
        shape=(DK, L),
        strides=(stride_qk_d, stride_qk_l),
        offsets=(start_k * BK, 0),
        block_shape=(BK, BL),
        order=(0, 1),
    )
    V_block_ptr = tl.make_block_ptr(
        base=V + off_b * stride_vo_b + off_h * stride_vo_h,
        shape=(L, DV),
        strides=(stride_vo_l, stride_vo_d),
        offsets=(0, start_v * BV),
        block_shape=(BL, BV),
        order=(1, 0),
    )

    s = tl.zeros([BK, BV], dtype=tl.float32)
    km = tl.zeros([BK], dtype=tl.float32)

    for _ in range(0, L, BL):
        k = tl.load(K_block_ptr, boundary_check=(0, 1))
        v = tl.load(V_block_ptr, boundary_check=(0, 1))

        v = (v * scale).to(v.dtype)
        s += tl.dot(k, v, allow_tf32=False)
        km += tl.sum(k, axis=1) / L

        K_block_ptr = tl.advance(K_block_ptr, (0, BL))
        V_block_ptr = tl.advance(V_block_ptr, (BL, 0))

    S_block_ptr = tl.make_block_ptr(
        base=S + off_bh * stride_s_bh,
        shape=(DK, DV),
        strides=(stride_s_dk, stride_s_dv),
        offsets=(start_k * BK, start_v * BV),
        block_shape=(BK, BV),
        order=(1, 0),
    )
    tl.store(S_block_ptr, s.to(S.dtype.element_ty), boundary_check=(0, 1))

    KM_block_ptr = KM + off_bh * stride_km_bh + start_k * BK + tl.arange(0, BK)
    tl.store(KM_block_ptr, km.to(KM.dtype.element_ty), mask=((start_k * BK + tl.arange(0, BK)) < DK))


@triton.autotune(
    configs=[
        triton.Config({'BL': BL, 'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BL in [32, 64, 128]
        for BK in [64]
        for BV in [64]
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=['L']
)
@triton.jit
def fused_fwd_kernel_o(
    Q, S, O, KM,
    stride_qk_b, stride_qk_l, stride_qk_h, stride_qk_d,
    stride_vo_b, stride_vo_l, stride_vo_h, stride_vo_d,
    stride_s_bh, stride_s_dk, stride_s_dv,
    stride_km_bh,
    eps,
    H: tl.constexpr,
    L: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BL: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    """
    The fused kernel computes O = Q @ S / Z
    """
    start_v, start_l, off_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)

    # Decompose off_bh into batch and head indices
    off_b = off_bh // H
    off_h = off_bh % H

    Q_block_ptr = tl.make_block_ptr(
        base=Q + off_b * stride_qk_b + off_h * stride_qk_h,
        shape=(L, DK),
        strides=(stride_qk_l, stride_qk_d),
        offsets=(start_l * BL, 0),
        block_shape=(BL, BK),
        order=(1, 0),
    )
    S_block_ptr = tl.make_block_ptr(
        base=S + off_bh * stride_s_bh,
        shape=(DK, DV),
        strides=(stride_s_dk, stride_s_dv),
        offsets=(0, start_v * BV),
        block_shape=(BK, BV),
        order=(1, 0),
    )
    KM_block_ptr = KM + off_bh * stride_km_bh + tl.arange(0, BK)

    o = tl.zeros([BL, BV], dtype=tl.float32)
    z = tl.zeros([BL], dtype=tl.float32)

    for offset_k in range(0, DK, BK):
        q = tl.load(Q_block_ptr, boundary_check=(0, 1))

        s = tl.load(S_block_ptr, boundary_check=(0, 1))
        km = tl.load(KM_block_ptr, mask=((offset_k + tl.arange(0, BK)) < DK))

        z += tl.sum(q * km[None, :], axis=1, keep_dims=False)
        o += tl.dot(q, s, allow_tf32=False)

        Q_block_ptr = tl.advance(Q_block_ptr, (0, BK))
        S_block_ptr = tl.advance(S_block_ptr, (BK, 0))
        KM_block_ptr = KM_block_ptr + tl.arange(0, BK)

    o = o / (z[:, None] + eps)

    O_block_ptr = tl.make_block_ptr(
        base=O + off_b * stride_vo_b + off_h * stride_vo_h,
        shape=(L, DV),
        strides=(stride_vo_l, stride_vo_d),
        offsets=(start_l * BL, start_v * BV),
        block_shape=(BL, BV),
        order=(1, 0),
    )
    tl.store(O_block_ptr, o.to(O.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def fused_bwd_kernel_ds_dq(
    O, Q, S, KM,
    dO, dQ, dS, dKZ,
    stride_qk_b, stride_qk_l, stride_qk_h, stride_qk_d,
    stride_vo_b, stride_vo_l, stride_vo_h, stride_vo_d,
    stride_ds_bh, stride_ds_k, stride_ds_v,
    stride_km_bh,
    stride_dkz_bh,
    eps,
    B: tl.constexpr,
    H: tl.constexpr,
    L: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BL: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    start_kv, start_l, off_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)

    NV = tl.cdiv(DV, BV)
    start_k = start_kv // (NV)
    start_v = start_kv % (NV)

    # Decompose off_bh into batch and head indices
    off_b = off_bh // H
    off_h = off_bh % H

    O_block_ptr = tl.make_block_ptr(
        base=O + off_b * stride_vo_b + off_h * stride_vo_h,
        shape=(L, DV),
        strides=(stride_vo_l, stride_vo_d),
        offsets=(start_l * BL, start_v * BV),
        block_shape=(BL, BV),
        order=(1, 0),
    )
    Q_block_ptr = tl.make_block_ptr(
        base=Q + off_b * stride_qk_b + off_h * stride_qk_h,
        shape=(L, DK),
        strides=(stride_qk_l, stride_qk_d),
        offsets=(start_l * BL, start_k * BK),
        block_shape=(BL, BK),
        order=(1, 0),
    )
    dO_block_ptr = tl.make_block_ptr(
        base=dO + off_b * stride_vo_b + off_h * stride_vo_h,
        shape=(L, DV),
        strides=(stride_vo_l, stride_vo_d),
        offsets=(start_l * BL, start_v * BV),
        block_shape=(BL, BV),
        order=(1, 0),
    )
    S_block_ptr = tl.make_block_ptr(
        base=S + off_bh * stride_ds_bh,
        shape=(DK, DV),
        strides=(stride_ds_k, stride_ds_v),
        offsets=(start_k * BK, start_v * BV),
        block_shape=(BK, BV),
        order=(1, 0),
    )
    KM_block_ptr = KM + off_bh * stride_km_bh + start_k * BK + tl.arange(0, BK)

    ds = tl.zeros([BK, BV], dtype=tl.float32)
    dq = tl.zeros([BL, BK], dtype=tl.float32)
    dz = tl.zeros([BL], dtype=tl.float32)
    dkz = tl.zeros([BK], dtype=tl.float32)

    q = tl.load(Q_block_ptr, boundary_check=(0, 1))
    o = tl.load(O_block_ptr, boundary_check=(0, 1))
    s = tl.load(S_block_ptr, boundary_check=(0, 1))
    do = tl.load(dO_block_ptr, boundary_check=(0, 1))
    km = tl.load(KM_block_ptr, mask=((start_k * BK + tl.arange(0, BK)) < DK))

    z = tl.sum(q * km[None, :], axis=1, keep_dims=True) + eps
    ds += tl.dot(tl.trans(q / z).to(do.dtype), do, allow_tf32=False)
    dz -= tl.sum(o * do / z, axis=1)
    dq += tl.dot(do, tl.trans(s), allow_tf32=False) / z + dz[:, None] * km[None, :]
    dkz += tl.sum(dz[:, None] * q, axis=0) / L

    dS_block_ptr = tl.make_block_ptr(
        base=dS + (off_bh + B * H * start_l) * stride_ds_bh,
        shape=(DK, DV),
        strides=(stride_ds_k, stride_ds_v),
        offsets=(start_k * BK, start_v * BV),
        block_shape=(BK, BV),
        order=(1, 0),
    )
    tl.store(dS_block_ptr, ds.to(dS.dtype.element_ty), boundary_check=(0, 1))

    dQ_block_ptr = tl.make_block_ptr(
        base=dQ + off_b * stride_qk_b + off_h * stride_qk_h,
        shape=(L, DK),
        strides=(stride_qk_l, stride_qk_d),
        offsets=(start_l * BL, start_k * BK),
        block_shape=(BL, BK),
        order=(1, 0),
    )
    tl.store(dQ_block_ptr, dq.to(dQ.dtype.element_ty), boundary_check=(0, 1))

    dKZ_block_ptr = dKZ + (off_bh + B * H * start_l) * stride_dkz_bh + start_k * BK + tl.arange(0, BK)
    tl.store(dKZ_block_ptr, dkz.to(dKZ.dtype.element_ty), mask=((start_k * BK + tl.arange(0, BK)) < DK))


@triton.jit
def fused_bwd_kernel_dk_dv(
    K, V,
    dK, dV, dS, dKZ,
    stride_qk_b, stride_qk_l, stride_qk_h, stride_qk_d,
    stride_vo_b, stride_vo_l, stride_vo_h, stride_vo_d,
    stride_s_bh, stride_s_dk, stride_s_dv,
    stride_dkz_bh,
    scale,
    H: tl.constexpr,
    L: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BL: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    start_kv, start_l, off_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)

    NV = tl.cdiv(DV, BV)
    start_k = start_kv // NV
    start_v = start_kv % NV

    # Decompose off_bh into batch and head indices
    off_b = off_bh // H
    off_h = off_bh % H

    K_block_ptr = tl.make_block_ptr(
        base=K + off_b * stride_qk_b + off_h * stride_qk_h,
        shape=(L, DK),
        strides=(stride_qk_l, stride_qk_d),
        offsets=(start_l * BL, start_k * BK),
        block_shape=(BL, BK),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        base=V + off_b * stride_vo_b + off_h * stride_vo_h,
        shape=(L, DV),
        strides=(stride_vo_l, stride_vo_d),
        offsets=(start_l * BL, start_v * BV),
        block_shape=(BL, BV),
        order=(1, 0),
    )
    dS_block_ptr = tl.make_block_ptr(
        base=dS + off_bh * stride_s_bh,
        shape=(DK, DV),
        strides=(stride_s_dk, stride_s_dv),
        offsets=(start_k * BK, start_v * BV),
        block_shape=(BK, BV),
        order=(1, 0),
    )
    dKZ_block_ptr = dKZ + off_bh * stride_dkz_bh + start_k * BK + tl.arange(0, BK)

    dk = tl.zeros([BL, BK], dtype=tl.float32)
    dv = tl.zeros([BL, BV], dtype=tl.float32)

    k = tl.load(K_block_ptr, boundary_check=(0, 1))
    v = tl.load(V_block_ptr, boundary_check=(0, 1))

    ds = tl.load(dS_block_ptr, boundary_check=(0, 1))
    dkz = tl.load(dKZ_block_ptr, mask=((start_k * BK + tl.arange(0, BK)) < DK))

    v = (v * scale).to(v.dtype)

    dk += tl.dot(v, tl.trans(ds), allow_tf32=False) + dkz[None, :]

    dv += tl.dot(k, ds, allow_tf32=False) * scale

    dK_block_ptr = tl.make_block_ptr(
        base=dK + off_b * stride_qk_b + off_h * stride_qk_h,
        shape=(L, DK),
        strides=(stride_qk_l, stride_qk_d),
        offsets=(start_l * BL, start_k * BK),
        block_shape=(BL, BK),
        order=(1, 0),
    )
    dV_block_ptr = tl.make_block_ptr(
        base=dV + off_b * stride_vo_b + off_h * stride_vo_h,
        shape=(L, DV),
        strides=(stride_vo_l, stride_vo_d),
        offsets=(start_l * BL, start_v * BV),
        block_shape=(BL, BV),
        order=(1, 0),
    )
    tl.store(dK_block_ptr, dk.to(dK.dtype.element_ty), boundary_check=(0, 1))
    tl.store(dV_block_ptr, dv.to(dV.dtype.element_ty), boundary_check=(0, 1))


class LinearAttnFunction(torch.autograd.Function):

    @staticmethod
    @contiguous
    def forward(ctx, q, k, v, scale, eps):
        B, L, H, K = q.shape
        V = v.shape[-1]

        grid = lambda meta: (
            triton.cdiv(V, meta['BV']),
            triton.cdiv(K, meta['BK']),
            B * H
        )
        s = torch.empty(B, H, K, V, device=k.device)
        km = torch.empty(B, H, K, device=k.device)
        fused_fwd_kernel_s_km[grid](
            k, v, s, km,
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            s.stride(1), s.stride(2), s.stride(3),
            km.stride(1),
            scale,
            H=H, L=L, DK=K, DV=V,
        )
        s = s.to(k.dtype)
        km = km.to(k.dtype)

        grid = lambda meta: (
            triton.cdiv(V, meta['BV']),
            triton.cdiv(L, meta['BL']),
            B * H
        )
        o = torch.empty_like(v)
        fused_fwd_kernel_o[grid](
            q, s, o, km,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            s.stride(1), s.stride(2), s.stride(3),
            km.stride(1),
            eps=eps,
            H=H, L=L, DK=K, DV=V,
        )
        """
        Since the sizes of S and k.mean are fixed,
        loading them is faster than recompute in most cases.
        """
        ctx.save_for_backward(q, k, v, o, s, km)
        ctx.scale = scale
        ctx.eps = eps
        return o

    @staticmethod
    @contiguous
    def backward(ctx, do):
        q, k, v, o, s, km = ctx.saved_tensors
        # Layout: (B, L, H, D)
        B, L, H, K = q.shape
        V = v.shape[-1]

        """
        Trade space for time.
        Load the entire hidden state at once to reduce MAC.
        This may not be applicable when the size of the hidden state is large,
        but let's proceed with this approach for now :-).
        """
        BL = 32
        NL = triton.cdiv(L, BL)

        BK, BV = K, V
        NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
        assert NK == NV == 1, "The fused kernel currently only supports NK = NV = 1"

        grid = (NK * NV, NL, B * H)

        dq = torch.empty_like(q)
        ds = torch.empty(NL, B, H, K, V, device=k.device)
        dkz = torch.empty(NL, B, H, K, device=k.device)
        fused_bwd_kernel_ds_dq[grid](
            o, q, s, km,
            do, dq, ds, dkz,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            ds.stride(2), ds.stride(3), ds.stride(4),
            km.stride(1),
            dkz.stride(2),
            eps=ctx.eps,
            B=B, H=H, L=L, DK=K, DV=V,
            BL=BL, BK=BK, BV=BV,
        )
        ds = ds.sum(0).to(k.dtype)
        dkz = dkz.sum(0)

        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        fused_bwd_kernel_dk_dv[grid](
            k, v,
            dk, dv, ds, dkz,
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            ds.stride(1), ds.stride(2), ds.stride(3),
            dkz.stride(1),
            scale=ctx.scale,
            H=H, L=L, DK=K, DV=V,
            BL=BL, BK=BK, BV=BV,
        )

        return dq, dk, dv, None, None, None


def linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: Optional[int] = None,
    eps: float = 1e-6
) -> torch.Tensor:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `(B, L, H, K)`
        k (torch.Tensor):
            keys of shape `(B, L, H, K)`
        v (torch.Tensor):
            values of shape `(B, L, H, V)`
        scale (Optional[int]):
            Scale factor for the attention scores.
            If not provided, it will default to `1 / L`. Default: `None`.
        eps (float):
            A small constant added to the denominator to prevent division by zero.

    Returns:
        torch.Tensor: Output of shape `(B, L, H, V)`
    """
    assert q.shape == k.shape, "q and k must have the same shape"
    assert q.shape[:-1] == v.shape[:-1], "q, k, v must have the same batch, length, and head dimensions"

    if scale is None:
        scale = k.shape[1] ** -1.0  # L is now at index 1
    o = LinearAttnFunction.apply(q, k, v, scale, eps)
    return o
