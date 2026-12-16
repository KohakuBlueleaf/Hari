"""Neighborhood Attention (NA2D / NA3D) & Partitioned Window Attention for Apple Silicon.

Provides:
- ``na3d`` / ``na2d``: Zero-recompile Metal 3 fused 3D/2D neighborhood attention (M1–M5).
  Each warp computes one spatial query token in FP32 registers (4 adjacent ``w`` queries per
  threadgroup sharing overlapping neighborhoods in L1/SLC) with zero intermediate ``unfold``
  memory allocation — exact NATTEN boundary clamping, arbitrary kernel size, dilation, and
  per-axis causality.
- ``window_attention``: Non-overlapping 2D/3D window (and shifted-window) attention backed
  by Hari's ``flash_attention`` with automatic spatial padding/unpadding.
"""

from functools import lru_cache
import math

import torch
import torch.nn.functional as F

from hari.runtime import MetalDynamicKernel, cached_float32_meta, cached_int32_meta
from .common import _DTYPE_MAP, _LOG2E, _M_INIT
from .dispatch import flash_attention


def _normalize_3tuple(val: int | tuple[int, int, int], name: str) -> tuple[int, int, int]:
    if isinstance(val, int):
        return (val, val, val)
    if isinstance(val, (tuple, list)) and len(val) == 3:
        return (int(val[0]), int(val[1]), int(val[2]))
    raise ValueError(f"{name} must be an int or 3-tuple, got {val!r}")


def _normalize_2tuple(val: int | tuple[int, int], name: str) -> tuple[int, int]:
    if isinstance(val, int):
        return (val, val)
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return (int(val[0]), int(val[1]))
    raise ValueError(f"{name} must be an int or 2-tuple, got {val!r}")


def _normalize_bool_3tuple(val: bool | tuple[bool, bool, bool]) -> tuple[int, int, int]:
    if isinstance(val, bool):
        v = 1 if val else 0
        return (v, v, v)
    if isinstance(val, (tuple, list)) and len(val) == 3:
        return (1 if val[0] else 0, 1 if val[1] else 0, 1 if val[2] else 0)
    raise ValueError(f"is_causal must be bool or 3-tuple of bools, got {val!r}")


# =============================================================================
# 1. Zero-Recompile Metal 3 Fused 3D Neighborhood Attention Kernel (M1-M5)
# =============================================================================


@lru_cache(maxsize=32)
def compile_na3d_kernel(
    d_pad: int,
    *,
    dtype: str = "bfloat16",
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 fused NA3D kernel (4 warps = 4 adjacent W queries/TG).

    Input/output layout: ``(B, T, H, W, Heads, D_pad)`` contiguous (NATTEN layout!).
    Supports arbitrary ``(B, T, H, W, Heads)``, ``(kt, kh, kw)``, ``(dt, dh, dw)``,
    and per-axis causality ``(ct, ch, cw)`` via runtime ``meta[18]``.

    meta (18 int32):
      ``[B, T, H, W, Hq, Hkv, kt, kh, kw, dt, dh, dw, ct, ch, cw, gx, 0, 0]``
    Grid: ``(min(total_w_tiles, 32768), ceildiv(total_w_tiles, 32768), 1)``, block ``(128, 1, 1)``.
    """
    if d_pad <= 0 or d_pad % 32 != 0:
        raise ValueError(f"d_pad must be a positive multiple of 32, got {d_pad}")

    mtype = "half" if dtype == "float16" else "bfloat"
    epl = d_pad // 32
    k_name = f"hari_na3d_{dtype}_d{d_pad}"

    def _vec_load(ptr: str, dst: str, scale_mul: str = "") -> str:
        lines = []
        if epl % 4 == 0:
            v4 = f"{mtype}4"
            for blk in range(epl // 4):
                vn = f"_{ptr}_v{blk}"
                lines.append(f"        {v4} {vn} = reinterpret_cast<const device {v4}*>({ptr})[{blk}];")
                for j, comp in enumerate(("x", "y", "z", "w")):
                    lines.append(f"        {dst}[{blk * 4 + j}] = float({vn}.{comp}){scale_mul};")
        elif epl % 2 == 0:
            v2 = f"{mtype}2"
            for blk in range(epl // 2):
                vn = f"_{ptr}_v{blk}"
                lines.append(f"        {v2} {vn} = reinterpret_cast<const device {v2}*>({ptr})[{blk}];")
                for j, comp in enumerate(("x", "y")):
                    lines.append(f"        {dst}[{blk * 2 + j}] = float({vn}.{comp}){scale_mul};")
        else:
            for j in range(epl):
                lines.append(f"        {dst}[{j}] = float({ptr}[{j}]){scale_mul};")
        return "\n".join(lines)

    q_load = _vec_load("qp", "q_reg", " * scale_log2e")
    k_load = _vec_load("kp", "k_reg")
    v_load = _vec_load("vp", "v_reg")

    msl = f"""#include <metal_stdlib>
using namespace metal;

static inline void __na_axis_bounds(
    int coord, int length, int ksize, int dil, int is_causal,
    thread int& start_c, thread int& count_c)
{{
    if (is_causal != 0) {{
        int steps_back = min(ksize - 1, coord / dil);
        start_c = coord - steps_back * dil;
        count_c = steps_back + 1;
    }} else {{
        int rem = coord % dil;
        int ni = coord / dil;
        int len_d = (length - rem + dil - 1) / dil;
        int eff_k = min(ksize, len_d);
        int n_start = ni - (ksize / 2);
        if (n_start < 0) n_start = 0;
        if (n_start + eff_k > len_d) n_start = len_d - eff_k;
        start_c = rem + n_start * dil;
        count_c = eff_k;
    }}
}}

kernel void {k_name}(
    const device {mtype}* Q [[buffer(0)]],
    const device {mtype}* K [[buffer(1)]],
    const device {mtype}* V [[buffer(2)]],
    device {mtype}* O [[buffer(3)]],
    const device int* meta [[buffer(4)]],
    const device float* scale_buf [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    constexpr int D = {d_pad};
    constexpr int EPL = {epl};

    const int B = meta[0];
    const int T = meta[1];
    const int H = meta[2];
    const int W = meta[3];
    const int Hq = meta[4];
    const int Hkv = meta[5];
    const int kt = meta[6], kh = meta[7], kw = meta[8];
    const int dt = meta[9], dh = meta[10], dw = meta[11];
    const int ct = meta[12], ch = meta[13], cw = meta[14];
    const int gx = meta[15];
    const int group_size = Hq / Hkv;
    const float scale_log2e = scale_buf[0];

    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;

    const int w_tiles = (W + 3) >> 2;
    const int tg_idx = (int)tgid.y * gx + (int)tgid.x;
    const int total_tgs = B * T * H * Hq * w_tiles;
    if (tg_idx >= total_tgs) return;

    // Decode (b, t, h, head_q, w_tile) so adjacent warps share (b, t, h, head_q) and hit L1/SLC!
    int tmp = tg_idx;
    const int wt = tmp % w_tiles; tmp /= w_tiles;
    const int head_q = tmp % Hq;  tmp /= Hq;
    const int y = tmp % H;        tmp /= H;
    const int z = tmp % T;        tmp /= T;
    const int b = tmp;

    const int x = wt * 4 + (int)warp_id;
    if (x >= W) return;

    const int head_kv = head_q / group_size;
    const size_t stride_w_q = (size_t)Hq * D;
    const size_t stride_h_q = (size_t)W * stride_w_q;
    const size_t stride_t_q = (size_t)H * stride_h_q;
    const size_t stride_b_q = (size_t)T * stride_t_q;

    const size_t stride_w_kv = (size_t)Hkv * D;
    const size_t stride_h_kv = (size_t)W * stride_w_kv;
    const size_t stride_t_kv = (size_t)H * stride_h_kv;
    const size_t stride_b_kv = (size_t)T * stride_t_kv;

    const size_t q_off = (size_t)b * stride_b_q + (size_t)z * stride_t_q + (size_t)y * stride_h_q
                       + (size_t)x * stride_w_q + (size_t)head_q * D;
    const device {mtype}* qp = Q + q_off + (int)lane * EPL;

    float q_reg[EPL];
    float o_reg[EPL];
{q_load}
    #pragma unroll
    for (int e = 0; e < EPL; ++e) o_reg[e] = 0.0f;

    int ts, tc, hs, hc, ws, wc;
    __na_axis_bounds(z, T, kt, dt, ct, ts, tc);
    __na_axis_bounds(y, H, kh, dh, ch, hs, hc);
    __na_axis_bounds(x, W, kw, dw, cw, ws, wc);

    const size_t kv_batch_head = (size_t)b * stride_b_kv + (size_t)head_kv * D + (int)lane * EPL;
    float m_run = {_M_INIT}f;
    float l_run = 0.0f;

    for (int it = 0; it < tc; ++it) {{
        const size_t t_off = kv_batch_head + (size_t)(ts + it * dt) * stride_t_kv;
        for (int ih = 0; ih < hc; ++ih) {{
            const size_t th_off = t_off + (size_t)(hs + ih * dh) * stride_h_kv;
            for (int iw = 0; iw < wc; ++iw) {{
                const size_t k_off = th_off + (size_t)(ws + iw * dw) * stride_w_kv;
                const device {mtype}* kp = K + k_off;
                const device {mtype}* vp = V + k_off;
                float k_reg[EPL];
                float v_reg[EPL];
{k_load}
{v_load}
                float dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < EPL; ++e) dot = fma(q_reg[e], k_reg[e], dot);
                float score = simd_sum(dot);
                float m_new = max(m_run, score);
                float alpha = exp2(m_run - m_new);
                float p = exp2(score - m_new);
                l_run = l_run * alpha + p;
                m_run = m_new;
                #pragma unroll
                for (int e = 0; e < EPL; ++e) o_reg[e] = fma(o_reg[e], alpha, p * v_reg[e]);
            }}
        }}
    }}

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    device {mtype}* op = O + q_off + (int)lane * EPL;
    #pragma unroll
    for (int e = 0; e < EPL; ++e) {{
        op[e] = {mtype}(o_reg[e] * inv_l);
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=32)
def compile_na3d_smem_kernel(
    d_pad: int,
    *,
    dtype: str = "bfloat16",
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 SMEM W-strip NA3D kernel (16 W-queries/TG, shared K/V strip).

    Cooperatively loads each ``(tk, hk)`` W-strip once into threadgroup SRAM and reuses every
    loaded K/V token across all 4 queries owned by each warp (valid when ``dw == 1``,
    ``kw <= 17``, and ``d_pad <= 128``).
    """
    if d_pad <= 0 or d_pad % 32 != 0 or d_pad > 128:
        raise ValueError(f"d_pad must be 32, 64, 96, or 128, got {d_pad}")

    mtype = "half" if dtype == "float16" else "bfloat"
    epl = d_pad // 32
    k_name = f"hari_na3d_smem_{dtype}_d{d_pad}"

    def _load_reg(src_ptr: str, dst: str, scale_mul: str = "") -> str:
        if epl == 4:
            v4 = f"{mtype}4"
            return (
                f"        {v4} _tmp = *reinterpret_cast<const {src_ptr} {v4}*>(ptr_ph);\n"
                f"        {dst}[0] = float(_tmp.x){scale_mul}; {dst}[1] = float(_tmp.y){scale_mul};\n"
                f"        {dst}[2] = float(_tmp.z){scale_mul}; {dst}[3] = float(_tmp.w){scale_mul};"
            )
        if epl == 2:
            v2 = f"{mtype}2"
            return (
                f"        {v2} _tmp = *reinterpret_cast<const {src_ptr} {v2}*>(ptr_ph);\n"
                f"        {dst}[0] = float(_tmp.x){scale_mul}; {dst}[1] = float(_tmp.y){scale_mul};"
            )
        return "\n".join(f"        {dst}[{j}] = float(ptr_ph[{j}]){scale_mul};" for j in range(epl))

    q_ld = _load_reg("device", "q_reg[qi]", " * scale_log2e").replace("ptr_ph", "qp")
    k_ld = _load_reg("threadgroup", "kv_r").replace("ptr_ph", "kp_s").replace("_tmp", "_ktmp")
    v_ld = _load_reg("threadgroup", "vv_r").replace("ptr_ph", "vp_s").replace("_tmp", "_vtmp")

    msl = f"""#include <metal_stdlib>
using namespace metal;

static inline void __na_smem_bounds(int coord, int length, int ksize, int dil, int is_causal, thread int& start_c, thread int& count_c) {{
    if (is_causal != 0) {{
        int sb = min(ksize - 1, coord / dil);
        start_c = coord - sb * dil;
        count_c = sb + 1;
    }} else {{
        int rem = coord % dil;
        int ni = coord / dil;
        int len_d = (length - rem + dil - 1) / dil;
        int eff_k = min(ksize, len_d);
        int ns = clamp(ni - (ksize / 2), 0, len_d - eff_k);
        start_c = rem + ns * dil;
        count_c = eff_k;
    }}
}}

kernel void {k_name}(
    const device {mtype}* Q [[buffer(0)]],
    const device {mtype}* K [[buffer(1)]],
    const device {mtype}* V [[buffer(2)]],
    device {mtype}* O [[buffer(3)]],
    const device int* meta [[buffer(4)]],
    const device float* scale_buf [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    constexpr int D = {d_pad};
    constexpr int EPL = {epl};
    constexpr int W_TILE = 16;
    constexpr int Q_PER_WARP = 4;
    constexpr int MAX_STRIP = 32;

    const int B = meta[0], T = meta[1], H = meta[2], W = meta[3], Hq = meta[4], Hkv = meta[5];
    const int kt = meta[6], kh = meta[7], kw = meta[8];
    const int dt = meta[9], dh = meta[10], ct = meta[12], ch = meta[13], cw = meta[14];
    const int gx = meta[15];
    const int group_size = Hq / Hkv;
    const float scale_log2e = scale_buf[0];

    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;

    const int w_tiles = (W + W_TILE - 1) / W_TILE;
    const int tg_idx = (int)tgid.y * gx + (int)tgid.x;
    if (tg_idx >= B * T * H * Hq * w_tiles) return;

    int tmp = tg_idx;
    const int wt = tmp % w_tiles; tmp /= w_tiles;
    const int head_q = tmp % Hq;  tmp /= Hq;
    const int y = tmp % H;        tmp /= H;
    const int z = tmp % T;        tmp /= T;
    const int b = tmp;

    const int head_kv = head_q / group_size;
    const int x0 = wt * W_TILE;
    const int x_end = min(W, x0 + W_TILE);

    const size_t stride_w_q = (size_t)Hq * D;
    const size_t stride_h_q = (size_t)W * stride_w_q;
    const size_t stride_t_q = (size_t)H * stride_h_q;
    const size_t stride_b_q = (size_t)T * stride_t_q;

    const size_t stride_w_kv = (size_t)Hkv * D;
    const size_t stride_h_kv = (size_t)W * stride_w_kv;
    const size_t stride_t_kv = (size_t)H * stride_h_kv;
    const size_t stride_b_kv = (size_t)T * stride_t_kv;

    float q_reg[Q_PER_WARP][EPL];
    float o_reg[Q_PER_WARP][EPL];
    float m_run[Q_PER_WARP];
    float l_run[Q_PER_WARP];
    int ws_q[Q_PER_WARP], we_q[Q_PER_WARP];

    const size_t q_row_base = (size_t)b * stride_b_q + (size_t)z * stride_t_q + (size_t)y * stride_h_q + (size_t)head_q * D;
    #pragma unroll
    for (int qi = 0; qi < Q_PER_WARP; ++qi) {{
        int x = x0 + (int)warp_id * Q_PER_WARP + qi;
        m_run[qi] = {_M_INIT}f;
        l_run[qi] = 0.0f;
        #pragma unroll
        for (int e = 0; e < EPL; ++e) o_reg[qi][e] = 0.0f;
        if (x < W) {{
            const device {mtype}* qp = Q + q_row_base + (size_t)x * stride_w_q + (int)lane * EPL;
{q_ld}
            int cnt;
            __na_smem_bounds(x, W, kw, 1, cw, ws_q[qi], cnt);
            we_q[qi] = ws_q[qi] + cnt;
        }} else {{
            ws_q[qi] = 0;
            we_q[qi] = 0;
        }}
    }}

    int s0, c0, s1, c1;
    __na_smem_bounds(x0, W, kw, 1, cw, s0, c0);
    __na_smem_bounds(x_end - 1, W, kw, 1, cw, s1, c1);
    const int strip_start = min(s0, s1);
    const int strip_end = max(s0 + c0, s1 + c1);
    const int strip_len = strip_end - strip_start;

    int ts, tc, hs, hc;
    __na_smem_bounds(z, T, kt, dt, ct, ts, tc);
    __na_smem_bounds(y, H, kh, dh, ch, hs, hc);

    threadgroup {mtype} K_smem[MAX_STRIP * D];
    threadgroup {mtype} V_smem[MAX_STRIP * D];

    const size_t kv_bh = (size_t)b * stride_b_kv + (size_t)head_kv * D;
    const int total_vecs = strip_len * 32;

    for (int it = 0; it < tc; ++it) {{
        const size_t t_off = kv_bh + (size_t)(ts + it * dt) * stride_t_kv;
        for (int ih = 0; ih < hc; ++ih) {{
            const size_t th_off = t_off + (size_t)(hs + ih * dh) * stride_h_kv;

            for (int idx = (int)tid; idx < total_vecs; idx += 128) {{
                int sw_i = idx >> 5;
                int lane_c = idx & 31;
                size_t src = th_off + (size_t)(strip_start + sw_i) * stride_w_kv + lane_c * EPL;
                size_t dst_i = (size_t)sw_i * D + lane_c * EPL;
                #pragma unroll
                for (int e = 0; e < EPL; ++e) {{
                    K_smem[dst_i + e] = K[src + e];
                    V_smem[dst_i + e] = V[src + e];
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int qi = 0; qi < Q_PER_WARP; ++qi) {{
                int rel0 = ws_q[qi] - strip_start;
                int cnt = we_q[qi] - ws_q[qi];
                for (int iw = 0; iw < cnt; ++iw) {{
                    int si = rel0 + iw;
                    const threadgroup {mtype}* kp_s = K_smem + si * D + (int)lane * EPL;
                    const threadgroup {mtype}* vp_s = V_smem + si * D + (int)lane * EPL;
                    float kv_r[EPL];
                    float vv_r[EPL];
{k_ld}
{v_ld}
                    float dot = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < EPL; ++e) dot = fma(q_reg[qi][e], kv_r[e], dot);
                    float score = simd_sum(dot);
                    float m_new = max(m_run[qi], score);
                    float alpha = exp2(m_run[qi] - m_new);
                    float p = exp2(score - m_new);
                    l_run[qi] = l_run[qi] * alpha + p;
                    m_run[qi] = m_new;
                    #pragma unroll
                    for (int e = 0; e < EPL; ++e) o_reg[qi][e] = fma(o_reg[qi][e], alpha, p * vv_r[e]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}

    #pragma unroll
    for (int qi = 0; qi < Q_PER_WARP; ++qi) {{
        int x = x0 + (int)warp_id * Q_PER_WARP + qi;
        if (x < W) {{
            float inv_l = (l_run[qi] > 0.0f) ? (1.0f / l_run[qi]) : 0.0f;
            device {mtype}* op = O + q_row_base + (size_t)x * stride_w_q + (int)lane * EPL;
            #pragma unroll
            for (int e = 0; e < EPL; ++e) op[e] = {mtype}(o_reg[qi][e] * inv_l);
        }}
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


def na3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: int | tuple[int, int, int],
    *,
    dilation: int | tuple[int, int, int] = 1,
    is_causal: bool | tuple[bool, bool, bool] = False,
    scale: float | None = None,
) -> torch.Tensor:
    """3D Neighborhood Attention (NATTEN layout ``(B, T, H, W, Heads, D)``) on Apple Silicon.

    Runs a zero-recompile fused Metal 3 kernel across M1–M5 with zero intermediate window
    materialization. Supports GQA (``H_q % H_kv == 0``), arbitrary kernel sizes, dilation,
    and per-axis causality.
    """
    if q.ndim != 6 or k.ndim != 6 or v.ndim != 6:
        raise ValueError("na3d expects 6D tensors (B, T, H, W, Heads, D)")
    if q.device.type != "mps" or k.device.type != "mps" or v.device.type != "mps":
        raise ValueError("q, k, v must be MPS tensors")
    if q.dtype not in _DTYPE_MAP or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"Matching float16/bfloat16 required, got q={q.dtype}, k={k.dtype}, v={v.dtype}")

    b, t, h, w, hq, d_orig = q.shape
    if k.shape[:4] != (b, t, h, w) or v.shape != k.shape or k.shape[-1] != d_orig:
        raise ValueError(f"Incompatible shapes for na3d: q={q.shape}, k={k.shape}, v={v.shape}")
    hkv = k.shape[4]
    if hq % hkv != 0:
        raise ValueError(f"H_q ({hq}) must be divisible by H_kv ({hkv})")

    kt, kh, kw = _normalize_3tuple(kernel_size, "kernel_size")
    dt, dh, dw = _normalize_3tuple(dilation, "dilation")
    ct, ch, cw = _normalize_bool_3tuple(is_causal)
    if min(kt, kh, kw, dt, dh, dw) <= 0:
        raise ValueError("kernel_size and dilation entries must be positive integers")

    if scale is None:
        scale = 1.0 / math.sqrt(d_orig)

    if b == 0 or t == 0 or h == 0 or w == 0 or hq == 0:
        return torch.empty_like(q)

    d_pad = ((d_orig + 31) // 32) * 32
    q_c = (F.pad(q, (0, d_pad - d_orig)) if d_pad != d_orig else q).contiguous()
    k_c = (F.pad(k, (0, d_pad - d_orig)) if d_pad != d_orig else k).contiguous()
    v_c = (F.pad(v, (0, d_pad - d_orig)) if d_pad != d_orig else v).contiguous()
    out_pad = torch.empty_like(q_c)

    use_smem = (dw == 1) and (kw <= 17) and (d_pad <= 128) and (w >= 4)
    w_tiles = (w + 15) // 16 if use_smem else (w + 3) // 4
    total_tgs = b * t * h * hq * w_tiles
    gx = min(total_tgs, 32768)
    gy = (total_tgs + gx - 1) // gx
    meta = cached_int32_meta(
        b, t, h, w, hq, hkv, kt, kh, kw, dt, dh, dw, ct, ch, cw, gx, 0, 0
    )
    sc_buf = cached_float32_meta(float(scale * _LOG2E), 0.0)
    kernel = (
        compile_na3d_smem_kernel(d_pad, dtype=_DTYPE_MAP[q.dtype])
        if use_smem
        else compile_na3d_kernel(d_pad, dtype=_DTYPE_MAP[q.dtype])
    )
    kernel.launch(q_c, k_c, v_c, out_pad, meta, sc_buf, grid=(gx, gy, 1))

    return out_pad if d_pad == d_orig else out_pad[..., :d_orig].contiguous()


def na2d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: int | tuple[int, int],
    *,
    dilation: int | tuple[int, int] = 1,
    is_causal: bool | tuple[bool, bool] = False,
    scale: float | None = None,
) -> torch.Tensor:
    """2D Neighborhood Attention (NATTEN layout ``(B, H, W, Heads, D)``) on Apple Silicon."""
    if q.ndim != 5 or k.ndim != 5 or v.ndim != 5:
        raise ValueError("na2d expects 5D tensors (B, H, W, Heads, D)")
    kh, kw = _normalize_2tuple(kernel_size, "kernel_size")
    dh, dw = _normalize_2tuple(dilation, "dilation")
    if isinstance(is_causal, bool):
        causal3 = (False, is_causal, is_causal)
    elif isinstance(is_causal, (tuple, list)) and len(is_causal) == 2:
        causal3 = (False, bool(is_causal[0]), bool(is_causal[1]))
    else:
        raise ValueError(f"is_causal must be bool or 2-tuple of bools, got {is_causal!r}")

    out3 = na3d(
        q.unsqueeze(1),
        k.unsqueeze(1),
        v.unsqueeze(1),
        kernel_size=(1, kh, kw),
        dilation=(1, dh, dw),
        is_causal=causal3,
        scale=scale,
    )
    return out3.squeeze(1)


# =============================================================================
# 2. Partitioned 2D / 3D Window Attention (with Optional Shifted Windows)
# =============================================================================


def window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int | tuple[int, ...],
    *,
    shift_size: int | tuple[int, ...] = 0,
    scale: float | None = None,
    metal4: bool | None = None,
) -> torch.Tensor:
    """Non-overlapping 2D or 3D Window Attention backed by Hari ``flash_attention``.

    Supports:
    - 2D layout ``(B, H, W, Heads, D)`` with ``window_size = (wh, ww)``
    - 3D layout ``(B, T, H, W, Heads, D)`` with ``window_size = (wt, wh, ww)``
    - Automatic zero-padding when spatial dimensions are not divisible by ``window_size``
    - Optional cyclic ``shift_size`` (Swin-style shifted-window attention with exact partition mask)
    """
    if q.ndim not in (5, 6) or k.shape[: q.ndim - 2] != q.shape[: q.ndim - 2] or v.shape != k.shape:
        raise ValueError(f"window_attention expects matching 5D or 6D tensors, got q={q.shape}, k={k.shape}")

    is_3d = q.ndim == 6
    if is_3d:
        b, t, h, w, hq, d = q.shape
        hkv = k.shape[4]
        wt, wh, ww = _normalize_3tuple(window_size, "window_size")  # type: ignore[arg-type]
        st, sh, sw = _normalize_3tuple(shift_size, "shift_size")  # type: ignore[arg-type]
    else:
        b, h, w, hq, d = q.shape
        hkv = k.shape[3]
        t = 1
        wt = 1
        wh, ww = _normalize_2tuple(window_size, "window_size")  # type: ignore[arg-type]
        st = 0
        sh, sw = _normalize_2tuple(shift_size, "shift_size")  # type: ignore[arg-type]
        q = q.unsqueeze(1)
        k = k.unsqueeze(1)
        v = v.unsqueeze(1)

    pt = (wt - t % wt) % wt
    ph = (wh - h % wh) % wh
    pw = (ww - w % ww) % ww
    tp, hp, wp = t + pt, h + ph, w + pw

    def _pad_spatial(x: torch.Tensor) -> torch.Tensor:
        if pt == 0 and ph == 0 and pw == 0:
            return x
        # x: [B, T, H, W, Heads, D] -> pad dims W, H, T
        return F.pad(x, (0, 0, 0, 0, 0, pw, 0, ph, 0, pt))

    qp, kp, vp = _pad_spatial(q), _pad_spatial(k), _pad_spatial(v)
    has_shift = (st != 0) or (sh != 0) or (sw != 0)
    if has_shift:
        shifts = (-st, -sh, -sw)
        qp = torch.roll(qp, shifts=shifts, dims=(1, 2, 3))
        kp = torch.roll(kp, shifts=shifts, dims=(1, 2, 3))
        vp = torch.roll(vp, shifts=shifts, dims=(1, 2, 3))

    nt, nh, nw = tp // wt, hp // wh, wp // ww
    win_tokens = wt * wh * ww
    n_win = nt * nh * nw

    def _to_windows(x: torch.Tensor, heads: int) -> torch.Tensor:
        return (
            x.reshape(b, nt, wt, nh, wh, nw, ww, heads, d)
            .permute(0, 1, 3, 5, 7, 2, 4, 6, 8)
            .reshape(b * n_win, heads, win_tokens, d)
            .contiguous()
        )

    qw = _to_windows(qp, hq)
    kw = _to_windows(kp, hkv)
    vw = _to_windows(vp, hkv)

    # Build mask when spatial padding or cyclic shift splits a window across disconnected regions
    need_mask = has_shift or (pt > 0) or (ph > 0) or (pw > 0)
    if not need_mask:
        ow = flash_attention(qw, kw, vw, scale=scale, metal4=metal4)
    else:
        # Label valid positions (and distinct cyclic-shift regions) so cross-region tokens are masked
        region = torch.zeros((1, tp, hp, wp), device=q.device, dtype=torch.int32)
        if has_shift:
            t_slices = (slice(0, tp - wt), slice(tp - wt, tp - st), slice(tp - st, tp)) if st > 0 else (slice(0, tp),)
            h_slices = (slice(0, hp - wh), slice(hp - wh, hp - sh), slice(hp - sh, hp)) if sh > 0 else (slice(0, hp),)
            w_slices = (slice(0, wp - ww), slice(wp - ww, wp - sw), slice(wp - sw, wp)) if sw > 0 else (slice(0, wp),)
            rid = 0
            for ts_ in t_slices:
                for hs_ in h_slices:
                    for ws_ in w_slices:
                        region[:, ts_, hs_, ws_] = rid
                        rid += 1
        # Mark out-of-bounds padded tokens with unique invalid region -1
        if pt > 0 or ph > 0 or pw > 0:
            valid = torch.ones((1, tp, hp, wp), device=q.device, dtype=torch.bool)
            if pt > 0:
                valid[:, t:, :, :] = False
            if ph > 0:
                valid[:, :, h:, :] = False
            if pw > 0:
                valid[:, :, :, w:] = False
            if has_shift:
                valid = torch.roll(valid, shifts=(-st, -sh, -sw), dims=(1, 2, 3))
            region = torch.where(valid, region, torch.full_like(region, -1))

        r_win = (
            region.reshape(1, nt, wt, nh, wh, nw, ww)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(n_win, win_tokens)
        )
        # Valid key: same region as query AND key is not padded (-1). (If query is padded, allow self to avoid NaN)
        same_reg = (r_win.unsqueeze(2) == r_win.unsqueeze(1)) & (r_win.unsqueeze(1) >= 0)
        diag = torch.eye(win_tokens, device=q.device, dtype=torch.bool).unsqueeze(0)
        q_invalid = (r_win < 0).unsqueeze(2)
        mask_win = torch.where(q_invalid, diag, same_reg)  # [n_win, win_tokens, win_tokens]
        mask_4d = mask_win.repeat(b, 1, 1).unsqueeze(1)    # [B*n_win, 1, win_tokens, win_tokens]
        ow = flash_attention(qw, kw, vw, scale=scale, attn_mask=mask_4d, metal4=metal4)

    out = (
        ow.reshape(b, nt, nh, nw, hq, wt, wh, ww, d)
        .permute(0, 1, 5, 2, 6, 3, 7, 4, 8)
        .reshape(b, tp, hp, wp, hq, d)
    )
    if has_shift:
        out = torch.roll(out, shifts=(st, sh, sw), dims=(1, 2, 3))
    out = out[:, :t, :h, :w, :, :].contiguous()
    return out if is_3d else out.squeeze(1)


__all__ = [
    "compile_na3d_kernel",
    "compile_na3d_smem_kernel",
    "na2d",
    "na3d",
    "window_attention",
]
