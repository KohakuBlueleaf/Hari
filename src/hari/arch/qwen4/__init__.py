"""Qwen4-specific fused Metal 3/4 kernels: 4-branch GatedResidual, PLE N-gram Embedding, and QSA."""

from .gated_residual import (
    compile_gated_residual_down_inject_decode_kernel,
    compile_gated_residual_norm_kernel,
    compile_gated_residual_sigmoid_mix_kernel,
    compile_gated_residual_up_mix_decode_kernel,
    compile_gated_residual_write_kernel,
    compile_gated_residual_write_norm_kernel,
    gated_residual_norm,
    gated_residual_read,
    gated_residual_write,
    gated_residual_write_norm,
)
from .ple import (
    compile_ple_gate_fuse_kernel,
    compile_ple_ngram_hash_gather_kernel,
    ple_gate_fuse,
    ple_ngram_hash_gather,
    ple_ngram_hash_params,
)
from .qsa import (
    compile_qsa_compress_kv_kernel,
    compile_qsa_indexer_scores_kernel,
    compile_qsa_sparse_gqa_kernel,
    qsa_compress_kv,
    qsa_indexer_topk,
    qsa_sparse_attention,
)

__all__ = [
    # GatedResidual (4-branch hyper-connection)
    "gated_residual_norm",
    "gated_residual_read",
    "gated_residual_write",
    "gated_residual_write_norm",
    "compile_gated_residual_norm_kernel",
    "compile_gated_residual_down_inject_decode_kernel",
    "compile_gated_residual_sigmoid_mix_kernel",
    "compile_gated_residual_up_mix_decode_kernel",
    "compile_gated_residual_write_kernel",
    "compile_gated_residual_write_norm_kernel",
    # PLE (Per-Layer N-gram Embedding)
    "ple_ngram_hash_params",
    "ple_ngram_hash_gather",
    "ple_gate_fuse",
    "compile_ple_ngram_hash_gather_kernel",
    "compile_ple_gate_fuse_kernel",
    # QSA (Qwen Sparse Attention)
    "qsa_compress_kv",
    "qsa_indexer_topk",
    "qsa_sparse_attention",
    "compile_qsa_compress_kv_kernel",
    "compile_qsa_indexer_scores_kernel",
    "compile_qsa_sparse_gqa_kernel",
]
