"""Linear Attention / Recurrent State-Space operators (Gated DeltaNet) for Apple Silicon Metal."""

from .gdn_norm import compile_gdn_rms_norm_gated_kernel, gdn_rms_norm_gated
from .gdn_prefill import (
    BT,
    compile_gdn_chunk_advance_kernel,
    compile_gdn_chunk_gram_kernel,
    compile_gdn_chunk_solve_tril_kernel,
    compile_gdn_gates_kernel,
    compile_gdn_prefill_prep_kernel,
    gdn_chunk_prefill,
    gdn_chunk_table,
)
from .gdn_state import (
    SCALE_BYTES,
    compile_gdn_recurrent_step_kernel,
    gdn_recurrent_step,
    gdn_state_dequantize,
    gdn_state_quantize,
    gdn_state_shape,
)

__all__ = [
    "BT",
    "SCALE_BYTES",
    "gdn_state_shape",
    "gdn_state_quantize",
    "gdn_state_dequantize",
    "gdn_recurrent_step",
    "gdn_chunk_table",
    "gdn_chunk_prefill",
    "gdn_rms_norm_gated",
    "compile_gdn_recurrent_step_kernel",
    "compile_gdn_prefill_prep_kernel",
    "compile_gdn_gates_kernel",
    "compile_gdn_chunk_gram_kernel",
    "compile_gdn_chunk_solve_tril_kernel",
    "compile_gdn_chunk_advance_kernel",
    "compile_gdn_rms_norm_gated_kernel",
]
