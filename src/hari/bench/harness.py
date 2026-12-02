"""Correctness verification and MPS performance benchmarking harness."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from rich.table import Table


@dataclass
class VerificationResult:
    passed: bool
    max_abs_err: float
    mean_abs_err: float
    max_rel_err: float
    rtol: float
    atol: float


@dataclass
class BenchMetrics:
    name: str
    backend: str
    shape: str
    dtype: str
    median_ms: float
    mean_ms: float
    min_ms: float
    p95_ms: float
    tflops: float | None = None
    gb_per_s: float | None = None
    speedup_vs_ref: float | None = None
    max_abs_err: float | None = None
    verified: bool | None = None
    extra: dict[str, Any] | None = None


def verify_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    rtol: float = 1e-2,
    atol: float = 1e-2,
) -> VerificationResult:
    """Compare two tensors in float32 and return detailed error statistics."""
    a = actual.detach().to(device="cpu", dtype=torch.float32)
    b = expected.detach().to(device="cpu", dtype=torch.float32)
    diff = (a - b).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() > 0 else 0.0
    denom = b.abs().clamp_min(1e-8)
    max_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
    passed = bool(torch.allclose(a, b, rtol=rtol, atol=atol))
    return VerificationResult(
        passed=passed,
        max_abs_err=max_abs,
        mean_abs_err=mean_abs,
        max_rel_err=max_rel,
        rtol=rtol,
        atol=atol,
    )


def _sync_mps() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def measure_mps_ms(
    fn: Callable[[], Any],
    *,
    warmup: int = 10,
    iters: int = 50,
    repeats: int = 1,
) -> tuple[float, float, float, float]:
    """Benchmark an MPS callable using synchronized wall-clock timing.

    Returns ``(median_ms, mean_ms, min_ms, p95_ms)``.
    """
    for _ in range(warmup):
        fn()
    _sync_mps()

    samples_ms: list[float] = []
    for _ in range(iters):
        _sync_mps()
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn()
        _sync_mps()
        t1 = time.perf_counter()
        samples_ms.append((t1 - t0) * 1000.0 / repeats)

    samples_ms.sort()
    median_ms = statistics.median(samples_ms)
    mean_ms = statistics.fmean(samples_ms)
    min_ms = samples_ms[0]
    p95_idx = min(len(samples_ms) - 1, int(0.95 * (len(samples_ms) - 1)))
    p95_ms = samples_ms[p95_idx]
    return median_ms, mean_ms, min_ms, p95_ms


def benchmark_op(
    *,
    name: str,
    backend: str,
    shape: str,
    dtype: str,
    fn: Callable[[], Any],
    flops: float | None = None,
    bytes_moved: float | None = None,
    ref_ms: float | None = None,
    verification: VerificationResult | None = None,
    warmup: int = 10,
    iters: int = 50,
    repeats: int = 1,
    extra: dict[str, Any] | None = None,
) -> BenchMetrics:
    median_ms, mean_ms, min_ms, p95_ms = measure_mps_ms(
        fn, warmup=warmup, iters=iters, repeats=repeats
    )
    secs = median_ms / 1e3
    tflops = (flops / secs / 1e12) if (flops is not None and secs > 0) else None
    gb_per_s = (bytes_moved / secs / 1e9) if (bytes_moved is not None and secs > 0) else None
    speedup = (ref_ms / median_ms) if (ref_ms is not None and median_ms > 0) else None

    return BenchMetrics(
        name=name,
        backend=backend,
        shape=shape,
        dtype=dtype,
        median_ms=median_ms,
        mean_ms=mean_ms,
        min_ms=min_ms,
        p95_ms=p95_ms,
        tflops=tflops,
        gb_per_s=gb_per_s,
        speedup_vs_ref=speedup,
        max_abs_err=verification.max_abs_err if verification else None,
        verified=verification.passed if verification else None,
        extra=extra,
    )


def render_bench_table(results: Sequence[BenchMetrics], title: str = "Hari Apple Silicon Benchmark") -> Table:
    table = Table(title=title, show_lines=False)
    table.add_column("Kernel", style="bold cyan")
    table.add_column("Backend", style="magenta")
    table.add_column("Shape")
    table.add_column("DType")
    table.add_column("Median (ms)", justify="right")
    table.add_column("Min (ms)", justify="right")
    table.add_column("TFLOPS", justify="right")
    table.add_column("GB/s", justify="right")
    table.add_column("vs PyTorch", justify="right")
    table.add_column("Check", justify="center")

    for r in results:
        tflops_s = f"{r.tflops:.2f}" if r.tflops is not None else "-"
        bw_s = f"{r.gb_per_s:.1f}" if r.gb_per_s is not None else "-"
        if r.speedup_vs_ref is None:
            spd_s = "1.00x" if r.backend.startswith("pytorch-mps") else "-"
        else:
            color = "green" if r.speedup_vs_ref >= 1.0 else "yellow"
            spd_s = f"[{color}]{r.speedup_vs_ref:.2f}x[/{color}]"

        if r.verified is None:
            chk_s = "-"
        elif r.verified:
            chk_s = f"[green]PASS[/green] ({r.max_abs_err:.1e})"
        else:
            chk_s = f"[red]FAIL[/red] ({r.max_abs_err:.1e})"

        table.add_row(
            r.name,
            r.backend,
            r.shape,
            r.dtype,
            f"{r.median_ms:.4f}",
            f"{r.min_ms:.4f}",
            tflops_s,
            bw_s,
            spd_s,
            chk_s,
        )
    return table


def print_results(results: Sequence[BenchMetrics], title: str = "Hari Apple Silicon Benchmark") -> None:
    Console().print(render_bench_table(results, title=title))


def save_results_json(results: Sequence[BenchMetrics], path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata or {},
        "results": [asdict(r) for r in results],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
