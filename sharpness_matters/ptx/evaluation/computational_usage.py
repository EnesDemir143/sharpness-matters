"""Inference cost benchmark (locked protocol: median of block medians + IQR).

Latency is measured at batch 1 (p50 and p90); throughput at batch 16 as total
images / total measured time. Warm-up runs for at least 10 iterations **and** at
least 1 s; measurement runs in blocks of 50 iterations, at least 5 blocks, stopping
once IQR/median <= 0.10 across the block medians or a block spends its 60 s budget.
Peak memory records both ``max_memory_allocated`` and ``max_memory_reserved`` after
``reset_peak_memory_stats``; CPU runs record ``None``. Every row records the batch
size and the evaluation precision.
"""


import os
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import click
import pandas as pd
import torch
from ptflops import get_model_complexity_info

from sharpness_matters.config.load_config import cfg
from sharpness_matters.ptx.models.cnn import CNNBinaryClassifier
from sharpness_matters.ptx.utils.logging_utils import initialize_logger

logger = initialize_logger(level="info")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = cfg.ptx.model.checkpoint_dir

BLOCK_ITERATIONS = 50
MIN_BLOCKS = 5
MAX_BLOCK_SECONDS = 60.0
MAX_IQR_RATIO = 0.10
WARMUP_ITERATIONS = 10
WARMUP_SECONDS = 1.0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("quantile of an empty sequence")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * float(q)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _median(values: Sequence[float]) -> float:
    return _quantile(values, 0.5)


def _warm_up(run_once, device: torch.device, warmup_iterations: int, warmup_seconds: float) -> None:
    start = time.perf_counter()
    iterations = 0
    while True:
        _sync(device)
        run_once()
        _sync(device)
        iterations += 1
        if iterations >= warmup_iterations and (time.perf_counter() - start) >= warmup_seconds:
            break


def _measure_blocks(
    run_once,
    device: torch.device,
    block_iterations: int = BLOCK_ITERATIONS,
    min_blocks: int = MIN_BLOCKS,
    max_block_seconds: float = MAX_BLOCK_SECONDS,
    max_iqr_ratio: float = MAX_IQR_RATIO,
) -> Dict[str, Any]:
    iteration_times: List[float] = []
    block_medians: List[float] = []
    block_seconds: List[float] = []
    while True:
        start = time.perf_counter()
        times: List[float] = []
        for _ in range(block_iterations):
            _sync(device)
            begin = time.perf_counter()
            run_once()
            _sync(device)
            times.append(time.perf_counter() - begin)
        elapsed = time.perf_counter() - start
        iteration_times.extend(times)
        block_medians.append(_median(times))
        block_seconds.append(elapsed)
        blocks = len(block_medians)
        median = _median(block_medians)
        iqr = _quantile(block_medians, 0.75) - _quantile(block_medians, 0.25)
        stable = median > 0.0 and (iqr / median) <= max_iqr_ratio
        if blocks >= min_blocks and (stable or elapsed >= max_block_seconds):
            break
    return {
        "iteration_times": iteration_times,
        "block_medians": block_medians,
        "block_seconds": block_seconds,
        "blocks": len(block_medians),
        "iterations": len(iteration_times),
        "measured_seconds": float(sum(iteration_times)),
    }


def measure_peak_memory(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Peak allocated and reserved memory (MB) for one forward; ``None`` on CPU."""
    record: Dict[str, Any] = {
        "peak_memory_allocated_mb": None,
        "peak_memory_reserved_mb": None,
    }
    if device.type != "cuda":
        return record
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        _ = model(dummy_input)
    _sync(device)
    record["peak_memory_allocated_mb"] = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
    )
    record["peak_memory_reserved_mb"] = (
        torch.cuda.max_memory_reserved(device) / (1024**2)
    )
    return record


def measure_inference_time(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    device: torch.device,
    precision: str = "32",
    warmup_iterations: int = WARMUP_ITERATIONS,
    warmup_seconds: float = WARMUP_SECONDS,
    block_iterations: int = BLOCK_ITERATIONS,
    min_blocks: int = MIN_BLOCKS,
) -> Dict[str, Any]:
    """Batch-1 latency: p50, p90 and the median/IQR of the block medians (ms)."""
    model.eval()
    with torch.no_grad():

        def run_once() -> None:
            _ = model(dummy_input)

        _warm_up(run_once, device, warmup_iterations, warmup_seconds)
        measured = _measure_blocks(
            run_once, device, block_iterations=block_iterations, min_blocks=min_blocks
        )
    times = measured["iteration_times"]
    medians = measured["block_medians"]
    return {
        "latency_p50_ms": _quantile(times, 0.50) * 1000.0,
        "latency_p90_ms": _quantile(times, 0.90) * 1000.0,
        "latency_block_median_ms": _median(medians) * 1000.0,
        "latency_block_iqr_ms": (
            _quantile(medians, 0.75) - _quantile(medians, 0.25)
        )
        * 1000.0,
        "latency_blocks": measured["blocks"],
        "batch_size": int(dummy_input.shape[0]),
        "precision": precision,
    }


def measure_throughput(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    device: torch.device,
    precision: str = "32",
    warmup_iterations: int = WARMUP_ITERATIONS,
    warmup_seconds: float = WARMUP_SECONDS,
    block_iterations: int = BLOCK_ITERATIONS,
    min_blocks: int = MIN_BLOCKS,
) -> Dict[str, Any]:
    """Images per second at the given batch: total images / total measured time."""
    model.eval()
    with torch.no_grad():

        def run_once() -> None:
            _ = model(dummy_input)

        _warm_up(run_once, device, warmup_iterations, warmup_seconds)
        measured = _measure_blocks(
            run_once, device, block_iterations=block_iterations, min_blocks=min_blocks
        )
    images = int(dummy_input.shape[0]) * int(measured["iterations"])
    seconds = max(float(measured["measured_seconds"]), 1e-12)
    return {
        "throughput_images_per_s": images / seconds,
        "throughput_blocks": measured["blocks"],
        "batch_size": int(dummy_input.shape[0]),
        "precision": precision,
    }


def calculate_flops(model: torch.nn.Module, input_size: tuple) -> tuple:
    """ptflops MACs and parameter count (``pytorch`` backend, no per-layer print)."""
    macs, params = get_model_complexity_info(
        model,
        input_size,
        as_strings=True,
        print_per_layer_stat=False,
        backend="pytorch",
    )
    return macs, params


@click.command()
@click.option(
    "--model_name",
    type=str,
    required=True,
    help="Choose a model type between densenet and resnet",
)
def main(model_name: str):
    """
    Benchmark one model across the configured image sizes.

    Args:
        model_name (str): Model architecture (densenet or resnet)
    """
    IMG_SIZES = [64, 128, 224, 512, 768, 1024]
    MODEL_NAME = model_name
    precision = "32"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_list = []
    for img_size in IMG_SIZES:
        logger.info(f"-----------Img Size: {img_size}-----------")
        CKPT_PATH = f"{CHECKPOINT_DIR}/{MODEL_NAME}/{MODEL_NAME}_{img_size}_logs/lightning_logs/version_0/checkpoints/"
        if not os.path.isdir(CKPT_PATH):
            logger.error(f"Checkpoint directory not found: {CKPT_PATH}")
            continue
        entries = sorted(os.listdir(CKPT_PATH))
        if not entries:
            logger.error(f"Checkpoint not found in: {CKPT_PATH}")
            continue
        CKPT_PATH = os.path.join(CKPT_PATH, entries[0])
        logger.info(f"Loading model from checkpoint: {CKPT_PATH}")
        model = CNNBinaryClassifier.load_from_checkpoint(CKPT_PATH)
        model.to(device)
        input_size = (1, img_size, img_size)
        latency_input = torch.zeros(1, *input_size, device=device)
        throughput_input = torch.zeros(16, *input_size, device=device)

        memory = measure_peak_memory(model, throughput_input, device)
        logger.debug(f"Peak memory allocated: {memory['peak_memory_allocated_mb']} MB")
        if device.type != "cuda":
            logger.debug("Peak memory measurement requires a CUDA-enabled GPU.")

        latency = measure_inference_time(
            model, latency_input, device, precision=precision
        )
        logger.debug(
            f"Latency p50: {latency['latency_p50_ms']:.2f} ms, "
            f"p90: {latency['latency_p90_ms']:.2f} ms, "
            f"block median: {latency['latency_block_median_ms']:.2f} ms "
            f"(IQR {latency['latency_block_iqr_ms']:.2f} ms)"
        )
        throughput = measure_throughput(
            model, throughput_input, device, precision=precision
        )
        logger.debug(
            f"Throughput: {throughput['throughput_images_per_s']:.2f} images/s "
            f"at batch {throughput['batch_size']}"
        )
        # Note: ptflops expects input_size as (channels, height, width)
        macs, params = calculate_flops(model, input_size)
        results_list.append(
            {
                "img_size": img_size,
                "Precision": precision,
                "Latency Batch": latency["batch_size"],
                "Throughput Batch": throughput["batch_size"],
                "Peak Memory Allocated (MB)": memory["peak_memory_allocated_mb"],
                "Peak Memory Reserved (MB)": memory["peak_memory_reserved_mb"],
                "Latency p50 (ms)": latency["latency_p50_ms"],
                "Latency p90 (ms)": latency["latency_p90_ms"],
                "Latency Block Median (ms)": latency["latency_block_median_ms"],
                "Latency Block IQR (ms)": latency["latency_block_iqr_ms"],
                "Throughput (images/s)": throughput["throughput_images_per_s"],
                "FLOPs (MACs)": macs,
                "Parameters": params,
            }
        )
        logger.debug(f"FLOPs (MACs): {macs}")
        logger.debug(f"Number of Parameters: {params}")

    results_df = pd.DataFrame(results_list)
    output_dir = Path(f"{PROJECT_ROOT}/output")
    output_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_dir / f"{MODEL_NAME}_performance_benchmarks.csv")


if __name__ == "__main__":
    main()
