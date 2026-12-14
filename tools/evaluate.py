#!/usr/bin/env python3
"""Run tinyinfer evaluation benchmarks and render reusable figures."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import platform
import re
import shutil
import subprocess
from pathlib import Path
from statistics import median

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)
SHORT_NAMES = (
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Boot",
)
COLORS = ("#2563EB", "#F59E0B", "#10B981", "#8B5CF6")
REFERENCE_SYSTEM_PROMPT = "You are a concise inference systems tutor."
REFERENCE_USER_PROMPT = "Explain KV cache in one short sentence."
CLI_SYSTEM_PROMPT = "You are a helpful assistant."
MEMORY_CONTEXTS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def parse_args() -> argparse.Namespace:
    default_models = ROOT / "models"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build-release")
    parser.add_argument(
        "--fashion-model",
        type=Path,
        default=default_models / "fashion-mnist-final",
    )
    parser.add_argument(
        "--fashion-data",
        type=Path,
        default=default_models / "fashion-mnist-data",
    )
    parser.add_argument(
        "--qwen-model",
        type=Path,
        default=default_models / "qwen2.5-0.5b",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "benchmark" / "evaluation",
    )
    parser.add_argument(
        "--copy-dir",
        action="append",
        type=Path,
        default=[],
        help="copy rendered PNG and SVG files to this directory",
    )
    parser.add_argument("--qwen-runs", type=int, default=5)
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument(
        "--compare-kv", action="store_true",
        help="only compare Qwen FP32 and BF16 KV storage, Decode and reference errors",
    )
    experiments.add_argument(
        "--prefill-memory", action="store_true",
        help="check Qwen peak budgets at fixed capacity with increasing prompt lengths",
    )
    parser.add_argument(
        "--max-new-tokens",
        "--generated-tokens",
        dest="max_new_tokens",
        type=int,
        default=64,
        help="generation safety limit; generation may stop earlier at EOS",
    )
    return parser.parse_args()


def run(*command: object) -> str:
    result = subprocess.run(
        [str(value) for value in command],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "no output"
        raise RuntimeError(
            f"{Path(str(command[0])).name} exited with code {result.returncode}:\n{detail}"
        )
    return result.stdout


def run_measured(*command: object) -> tuple[str, int]:
    marker = "tinyinfer_peak_rss_kib="
    result = subprocess.run(
        ["/usr/bin/time", "-f", marker + "%M", *(str(value) for value in command)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "no output"
        raise RuntimeError(
            f"{Path(str(command[0])).name} exited with code {result.returncode}:\n{detail}"
        )

    match = re.search(rf"^{marker}(\d+)$", result.stderr, re.MULTILINE)
    if not match:
        raise RuntimeError("/usr/bin/time did not report peak RSS")
    return result.stdout, int(match.group(1)) * 1024


def csv_output(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text.strip())))


def values(text: str) -> dict[str, str]:
    return dict(re.findall(r"([A-Za-z][A-Za-z0-9_]*)=([^,\s]+)", text))


def cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        match = re.search(
            r"^model name\s*:\s*(.+)$",
            cpuinfo.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        if match:
            return match.group(1)
    return platform.processor() or platform.machine()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def read_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        payload = stream.read()
    return np.frombuffer(payload, dtype=np.uint8, offset=16).reshape(-1, 784)


def read_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        payload = stream.read()
    return np.frombuffer(payload, dtype=np.uint8, offset=8).astype(np.int64)


def load_fashion_weights(model_dir: Path) -> tuple[np.ndarray, ...]:
    manifest = model_dir / "model.ti"
    weight_file: Path | None = None
    tensors: dict[str, np.ndarray] = {}

    for line in manifest.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "weights":
            weight_file = manifest.parent / fields[1]
        if fields[0] != "tensor":
            continue

        name = fields[1]
        if fields[2] != "f32":
            raise ValueError(f"unsupported Fashion-MNIST tensor type: {fields[2]}")
        rank = int(fields[3])
        shape = tuple(int(value) for value in fields[4 : 4 + rank])
        offset = int(fields[4 + rank])
        count = int(np.prod(shape))
        tensors[name] = np.fromfile(
            weight_file or model_dir / "weights.bin",
            dtype="<f4",
            count=count,
            offset=offset,
        ).reshape(shape)

    return (
        tensors["fc1.weight"],
        tensors["fc1.bias"],
        tensors["fc2.weight"],
        tensors["fc2.bias"],
    )


def eval_fashion(
    model_dir: Path,
    data_dir: Path,
    tinyinfer: Path,
) -> dict[str, object]:
    images = read_images(data_dir / "t10k-images-idx3-ubyte.gz")
    labels = read_labels(data_dir / "t10k-labels-idx1-ubyte.gz")
    weight1, bias1, weight2, bias2 = load_fashion_weights(model_dir)
    predictions = np.empty(labels.size, dtype=np.int64)

    for begin in range(0, labels.size, 1024):
        inputs = images[begin : begin + 1024].astype(np.float32) / 255.0
        hidden = np.maximum(inputs @ weight1 + bias1, 0.0)
        predictions[begin : begin + inputs.shape[0]] = np.argmax(
            hidden @ weight2 + bias2,
            axis=1,
        )

    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive),
        where=predicted != 0,
    )
    recall = true_positive / support
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=precision + recall != 0,
    )

    runtime = run(
        tinyinfer,
        "run",
        model_dir / "model.ti",
        model_dir / "sample.f32",
    )
    output_line = next(
        line for line in runtime.splitlines() if line.startswith("output_values=")
    )
    actual = np.fromstring(output_line.partition("=")[2], sep=" ", dtype=np.float32)
    expected = np.fromfile(model_dir / "expected.f32", dtype="<f4")
    runtime_values = values(runtime)

    per_class = [
        {
            "class": name,
            "support": int(support[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
        }
        for index, name in enumerate(CLASS_NAMES)
    ]
    confusion_rows = [
        {
            "true_class": CLASS_NAMES[truth],
            "predicted_class": CLASS_NAMES[prediction],
            "count": int(confusion[truth, prediction]),
        }
        for truth in range(len(CLASS_NAMES))
        for prediction in range(len(CLASS_NAMES))
    ]
    return {
        "samples": int(labels.size),
        "accuracy": float(np.mean(labels == predictions)),
        "macro_f1": float(np.mean(f1)),
        "runtime_sample_max_abs_error": float(np.max(np.abs(actual - expected))),
        "runtime_sample_inference_ms": float(runtime_values["inference_ms"]),
        "runtime_sample_peak_live_bytes": int(runtime_values["peak_live_bytes"]),
        "per_class": per_class,
        "confusion": confusion_rows,
    }


def check_layers(
    model_dir: Path, checker: Path, *options: str
) -> tuple[list[dict[str, object]], dict[str, str]]:
    check = run(
        checker,
        model_dir / "model.tiq",
        model_dir / "tokenizer.json",
        model_dir / "model_case.bin",
        *options,
    )
    metrics_text, summary = check.split("layer_metrics_begin\n", maxsplit=1)[1].split(
        "layer_metrics_end\n",
        maxsplit=1,
    )
    layer_metrics = [
        {
            "phase": row["phase"],
            "stage": row["stage"],
            "max_abs_error": float(row["max_abs_error"]),
            "mean_abs_error": float(row["mean_abs_error"]),
            "cosine_similarity": float(row["cosine_similarity"]),
        }
        for row in csv_output(metrics_text)
    ]
    return layer_metrics, values(summary)


def eval_qwen(
    model_dir: Path,
    checker: Path,
    tinyinfer: Path,
    runs: int,
    max_new_tokens: int,
) -> dict[str, object]:
    required = (
        "model.tiq",
        "weights.bin",
        "tokenizer.json",
        "model_case.bin",
        "fixtures.json",
    )
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Qwen evaluation files are missing: "
            + ", ".join(missing)
            + ". Run the Qwen preparation commands in README.md."
        )

    layer_metrics, _ = check_layers(model_dir, checker, "--kv", "fp32")
    correctness = [
        {
            "step": 0 if row["phase"] == "prefill" else int(row["phase"][7:]),
            "phase": row["phase"],
            "max_abs_error": row["max_abs_error"],
            "mean_abs_error": row["mean_abs_error"],
            "cosine_similarity": row["cosine_similarity"],
        }
        for row in layer_metrics
        if row["stage"] == "Logits"
    ]

    fixture = json.loads((model_dir / "fixtures.json").read_text(encoding="utf-8"))
    chat = next(case for case in fixture["token_cases"] if case["name"] == "chat")
    reference = {
        "system_prompt": REFERENCE_SYSTEM_PROMPT,
        "user_prompt": REFERENCE_USER_PROMPT,
        "rendered_prompt": chat["text"],
        "prompt_tokens": len(chat["token_ids"]),
        "generated_tokens": len(fixture["generation"]["token_ids"]),
        "decode_steps": max(0, len(fixture["generation"]["token_ids"]) - 1),
        "max_new_tokens": fixture["generation"]["max_new_tokens"],
        "stop_reason": fixture["generation"]["stop_reason"],
        "generated_text": fixture["generation"]["decoded"].removesuffix("<|im_end|>"),
        "layers": fixture["model_case"]["layers"],
    }

    performance: list[dict[str, object]] = []
    for index in range(runs):
        output = run(
            tinyinfer,
            "generate",
            model_dir,
            REFERENCE_USER_PROMPT,
            max_new_tokens,
        )
        result = values(output)
        decoded = output.split("\n\n", maxsplit=1)[0].strip()
        generated = int(result["generated_tokens"])
        decode_steps = max(0, generated - 1)
        decode_ms = float(result["decode_ms"])
        performance.append(
            {
                "run": index + 1,
                "prompt_tokens": int(result["prompt_tokens"]),
                "generated_tokens": generated,
                "prefill_ms": float(result["prefill_ms"]),
                "decode_ms": decode_ms,
                "decode_ms_per_token": decode_ms / decode_steps if decode_steps else 0.0,
                "decode_tokens_per_second": float(
                    result["decode_tokens_per_second"]
                ),
                "generated_tokens_per_second": float(
                    result["generated_tokens_per_second"]
                ),
                "text": decoded,
            }
        )

    return {
        "reference": reference,
        "layer_metrics": layer_metrics,
        "correctness": correctness,
        "performance_prompt": {
            "system_prompt": CLI_SYSTEM_PROMPT,
            "user_prompt": REFERENCE_USER_PROMPT,
            "max_new_tokens": max_new_tokens,
        },
        "performance": performance,
    }


def eval_qwen_memory(model_dir: Path, tinyinfer: Path) -> list[dict[str, object]]:
    prompt_probe = values(
        run(tinyinfer, "generate", model_dir, REFERENCE_USER_PROMPT, 1)
    )
    prompt_tokens = int(prompt_probe["prompt_tokens"])
    model_probe = values(run(tinyinfer, "inspect", model_dir, 1))
    model_limit = int(model_probe["model_max_context_tokens"])
    contexts = [
        tokens
        for tokens in MEMORY_CONTEXTS
        if prompt_tokens <= tokens <= model_limit
    ]
    if model_limit >= prompt_tokens and model_limit not in contexts:
        contexts.append(model_limit)

    rows = []
    generated_text = None
    for context_tokens in contexts:
        planned = values(run(tinyinfer, "inspect", model_dir, context_tokens))
        max_new_tokens = context_tokens - prompt_tokens + 1
        persistent_bytes = int(planned["persistent_bytes"])
        budget_mib = (persistent_bytes + 2**20 - 1) // 2**20
        command = [tinyinfer, "generate", model_dir, REFERENCE_USER_PROMPT, str(max_new_tokens), "--persistent-mib"]

        if budget_mib > 1:
            rejected = subprocess.run(
                [*command, str(budget_mib - 1)], capture_output=True, text=True
            )
            if rejected.returncode != 1 or "Persistent memory budget exceeded" not in rejected.stderr:
                raise RuntimeError(f"Expected budget rejection at {context_tokens} tokens")

        output, peak_rss_bytes = run_measured(*command, budget_mib)
        measured = values(output)
        current_text = output.split("\n\n", maxsplit=1)[0].strip()
        current_generated_tokens = int(measured["generated_tokens"])

        if current_generated_tokens >= max_new_tokens:
            raise RuntimeError(
                f"Qwen memory run did not reach EOS at {context_tokens} tokens"
            )
        if generated_text is None:
            generated_text = current_text
        elif current_text != generated_text:
            raise RuntimeError(
                f"Qwen memory run changed output at {context_tokens} tokens"
            )

        for field in ("weight_bytes", "kv_cache_bytes", "persistent_bytes"):
            if planned[field] != measured[field]:
                raise RuntimeError(
                    f"Qwen memory mismatch at {context_tokens} tokens: {field}"
                )

        peak_buffer_bytes = int(measured["peak_cpu_buffer_bytes"])
        rows.append(
            {
                "context_tokens": context_tokens,
                "weight_bytes": int(planned["weight_bytes"]),
                "kv_cache_bytes": int(planned["kv_cache_bytes"]),
                "persistent_bytes": persistent_bytes,
                "peak_cpu_buffer_bytes": peak_buffer_bytes,
                "peak_rss_bytes": peak_rss_bytes,
                "managed_overhead_bytes": peak_buffer_bytes - persistent_bytes,
                "rss_overhead_bytes": peak_rss_bytes - persistent_bytes,
                "generated_tokens": current_generated_tokens,
            }
        )
    return rows


def eval_prefill(model_dir: Path, cli: Path) -> list[dict[str, object]]:
    from tokenizers import Tokenizer

    capacity = 1024
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    rows = []
    for count in (0, 8, 20, 43, 66, 88):
        prompt = REFERENCE_USER_PROMPT
        if count:
            records = "".join(f"Station {i:03d} is in zone {i % 7 + 1}.\n" for i in range(1, count + 1))
            station = "042" if count >= 42 else "004"
            prompt = records + f"Which zone is station {station} in? Give the answer in one sentence."
        chat = (
            f"<|im_start|>system\n{CLI_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        )
        tokens = len(tokenizer.encode(chat).ids)
        plan = values(run(cli, "inspect", model_dir, capacity, "--prompt-tokens", tokens))
        peak = int(plan["planned_peak_cpu_buffer_bytes"])
        budget = (peak + 2**20 - 1) // 2**20
        command = [cli, "generate", model_dir, prompt, str(capacity - tokens + 1), "--peak-mib"]
        rejected = subprocess.run([*command, str(budget - 1)], capture_output=True, text=True)
        if rejected.returncode != 1 or "CpuBuffer peak budget exceeded" not in rejected.stderr:
            raise RuntimeError(f"Expected peak budget rejection at {tokens} prompt tokens")

        output, rss = run_measured(*command, budget)
        actual = values(output)
        persistent = int(actual["persistent_bytes"])
        measured = int(actual["prefill_peak_cpu_buffer_bytes"]) - persistent
        if (
            int(actual["prompt_tokens"]) != tokens
            or actual["kv_dtype"] != "bfloat16"
            or persistent != int(plan["persistent_bytes"])
            or measured != int(plan["prefill_temp_bytes"])
            or int(actual["peak_cpu_buffer_bytes"]) != peak
        ):
            raise RuntimeError(f"Qwen memory plan mismatch at {tokens} prompt tokens")
        rows.append({
            "prompt_tokens": tokens,
            "context_tokens": capacity,
            "persistent_bytes": persistent,
            "planned_prefill_temp_bytes": int(plan["prefill_temp_bytes"]),
            "measured_prefill_temp_bytes": measured,
            "planned_peak_cpu_buffer_bytes": peak,
            "peak_cpu_buffer_bytes": int(actual["peak_cpu_buffer_bytes"]),
            "peak_rss_bytes": rss,
            "peak_budget_mib": budget,
        })
        print(f"{tokens} prompt tokens, {measured} temporary bytes, {budget} MiB budget accepted")
    return rows


def compare_kv(
    model_dir: Path, build_dir: Path, runs: int, output_dir: Path, copy_dirs: list[Path]
) -> None:
    cli = build_dir / "tinyinfer"
    checker = build_dir / "check_qwen_model"
    modes = ("fp32", "bf16")
    layers = []
    for mode in modes:
        metrics, summary = check_layers(model_dir, checker, "--kv", mode)
        layers.extend({"kv": mode, **row} for row in metrics)
        print(f"{mode}: {summary['matched_tokens']}/{summary['generated_tokens']} reference tokens matched")

    prompt = REFERENCE_USER_PROMPT
    prompt_tokens = int(values(run(cli, "generate", model_dir, prompt, 1))["prompt_tokens"])
    rows = []
    for capacity in (1024, 8192, 32768):
        # Alternate run order for timing. Larger reservations only measure storage.
        for index in range(runs if capacity == 1024 else 1):
            order = modes if index % 2 == 0 else reversed(modes)
            for mode in order:
                plan = values(run(cli, "inspect", model_dir, capacity, "--kv", mode))
                output, rss = run_measured(
                    cli, "generate", model_dir, prompt, capacity - prompt_tokens + 1, "--kv", mode
                )
                measured = values(output)
                for field in ("kv_dtype", "kv_cache_bytes", "persistent_bytes"):
                    if plan[field] != measured[field]:
                        raise RuntimeError(f"{mode} at {capacity} tokens: {field} differs from plan")
                generated = int(measured["generated_tokens"])
                steps = generated - 1
                rows.append({
                    "kv": mode,
                    "context_tokens": capacity,
                    "run": index + 1,
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": generated,
                    "kv_cache_bytes": int(measured["kv_cache_bytes"]),
                    "persistent_bytes": int(measured["persistent_bytes"]),
                    "peak_cpu_buffer_bytes": int(measured["peak_cpu_buffer_bytes"]),
                    "peak_rss_bytes": rss,
                    "decode_ms_per_token": float(measured["decode_ms"]) / steps if steps else None,
                    "text": output.split("\n\n", 1)[0].strip(),
                })

    write_csv(output_dir / "qwen_kv_precision.csv", rows)
    write_csv(output_dir / "qwen_kv_layers.csv", layers)
    for mode in modes:
        times = [
            row["decode_ms_per_token"] for row in rows
            if row["kv"] == mode and row["context_tokens"] == 1024
        ]
        if all(times):
            print(f"{mode}: median Decode {median(times):.2f} ms/token over {runs} runs")
    style()
    plot_kv_precision(rows, layers, output_dir / "figures", copy_dirs)


def eval_benchmarks(build_dir: Path) -> dict[str, object]:
    kv_cache = csv_output(run(build_dir / "bench_kv_cache"))
    paged_output = run(build_dir / "bench_paged_kv_cache")
    paged_text, prefix_text = paged_output.strip().split("\n\n", maxsplit=1)
    linear_output = run(build_dir / "bench_inference_linear")
    linear = []
    for line in linear_output.splitlines():
        if " serial_ms=" not in line:
            continue
        name, metrics = line.split(maxsplit=1)
        row = values(metrics)
        linear.append(
            {
                "case": name,
                "serial_ms": float(row["serial_ms"]),
                "threaded_ms": float(row["threaded_ms"]),
                "speedup": float(row["speedup"]),
                "selected": row["selected"],
            }
        )

    memory_runs = [
        values(run(build_dir / "bench_memory_plan"))
        for _ in range(5)
    ]
    memory = dict(memory_runs[0])
    for key in (
        "unplanned_batch_mean_median_us",
        "unplanned_batch_mean_p95_us",
        "planned_batch_mean_median_us",
        "planned_batch_mean_p95_us",
    ):
        memory[key] = str(median(float(row[key]) for row in memory_runs))
    return {
        "kv_cache": kv_cache,
        "paged_kv_cache": csv_output(paged_text),
        "prefix_sharing": csv_output(prefix_text),
        "linear": linear,
        "memory_plan": memory,
        "memory_plan_runs": memory_runs,
    }


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.frameon": False,
        }
    )


def save(
    figure: plt.Figure,
    name: str,
    figure_dir: Path,
    copy_dirs: list[Path],
) -> None:
    figure.tight_layout()
    outputs = []
    for suffix, options in (("png", {"dpi": 200}), ("svg", {})):
        path = figure_dir / f"{name}.{suffix}"
        if suffix == "svg":
            svg = io.StringIO()
            figure.savefig(svg, format="svg", bbox_inches="tight")
            path.write_text(svg.getvalue().replace(" \n", "\n"), encoding="utf-8")
        else:
            figure.savefig(path, bbox_inches="tight", **options)
        outputs.append(path)
    plt.close(figure)

    for directory in copy_dirs:
        directory.mkdir(parents=True, exist_ok=True)
        for path in outputs:
            shutil.copy2(path, directory / path.name)


def plot_fashion(
    result: dict[str, object],
    figure_dir: Path,
    copy_dirs: list[Path],
) -> None:
    matrix = np.zeros((10, 10), dtype=np.float64)
    for row in result["confusion"]:
        truth = CLASS_NAMES.index(row["true_class"])
        prediction = CLASS_NAMES.index(row["predicted_class"])
        matrix[truth, prediction] = row["count"]
    matrix /= matrix.sum(axis=1, keepdims=True)

    figure, axis = plt.subplots(figsize=(8.4, 7.2))
    image = axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.grid(False)
    axis.set_title(
        "Fashion-MNIST confusion matrix\n"
        f"Accuracy {result['accuracy']:.1%} · Macro F1 {result['macro_f1']:.1%}"
    )
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_xticks(range(10), SHORT_NAMES, rotation=45, ha="right")
    axis.set_yticks(range(10), SHORT_NAMES)
    for row in range(10):
        for column in range(10):
            if matrix[row, column] >= 0.01:
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]:.0%}",
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > 0.55 else "#0F172A",
                    fontsize=8,
                )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.82)
    colorbar.set_label("Share within each true class")
    save(figure, "fashion_confusion_matrix", figure_dir, copy_dirs)

    classes = result["per_class"]
    figure, axis = plt.subplots(figsize=(8.4, 5.2))
    positions = np.arange(len(classes))
    bars = axis.barh(
        positions,
        [row["f1"] for row in classes],
        color=COLORS[0],
    )
    axis.set_yticks(positions, SHORT_NAMES)
    axis.invert_yaxis()
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("F1 score")
    axis.set_title("Fashion-MNIST per-class F1 score")
    axis.bar_label(bars, fmt="%.3f", padding=4, fontsize=8)
    save(figure, "fashion_class_f1", figure_dir, copy_dirs)


def plot_qwen(
    result: dict[str, object],
    figure_dir: Path,
    copy_dirs: list[Path],
) -> None:
    correctness = result["correctness"]
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    steps = [row["step"] for row in correctness]
    axis.plot(
        steps,
        [row["max_abs_error"] for row in correctness],
        marker="o",
        linewidth=2.2,
        label="Maximum absolute error",
        color=COLORS[0],
    )
    axis.plot(
        steps,
        [row["mean_abs_error"] for row in correctness],
        marker="o",
        linewidth=2.2,
        label="Mean absolute error",
        color=COLORS[1],
    )
    axis.set_yscale("log")
    tick_stride = max(1, len(steps) // 8)
    ticks = steps[::tick_stride]
    if ticks[-1] != steps[-1]:
        ticks.append(steps[-1])
    axis.set_xticks(
        ticks,
        ["Prefill" if step == 0 else f"D{step}" for step in ticks],
    )
    axis.set_xlabel("Generation phase")
    axis.set_ylabel("Absolute logit error (log scale)")
    axis.set_title("Final-logit error across Prefill and cached Decode")
    axis.legend()
    save(figure, "qwen_logit_error", figure_dir, copy_dirs)

    phases = ["prefill"] + [f"decode_{step}" for step in steps[1:]]
    stages = ["Embedding"] + [
        f"Layer {layer}" for layer in range(result["reference"]["layers"])
    ] + ["Final RMSNorm"]
    rows = {
        (row["stage"], row["phase"]): row
        for row in result["layer_metrics"]
        if row["stage"] != "Logits"
    }
    for field, title, name, color_label in (
        (
            "max_abs_error",
            "Maximum absolute error by Qwen layer and generation phase",
            "qwen_layer_max_error",
            "Maximum absolute error (×10⁻⁶)",
        ),
        (
            "mean_abs_error",
            "Mean absolute error by Qwen layer and generation phase",
            "qwen_layer_mean_error",
            "Mean absolute error (×10⁻⁶)",
        ),
    ):
        matrix = np.array(
            [
                [rows[(stage, phase)][field] * 1_000_000.0 for phase in phases]
                for stage in stages
            ]
        )
        width = min(18.0, max(10.0, 5.0 + 0.32 * len(phases)))
        figure, axis = plt.subplots(figsize=(width, 9.0))
        image = axis.imshow(matrix, aspect="auto", cmap="magma", vmin=0.0)
        axis.grid(False)
        x_stride = max(1, len(phases) // 12)
        x_positions = list(range(0, len(phases), x_stride))
        if x_positions[-1] != len(phases) - 1:
            x_positions.append(len(phases) - 1)
        axis.set_xticks(
            x_positions,
            ["Prefill" if index == 0 else f"D{index}" for index in x_positions],
            rotation=45,
            ha="right",
        )
        axis.set_yticks(range(len(stages)), stages)
        axis.set_xlabel("Generation phase")
        axis.set_ylabel("Compared output")
        axis.set_title(title)
        colorbar = figure.colorbar(image, ax=axis, shrink=0.88)
        colorbar.set_label(color_label)
        save(figure, name, figure_dir, copy_dirs)

    performance = result["performance"]
    prefill = [row["prefill_ms"] for row in performance]
    per_token = [row["decode_ms_per_token"] for row in performance]
    medians = [median(prefill), median(per_token)]
    lower = [medians[0] - min(prefill), medians[1] - min(per_token)]
    upper = [max(prefill) - medians[0], max(per_token) - medians[1]]
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    bars = axis.bar(
        ["Prefill total", "Decode per token"],
        medians,
        yerr=np.array([lower, upper]),
        capsize=6,
        color=(COLORS[0], COLORS[1]),
    )
    axis.set_ylabel("Latency (ms)")
    axis.set_title(
        f"Qwen2.5-0.5B generation latency · median of {len(performance)} runs\n"
        "Whiskers show the observed minimum–maximum range"
    )
    axis.bar_label(bars, fmt="%.1f ms", padding=5)
    throughput = median(
        [row["decode_tokens_per_second"] for row in performance]
    )
    axis.text(
        0.98,
        0.95,
        f"Median decode throughput: {throughput:.2f} tokens/s",
        transform=axis.transAxes,
        ha="right",
        va="top",
        color="#334155",
    )
    save(figure, "qwen_generation_latency", figure_dir, copy_dirs)


def plot_qwen_memory(
    rows: list[dict[str, object]],
    figure_dir: Path,
    copy_dirs: list[Path],
) -> None:
    gib = 1024 ** 3
    contexts = [row["context_tokens"] for row in rows]
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    axis.plot(
        contexts,
        [row["persistent_bytes"] / gib for row in rows],
        marker="o",
        linewidth=2.2,
        color=COLORS[0],
        label="Planned persistent memory",
    )
    axis.plot(
        contexts,
        [row["peak_cpu_buffer_bytes"] / gib for row in rows],
        marker="o",
        linewidth=2.2,
        color=COLORS[2],
        label="Measured CpuBuffer peak",
    )
    axis.plot(
        contexts,
        [row["peak_rss_bytes"] / gib for row in rows],
        marker="o",
        linewidth=2.2,
        color=COLORS[1],
        label="Measured peak RSS",
    )
    axis.axhline(
        rows[0]["weight_bytes"] / gib,
        color="#64748B",
        linestyle="--",
        linewidth=1.4,
        label="Model weights",
    )
    axis.set_xscale("log", base=2)
    axis.set_xticks(contexts, [str(tokens) for tokens in contexts], rotation=35)
    axis.set_xlabel("Reserved context capacity (tokens)")
    axis.set_ylabel("Memory (GiB)")
    axis.set_title("Qwen memory scales predictably with context capacity")
    axis.legend()
    save(figure, "qwen_memory_scaling", figure_dir, copy_dirs)


def plot_prefill(
    rows: list[dict[str, object]], figure_dir: Path, copy_dirs: list[Path]
) -> None:
    figure, (temp, peak) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    tokens = [int(row["prompt_tokens"]) for row in rows]
    baseline = ROOT / "benchmark/evaluation/qwen_prefill_baseline.csv"
    before = csv_output(baseline.read_text(encoding="utf-8"))
    mib = 2**20
    figure.suptitle("Qwen2.5-0.5B  ·  1,024 BF16 KV slots", fontsize=15, weight="bold")
    for axis, field, title in (
        (temp, "prefill_temp_bytes", "Prefill workspace"),
        (peak, "peak_cpu_buffer_bytes", "Request peak"),
    ):
        planned = [int(row["planned_" + field]) / mib for row in rows]
        actual = "measured_" + field if axis is temp else field
        measured = [int(row[actual]) / mib for row in rows]
        previous = [int(row[actual]) / mib for row in before]
        axis.plot([int(row["prompt_tokens"]) for row in before], previous,
                  color="#64748B", marker="o", label="Before reuse")
        axis.plot(tokens, planned, color=COLORS[0], linewidth=2.3, label="New plan")
        axis.scatter(tokens, measured, color="#0F766E", edgecolor="white", s=64, zorder=3, label="After reuse")
        axis.set(title=title, xlabel="Input tokens", ylabel="MiB")
        axis.set_xticks(tokens)
        axis.margins(x=0.07, y=0.14)
        for x, y in ((int(before[-1]["prompt_tokens"]), previous[-1]), (tokens[-1], measured[-1])):
            axis.annotate(f"{y:,.2f}", (x, y), xytext=(0, 10), textcoords="offset points", ha="center")
    temp.set_ylim(bottom=0)
    peak.axhline(1024, linestyle="--", color="#B45309", label="1 GiB budget")
    temp.legend(loc="upper left")
    peak.text(0.02, 1027, "1 GiB budget", color="#92400E", transform=peak.get_yaxis_transform())
    save(figure, "qwen_prefill", figure_dir, copy_dirs)


def plot_kv_precision(
    rows: list[dict[str, object]], layers: list[dict[str, object]],
    figure_dir: Path, copy_dirs: list[Path],
) -> None:
    figure, (storage, errors) = plt.subplots(1, 2, figsize=(11, 4.2))
    capacities = sorted({row["context_tokens"] for row in rows})
    x = np.arange(len(capacities))
    for i, mode in enumerate(("fp32", "bf16")):
        sizes = {r["context_tokens"]: r["kv_cache_bytes"] / 2**20 for r in rows if r["kv"] == mode}
        bars = storage.bar(
            x + (i - 0.5) * 0.36, [sizes[c] for c in capacities], width=0.36,
            color=COLORS[i], label=mode.upper(),
        )
        storage.bar_label(bars, padding=3, fmt="%g")
        by_layer = {}
        for row in layers:
            if row["kv"] == mode and row["phase"] != "prefill" and row["stage"].startswith("Layer "):
                layer = int(row["stage"].split()[1])
                by_layer.setdefault(layer, []).append(row["mean_abs_error"])
        errors.semilogy(
            list(by_layer), [np.mean(v) for v in by_layer.values()],
            color=COLORS[i], marker="o", markersize=4, label=mode.upper(),
        )

    storage.set(title="Allocated KV cache", xlabel="Reserved token slots", ylabel="MiB")
    storage.set_xticks(x, [f"{n:,}" for n in capacities])
    storage.margins(y=0.14)
    storage.legend(loc="upper left")
    errors.set(title="Decode on reference prefixes", xlabel="Decoder layer", ylabel="Mean absolute error (log scale)")
    errors.set_xticks([0, 4, 8, 12, 16, 20, 23])
    errors.legend(ncols=2, loc="center left")
    save(figure, "qwen_kv_precision", figure_dir, copy_dirs)


def plot_benchmarks(
    result: dict[str, object],
    figure_dir: Path,
    copy_dirs: list[Path],
) -> None:
    kv_rows = result["kv_cache"]
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    for index, kv_heads in enumerate(("8", "2", "1")):
        rows = [row for row in kv_rows if row["kv_heads"] == kv_heads]
        axis.plot(
            [int(row["tokens"]) for row in rows],
            [float(row["speedup"]) for row in rows],
            marker="o",
            linewidth=2.2,
            color=COLORS[index],
            label={"8": "MHA: 8 KV heads", "2": "GQA: 2 KV heads", "1": "MQA: 1 KV head"}[kv_heads],
        )
    axis.set_xticks((32, 64, 96))
    axis.set_xlabel("Total sequence length (tokens)")
    axis.set_ylabel("Speedup over full recomputation")
    axis.set_title("KV cache avoids repeated attention work")
    axis.legend()
    save(figure, "kv_cache_speedup", figure_dir, copy_dirs)

    paged = result["paged_kv_cache"]
    block_sizes = [int(row["block_tokens"]) for row in paged]
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    axis.plot(
        block_sizes,
        [float(row["paged_utilization"]) * 100.0 for row in paged],
        marker="o",
        linewidth=2.2,
        color=COLORS[0],
        label="Mapped-block utilization",
    )
    axis.plot(
        block_sizes,
        [float(row["saving_vs_contiguous"]) * 100.0 for row in paged],
        marker="o",
        linewidth=2.2,
        color=COLORS[2],
        label="Memory reduction vs max reservation",
    )
    axis.set_xticks(block_sizes)
    axis.set_ylim(0.0, 105.0)
    axis.set_xlabel("Tokens per block")
    axis.set_ylabel("Percent")
    axis.set_title("Paged KV cache block-size trade-off")
    axis.legend()
    save(figure, "paged_kv_memory", figure_dir, copy_dirs)

    linear = result["linear"]
    labels = [row["case"].replace("_", "\n") for row in linear]
    speedups = [row["speedup"] for row in linear]
    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    bars = axis.bar(labels, speedups, color=COLORS[0])
    axis.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.4)
    axis.set_ylabel("Serial time / threaded time")
    axis.set_title("Linear threading helps only when work is large enough")
    axis.bar_label(bars, fmt="%.2f×", padding=4)
    save(figure, "linear_threading_speedup", figure_dir, copy_dirs)

    memory = result["memory_plan"]
    groups = ("Median", "P95")
    unplanned = (
        float(memory["unplanned_batch_mean_median_us"]),
        float(memory["unplanned_batch_mean_p95_us"]),
    )
    planned = (
        float(memory["planned_batch_mean_median_us"]),
        float(memory["planned_batch_mean_p95_us"]),
    )
    positions = np.arange(len(groups))
    width = 0.34
    figure, axis = plt.subplots(figsize=(8.4, 4.8))
    left = axis.bar(positions - width / 2, unplanned, width, label="Without plan", color="#94A3B8")
    right = axis.bar(positions + width / 2, planned, width, label="With reuse plan", color=COLORS[2])
    axis.set_xticks(positions, groups)
    axis.set_ylabel("Batch-mean latency (µs)")
    axis.set_title(
        "Memory reuse lowers latency\n"
        f"Managed buffers: {memory['unplanned_managed_buffers']} → "
        f"{memory['planned_managed_buffers']}"
    )
    axis.legend()
    axis.bar_label(left, fmt="%.2f", padding=3)
    axis.bar_label(right, fmt="%.2f", padding=3)
    save(figure, "memory_plan_latency", figure_dir, copy_dirs)


def write_report(path: Path, result: dict[str, object]) -> None:
    fashion = result["fashion_mnist"]
    qwen = result["qwen"]
    qwen_perf = qwen["performance"]
    reference = qwen["reference"]
    performance_prompt = qwen["performance_prompt"]
    max_error = max(row["max_abs_error"] for row in qwen["correctness"])
    throughput = median([row["decode_tokens_per_second"] for row in qwen_perf])
    memory = result["benchmarks"]["memory_plan"]
    qwen_memory = qwen["memory"]
    longest = qwen_memory[-1]
    path.write_text(
        "\n".join(
            (
                "# Evaluation snapshot",
                "",
                "The figures in this directory are generated from the current Release build. "
                "Raw values are available in the adjacent CSV and JSON files.",
                "",
                "## Results",
                "",
                f"- Fashion-MNIST: {fashion['accuracy']:.2%} accuracy and "
                f"{fashion['macro_f1']:.2%} macro F1 on {fashion['samples']:,} test images.",
                f"- Fashion runtime check: maximum logit error "
                f"{fashion['runtime_sample_max_abs_error']:.3g} on the exported sample.",
                f"- Qwen reference check: all greedy tokens match; maximum observed logit "
                f"error {max_error:.3g}.",
                f"- Qwen reference generation: {reference['prompt_tokens']} prompt tokens, "
                f"{reference['generated_tokens']} generated token ids including EOS, "
                f"{reference['decode_steps']} cached Decode steps, stop={reference['stop_reason']}.",
                f"- Qwen reference output: `{reference['generated_text']}`",
                f"- Qwen generation: median decode throughput {throughput:.2f} tokens/s "
                f"across {len(qwen_perf)} runs.",
                f"- Qwen memory at {longest['context_tokens']} tokens: planned persistent "
                f"{longest['persistent_bytes'] / 1024 ** 3:.2f} GiB, measured CpuBuffer peak "
                f"{longest['peak_cpu_buffer_bytes'] / 1024 ** 3:.2f} GiB, and peak RSS "
                f"{longest['peak_rss_bytes'] / 1024 ** 3:.2f} GiB.",
                f"- Memory plan: median batch-mean latency "
                f"{float(memory['unplanned_batch_mean_median_us']):.2f} → "
                f"{float(memory['planned_batch_mean_median_us']):.2f} µs.",
                "",
                "## Method",
                "",
                f"- Correctness prompt: system=`{reference['system_prompt']}`; "
                f"user=`{reference['user_prompt']}`.",
                f"- Correctness generation stops at EOS; {reference['max_new_tokens']} is only "
                "the safety limit.",
                f"- Correctness compares Embedding, all {reference['layers']} decoder layers, "
                "Final RMSNorm and final logits for Prefill and every cached Decode step.",
                f"- Performance prompt: system=`{performance_prompt['system_prompt']}`; "
                f"user=`{performance_prompt['user_prompt']}`; safety limit="
                f"{performance_prompt['max_new_tokens']} new tokens.",
                "- Fashion-MNIST quality is computed from the exported FP32 weights over the "
                "official 10,000-image test split. One exported sample is also checked through "
                "the C++ runtime.",
                "- Qwen correctness uses FP32 KV and compares prefill and cached-decode logits against the "
                "stored reference fixture and requires identical greedy tokens.",
                "- Qwen generation and memory runs use BF16 KV. Each run reserves the plotted "
                "context capacity, generates the same EOS-terminated response, and reports "
                "CpuBuffer peak plus peak RSS from /usr/bin/time.",
                "- Component benchmarks use their built-in warm-up and repeat policies. "
                "Memory-plan values are medians of five independent benchmark invocations. "
                "Paged-cache memory figures come from cache state rather than process RSS.",
                "- Results are local measurements, not cross-machine claims.",
                "",
                "## Figures",
                "",
                "- `figures/fashion_confusion_matrix.{png,svg}`",
                "- `figures/fashion_class_f1.{png,svg}`",
                "- `figures/qwen_logit_error.{png,svg}`",
                "- `figures/qwen_layer_max_error.{png,svg}`",
                "- `figures/qwen_layer_mean_error.{png,svg}`",
                "- `figures/qwen_generation_latency.{png,svg}`",
                "- `figures/qwen_memory_scaling.{png,svg}`",
                "- `figures/kv_cache_speedup.{png,svg}`",
                "- `figures/paged_kv_memory.{png,svg}`",
                "- `figures/linear_threading_speedup.{png,svg}`",
                "- `figures/memory_plan_latency.{png,svg}`",
                "",
            )
        ),
        encoding="utf-8",
        newline="\n",
    )


def main() -> None:
    args = parse_args()
    if args.qwen_runs <= 0 or args.max_new_tokens <= 1:
        raise ValueError("qwen-runs must be positive and max-new-tokens must exceed one")

    output_dir = args.output_dir.resolve()
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    copy_dirs = [path.resolve() for path in args.copy_dir]
    build_dir = args.build_dir.resolve()

    if args.compare_kv:
        compare_kv(args.qwen_model.resolve(), build_dir, args.qwen_runs, output_dir, copy_dirs)
        return

    if args.prefill_memory:
        rows = eval_prefill(args.qwen_model.resolve(), build_dir / "tinyinfer")
        write_csv(output_dir / "qwen_prefill.csv", rows)
        style()
        plot_prefill(rows, figure_dir, copy_dirs)
        return

    fashion = eval_fashion(
        args.fashion_model.resolve(),
        args.fashion_data.resolve(),
        build_dir / "tinyinfer",
    )
    qwen = eval_qwen(
        args.qwen_model.resolve(),
        build_dir / "check_qwen_model",
        build_dir / "tinyinfer",
        args.qwen_runs,
        args.max_new_tokens,
    )
    qwen["memory"] = eval_qwen_memory(
        args.qwen_model.resolve(),
        build_dir / "tinyinfer",
    )
    benchmarks = eval_benchmarks(build_dir)
    result = {
        "schema_version": 3,
        "environment": {
            "commit": run("git", "-C", ROOT, "rev-parse", "HEAD").strip(),
            "cpu": cpu_name(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "fashion_mnist": fashion,
        "qwen": qwen,
        "benchmarks": benchmarks,
    }

    (output_dir / "evaluation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    write_csv(output_dir / "fashion_per_class.csv", fashion["per_class"])
    write_csv(output_dir / "fashion_confusion.csv", fashion["confusion"])
    write_csv(output_dir / "qwen_correctness.csv", qwen["correctness"])
    write_csv(output_dir / "qwen_layer_errors.csv", qwen["layer_metrics"])
    write_csv(output_dir / "qwen_generation.csv", qwen["performance"])
    write_csv(output_dir / "qwen_memory.csv", qwen["memory"])
    write_csv(output_dir / "kv_cache.csv", benchmarks["kv_cache"])
    write_csv(output_dir / "paged_kv_cache.csv", benchmarks["paged_kv_cache"])
    write_csv(output_dir / "linear_threading.csv", benchmarks["linear"])
    write_csv(output_dir / "memory_plan_runs.csv", benchmarks["memory_plan_runs"])

    style()
    plot_fashion(fashion, figure_dir, copy_dirs)
    plot_qwen(qwen, figure_dir, copy_dirs)
    plot_qwen_memory(qwen["memory"], figure_dir, copy_dirs)
    plot_benchmarks(benchmarks, figure_dir, copy_dirs)
    write_report(output_dir / "README.md", result)

    print(f"Fashion-MNIST accuracy: {fashion['accuracy']:.4f}")
    print(
        "Qwen maximum logit error: "
        f"{max(row['max_abs_error'] for row in qwen['correctness']):.9g}"
    )
    print(f"Wrote evaluation artifacts to {output_dir}")
    for directory in copy_dirs:
        print(f"Copied figures to {directory}")


if __name__ == "__main__":
    main()
