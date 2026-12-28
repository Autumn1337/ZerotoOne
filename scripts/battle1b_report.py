"""Summarize Battle 1B training cost, per-checkpoint evaluations, and RTX 4080 Laptop inference VRAM budgets."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from zerotoone.model import ModelConfig, get_preset, list_presets
from zerotoone.model.accounting import summarize_config

TASKS = ("arc_easy", "arc_challenge", "sciq", "hellaswag", "mmlu_val", "ceval_zh")
MODES = {"niah_native": "原生", "niah_yarn8k": "YaRN 8K", "niah_yarn16k": "YaRN 16K"}
LENGTHS = ("4096", "8192", "16384")


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except ValueError as error:
        raise ValueError(f"{path} {error}") from error


def metric_rows(path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path} 第 {number} 行 {error}") from error


def training(path, world_size):
    totals, counts = Counter(), Counter()
    sizes = set()
    validation = {}
    previous = skipped = seconds = gpu_seconds = 0
    sparse = False
    timed = True
    peak = None
    valid = 0
    for row in metric_rows(path):
        if row.get("skipped"):
            skipped += 1
            continue
        for key in ("tokens_per_s", "mfu_model", "optimizer_time_fraction"):
            if row.get(key) is not None:
                totals[key] += row[key]
                counts[key] += 1
        if row.get("peak_vram_gib") is not None:
            peak = max(peak or 0, row["peak_vram_gib"])

        # seconds is the wall time of one update; sparse logs attribute prior unlogged steps to the sampled step.
        step = row["step"]
        span = max(1, step - previous)
        previous = step
        sparse |= span > 1
        timed &= row.get("seconds") is not None
        elapsed = (row.get("seconds") or 0) * span
        seconds += elapsed
        size = row.get("world_size") or world_size
        sizes.add(size)
        gpu_seconds += elapsed * (size or 0)
        if row.get("cumulative_valid_tokens") is not None:
            valid = row["cumulative_valid_tokens"]
        elif valid is not None and span == 1 and row.get("valid_tokens") is not None:
            valid += row["valid_tokens"]
        else:
            valid = None
        if row.get("val_bpb") is not None:
            validation[step] = dict(
                val_overall=row["val_bpb"], val_domains=row.get("val_bpb_by_domain", {})
            )

    def mean(key, scale=1):
        return totals[key] / counts[key] * scale if counts[key] else None

    timed = timed and bool(sizes)
    return dict(
        steps=previous if sizes else None,
        skipped=skipped,
        valid_tokens=valid if sizes else None,
        mean_tps=mean("tokens_per_s"),
        billion_tokens_per_day=mean("tokens_per_s", 86400 / 1e9),
        mean_mfu=mean("mfu_model"),
        mfu_pct=mean("mfu_model", 100),
        mean_opt=mean("optimizer_time_fraction"),
        opt_pct=mean("optimizer_time_fraction", 100),
        peak_vram_gib=peak,
        world_size=next(iter(sizes)) if len(sizes) == 1 else None,
        wall_hours=seconds / 3600 if timed else None,
        gpu_hours=gpu_seconds / 3600 if timed and None not in sizes else None,
        hours_estimated=sparse,
    ), validation


def budget(name, config):
    preset = "moe_4.99b_a0.91b" if name == "moe_4.99b" else name
    if config:
        model = ModelConfig.from_dict(config)
    elif preset in list_presets():
        model = get_preset(preset)
    else:
        return None
    report = summarize_config(model)
    w4 = report.memory.w4a16_bytes / 2**30
    result = dict(
        source="model_config" if config else preset,
        total_params=report.params.total_params,
        active_params=report.params.active_params,
        capacity_gib=12,
        w4a16_gib=w4,
    )
    for k in (32, 128):
        kv = report.memory.kv_by_length[k * 1024] / 2**30
        result[f"kv_{k}k_gib"] = kv
        result[f"total_{k}k_gib"] = w4 + kv
        result[f"free_{k}k_gib"] = 12 - w4 - kv
    return result


def evaluation(step, files, validation):
    result = dict(checkpoint_step=step, files=[], val_overall=None, val_domains={}, ext={})
    result.update(validation)
    for mode in MODES:
        result[mode] = {}
    for path, data in files:
        result["files"].append(str(path))
        scale = (data.get("model_config") or {}).get("yarn_scale", 1)
        if "yarn_16k" in path.stem or scale == 4:
            mode = "niah_yarn16k"
        elif "yarn_8k" in path.stem or scale == 2:
            mode = "niah_yarn8k"
        else:
            mode = "niah_native"
        context = data.get("long_context") or {}
        result[mode].update(context.get("by_length", {}))
        if skipped := context.get("skipped_lengths"):
            result.setdefault("niah_skipped", {})[mode] = [str(n) for n in skipped]
        if mode != "niah_native":
            continue
        if bpb := data.get("bpb"):
            result["val_overall"] = bpb["overall"]["bpb"]
            result["val_domains"] = {d: r["bpb"] for d, r in bpb["domains"].items()}
        for task, row in (data.get("cloze") or {}).items():
            if task in TASKS:
                result["ext"][task] = dict(
                    acc_raw=row["acc_raw"],
                    acc_norm=row["acc_norm"],
                    gold_bpb=row["mean_gold_bpb"],
                    margin_bits=row["mean_margin_bits"],
                    n=row.get("num_examples"),
                )
    ext = result["ext"]
    if len(ext) == len(TASKS):
        for key, suffix in (
            ("acc_raw", "raw"),
            ("acc_norm", "norm"),
            ("gold_bpb", "gold_bpb"),
            ("margin_bits", "margin"),
        ):
            result[f"ext_macro_{suffix}"] = fmean(row[key] for row in ext.values())
    return result


def run_report(name, root, world_size):
    if not root.is_dir():
        raise ValueError(f"Run directory not found: {root}")
    groups = {}
    config = None
    sizes = set()
    steps = [p for p in root.glob("step_*") if p.is_dir() and p.name[5:].isdigit()]
    for directory in [root, *sorted(steps, key=lambda p: int(p.name[5:]))]:
        step = None if directory == root else int(directory.name[5:])
        manifest = directory / "manifest.json"
        if manifest.is_file():
            meta = read_json(manifest)
            if step is None:
                step = meta.get("step")
            if meta.get("world_size"):
                sizes.add(meta["world_size"])
            config = meta.get("model") or config
        for path in sorted(directory.glob("eval_*.json")):
            data = read_json(path)
            checkpoint = data.get("checkpoint_step")
            if checkpoint is None:
                checkpoint = step
            elif step is not None and step != checkpoint:
                raise ValueError(f"checkpoint_step in {path} does not match directory")
            groups.setdefault(checkpoint, []).append((path.relative_to(root), data))
            config = config or data.get("model_config")
    if len(sizes) == 1:
        world_size = sizes.pop()
    metrics, validation = training(root / "metrics.jsonl", world_size)
    if not groups and not metrics["steps"] and not metrics["skipped"]:
        raise ValueError(f"No training or evaluation records found in {root}")
    checkpoints = [
        evaluation(step, groups.get(step, []), validation.get(step, {}))
        for step in sorted(groups.keys() | validation.keys(), key=lambda s: -1 if s is None else s)
    ]
    return dict(run=name, **metrics, checkpoints=checkpoints, rtx4080=budget(name, config))


def fmt(value, spec=".4f"):
    return "—" if value is None else format(value, spec)


def markdown(runs):
    lines = ["# Battle 1B · 模型对比", "", "— 表示缺少数据。"]

    def table(title, headers):
        lines.extend(
            ["", f"## {title}", "", row(*headers), row("---", *["---:"] * (len(headers) - 1))]
        )

    def add(*cells):
        lines.append(row(*cells))

    def row(*cells):
        return "| " + " | ".join(str(c).replace("|", r"\|") for c in cells) + " |"

    trained = [r for r in runs if r["steps"] is not None or r["skipped"]]
    if trained:
        table(
            "训练效率",
            ["运行", "步数", "累计有效 token", "tok/s", "B tok/day", "MFU", "优化器", "峰值 GiB"],
        )
        for r in trained:
            add(
                r["run"],
                fmt(r["steps"], "d"),
                fmt(r["valid_tokens"], ",d"),
                fmt(r["mean_tps"], ",.0f"),
                fmt(r["billion_tokens_per_day"], ".3f"),
                fmt(r["mean_mfu"], ".2%"),
                fmt(r["mean_opt"], ".2%"),
                fmt(r["peak_vram_gib"], ".2f"),
            )
        table("训练成本", ["运行", "卡数", "跳过步数", "墙钟小时", "GPU·小时"])
        for r in trained:
            add(
                r["run"],
                fmt(r["world_size"], "d"),
                r["skipped"],
                fmt(r["wall_hours"], ".3f"),
                fmt(r["gpu_hours"], ".3f"),
            )
        lines.extend(["", "按训练步耗时统计，不含评测和存盘。"])
    if any(r["hours_estimated"] for r in runs):
        labels = "、".join(r["run"] for r in runs if r["hours_estimated"])
        lines.append(f"{labels} 的日志不连续，耗时按采样步间隔估算。")

    checks = [(r["run"], fmt(c["checkpoint_step"], "d"), c) for r in runs for c in r["checkpoints"]]
    domains = sorted({d for _, _, c in checks for d in c["val_domains"]})
    if any(c["val_overall"] is not None or c["val_domains"] for _, _, c in checks):
        table("验证 BPB ↓", ["运行", "步数", "总体", *domains])
    for name, step, c in checks:
        if c["val_overall"] is not None or c["val_domains"]:
            add(name, step, fmt(c["val_overall"]), *(fmt(c["val_domains"].get(d)) for d in domains))

    if any(c["ext"] for _, _, c in checks):
        table(
            "外部零样本评测",
            ["运行", "步数", "任务", "题数", "Raw ↑", "Norm ↑", "Gold BPB ↓", "Margin (bits) ↑"],
        )
    for name, step, c in checks:
        for task in TASKS:
            if score := c["ext"].get(task):
                add(
                    name,
                    step,
                    task,
                    fmt(score["n"], ",d"),
                    fmt(score["acc_raw"], ".2%"),
                    fmt(score["acc_norm"], ".2%"),
                    fmt(score["gold_bpb"]),
                    fmt(score["margin_bits"]),
                )
        if "ext_macro_raw" in c:
            add(
                name,
                step,
                "**六项宏平均**",
                "—",
                fmt(c["ext_macro_raw"], ".2%"),
                fmt(c["ext_macro_norm"], ".2%"),
                fmt(c["ext_macro_gold_bpb"]),
                fmt(c["ext_macro_margin"]),
            )

    lengths = set()
    for _, _, c in checks:
        for mode in MODES:
            lengths.update(c[mode])
            lengths.update(c.get("niah_skipped", {}).get(mode, []))
    if lengths:
        columns = sorted(lengths.union(LENGTHS), key=int)
        labels = [f"{int(n) // 1024}K" if int(n) % 1024 == 0 else n for n in columns]
        table("NIAH · Needle BPB ↓ / Exact Match ↑", ["运行", "步数", "位置编码", *labels])
    for name, step, c in checks:
        for mode, label in MODES.items():
            skipped = c.get("niah_skipped", {}).get(mode, [])
            if c[mode] or skipped:
                cells = []
                for length in columns:
                    score = c[mode].get(length)
                    cells.append(
                        f"{fmt(score['needle_bpb'])} / {fmt(score.get('exact_match'), '.2%')}"
                        if score
                        else "超窗跳过"
                        if length in skipped
                        else "—"
                    )
                add(name, step, label, *cells)

    if not any(r["rtx4080"] for r in runs):
        return "\n".join(lines) + "\n"
    table(
        "RTX 4080 Laptop · 12 GiB 显存预算",
        ["运行", "W4A16", "32K KV", "32K 合计", "32K 余量", "128K KV", "128K 合计", "128K 余量"],
    )
    for r in runs:
        mem = r["rtx4080"] or {}
        keys = [f"{item}_{k}k_gib" for k in (32, 128) for item in ("kv", "total", "free")]
        add(r["run"], *(fmt(mem.get(key), ".3f") for key in ["w4a16_gib", *keys]))
    lines.extend(
        [
            "",
            "单位为 GiB。权重含分组元数据，按每参数 5 bit 估算。单序列 BF16 KV，余量还需容纳激活和运行时工作区。",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, metavar="NAME:DIR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, help="Print to stdout when omitted")
    parser.add_argument(
        "--world-size",
        type=int,
        help="Fallback GPU count when omitted from both logs and checkpoints",
    )
    args = parser.parse_args()
    if args.world_size is not None and args.world_size < 1:
        parser.error("--world-size must be positive")
    if args.markdown and args.output.resolve() == args.markdown.resolve():
        parser.error("JSON and Markdown output paths must differ")
    runs = []
    try:
        for spec in args.runs:
            name, _, path = spec.partition(":")
            if not name or not path or any(r["run"] == name for r in runs):
                parser.error(f"Expected unique NAME:DIR, got {spec!r}")
            runs.append(run_report(name, Path(path), args.world_size))
        report = markdown(runs)
        payload = json.dumps(runs, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        if args.markdown:
            args.markdown.parent.mkdir(parents=True, exist_ok=True)
            args.markdown.write_text(report, encoding="utf-8")
        else:
            print(report, end="")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
