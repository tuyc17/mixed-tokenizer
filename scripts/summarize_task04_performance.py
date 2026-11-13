"""Archive verified T04-E samples and produce readable tables and static plots.

This script never runs inference or fabricates missing measurements. Both input
reports must already be PASS. HTTP rows are pooled across measured batches;
throughput divides total tokens by total batch wall time. Hot compile_handle
observations remain five batch means, not 5000 individually timed calls.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ("cold_schema", "hot_handle", "unconstrained", "long1000")
CASES = ("small", "coding_agent", "large_report")
DOMAINS = ("native", "P4", "P6")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    left = int(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def describe(values) -> dict | None:
    data = [float(value) for value in values if value is not None]
    if not data:
        return None
    return {"n": len(data), "mean": statistics.mean(data), "median": statistics.median(data),
            "min": min(data), "max": max(data), "p95_diagnostic": percentile(data, 0.95)}


def metric(row: dict, name: str, statistic="median_ms", scale=1.0) -> float:
    return row[name][statistic] * scale


def number(value, places=3) -> str:
    return "—" if value is None else f"{value:,.{places}f}"


def pooled_http(phases: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for phase in phases:
        groups[(phase["domain"], phase["concurrency"], phase["mode"])].append(phase)
    result = []
    for (domain, concurrency, mode), cells in sorted(groups.items()):
        samples = [sample for cell in cells for sample in cell["samples"]]
        seconds = sum(cell["summary"]["elapsed_s"] for cell in cells)
        complete = sum(sample["schema_complete"] is True for sample in samples)
        process_deltas = []
        for cell in cells:
            before = {p["pid"]: p["cpu_s"] for p in cell["processes_before"]}
            # New or exited PIDs are not assigned an invented CPU delta.
            process_deltas.append(sum(p["cpu_s"] - before[p["pid"]]
                                      for p in cell["processes_after"] if p["pid"] in before))
        row = {"domain": domain, "concurrency": concurrency, "mode": mode,
               "batches": len(cells), "requests": len(samples), "elapsed_s": seconds,
               "tokens": sum(s["token_count"] for s in samples),
               "token_per_s": sum(s["token_count"] for s in samples) / seconds,
               "finished_request_per_s": len(samples) / seconds,
               "complete_schema_count": complete, "complete_schema_per_s": complete / seconds if mode != "unconstrained" else None,
               "probe_total_ms": sum(cell["probe_total_ms"] for cell in cells),
               "probe_errors": [error for cell in cells for error in cell["probe_errors"]],
               "observed_running_peak": max(cell["observed_running_peak"] for cell in cells),
               "observed_waiting_peak": max(cell["observed_waiting_peak"] for cell in cells),
               "observed_tree_RSS_peak_bytes": max(cell["observed_tree_RSS_peak_bytes"] for cell in cells),
               "same_pid_process_tree_CPU_delta_s": sum(process_deltas),
               "multi_token_events": sum(s["multi_token_events"] for s in samples)}
        for key in ("TTFT_token_event_ms", "TTFT_visible_character_ms", "TPOT_ms", "latency_ms"):
            row[key] = describe(sample[key] for sample in samples)
        histogram = defaultdict(float)
        for cell in cells:
            for name, value in cell["histogram_deltas"].items():
                histogram[name] += value
        row["histogram_deltas"] = dict(histogram)
        result.append(row)
    return result


def compile_groups(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["profile"], row["case"], row["threads"], row["mode"])].append(row)
    return [{"profile": p, "case": c, "threads": t, "mode": m,
             "wall_ms": describe(r["wall_ms"] for r in records),
             "cpu_ms": describe(r["cpu_ms"] for r in records),
             "rule_hit_deltas": [r["stats_after"]["hits"] - r["stats_before"]["hits"] for r in records]}
            for (p, c, t, m), records in sorted(groups.items())]


def trusted_frontend_groups(rows: list[dict]) -> list[dict]:
    """Summarize the second clock measured on each real supplemented request."""
    fields = ("trusted_input_preparation_ms", "trusted_start_to_HTTP_dispatch_ms",
              "TTFT_token_event_ms", "trusted_e2e_TTFT_token_event_ms",
              "trusted_e2e_TTFT_visible_character_ms", "trusted_e2e_latency_ms")
    return [{"domain": row["domain"], "concurrency": row["concurrency"], "mode": row["mode"],
             "requests": len(row["samples"]), "scope": row["scope"],
             **{field: describe(s[field] for s in row["samples"]) for field in fields}}
            for row in rows]


def dump_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("cannot archive an empty measurement table")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(output: Path, http_rows, pipeline) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = ("#34699A", "#D27B35", "#388778")
    produced = []

    def save(fig, stem):
        for suffix in ("png", "svg"):
            target = output / f"{stem}.{suffix}"
            fig.savefig(target, dpi=170, bbox_inches="tight")
            produced.append(target)
        plt.close(fig)

    table = {(r["domain"], r["concurrency"], r["mode"]): r for r in http_rows}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
    short_modes = MODES[:3]
    xs = np.arange(3)
    for axis, concurrency in zip(axes, (1, 4), strict=True):
        for index, domain in enumerate(DOMAINS):
            values = [table[(domain, concurrency, mode)]["TTFT_token_event_ms"]["mean"] for mode in short_modes]
            axis.bar(xs + (index - 1) * .25, values, .24, label=domain if domain == "native" else f"mixed {domain}", color=colors[index])
        axis.set_xticks(xs, ("Cold schema", "Hot handle", "Unconstrained"))
        axis.set_ylabel("Mean client token-event TTFT (ms)")
        axis.set_title(f"Client concurrency {concurrency}")
        axis.grid(axis="y", alpha=.18)
        axis.set_axisbelow(True)
    axes[0].legend(frameon=False)
    fig.suptitle("Local CPU HTTP samples — prefix caching disabled", fontsize=13)
    save(fig, "http_ttft")

    records = {(r["profile"], r["case"]): r for r in pipeline["artifacts"] if r["name"] == "complete_envelope"}
    labels = [(p, c) for c in CASES for p in ("P4", "P6")]
    fig, axis = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
    xs = np.arange(len(labels))
    for index, field in enumerate(("raw_bytes", "gzip1_bytes", "gzip9_bytes")):
        values = [records[key][field] / 1e6 for key in labels]
        axis.bar(xs + (index - 1) * .25, values, .24, color=colors[index], label={"raw_bytes": "Raw", "gzip1_bytes": "gzip level 1", "gzip9_bytes": "gzip level 9"}[field])
    axis.set_xticks(xs, [f"{c.replace('_', ' ')}\n{p}" for p, c in labels])
    axis.set_ylabel("Complete serialized envelope (MB, 10^6 bytes)")
    axis.set_title("Measured full envelopes — component gzip sizes are not added")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=.18)
    axis.set_axisbelow(True)
    save(fig, "complete_envelope_sizes")

    runtime = {(r["profile"], r["threads"], r["case"], r["rule_cache"]): r for r in pipeline["runtime"]}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for axis, (profile, threads) in zip(axes.flat, (("P4", 1), ("P4", 8), ("P6", 1), ("P6", 8)), strict=True):
        for index, enabled in enumerate((False, True)):
            samples = [runtime[(profile, threads, case, enabled)]["hot_handle_batch_mean_per_call"] for case in CASES]
            means = [s["mean_ms"] * 1000 for s in samples]
            lows = [max(0, mean - s["min_ms"] * 1000) for mean, s in zip(means, samples, strict=True)]
            highs = [max(0, s["max_ms"] * 1000 - mean) for mean, s in zip(means, samples, strict=True)]
            axis.bar(np.arange(3) + (index - .5) * .3, means, .29, color=colors[index],
                     label=f"Rule cache {'on' if enabled else 'off'}", yerr=[lows, highs], capsize=3)
        axis.set_xticks(np.arange(3), ("Small", "Coding agent", "Large report"))
        axis.set_ylabel("Batch mean per call (µs)")
        axis.set_title(f"{profile} · compiler threads {threads}")
        axis.grid(axis="y", alpha=.18)
        axis.set_axisbelow(True)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Hot compile_handle — mean and range of five 1000-call batch means", fontsize=13)
    save(fig, "hot_handle_batches")
    return produced


def markdown(pipeline, http, derived, output: Path) -> str:
    rows = derived["http_pooled"]
    lookup = {(r["domain"], r["concurrency"], r["mode"]): r for r in rows}
    ratio_rows = []
    for profile in ("P4", "P6"):
        for concurrency in (1, 4):
            for mode in MODES[:3]:
                baseline, candidate = lookup[("native", concurrency, mode)], lookup[(profile, concurrency, mode)]
                ttft_change = (candidate["TTFT_token_event_ms"]["mean"] / baseline["TTFT_token_event_ms"]["mean"] - 1) * 100
                throughput_change = (candidate["token_per_s"] / baseline["token_per_s"] - 1) * 100
                ratio_rows.append((profile, concurrency, mode, ttft_change, throughput_change))
    hot = [r["hot_handle_batch_mean_per_call"]["mean_ms"] * 1000 for r in pipeline["runtime"] if r["profile"] == "P4" and r["threads"] == 8 and not r["rule_cache"]]
    complete = [r for r in pipeline["artifacts"] if r["name"] == "complete_envelope"]
    measured_requests = sum(r["requests"] for r in rows)
    probe_errors = sum(len(r["probe_errors"]) for r in rows)
    mode_cn = {"cold_schema": "新schema", "hot_handle": "热句柄", "unconstrained": "无约束", "long1000": "3500输入及1000输出"}
    case_cn = {"small": "小型FSM", "coding_agent": "Coding Agent", "large_report": "较大报告约束"}
    lines = [
        "# T04-E 本机性能与制品测量", "",
        "状态：两套独立测量报告均为PASS；数据已归档，等待用户整体审阅。本项不修改生产代码，不提交commit，不推送远端。", "",
        f"本轮完成{len(pipeline['compilation'])}次低层编译测量、{len(pipeline['runtime'])}组运行时导入与缓存测量，以及{len(http['services'])}次真实服务启动、{measured_requests}个主要HTTP测量请求。默认配置下，P4八线程热 `compile_handle` 的批均单次耗时为 {number(min(hot))}–{number(max(hot))} 微秒。", "",
        f"新schema导入是本轮明显成本：P4在并发1/4下的冷schema平均TTFT为 {number(lookup[('P4',1,'cold_schema')]['TTFT_token_event_ms']['mean'])}/{number(lookup[('P4',4,'cold_schema')]['TTFT_token_event_ms']['mean'])} ms，对应原生为 {number(lookup[('native',1,'cold_schema')]['TTFT_token_event_ms']['mean'])}/{number(lookup[('native',4,'cold_schema')]['TTFT_token_event_ms']['mean'])} ms；热句柄平均TTFT则为 {number(lookup[('P4',1,'hot_handle')]['TTFT_token_event_ms']['mean'])}/{number(lookup[('P4',4,'hot_handle')]['TTFT_token_event_ms']['mean'])} ms，对应原生 {number(lookup[('native',1,'hot_handle')]['TTFT_token_event_ms']['mean'])}/{number(lookup[('native',4,'hot_handle')]['TTFT_token_event_ms']['mean'])} ms。微秒级热句柄命中不能代表首次导入成本。", "",
        "这些本机CPU样本不能概括为固定开销或稳定加速，也不能用于判定910B3上的平均TTFT小于3秒或边云吞吐劣化小于5%；本项未执行目标设备或边云性能验收。", "",
        f"完整每schema封装实测原始尺寸为 {min(r['raw_bytes'] for r in complete):,}–{max(r['raw_bytes'] for r in complete):,} 字节，gzip9为 {min(r['gzip9_bytes'] for r in complete):,}–{max(r['gzip9_bytes'] for r in complete):,} 字节。该数字包括Grammar和Plan等完整封装；不是单独Grammar大小，也不是实际网络wire bytes。", "",
        "## 测量配置与边界", "",
        f"平台为 `{pipeline['platform']}`；一层随机模型、完整248320词表、8192上下文，CPU同步推理；未新增CPU异步平台适配。测量前功能服务和单元测试已停止，低层测量与HTTP测量按顺序独立执行。权重及实际XGrammar库摘要由原始报告绑定；本报告保留全部样本和归档SHA。", "",
        "P4、P6为公开测试双射，不能作为生产秘密；二者使用相同完整词表及模型权重。本轮测的是既有Demo的最小校验默认配置。", "",
        "| 层次 | 明确配置 | 可解释的范围 |", "| --- | --- | --- |",
        "| 低层native编译 | 每次新编译器，cache关闭，分别1/8线程。 | 从已生成Grammar到CompiledGrammar；是冷编译对照。 |",
        "| 低层mixed编译 | 规则缓存关闭、开启全冷、A后构建共享规则的B、相同A规则热重建；1/8线程，每配置至少5次。 | 原生缓存结构一致性在计时后检查；诊断不进入被测编译调用。 |",
        "| HTTP native | 原生默认8线程、原生缓存开启；未设置校验参考开关。 | 正常原生服务基线，与低层cache-off基线不是同一配置。 |",
        "| HTTP mixed | 8线程，规则缓存关闭，完整句柄LRU开启；最小校验，debug和缓存诊断关闭。 | 本轮默认Demo路径。 |",
        "| 所有HTTP | prefix caching关闭；服务上下文8192、batch token预算512、max_num_seqs=4。 | 排除共享prompt KV前缀命中；仍会受OS页缓存、CPU频率及正常队列影响。 |",
        "| 冷schema | 每服务初始化后，首次出现的完整schema键/句柄；三批各20个唯一源。 | 原生跨规则缓存可能已热，不能称所有内部缓存均冷。P6只做一批代表性交叉复核。 |",
        "| 热句柄 | 显式预热后重复相同句柄；冷schema挤出旧项后重新预热。 | 完整句柄命中；不是一次新schema编译。 |", "",
        "HTTP TTFT从客户端发送请求计时，可信输入混淆准备另记且不包含在其中。`TTFT_token_event_ms`为首次携带Token ID的SSE事件；`TTFT_visible_character_ms`为首次可呈现的还原字符。TPOT按首末Token事件时间跨度除以实际输出token数减一；保留一事件携带多个ID的数量，不把SSE包数当token数，也不将该观测称为模型内部逐token执行时长。", "",
        "## HTTP实测", "",
        "下表将各测量批的请求样本合并计算均值；吞吐使用总token数除以各批总墙钟时间，不平均不同批次的吞吐比值。p95仅在原始表中作为诊断统计；小样本不支持可靠尾延迟结论。", "",
        "| 服务 | 客户端并发 | 类型 | 请求数 | Token事件TTFT均值 ms | 首可还原字符均值 ms | TPOT均值 ms | 输出token/s | 完整schema/s |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for domain in DOMAINS:
        for concurrency in (1, 4):
            for mode in MODES:
                row = lookup[(domain, concurrency, mode)]
                means = [row[k]["mean"] if row[k] else None for k in ("TTFT_token_event_ms", "TTFT_visible_character_ms", "TPOT_ms")]
                lines.append(f"| {domain} | {concurrency} | {mode_cn[mode]} | {row['requests']} | {number(means[0])} | {number(means[1])} | {number(means[2])} | {number(row['token_per_s'], 1)} | {number(row['complete_schema_per_s'], 2)} |")
    lines += ["", "长请求的1000步输出是按 `0{1001}` 文法在达到完整结果前停止；`schema_complete=False`，完整schema吞吐记0，不能计作成功业务响应。无约束请求的完整schema吞吐不适用。长请求每组至少3个样本，并发4组使用4个请求；实际观察的引擎峰值另见资源表。", "",
              "![HTTP平均TTFT](results/task04e/http_ttft.png)", "", "图1：短请求的平均Token事件TTFT。P4和原生每单元3批×20请求；P6每单元1批×20请求，样本量不同。", "",
              "| Profile | 并发 | 类型 | 平均TTFT变化 | 输出token吞吐变化 |", "| --- | --- | --- | --- | --- |"]
    for profile, concurrency, mode, ttft, rate in ratio_rows:
        lines.append(f"| {profile} | {concurrency} | {mode_cn[mode]} | {ttft:+.1f}% | {rate:+.1f}% |")
    lines += ["", "上述百分比是当前样本之比，不提供因果置信区间；服务依次启动、固定工作负载和有限次数仍可能包含系统噪声。", "",
              "### 包含可信输入准备的独立补充", "",
              f"另实测{sum(r['requests'] for r in derived['trusted_frontend'])}个P4请求，每个请求在 `prepare_text` 之前开始计时，直到HTTP返回及输出还原。下表直接汇总同一请求的实测时钟，未将独立测量均值相加；不并入前述HTTP-only基线表。可信前端已初始化，关闭资源探针，包含prompt转换、envelope及请求序列化，不包含Grammar制品准备或服务启动。", "",
              "| 并发 | 类型 | 请求数 | 输入准备均值 ms | 开始至HTTP发送均值 ms | HTTP-only TTFT均值 ms | 含准备TTFT均值 ms | 含准备首还原字符均值 ms | 含准备完整延迟均值 ms |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in derived["trusted_frontend"]:
        fields = ("trusted_input_preparation_ms", "trusted_start_to_HTTP_dispatch_ms", "TTFT_token_event_ms", "trusted_e2e_TTFT_token_event_ms", "trusted_e2e_TTFT_visible_character_ms", "trusted_e2e_latency_ms")
        values = [row[key]["mean"] if row[key] else None for key in fields]
        lines.append(f"| {row['concurrency']} | {mode_cn[row['mode']]} | {row['requests']} | " + " | ".join(number(value) for value in values) + " |")
    lines += ["", "此补充的两种TTFT共享同一次HTTP请求，二者之差对应请求自身的发送前耗时。长请求仍为合法前缀截断；完整延迟表示请求耗时，不表示完成schema。单批小样本只作范围观察。", "",
              "| 服务 | 客户端并发 | 进程启动至ready ms | 首条约束请求TTFT ms |", "| --- | --- | --- | --- |"]
    for row in http["services"]:
        first = row["first_grammar_request_including_profile_initialization"]
        lines.append(f"| {row['domain']} | {row['concurrency']} | {number(row['startup_to_ready_ms'])} | {number(first['TTFT_token_event_ms'])} |")
    lines += ["", "每服务只测一次启动和首次约束请求，后者包含该服务首次profile初始化及首次编译；它们不混入上面的冷schema/热句柄重复样本，不能据此给出可靠启动分位数。", "",
              "## 编译与导入", "",
              "低层表为墙钟时间中位数，单位ms；native列明确关闭缓存。规则热重建仍执行真实编译入口，与完整 `compile_handle` 热命中不同。共享规则B在预热A后构建；命中计数在计时外读取。其余四列构建A，B与A不是相同约束，不能直接用共享B与缓存关A的差值归因缓存收益；严格同B的开关对照见既有T03规则缓存报告。", "",
              "| Profile | 约束 | 线程 | native冷编译 | mixed缓存关 | mixed缓存开全冷 | 共享规则B | 规则热重建A |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    comp = {(r["profile"], r["case"], r["threads"], r["mode"]): r for r in derived["compile_groups"]}
    for profile in ("P4", "P6"):
        for case in CASES:
            for threads in (1, 8):
                vals = [comp[(profile, case, threads, mode)]["wall_ms"]["median"] for mode in ("native", "off", "cold_on", "shared_rule", "warm_rule")]
                lines.append(f"| {profile} | {case_cn[case]} | {threads} | " + " | ".join(number(v) for v in vals) + " |")
    lines += ["", "完整运行时入口下的默认P4八线程、规则缓存关闭结果如下。构造、首次句柄导入、热命中及真实LRU淘汰后重编译分别测量；它们不可当成同一个延迟指标。", "",
              "| 约束 | 构造中位数 ms | 首次compile_handle中位数 ms | 热批均单次均值 µs | 五个批均范围 µs | 淘汰重编译中位数 ms |", "| --- | --- | --- | --- | --- | --- |"]
    for row in pipeline["runtime"]:
        if row["profile"] == "P4" and row["threads"] == 8 and not row["rule_cache"]:
            h = row["hot_handle_batch_mean_per_call"]
            lines.append(f"| {case_cn[row['case']]} | {number(metric(row,'constructor'))} | {number(metric(row,'first_handle'))} | {number(h['mean_ms']*1000)} | {number(h['min_ms']*1000)}–{number(h['max_ms']*1000)} | {number(metric(row,'actual_LRU_eviction_recompile'))} |")
    lines += ["", "热句柄每组测5批，每批1000次调用；记录的是5个“批总耗时÷1000”。其范围或p95描述的是批均值分布，不能写成单次调用p95，更不能当作HTTP TTFT。", "",
              "HTTP冷请求还经过API服务前端准入、engine进程自己的首次schema快照、请求调度及模型推理。`validate_mixed_handle`与 `compile_handle`分别调用各进程本地 `_ArtifactRegistry.snapshot`，不是跨进程共享同一个Python快照。因此HTTP的137/310ms量级与低层约60ms首次 `compile_handle` 不能直接相减后归因C++编译；当前约3MB Plan的读盘、JSON解析、规范化和绑定也在相关调用路径中。本轮没有跨进程分布式trace，以上是代码路径的成本来源分析，未测各项在HTTP差值中的精确占比，也未新增性能优化生产改动。", "",
              "![热句柄批均耗时](results/task04e/hot_handle_batches.png)", "", "图2：热句柄批均单次耗时。柱为五个批均值的均值，误差线为这五个值的最小至最大范围。", "",
              "## 离线阶段及在线导入分解", "",
              "| Profile | 约束 | 新进程总墙钟 ms | 其中完整生产build调用 ms | 子进程峰值RSS MiB |", "| --- | --- | --- | --- | --- |"]
    for row in pipeline["cold_producer_processes"]:
        lines.append(f"| {row['profile']} | {case_cn[row['case']]} | {number(row['fresh_interpreter_wall_including_imports']['wall_ms'])} | {number(row['production_build_call']['wall_ms'])} | {number(row['peak_RSS_bytes']/2**20,1)} |")
    lines += ["", "新进程总墙钟包括解释器导入及退出等成本；`production_build_call`调用未修改的完整制品生成器，包括原资产/TI初始化、前端、Plan、转译、绑定和落盘。这里只隔离了新Python进程，未清空OS文件页缓存，不是冷磁盘I/O测量。每约束的新进程测量只有一次，不报告其可靠分位数。父进程等待期间的CPU时间不能替代子进程CPU时间。", "",
              "以下是P4在已初始化可信上下文后的分阶段中位数；各阶段用于定位成本，不应简单相加冒充完整冷启动。", "",
              "| 约束 | 原生语义前端 ms | 优化Grammar与Plan导出 ms | Grammar字节转译 ms | Plan字节转译 ms | Grammar序列化 ms | Plan序列化 ms | 完整封装持久写入 ms |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    phase_fields = ("native_semantic_frontend", "optimized_Grammar_Plan_export", "Grammar_byte_translation", "Plan_byte_translation", "mixed_Grammar_serialize", "mixed_Plan_serialize", "envelope_durable_write")
    for row in pipeline["phases"]:
        if row["profile"] == "P4" and row["case"] in CASES:
            values = [describe(v["wall_ms"] for v in row["samples"][field])["median"] for field in phase_fields]
            lines.append(f"| {case_cn[row['case']]} | " + " | ".join(number(v) for v in values) + " |")
    lines += ["", "在线导入额外分开记录profile读盘/解析/绑定、schema快照、TokenizerInfo反序列化、compiler构造、Grammar反序列化和原生Plan加载/索引/缓存构建。原生Plan索引与缓存构建共享一个不可拆分的native调用；Python `json.loads(plan)` 是独立诊断，不能声称等于C++真实索引耗时。详见归档JSON的 `online_import_diagnostics`。", "",
              "## 完整制品尺寸", "",
              "| Profile | 约束 | 原始完整封装 bytes | gzip1 bytes | gzip9 bytes | gzip9比例 |", "| --- | --- | --- | --- | --- | --- |"]
    for row in complete:
        lines.append(f"| {row['profile']} | {case_cn[row['case']]} | {row['raw_bytes']:,} | {row['gzip1_bytes']:,} | {row['gzip9_bytes']:,} | {row['gzip9_bytes']/row['raw_bytes']:.1%} |")
    lines += ["", "完整封装的压缩及解压成本如下，均为三次墙钟中位数；不能只比较压缩尺寸而忽略CPU时间。JSON解析列针对未压缩完整封装，同样测三次。", "",
              "| Profile | 约束 | gzip1 ms | gunzip1 ms | gzip9 ms | gunzip9 ms | JSON解析 ms |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in complete:
        values = [row["samples"][key]["median_ms"] for key in ("gzip1", "gunzip1", "gzip9", "gunzip9")]
        values.append(row["json_parse"]["median_ms"])
        lines.append(f"| {row['profile']} | {case_cn[row['case']]} | " + " | ".join(number(value) for value in values) + " |")
    lines += ["", "为便于后续边云划分，下面单列文法及构建计划。所有数字来自同一套实际封装，单位bytes；混淆Grammar只是其中一项，不足以代表当前Demo的全量输入。", "",
              "| Profile | 约束 | 原Grammar | 混淆Grammar | 混淆Grammar gzip9 | 混淆Plan | 混淆Plan gzip9 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    artifacts = {(r["profile"], r["case"], r["name"]): r for r in pipeline["artifacts"]}
    for profile in ("P4", "P6"):
        for case in CASES:
            original = artifacts[(profile, case, "original_Grammar")]
            grammar = artifacts[(profile, case, "mixed_Grammar")]
            plan = artifacts[(profile, case, "mixed_Plan")]
            values = (original["raw_bytes"], grammar["raw_bytes"], grammar["gzip9_bytes"], plan["raw_bytes"], plan["gzip9_bytes"])
            lines.append(f"| {profile} | {case_cn[case]} | " + " | ".join(f"{v:,}" for v in values) + " |")
    lines += ["", "![完整封装尺寸](results/task04e/complete_envelope_sizes.png)", "", "图3：完整封装直接压缩的测量值。字段分别压缩后的尺寸之和不能替代这个数字。", "",
              "原始/混淆Grammar、原始/混淆Plan、Plan的sorted IDs/trie/ASCII集合/intervals/observers、CompiledGrammar诊断序列化及共享tokenizer部署文件均分别测量，见 `artifact_sizes.csv`。CompiledGrammar诊断序列化大小不是当前传输协议，也不是matcher或缓存的实际内存占用。所有gzip设置固定level1/9及mtime=0，并测压缩、解压和JSON解析；完整原始样本保留。", "",
              "共享部署JSON制品列在下表；它们按profile准备，可由多个schema使用，不计入每schema完整封装。这里只测部署目录的5个JSON文件，不包含模型权重；gzip列是每个文件独立压缩的结果，不代表将整个目录打包压缩后的大小。", "",
              "| Profile | 文件 | 原始 bytes | 独立gzip1 bytes | 独立gzip9 bytes |", "| --- | --- | --- | --- | --- |"]
    for row in pipeline["artifacts"]:
        if row["case"] == "shared_deployment":
            lines.append(f"| {row['profile']} | `{row['name']}` | {row['raw_bytes']:,} | {row['gzip1_bytes']:,} | {row['gzip9_bytes']:,} |")
    lines += ["", "各profile共享部署的5个原始JSON文件总字节数见 `shared_deployment_summary.csv`；其中逐文件gzip相加明确标为分别传输的尺寸之和，不替代联合封装测量。", "",
              "## 逐token操作与资源观察", "",
              "| Profile | 域 | fill mask中位数 µs | accept中位数 µs | CPU mask应用中位数 µs | 输出载体中位数 µs | 逆映射还原中位数 µs | timer空调用中位数 µs |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in pipeline["token_operations"]:
        values = [row["samples"].get(name, {}).get("median_ms") for name in ("fill_mask", "accept", "mask_apply_cpu", "output_carrier", "restore", "timer_noop")]
        lines.append(f"| {row['profile']} | {row['domain']} | " + " | ".join(number(v*1000 if v is not None else None) for v in values) + " |")
    lines += ["", "逐token测量使用真实无限FSM `0+`，每项1000次；mask应用前在计时外重置logits，模拟新一轮模型输出。timer成本原样保留且没有扣减；这些是CPU原语测量，不是GPU/NPU采样器性能。", "",
              "| 服务 | 并发 | 类型 | 引擎running峰值 | waiting峰值 | 观测进程树RSS峰值 MiB | 同PID累计CPU增量 s | 探针累计耗时 ms |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        lines.append(f"| {row['domain']} | {row['concurrency']} | {mode_cn[row['mode']]} | {number(row['observed_running_peak'],0)} | {number(row['observed_waiting_peak'],0)} | {number(row['observed_tree_RSS_peak_bytes']/2**20,1)} | {number(row['same_pid_process_tree_CPU_delta_s'],2)} | {number(row['probe_total_ms'],2)} |")
    lines += ["", f"探针记录错误数量为{probe_errors}；完整错误类型保留在JSON。RSS峰值来自轮询观测，每次读取后等待50ms，可能漏过更短峰值。进程树RSS相加可能重复计算共享页；CPU增量仅对前后都存在的同一PID求差，不估算已退出进程。低层进程RSS还包含可信oracle及临时对象；规则缓存统计的估算字节、序列化制品尺寸和进程RSS是三种不同量。", "",
              "Probe on/off配对诊断另外执行，并改变两个并发组的先后顺序，记录TTFT、吞吐及探针耗时。它用于暴露观察开销，不是随机化因果实验；主要HTTP结果仍包含实际探针开销，没有把开关差值机械扣除。", "",
              "| 服务 | 并发 | 类型 | 探针 | 请求数 | TTFT均值 ms | 输出token/s |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in http["probe_calibration"]:
        lines.append(f"| {row['domain']} | {row['concurrency']} | {mode_cn[row['mode']]} | {'开' if row['probe_enabled'] else '关'} | {len(row['samples'])} | {number(row['summary']['TTFT_token_event_ms']['mean'])} | {number(row['summary']['token_per_s'],1)} |")
    lines += ["", "## 复现及归档", "",
              "先按[T04-A复现说明](task04a_context_length.md)准备8192小模型及P4/P6部署，并确认该轮 `inputs.json` 实际路径。以下示例复用已验收T04-A输入，从新目录生成本项制品，然后串行运行两套测量。输入准备为每profile生成68个不同Grammar制品，共136个；与未修改的生产生成器对照后才继续。准备与结果目录均必须为新目录。", "",
              "先停止功能测试和其他推理服务；在仓库根目录运行：", "",
              "```sh", 'export PYTHONPATH="$PWD/src:$PWD/tests:$PWD/scripts:$PWD/artifacts/t03/vendor/vllm:$PWD/artifacts/t03/vendor/xgrammar/python"', 'export DYLD_LIBRARY_PATH="$PWD/artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"', 'export MIXED_TOKENIZER_SOURCE_DIR="$PWD/artifacts/handoff-source"', "unset PYTHONOPTIMIZE",
              ".venv-t03/bin/python scripts/benchmark_task04_pipeline.py prepare \\", "  --manifest artifacts/t04a/e2e-run2/inputs.json \\", "  --output artifacts/t04e/inputs-reproduction",
              ".venv-t03/bin/python scripts/benchmark_task04_pipeline.py measure \\", "  --inputs artifacts/t04e/inputs-reproduction/inputs.json \\", "  --output artifacts/t04e/pipeline-reproduction --trials 5",
              ".venv-t03/bin/python scripts/benchmark_task04_http.py \\", "  --inputs artifacts/t04e/inputs-reproduction/inputs.json \\", "  --output artifacts/t04e/http-reproduction", "```", "",
              "两份状态均PASS后，用bundled Python生成本报告和图；整理器拒绝RUNNING/FAIL输入。", "",
              "```sh", "PYTHONPATH=../report/work/deps MPLCONFIGDIR=../report/work/t04e-matplotlib \\", "  /Users/chuwenjie/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \\", "  scripts/summarize_task04_performance.py \\", "  --pipeline artifacts/t04e/pipeline-run1/measurements.json \\", "  --http artifacts/t04e/http-run1/http.json", "```", "",
              "归档入口：[review-manifest.json](results/task04e/review-manifest.json)。原始JSON按原字节gzip归档并保留解压后SHA；原始编译/HTTP CSV、汇总CSV、图PNG/SVG均可编辑或重算。报告不删除异常样本、不合并失败轮次，不以结果图替代原始样本。", "",
              "尚未测量或不能外推的范围包括真实27B权重、混合注意力、多模态、thinking、MTP、设备异步、多卡/NPU和边云传输；本机结果只提供后续拆分设计所需的测量字段与本机参考值。", ""]
    if (output / "queue-notes.md").is_file():
        lines += ["## 独立补充：同编译器多schema排队", "",
                  "另行完成[真实编译器队列诊断](results/task04e/queue-notes.md)，原始数据见 [queue-summary.json](results/task04e/queue-summary.json)。该补充验证同一实例的锁仍使多schema编译串行，热句柄也会等待正在持锁的冷编译；8个原生编译线程并不代表8个schema并行。100次冷构建、100次热身份检查及100次原生adaptive cache全字段比较通过，未发现状态串扰。", "",
                  "队列等待测量带锁代理探针和显式同步，成本及人工handoff单独记录。它没有新增HTTP请求或完整Matcher位图比较，不能加入上述861个HTTP或功能验收mask计数，也不能替代无锁探针的微秒级热句柄测量。", ""]
    return "\n".join(lines)


def run(args) -> None:
    pipeline = json.loads(args.pipeline.read_text())
    http = json.loads(args.http.read_text())
    if pipeline.get("status") != "PASS" or http.get("status") != "PASS":
        raise ValueError("Both benchmark reports must be final PASS before generating deliverables")
    if pipeline["trials"] < 5 or not pipeline["compilation"] or not http["phases"]:
        raise ValueError("Required performance samples are missing")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    queue_path = output / "queue-summary.json"
    if queue_path.exists() and json.loads(queue_path.read_text()).get("status") != "PASS":
        raise ValueError("Optional queue appendix must be final PASS")
    for name, path in (("pipeline", args.pipeline), ("http", args.http)):
        (output / f"{name}-raw.json.gz").write_bytes(gzip.compress(path.read_bytes(), compresslevel=9, mtime=0))
    for src, name in ((args.pipeline.parent / "compile_samples.csv", "compile_samples.csv"),
                      (args.http.parent / "request_samples.csv", "request_samples.csv")):
        if not src.is_file():
            raise ValueError(f"Missing raw CSV: {src}")
        (output / name).write_bytes(src.read_bytes())
    derived = {"status": "PASS", "http_pooled": pooled_http(http["phases"]),
               "compile_groups": compile_groups(pipeline["compilation"]),
               "trusted_frontend": trusted_frontend_groups(http["trusted_frontend_end_to_end"]),
               "pipeline_source": str(args.pipeline.resolve()), "http_source": str(args.http.resolve())}
    if len(derived["http_pooled"]) != 24:
        raise ValueError("Expected all 3 domains × 2 concurrencies × 4 HTTP workloads")
    (output / "summary.json").write_text(json.dumps(derived, ensure_ascii=False, indent=2) + "\n")
    http_csv = []
    for row in derived["http_pooled"]:
        flat = {key: row[key] for key in ("domain", "concurrency", "mode", "batches", "requests", "elapsed_s", "token_per_s", "finished_request_per_s", "complete_schema_per_s", "observed_running_peak", "observed_tree_RSS_peak_bytes")}
        for key in ("TTFT_token_event_ms", "TTFT_visible_character_ms", "TPOT_ms", "latency_ms"):
            for statistic in ("n", "mean", "median", "min", "max", "p95_diagnostic"):
                flat[key + "_" + statistic] = row[key][statistic] if row[key] else None
        http_csv.append(flat)
    dump_csv(output / "http_summary.csv", http_csv)
    trusted_csv = []
    for group in http["trusted_frontend_end_to_end"]:
        for sample in group["samples"]:
            trusted_csv.append({"domain": group["domain"], "concurrency": group["concurrency"], "mode": group["mode"],
                                **{key: sample[key] for key in ("prompt_tokens", "token_count", "schema_complete", "TTFT_token_event_ms", "trusted_input_preparation_ms", "trusted_start_to_HTTP_dispatch_ms", "trusted_e2e_TTFT_token_event_ms", "trusted_e2e_TTFT_visible_character_ms", "trusted_e2e_latency_ms")}})
    dump_csv(output / "trusted_frontend_samples.csv", trusted_csv)
    dump_csv(output / "artifact_sizes.csv", [{key: row[key] for key in ("profile", "case", "name", "raw_bytes", "gzip1_bytes", "gzip9_bytes")} for row in pipeline["artifacts"]])
    dump_csv(output / "artifact_processing.csv", [
        {"profile": row["profile"], "case": row["case"], "name": row["name"],
         **{key + "_median_ms": row["samples"][key]["median_ms"] for key in ("gzip1", "gunzip1", "gzip9", "gunzip9")},
         "json_parse_median_ms": row["json_parse"]["median_ms"]}
        for row in pipeline["artifacts"]])
    shared_rows = []
    for profile in ("P4", "P6"):
        entries = [r for r in pipeline["artifacts"] if r["profile"] == profile and r["case"] == "shared_deployment"]
        shared_rows.append({"profile": profile, "JSON_files": len(entries), "raw_JSON_files_total_bytes": sum(r["raw_bytes"] for r in entries),
                            "individual_gzip1_files_sum_bytes_NOT_joint_archive": sum(r["gzip1_bytes"] for r in entries),
                            "individual_gzip9_files_sum_bytes_NOT_joint_archive": sum(r["gzip9_bytes"] for r in entries)})
    dump_csv(output / "shared_deployment_summary.csv", shared_rows)
    produced = plots(output, derived["http_pooled"], pipeline)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(markdown(pipeline, http, derived, output))
    manifest = {"task": "T04-E", "status": "COMPLETE_PENDING_USER_REVIEW",
                "input_sha256": {str(p.resolve()): sha(p) for p in (args.pipeline, args.http)},
                "script_sha256": sha(Path(__file__)),
                "raw_json_gzip_is_lossless": True,
                "measurements_are_local_CPU_only": True,
                "actual_library": http["actual_library"],
                "primary_HTTP_requests": sum(row["requests"] for row in derived["http_pooled"]),
                "probe_calibration_requests": sum(len(row["samples"]) for row in http["probe_calibration"]),
                "trusted_frontend_requests": sum(len(row["samples"]) for row in http["trusted_frontend_end_to_end"]),
                "compiled_samples": len(pipeline["compilation"]),
                "service_log_sha256": {row["log"]: sha(Path(row["log"])) for row in http["services"]},
                "figure_paths": [str(p) for p in produced],
                "files_sha256": {p.name: sha(p) for p in output.iterdir() if p.is_file() and p.name != "review-manifest.json"},
                "report_sha256": sha(args.report)}
    for name, source in (("pipeline", args.pipeline), ("http", args.http)):
        if gzip.decompress((output / f"{name}-raw.json.gz").read_bytes()) != source.read_bytes():
            raise AssertionError("archived raw JSON differs")
    (output / "review-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "report": str(args.report), "figures": len(produced) // 2,
                      "primary_HTTP_requests": manifest["primary_HTTP_requests"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--http", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/results/task04e")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/task04e_performance.md")
    run(parser.parse_args())
