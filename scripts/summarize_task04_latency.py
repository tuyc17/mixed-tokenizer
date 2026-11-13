"""Summarize new T04 latency evidence without editing the historical reports.

Only final PASS inputs are accepted. TTFT decomposition uses matched batch means
and actual server histogram deltas, so its identity closes algebraically. Its
signed differences are observation intervals, not causal function attribution.
Probe intervals and the native middleware ABA control remain separate evidence.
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
PARTS = ("trusted_preparation", "request_setup", "HTTP_minus_server",
         "server_minus_queue_prefill", "queue", "prefill")
PART_NAMES = ("可信输入准备", "请求构造", "HTTP与服务端TTFT之差", "服务端其余观察区间", "排队区间", "prefill区间")
HANDLE = "mixed_tokenizer.grammar_runtime.MixedGrammarCompiler.compile_handle"
BYTE_COMPILE = "xgrammar.compiler.GrammarCompiler.compile_optimized_byte_grammar"
SNAPSHOT = "mixed_tokenizer.grammar_runtime._ArtifactRegistry.snapshot"
VALIDATE = "mixed_tokenizer.grammar_runtime.validate_mixed_handle"
INPUT_PROCESSOR = "vllm.v1.engine.input_processor.InputProcessor.process_inputs"
BACKEND_COMPILE = "vllm.v1.structured_output.backend_xgrammar.XgrammarBackend.compile_grammar"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean(samples, field):
    values = [s[field] for s in samples if s[field] is not None]
    return statistics.mean(values) if values else None


def fmt(value, places=3):
    return "—" if value is None else f"{value:,.{places}f}"


def histogram_mean_ms(histogram, name, count):
    actual = histogram[f"vllm:{name}_count"]
    if actual != count:
        raise AssertionError(f"unmatched histogram population {name}: {actual} != {count}")
    return histogram[f"vllm:{name}_sum"] * 1000 / count


def aggregate(phases):
    samples = [sample for p in phases for sample in p["samples"]]
    n = len(samples)
    hist = defaultdict(float)
    for phase in phases:
        for name, value in phase["histogram_deltas"].items():
            hist[name] += value
    http = mean(samples, "HTTP_TTFT_ms")
    server = histogram_mean_ms(hist, "time_to_first_token_seconds", n)
    queue = histogram_mean_ms(hist, "request_queue_time_seconds", n)
    prefill = histogram_mean_ms(hist, "request_prefill_time_seconds", n)
    intervals = dict(zip(PARTS, (
        mean(samples, "input_preparation_ms"), mean(samples, "request_setup_ms"),
        http - server, server - queue - prefill, queue, prefill), strict=True))
    trusted = mean(samples, "trusted_TTFT_ms")
    if abs(sum(intervals.values()) - trusted) > 1e-6:
        raise AssertionError("same-population TTFT identity did not close")
    decode_tokens = sum(s["output_tokens"] - 1 for s in samples)
    assert hist["vllm:request_decode_time_seconds_count"] == n
    return {"requests": n, "batches": len(phases), "HTTP_TTFT_mean_ms": http,
            "trusted_TTFT_mean_ms": trusted,
            "trusted_first_visible_mean_ms": mean(samples, "trusted_first_visible_ms"),
            "server_TTFT_mean_ms": server, "intervals_ms": intervals,
            "HTTP_TPOT_mean_ms": mean(samples, "TPOT_ms"),
            "server_decode_TPOT_ms": hist["vllm:request_decode_time_seconds_sum"] * 1000 / decode_tokens if decode_tokens else None,
            "client_SSE_json_ms_per_request": mean(samples, "client_SSE_json_ms"),
            "client_restore_ms_per_request": mean(samples, "client_restore_ms"),
            "generated_tokens": sum(s["output_tokens"] for s in samples),
            "elapsed_s": sum(p["elapsed_s"] for p in phases),
            "histogram_deltas": dict(hist),
            "identity_error_ms": sum(intervals.values()) - trusted}


def main_groups(main):
    groups = defaultdict(list)
    order_groups = defaultdict(list)
    for phase in main["phases"]:
        key = (phase["domain"], phase["mode"], phase["length"], phase["concurrency"], phase["budget"])
        groups[key].append(phase)
        order_groups[(phase["service"], *key)].append(phase)
    rows = [{**dict(zip(("domain", "mode", "length", "concurrency", "budget"), key, strict=True)),
             **aggregate(phases)} for key, phases in sorted(groups.items())]
    order = [{**dict(zip(("service", "domain", "mode", "length", "concurrency", "budget"), key, strict=True)),
              **aggregate(phases)} for key, phases in sorted(order_groups.items())]
    return rows, order


def differences(rows):
    lookup = {(r["domain"], r["mode"], r["length"], r["concurrency"], r["budget"]): r for r in rows}
    result = []
    for row in rows:
        if row["domain"] != "P4":
            continue
        baseline = lookup[("native", row["mode"], row["length"], row["concurrency"], row["budget"])]
        delta = row["trusted_TTFT_mean_ms"] - baseline["trusted_TTFT_mean_ms"]
        contribution = {key: row["intervals_ms"][key] - baseline["intervals_ms"][key] for key in PARTS}
        assert abs(sum(contribution.values()) - delta) < 1e-6
        # A small or negative denominator cannot support a useful "slowdown
        # share". Keep signed milliseconds in every case; only disclose ratios
        # for a net positive change exceeding both explicit thresholds.
        report_ratio = delta > 1.0 and delta > .05 * baseline["trusted_TTFT_mean_ms"]
        result.append({"mode": row["mode"], "length": row["length"], "concurrency": row["concurrency"], "budget": row["budget"],
                       "native_trusted_TTFT_ms": baseline["trusted_TTFT_mean_ms"],
                       "mixed_trusted_TTFT_ms": row["trusted_TTFT_mean_ms"], "delta_ms": delta,
                       "interval_deltas_ms": contribution,
                       "signed_interval_percent_of_net_delta": {k: 100 * v / delta for k, v in contribution.items()} if report_ratio else None,
                       "ratio_policy": "only net delta >1 ms AND >5% native; signed observational ratios, not causal shares"})
    return result


def probe_evidence(probe):
    hot = []
    cold_groups = defaultdict(lambda: defaultdict(int))
    runtime = []
    cold_phases = defaultdict(list)
    for phase in probe["phases"]:
        delta = phase["probe_delta"]
        if phase["domain"] == "P4" and phase["mode"].startswith("hot_"):
            n = len(phase["samples"])
            handle = delta.get(HANDLE, {}).get("count", 0)
            compiled = delta.get(BYTE_COMPILE, {}).get("count", 0)
            if handle != n or compiled != 0:
                raise AssertionError("hot handle evidence does not match the request population")
            hot.append({"length": phase["length"], "concurrency": phase["concurrency"],
                        "mode": phase["mode"], "batch": phase["batch"],
                        "requests": n, "compile_handle_calls": handle, "native_byte_compile_calls": compiled})
        if phase["mode"] == "cold_schema":
            cold_phases[(phase["domain"], phase["length"])].append(phase)
            for label, values in delta.items():
                target = cold_groups[(phase["domain"], phase["length"], label)]
                for field in ("count", "inclusive_ns", "exclusive_ns"):
                    target[field] += values[field]
        if phase["mode"] == "hot_decode_1000":
            runtime.append({"domain": phase["domain"], "length": phase["length"],
                            "concurrency": phase["concurrency"], "requests": len(phase["samples"]),
                            "probe_delta": delta})
    cold = [{"domain": domain, "length": length, "label": label, **dict(values)}
            for (domain, length, label), values in sorted(cold_groups.items())]
    processes = []
    for service in probe["services"]:
        for record in service["final_probe"]["processes"]:
            stats = record["stats"]
            if any(row.get("exceptions") for row in stats.values()):
                raise AssertionError("profiling observed an exception")
            role = ("API" if stats.get(VALIDATE, {}).get("count", 0) else
                    "engine" if stats.get(HANDLE, {}).get("count", 0) else "other")
            processes.append({"domain": service["domain"], "pid": record["pid"],
                              "role_inferred_from_called_methods": role, "stats": stats,
                              "installed": record["installed"]})
    cold_partition = []
    for length in (64, 3500):
        domains = {}
        for domain in ("native", "P4"):
            phases = cold_phases[(domain, length)]
            samples = [s for p in phases for s in p["samples"]]
            n = len(samples)
            spans = {}
            for name, label in (("API_InputProcessor", INPUT_PROCESSOR), ("engine_backend_compile", BACKEND_COMPILE)):
                calls = sum(p["probe_delta"].get(label, {}).get("count", 0) for p in phases)
                if calls != n:
                    raise AssertionError(f"cold parent-span population mismatch: {domain}/{label}")
                spans[name] = sum(p["probe_delta"][label]["inclusive_ns"] for p in phases) / n / 1e6
            http_ms = mean(samples, "HTTP_TTFT_ms")
            spans["other_observed_interval"] = http_ms - sum(spans.values())
            domains[domain] = {"requests": n, "HTTP_TTFT_ms": http_ms, "intervals_ms": spans}
        delta = domains["P4"]["HTTP_TTFT_ms"] - domains["native"]["HTTP_TTFT_ms"]
        differences_ms = {key: domains["P4"]["intervals_ms"][key] - domains["native"]["intervals_ms"][key]
                          for key in domains["native"]["intervals_ms"]}
        assert abs(sum(differences_ms.values()) - delta) < 1e-6
        cold_partition.append({"length": length, "concurrency": 1, "domains": domains,
                               "delta_HTTP_TTFT_ms": delta, "interval_deltas_ms": differences_ms,
                               "signed_percent_of_delta": {key: 100 * value / delta for key, value in differences_ms.items()}
                               if delta > 1 and delta > .05 * domains["native"]["HTTP_TTFT_ms"] else None})
    return {"mixed_hot_batches": hot, "cold_exclusive_spans": cold,
            "cold_HTTP_parent_partition": cold_partition,
            "long_decode_diagnostics": runtime, "final_process_totals": processes,
            "per_batch_entry_tags_available": False,
            "per_batch_PID_deltas_available": False}


def old_evidence(old):
    trusted = []
    for group in old["trusted_frontend_end_to_end"]:
        if group["mode"] != "long1000":
            continue
        samples = group["samples"]
        prep = mean(samples, "trusted_input_preparation_ms")
        dispatch = mean(samples, "trusted_start_to_HTTP_dispatch_ms")
        trusted.append({"concurrency": group["concurrency"], "requests": len(samples),
                        "preparation_ms": prep, "setup_ms": dispatch - prep,
                        "HTTP_TTFT_ms": mean(samples, "TTFT_token_event_ms"),
                        "trusted_TTFT_ms": mean(samples, "trusted_e2e_TTFT_token_event_ms"),
                        "trusted_first_visible_ms": mean(samples, "trusted_e2e_TTFT_visible_character_ms"),
                        "per_request_trusted_TTFT_ms": [s["trusted_e2e_TTFT_token_event_ms"] for s in samples]})
    mixed_main = [{"concurrency": phase["concurrency"],
                   "per_request_HTTP_TTFT_ms": [s["TTFT_token_event_ms"] for s in phase["samples"]]}
                  for phase in old["phases"] if phase["domain"] == "P4" and phase["mode"] == "long1000"]
    return {"trusted_supplement": trusted, "P4_original_main_long": mixed_main}


def csv_write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(output, grouped, deltas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "axes.spines.right": False, "axes.spines.top": False})
    files = []

    def save(fig, name):
        for suffix in ("png", "svg"):
            path = output / f"{name}.{suffix}"
            fig.savefig(path, dpi=170, bbox_inches="tight")
            files.append(path)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for axis, concurrency in zip(axes, (1, 4), strict=True):
        for domain, color in (("native", "#34699a"), ("P4", "#d27b35")):
            selected = sorted((r for r in grouped if r["mode"] == "hot_TTFT_one_token" and r["domain"] == domain and r["concurrency"] == concurrency), key=lambda r: r["length"])
            axis.plot([r["length"] for r in selected], [r["trusted_TTFT_mean_ms"] for r in selected], "o-", label=domain, color=color)
        axis.set_title(f"Client concurrency {concurrency}")
        axis.set_xlabel("Actual input Token IDs")
        axis.set_ylabel("Mean TTFT including trusted preparation (ms)")
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Local CPU ABBA — hot Grammar, one output token, no tracing hooks")
    save(fig, "latency_hot_ttft")
    selected = next(r for r in deltas if r["mode"] == "hot_TTFT_one_token" and r["length"] == 3500 and r["concurrency"] == 4)
    values = [selected["interval_deltas_ms"][key] for key in PARTS]
    labels = ("Trusted preparation", "Request construction", "HTTP minus server TTFT", "Other server interval", "Queue interval", "Prefill interval")
    fig, axis = plt.subplots(figsize=(10.5, 4.4), constrained_layout=True)
    axis.barh(np.arange(6), values, color=["#d27b35" if v >= 0 else "#34699a" for v in values])
    axis.set_yticks(np.arange(6), labels)
    axis.invert_yaxis()
    axis.axvline(0, color="#444", lw=.8)
    axis.set_xlabel("P4 minus native interval mean (ms; signed)")
    axis.set_title(f"3500 inputs, concurrency 4, one output — net TTFT difference {selected['delta_ms']:.3f} ms")
    axis.grid(axis="x", alpha=.2)
    fig.text(.5, -.025, "Observed interval identity; not causal attribution to JSON, C++ compilation or model kernels", ha="center", fontsize=9)
    save(fig, "latency_signed_intervals")
    return files


def report_text(data, guard, output):
    groups = data["main_groups"]
    lookup = {(r["domain"], r["mode"], r["length"], r["concurrency"]): r for r in groups}
    focus = [r for r in data["differences"] if r["mode"] == "hot_TTFT_one_token" and r["length"] == 3500]
    lines = ["# T04 延迟归因补充：热缓存、分段时钟与middleware控制", "",
             "结论：旧42.953/118.507ms都是3500个输入Token，差别是客户端并发1/4，并不是两个输入长度的编译时延。Grammar编译接口不接收prompt；本轮热格实际进入native混淆编译的次数为0。输入增长会增加输入处理与prefill工作，不能据TTFT随输入增长认定Grammar重新编译。", "",
             "本轮对齐热Grammar、输入长度和输出预算后分别测量可信输入准备、服务前端、排队、prefill及decode。所有数据来自本机CPU随机参数小模型；没有修改生产算法，也没有覆盖910B、MTP或边云部署。历史T04-E报告及原始数据保持不变。", "",
             f"无探针ABBA共{data['main_requests']}个测量请求，独立profiling共{data['probe_requests']}个测量请求，原生middleware ABA共{guard['main_requests']}个测量请求。预热不并入这些样本；原始逐批数据和所有测量脚本摘要均归档。", "",
             "| 3500输入、1输出 | 原生含准备TTFT ms | P4含准备TTFT ms | P4−原生 ms |", "| --- | --- | --- | --- |"]
    for row in focus:
        lines.append(f"| 并发{row['concurrency']} | {fmt(row['native_trusted_TTFT_ms'])} | {fmt(row['mixed_trusted_TTFT_ms'])} | {row['delta_ms']:+.3f} |")
    lines += ["", "## 一、无探针ABBA：同长度、同schema、同预算", "",
              "服务顺序为原生A1→混淆B1→混淆B2→原生A2；所有请求使用 `0{1001}`，关闭prefix caching，每格显式预热Grammar。输入为实际64/512/3500/7000个ID，输出预算1与1000分开分析。四服务均保留原生模型、完整词表、采样器和固定线程配置。“无探针”仅指没有启用服务函数profiling和周期metrics探针；客户端逐请求及SSE计时始终存在，批次前后也读取metrics。", "",
              "| 输入 | 并发 | 原生请求数 | P4请求数 | 原生HTTP TTFT ms | P4 HTTP TTFT ms | 原生含准备TTFT ms | P4含准备TTFT ms |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for length in (64, 512, 3500, 7000):
        for concurrency in (1, 4):
            a, b = [lookup[(domain, "hot_TTFT_one_token", length, concurrency)] for domain in ("native", "P4")]
            lines.append(f"| {length} | {concurrency} | {a['requests']} | {b['requests']} | {fmt(a['HTTP_TTFT_mean_ms'])} | {fmt(b['HTTP_TTFT_mean_ms'])} | {fmt(a['trusted_TTFT_mean_ms'])} | {fmt(b['trusted_TTFT_mean_ms'])} |")
    lines += ["", "![热TTFT长度对照](results/task04-latency/latency_hot_ttft.png)", "",
              "每单元的无探针1-token结果来自两个服务各5批×4请求；它不是可靠尾分位数估计。固定并发下请求数量有限，保留A/B顺序漂移而不把一次差值写为普适开销。", "",
              "| 输入 | 并发 | A1含准备TTFT | B1含准备TTFT | B2含准备TTFT | A2含准备TTFT |", "| --- | --- | --- | --- | --- | --- |"]
    order = {(r["service"], r["mode"], r["length"], r["concurrency"]): r for r in data["order_groups"]}
    for length in (64, 512, 3500, 7000):
        for concurrency in (1, 4):
            values = [order[(service, "hot_TTFT_one_token", length, concurrency)]["trusted_TTFT_mean_ms"] for service in range(4)]
            lines.append(f"| {length} | {concurrency} | " + " | ".join(fmt(v) for v in values) + " |")
    lines += ["", "## 二、TTFT区间恒等式与带符号差值", "",
              "同一测量批的客户端均值和服务端histogram样本数逐一核对。定义：", "",
              "`含准备TTFT = 可信准备 + 请求构造 + (HTTP TTFT−服务端TTFT) + (服务端TTFT−排队−prefill) + 排队 + prefill`", "",
              "可信准备包括原生预分词、字节置换及envelope序列化；请求构造包含请求JSON等发送前工作。后两个差值是观测边界之间的残余，不能命名为JSON解析、编译器、进程通信或某一个函数。服务端prefill为首次SCHEDULED至首Token事件的时间区间，含chunked prefill及可能等待，不是模型算子净耗时。服务端和客户端只按同批同样本数对齐，没有逐请求跨进程trace。", "",
              "3500输入、1输出的各观察区间均值如下，单位ms；各行六项相加等于该行含准备TTFT。", "",
              "| 域 | 并发 | 可信准备 | 请求构造 | HTTP−服务端残余 | 服务端其余区间 | 排队 | prefill | 含准备TTFT |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for domain in ("native", "P4"):
        for concurrency in (1, 4):
            row = lookup[(domain, "hot_TTFT_one_token", 3500, concurrency)]
            lines.append(f"| {domain} | {concurrency} | " + " | ".join(fmt(row["intervals_ms"][key]) for key in PARTS) + f" | {fmt(row['trusted_TTFT_mean_ms'])} |")
    lines += ["",
              "下表为3500输入、1输出的P4−原生差值；正负项均保留，单位ms。", "",
              "| 并发 | 可信准备 | 请求构造 | HTTP−服务端残余 | 服务端其余区间 | 排队 | prefill | 净TTFT差值 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in focus:
        lines.append(f"| {row['concurrency']} | " + " | ".join(f"{row['interval_deltas_ms'][key]:+.3f}" for key in PARTS) + f" | {row['delta_ms']:+.3f} |")
    lines += ["", "只有净差值同时大于1ms且大于原生均值5%时，才列出“该区间差值÷净差值”。这只是避免小分母的展示规则，不是统计显著性标准。这些比例带符号，可能为负或超过100%，不是函数因果贡献；其余情况只保留毫秒差值，不给出劣化占比。", "",
              "| 并发 | 可信准备比例 | 请求构造比例 | HTTP−服务端残余比例 | 服务端其余比例 | 排队比例 | prefill比例 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in focus:
        percentages = row["signed_interval_percent_of_net_delta"]
        lines.append(f"| {row['concurrency']} | " + " | ".join(f"{percentages[key]:+.1f}%" if percentages else "不列占比" for key in PARTS) + " |")
    lines += ["", "![3500并发4区间差值](results/task04-latency/latency_signed_intervals.png)", "",
              "## 三、decode指标及原生middleware ABA控制", "",
              "HTTP TPOT按首末Token事件跨度除以实际输出数减一；服务端decode TPOT按完成请求的decode区间累计除以对应输出数减一。两者分开报告；客户端JSON解析/还原累计或probe函数耗时不能再强行加到其中。1000-token请求仍未完成 `0{1001}`，只是合法前缀截断，业务完整schema吞吐为0。", "",
              "| 输入 | 并发 | 原生HTTP TPOT ms | P4 HTTP TPOT ms | 原生服务端decode TPOT ms | P4服务端decode TPOT ms | P4客户端JSON/请求 ms | P4客户端还原/请求 ms |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for length in (64, 3500):
        for concurrency in (1, 4):
            a, b = [lookup[(domain, "hot_decode_1000", length, concurrency)] for domain in ("native", "P4")]
            values = (a["HTTP_TPOT_mean_ms"], b["HTTP_TPOT_mean_ms"], a["server_decode_TPOT_ms"], b["server_decode_TPOT_ms"], b["client_SSE_json_ms_per_request"], b["client_restore_ms_per_request"])
            lines.append(f"| {length} | {concurrency} | " + " | ".join(fmt(v) for v in values) + " |")
    lines += ["", "另以完全原生输入/模型运行A→B→A。B仅新增 `BaseHTTPMiddleware.dispatch` 并执行 `await call_next(request)`，不读请求body、不解析JSON、不做混淆或准入校验。它观察额外task/SSE流路径的本机影响，不等于完整MixedRequestGuard的总成本，也不能直接从P4差值中减掉该控制量。", "",
              "| 输入 | 并发 | A1 HTTP TPOT | B透传 HTTP TPOT | A2 HTTP TPOT | B−两A均值 | B相对两A均值 | A1/B/A2服务端decode TPOT |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in guard["ABA_comparisons"]:
        t = row["HTTP_TPOT_mean_ms"]
        core = row["server_decode_TPOT_ms"]
        lines.append(f"| {row['length']} | {row['concurrency']} | {fmt(t['A_before'])} | {fmt(t['B_passthrough'])} | {fmt(t['A_after'])} | {t['B_minus_A_bracket_mean']:+.3f} | {t['B_vs_A_bracket_percent']:+.1f}% | " + "/".join(fmt(core[k]) for k in ("A_before", "B_passthrough", "A_after")) + " |")
    effects = [r["HTTP_TPOT_mean_ms"]["B_vs_A_bracket_percent"] for r in guard["ABA_comparisons"]]
    drift = [r["HTTP_TPOT_mean_ms"]["A_after_vs_A_before_percent"] for r in guard["ABA_comparisons"]]
    lines += ["", f"本次B相对两A均值的TPOT变化范围为{min(effects):+.2f}%至{max(effects):+.2f}%，方向不一致；A前后漂移为{min(drift):+.2f}%至{max(drift):+.2f}%。这些结果不支持稳定的middleware新增成本，也不能据负值宣称稳定加速；不能据此把旧TPOT差值固定归因middleware。", "",
              "每格只有4条实际1000-token请求，A1与A2是漂移参考，不能据此宣称可靠置信区间或在其他平台同幅度变化。所有请求真实输出ID均为15×1000，完整prompt ID摘要在A/B/A间一致；12条显式预热独立保存。", "",
              "## 四、独立profiling证据及边界", "",
              f"P4的{len(data['probe']['mixed_hot_batches'])}个热批次逐批确认 `compile_handle` 调用数等于请求数，`compile_optimized_byte_grammar` 调用数为0。因此这些热批没有重新进入混淆native字节编译。逐批只保存count/inclusive/exclusive差值，没有entry_tags或PID差值；不能宣称逐格实测context_present。以下按PID列出服务整个生命周期的终态计数（含预热），作为交叉核对。", "",
              "| P4进程 | 按实际调用推定角色 | validate次数 | snapshot次数 | compile_handle次数 | 进入时present/absent | native字节编译次数 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for process in data["probe"]["final_process_totals"]:
        if process["domain"] != "P4" or process["role_inferred_from_called_methods"] == "other":
            continue
        stats = process["stats"]
        count = lambda label, stats=stats: stats.get(label, {}).get("count", 0)
        tags = stats.get(HANDLE, {}).get("entry_tags", {})
        lines.append(f"| {process['pid']} | {process['role_inferred_from_called_methods']} | {count(VALIDATE)} | {count(SNAPSHOT)} | {count(HANDLE)} | {tags.get('context_present_at_entry',0)}/{tags.get('context_absent_at_entry',0)} | {count(BYTE_COMPILE)} |")
    lines += ["", "API与engine各有进程本地snapshot；终态计数不能拆成某个冷批的逐PID耗时。进入时present/absent为未加锁观察，在并发下不是精确cache miss定义；实际native入口计数是补充证据。", "",
              "冷schema单并发另用两个顺序发生的主调用分解HTTP增量：API `InputProcessor.process_inputs` 在提交engine之前完成，engine `XgrammarBackend.compile_grammar` 在首个合法调度前完成。每个冷请求两者各调用一次；主调用本身不重叠，分别保留inclusive时长，其子函数不能再加到该分解中。下表都是有服务函数探针的诊断样本，不替代上面的无探针性能。其他区间保留符号，包含未分段部分和探针扰动，不能强归因。", "",
              "| 输入/并发 | 原生HTTP TTFT ms | P4 HTTP TTFT ms | ΔAPI主调用 ms | Δengine主调用 ms | Δ其他 ms | ΔHTTP TTFT ms | 对应带符号比例(API/engine/其他) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in data["probe"]["cold_HTTP_parent_partition"]:
        values = [row["interval_deltas_ms"][key] for key in ("API_InputProcessor", "engine_backend_compile", "other_observed_interval")]
        percentages = row["signed_percent_of_delta"]
        shares = "/".join(f"{percentages[key]:+.1f}%" for key in ("API_InputProcessor", "engine_backend_compile", "other_observed_interval")) if percentages else "不列占比"
        lines.append(f"| {row['length']}/1 | {fmt(row['domains']['native']['HTTP_TTFT_ms'])} | {fmt(row['domains']['P4']['HTTP_TTFT_ms'])} | " + " | ".join(f"{v:+.3f}" for v in values) + f" | {row['delta_HTTP_TTFT_ms']:+.3f} | {shares} |")
    lines += ["", "对应的嵌套子函数另表只累计同线程互斥exclusive区间，不叠加inclusive；跨线程/进程的累计墙钟仍可能重叠，不能直接相加等同HTTP时延。", "",
              "| 域 | 输入 | 冷格方法 | count | 累计exclusive ms | 每次exclusive µs |", "| --- | --- | --- | --- | --- | --- |"]
    for row in data["probe"]["cold_exclusive_spans"]:
        if not any(part in row["label"] for part in ("grammar_runtime", "GrammarCompiler", "XgrammarBackend.compile_grammar", "_tokenize_prompt", "process_inputs")):
            continue
        lines.append(f"| {row['domain']} | {row['length']} | `{row['label'].split('.')[-2]}.{row['label'].split('.')[-1]}` | {row['count']} | {fmt(row['exclusive_ns']/1e6)} | {fmt(row['exclusive_ns']/row['count']/1000)} |")
    lines += ["", "3500输入、1000输出的probe每次调用统计如下。单位µs；`Fast.update`包含其调用的`Fast.decode_next`，两者inclusive不能相加。fill和accept为实际文法接口调用，不将OutputProcessor的批次调用数冒称token数。", "",
              "| 域/并发 | 方法 | 实际次数 | 每次inclusive µs | 每次exclusive µs |", "| --- | --- | --- | --- | --- |"]
    requested = ("vllm.v1.structured_output.backend_xgrammar.XgrammarGrammar.fill_bitmask", "vllm.v1.structured_output.backend_xgrammar.XgrammarGrammar.accept_tokens", "vllm.v1.engine.detokenizer.FastIncrementalDetokenizer.decode_next", "vllm.v1.engine.detokenizer.FastIncrementalDetokenizer.update")
    for row in data["probe"]["long_decode_diagnostics"]:
        if row["length"] != 3500:
            continue
        for label in requested:
            stat = row["probe_delta"].get(label)
            if not stat or not stat["count"]:
                raise AssertionError(f"missing per-call runtime probe: {label}")
            short = ".".join(label.split(".")[-2:])
            lines.append(f"| {row['domain']}/{row['concurrency']} | `{short}` | {stat['count']} | {fmt(stat['inclusive_ns']/stat['count']/1000)} | {fmt(stat['exclusive_ns']/stat['count']/1000)} |")
    lines += ["", "完整累计诊断保留于 `latency-summary.json`。这些span可跨进程或线程并行，probe本身也增加计数和定时开销，不能把其每次平均耗时机械加到engine TPOT。初始化、首步和稳态的独立控制见组件附录；这里不将函数调用计时当作无探针系统的因果成本。", "",
              "## 五、旧42.953/118.507ms的精确解释", "",
              "它们是同样3500输入Token的P4补充组，分别并发1的3条与并发4的4条，运行于原主long组之后；中间只访问hot和long两个句柄，无重启或淘汰，因此按执行路径使用已热CompiledGrammar。旧补充关闭probe，且未采集histogram，不能拿旧主组queue/prefill分解其耗时。", "",
              "| 并发 | 可信准备ms | 其余发送前ms | HTTP TTFT ms | 含准备首Token事件ms | 含准备首还原字符ms |", "| --- | --- | --- | --- | --- | --- |"]
    for row in data["old"]["trusted_supplement"]:
        values = [row[k] for k in ("preparation_ms", "setup_ms", "HTTP_TTFT_ms", "trusted_TTFT_ms", "trusted_first_visible_ms")]
        lines.append(f"| {row['concurrency']} | " + " | ".join(fmt(v) for v in values) + " |")
    lines += ["", "42.953/118.507ms的终点是携带ID的SSE事件到达，位于JSON解析和逆映射之前；首个还原字符对应43.185/118.714ms。旧主long没有显式预热，P4并发1三条HTTP TTFT为167.053、32.853、27.980ms，混合首次冷请求和后续热请求；原75.962ms均值不可称为热态TTFT。主组与补充组的缓存、探针和批次条件不同，差值不能全归因某一个因素。", "",
              "## 六、组件附录、复现和限制", "",
              "独立组件实测见[输入、分词、detokenizer组件说明](task04_latency_components.md)，原始摘要及批量低扰动补充位于同目录的 `components-review-manifest.json`、`components-summary.json.gz`、`input-batches-summary.json`。该附录的微基准不是HTTP差值的因果分摊；生产流程无需为本轮分析改变。", "",
              "先按[T04-E环境与输入准备](task04e_performance.md)设置源码PYTHONPATH、DYLD_LIBRARY_PATH和 `.venv-t03`；下列命令明确依赖已经准备且验证PASS的 `artifacts/t04e/inputs/inputs.json`。各服务和CPU测量须独占窗口，不并行运行；每个输出路径使用新目录，保持断言开启。组件低扰动补测命令见组件附录。", "",
              "```sh", ".venv-t03/bin/python scripts/benchmark_task04_latency_http.py \\", "  --inputs artifacts/t04e/inputs/inputs.json --output artifacts/t04-latency/reproduce-http",
              ".venv-t03/bin/python scripts/benchmark_task04_latency_components.py \\", "  --inputs artifacts/t04e/inputs/inputs.json --output artifacts/t04-latency/reproduce-components",
              ".venv-t03/bin/python scripts/benchmark_task04_latency_http.py --instrumented \\", "  --inputs artifacts/t04e/inputs/inputs.json --output artifacts/t04-latency/reproduce-probe",
              ".venv-t03/bin/python scripts/benchmark_task04_latency_guard.py \\", "  --inputs artifacts/t04e/inputs/inputs.json --output artifacts/t04-latency/reproduce-guard", "```", "",
              "归档入口：[latency-review-manifest.json](results/task04-latency/latency-review-manifest.json)。`latency-request-samples.csv`保留每个新无探针/probe/guard请求；原始JSON无损gzip保存。所有阶段耗时均保持原始符号，不删除负差值、不把观察残余赋予未经测量的函数名。目标设备、MTP、边云5ms RTT/2Gbps和真实27B质量及性能仍未验收。", ""]
    return "\n".join(lines)


def run(args):
    paths = {"main": args.main, "probe": args.probe, "guard": args.guard, "old": args.old}
    reports = {name: json.loads(path.read_text()) for name, path in paths.items()}
    if any(value.get("status") != "PASS" for value in reports.values()):
        raise ValueError("All raw reports must be final PASS")
    if reports["main"]["instrumented"] or not reports["probe"]["instrumented"]:
        raise ValueError("main/probe reports were reversed")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    required = (output / "components-review-manifest.json", output / "input-batches-summary.json")
    if not all(path.is_file() for path in required):
        raise ValueError("Completed component appendices are required before final reporting")
    grouped, order = main_groups(reports["main"])
    derived = {"status": "PASS", "main_groups": grouped, "order_groups": order,
               "differences": differences(grouped), "probe": probe_evidence(reports["probe"]),
               "old": old_evidence(reports["old"]),
               "main_requests": sum(len(p["samples"]) for p in reports["main"]["phases"]),
               "probe_requests": sum(len(p["samples"]) for p in reports["probe"]["phases"])}
    owned = []
    for name, path in paths.items():
        # The historical report is also archived unchanged for the explicit
        # old/new scope comparison, never rewritten at its original location.
        destination = output / f"latency-{name}-raw.json.gz"
        destination.write_bytes(gzip.compress(path.read_bytes(), compresslevel=9, mtime=0))
        assert gzip.decompress(destination.read_bytes()) == path.read_bytes()
        owned.append(destination)
    summary_path = output / "latency-summary.json"
    summary_path.write_text(json.dumps(derived, ensure_ascii=False, indent=2) + "\n")
    owned.append(summary_path)
    sample_rows = []
    for name in ("main", "probe", "guard"):
        for phase in reports[name]["phases"]:
            for sample_index, sample in enumerate(phase["samples"]):
                sample_rows.append({"dataset": name, "service": phase.get("service", phase.get("service_index")),
                                    "domain_or_condition": phase.get("domain", phase.get("condition")),
                                    "mode": phase.get("mode", "guard_decode_1000"), "length": phase["length"],
                                    "concurrency": phase["concurrency"], "batch": phase.get("batch", 0), "sample": sample_index,
                                    **{field: sample[field] for field in ("output_tokens", "input_preparation_ms", "request_setup_ms", "HTTP_TTFT_ms", "trusted_TTFT_ms", "trusted_first_visible_ms", "HTTP_latency_ms", "TPOT_ms", "client_SSE_json_ms", "client_restore_ms")}})
    csv_path = output / "latency-request-samples.csv"
    csv_write(csv_path, sample_rows)
    owned.append(csv_path)
    guard_console = args.guard.parent.parent / (args.guard.parent.name + ".console.log")
    if guard_console.is_file():
        copied_console = output / "latency-guard-console.log"
        copied_console.write_bytes(guard_console.read_bytes())
        owned.append(copied_console)
    owned.extend(figures(output, grouped, derived["differences"]))
    args.report.write_text(report_text(derived, reports["guard"], output))
    manifest = {"status": "COMPLETE_PENDING_USER_REVIEW", "source_script_sha256": sha(Path(__file__)),
                "input_sha256": {str(path.resolve()): sha(path) for path in paths.values()},
                "files_sha256": {path.name: sha(path) for path in owned},
                "component_appendix_sha256": {path.name: sha(path) for path in required},
                "report_sha256": sha(args.report), "raw_archives_are_lossless": True,
                "no_historical_files_changed": True,
                "counts": {"main_requests": derived["main_requests"], "probe_requests": derived["probe_requests"], "guard_requests": reports["guard"]["main_requests"]}}
    (output / "latency-review-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "report": str(args.report), "counts": manifest["counts"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=ROOT / "artifacts/t04e/latency-http-run1/summary.json")
    parser.add_argument("--probe", type=Path, default=ROOT / "artifacts/t04e/latency-probe-run1/summary.json")
    parser.add_argument("--guard", type=Path, default=ROOT / "artifacts/t04-latency/guard-aba-run1/summary.json")
    parser.add_argument("--old", type=Path, default=ROOT / "artifacts/t04e/http-run1/http.json")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/results/task04-latency")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/task04_latency_analysis.md")
    run(parser.parse_args())
