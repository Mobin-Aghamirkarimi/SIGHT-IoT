#!/usr/bin/env python3
"""CPU latency benchmark for local small LLM controllers served by Ollama.

Measures per-reading inference latency on 40 real plain-prompt (C1) greenhouse
control inputs with schema-constrained JSON decoding, preceded by 2 warm-up
prompts excluded from timing.

Usage:
    python bench_latency.py pull
    python bench_latency.py run
    python bench_latency.py run --dry-run

Standard library only (Python 3.9+).
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:11434"
SLOT_SECONDS = 300.0
SEED = 20261117
NUM_PREDICT = 48
NUM_CTX = 4096

MODELS = [
    "llama3.2",
    "gemma2:2b",
    "granite3.1-dense:2b",
    "qwen2.5:3b",
]

ACTUATOR_KEYS = ["Fan", "Watering", "WaterPump"]
STATES = ["ON", "OFF", "ABSTAIN"]

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        k: {"type": "string", "enum": STATES} for k in ACTUATOR_KEYS
    },
    "required": list(ACTUATOR_KEYS),
    "additionalProperties": False,
}

BASE_DECODE_OPTIONS = {
    "repeat_penalty": 1.0,
    "top_p": 1.0,
    "min_p": 0.0,
    "repeat_last_n": 0,
    "temperature": 0.0,
    "top_k": 1,
    "num_predict": NUM_PREDICT,
    "num_ctx": NUM_CTX,
    "seed": SEED,
}


def build_options(allow_gpu: bool = False) -> dict:
    opts = dict(BASE_DECODE_OPTIONS)
    if not allow_gpu:
        opts["num_gpu"] = 0
    return opts


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile (0 <= p <= 100), matching numpy default."""
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        out = subprocess.check_output(
            cmd, stderr=subprocess.DEVNULL, timeout=timeout, text=True
        )
        return out.strip()
    except Exception:
        return ""


def detect_hardware() -> dict:
    """Collect CPU model, physical/logical core counts, total RAM, OS, Python."""
    sys_name = platform.system()
    cpu_model = platform.processor() or ""
    logical_cores = os.cpu_count()
    physical_cores = None
    total_ram_bytes = None

    if sys_name == "Windows":
        try:
            import winreg  # type: ignore
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            cpu_model = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
            winreg.CloseKey(key)
        except Exception:
            pass
        # Physical cores via Windows kernel32 GetLogicalProcessorInformation (no subprocess)
        try:
            class _SLPI(ctypes.Structure):
                _fields_ = [
                    ("ProcessorMask", ctypes.c_size_t),
                    ("Relationship", ctypes.c_int),
                    ("Reserved", ctypes.c_ulonglong * 2),
                ]
            buflen = ctypes.c_ulong(0)
            ctypes.windll.kernel32.GetLogicalProcessorInformation(None, ctypes.byref(buflen))
            if buflen.value > 0:
                count = buflen.value // ctypes.sizeof(_SLPI)
                buf = (_SLPI * count)()
                if ctypes.windll.kernel32.GetLogicalProcessorInformation(buf, ctypes.byref(buflen)):
                    # Relationship == 0 is RelationProcessorCore
                    cores = sum(1 for item in buf if item.Relationship == 0)
                    if cores > 0:
                        physical_cores = cores
        except Exception:
            pass
        if physical_cores is None:
            ps_cores = _run_cmd([
                "powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum",
            ], timeout=10.0)
            if ps_cores.isdigit():
                physical_cores = int(ps_cores)
        # Total RAM via GlobalMemoryStatusEx
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_ram_bytes = int(stat.ullTotalPhys)
        except Exception:
            pass

    elif sys_name == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                core_pairs = set()
                phys_id = None
                for line in f:
                    if line.startswith("model name") and not cpu_model:
                        cpu_model = line.split(":", 1)[1].strip()
                    elif line.startswith("physical id"):
                        phys_id = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core_pairs.add((phys_id, line.split(":", 1)[1].strip()))
                if core_pairs:
                    physical_cores = len(core_pairs)
        except Exception:
            pass
        try:
            with open("/proc/meminfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        total_ram_bytes = kb * 1024
                        break
        except Exception:
            pass

    elif sys_name == "Darwin":
        brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            cpu_model = brand
        pc = _run_cmd(["sysctl", "-n", "hw.physicalcpu"])
        if pc.isdigit():
            physical_cores = int(pc)
        mem = _run_cmd(["sysctl", "-n", "hw.memsize"])
        if mem.isdigit():
            total_ram_bytes = int(mem)

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "cpu_model": cpu_model or "unknown",
        "physical_cores": physical_cores,
        "logical_threads": logical_cores,
        "total_ram_bytes": total_ram_bytes,
        "total_ram_gib": (round(total_ram_bytes / (1024 ** 3), 2) if total_ram_bytes else None),
    }


def http_json(url: str, payload: dict | None = None, timeout: float = 600.0) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_ollama_version(base_url: str) -> str:
    try:
        info = http_json(f"{base_url}/api/version", timeout=10.0)
        if isinstance(info, dict) and info.get("version"):
            return str(info["version"])
    except Exception:
        pass
    out = _run_cmd(["ollama", "--version"])
    return out or "unknown"


def get_model_metadata(base_url: str, model: str) -> dict:
    """Query /api/show and /api/tags (with CLI fallback) for quantization, size, and digest."""
    meta = {
        "tag": model,
        "family": None,
        "parameter_size": None,
        "quantization_level": None,
        "format": None,
        "digest": None,
        "disk_size_bytes": None,
    }
    try:
        show = http_json(f"{base_url}/api/show", {"name": model}, timeout=30.0)
        details = show.get("details") or {}
        meta["family"] = details.get("family")
        meta["parameter_size"] = details.get("parameter_size")
        meta["quantization_level"] = details.get("quantization_level")
        meta["format"] = details.get("format")
    except Exception:
        cli = _run_cmd(["ollama", "show", model], timeout=15.0)
        for line in cli.splitlines():
            low = line.lower()
            if "quantization" in low:
                meta["quantization_level"] = line.split()[-1]
            elif "parameters" in low:
                meta["parameter_size"] = line.split()[-1]
            elif "architecture" in low:
                meta["family"] = line.split()[-1]

    try:
        tags = http_json(f"{base_url}/api/tags", timeout=15.0)
        for item in tags.get("models") or []:
            name = item.get("name", "")
            if name == model or name == f"{model}:latest":
                meta["digest"] = item.get("digest")
                meta["disk_size_bytes"] = item.get("size")
                d = item.get("details") or {}
                meta["quantization_level"] = meta["quantization_level"] or d.get("quantization_level")
                meta["parameter_size"] = meta["parameter_size"] or d.get("parameter_size")
                meta["family"] = meta["family"] or d.get("family")
                break
    except Exception:
        pass
    return meta


def get_loaded_model_ram(base_url: str, model: str) -> dict:
    """Query /api/ps to read resident memory footprint of the currently loaded model."""
    try:
        ps = http_json(f"{base_url}/api/ps", timeout=15.0)
        for item in ps.get("models") or []:
            name = item.get("name", "")
            if name == model or name == f"{model}:latest" or name.split(":")[0] == model.split(":")[0]:
                size = item.get("size")
                vram = item.get("size_vram")
                return {
                    "size_bytes": size,
                    "size_gib": (round(size / (1024 ** 3), 3) if isinstance(size, (int, float)) else None),
                    "size_vram_bytes": vram,
                    "size_vram_gib": (round(vram / (1024 ** 3), 3) if isinstance(vram, (int, float)) else None),
                }
    except Exception:
        pass
    return {"size_bytes": None, "size_gib": None, "size_vram_bytes": None, "size_vram_gib": None}


def unload_model(base_url: str, model: str) -> None:
    """Ask Ollama to unload the model so the next model starts with clean memory."""
    try:
        http_json(
            f"{base_url}/api/generate",
            {"model": model, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=30.0,
        )
    except Exception:
        pass


def load_prompts(path: str) -> tuple[list[dict], list[dict]]:
    warmups, timed = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            expected_sha = hashlib.sha256(rec["prompt"].encode("utf-8")).hexdigest()
            if rec.get("prompt_sha") and rec["prompt_sha"] != expected_sha:
                raise ValueError(f"Prompt SHA-256 mismatch at record index={rec.get('index')}")
            if rec.get("warmup"):
                warmups.append(rec)
            else:
                timed.append(rec)
    if len(warmups) != 2 or len(timed) != 40:
        raise ValueError(f"Expected 2 warm-up and 40 timed prompts, found {len(warmups)} and {len(timed)}")
    return warmups, timed


def parse_valid_answer(text: str) -> bool:
    if not isinstance(text, str):
        return False
    try:
        obj = json.loads(text.strip())
    except Exception:
        return False
    if not isinstance(obj, dict) or set(obj.keys()) != set(ACTUATOR_KEYS):
        return False
    return all(obj[k] in STATES for k in ACTUATOR_KEYS)


def cmd_pull(args: argparse.Namespace) -> int:
    models = args.models
    print(f"Pulling {len(models)} models from Ollama at {args.url} ...")
    for m in models:
        print(f"  -> {m} ...", flush=True)
        if args.dry_run:
            print(f"     [dry-run] would pull {m}")
            continue
        try:
            res = http_json(f"{args.url}/api/pull", {"name": m, "stream": False}, timeout=3600.0)
            print(f"     status: {res.get('status', 'ok')}")
        except urllib.error.URLError:
            # Fallback to ollama CLI if server is not yet running or stream=False is unsupported
            try:
                rc = subprocess.call(["ollama", "pull", m])
            except FileNotFoundError:
                print(
                    f"ERROR: Cannot reach Ollama at {args.url} and 'ollama' was not found on PATH.",
                    file=sys.stderr,
                )
                return 1
            if rc != 0:
                print(f"ERROR: failed to pull {m} (exit code {rc})", file=sys.stderr)
                return rc
    print("Pull complete.")
    return 0


def format_summary_md(results: dict) -> str:
    hw = results["hardware"]
    cfg = results["config"]
    lines = [
        "# Local CPU Inference Latency Benchmark Summary",
        "",
        f"- **Timestamp (UTC):** {results['timestamp_utc']}",
        f"- **Execution device:** {cfg['device_mode']}",
        f"- **Ollama version:** {results['ollama_version']}",
        f"- **CPU:** {hw['cpu_model']}",
        f"- **Cores / threads:** {hw['physical_cores']} physical / {hw['logical_threads']} logical",
        f"- **System RAM:** {hw['total_ram_gib']} GiB",
        f"- **OS / Python:** {hw['os']} / Python {hw['python']}",
        f"- **Protocol:** {cfg['n_warmup']} warm-up prompts (excluded) + {cfg['n_timed']} timed C1 prompts per model; "
        f"`temperature=0`, `top_k=1`, `num_predict={cfg['options']['num_predict']}`, "
        f"`num_ctx={cfg['options']['num_ctx']}`, `seed={cfg['options']['seed']}`, "
        f"JSON schema constrained decoding; reporting slot = {int(cfg['slot_seconds'])} s.",
        "",
        "| Model tag | Quantization | Params | Model RAM (GiB) | Median latency (s) | p95 latency (s) | Median / 300 s (%) | p95 / 300 s (%) | Valid JSON |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in results["models"]:
        t = m["timing_wall_s"]
        meta = m["metadata"]
        ram = m["memory_ps"]["size_gib"]
        ram_str = f"{ram:.2f}" if isinstance(ram, (int, float)) else "n/a"
        med = t["median"]
        p95 = t["p95"]
        lines.append(
            f"| `{m['model']}` | {meta.get('quantization_level') or 'n/a'} | "
            f"{meta.get('parameter_size') or 'n/a'} | {ram_str} | "
            f"{med:.3f} | {p95:.3f} | {100.0 * med / cfg['slot_seconds']:.2f}% | "
            f"{100.0 * p95 / cfg['slot_seconds']:.2f}% | {m['valid_json']}/{cfg['n_timed']} |"
        )
    lines.append("")
    return "\n".join(lines)


def cmd_run(args: argparse.Namespace) -> int:
    warmups, timed = load_prompts(args.prompts)
    opts = build_options(allow_gpu=args.allow_gpu)
    hw = detect_hardware()
    device_mode = "GPU-enabled (user override)" if args.allow_gpu else "CPU-only (num_gpu=0)"

    if args.dry_run:
        print("DRY RUN -- no calls sent to Ollama, no latency numbers recorded.")
        print("Hardware detected:", json.dumps(hw, indent=2))
        print("Models:", args.models)
        print("Prompts loaded:", f"{len(warmups)} warm-up + {len(timed)} timed from {args.prompts}")
        print("Execution mode:", device_mode)
        print("Decode options:", json.dumps(opts, sort_keys=True))
        print("JSON schema:", json.dumps(ANSWER_SCHEMA, sort_keys=True))
        return 0

    ollama_ver = get_ollama_version(args.url)
    print(f"Benchmarking {len(args.models)} models on {hw['cpu_model']} ({device_mode}), Ollama {ollama_ver}")

    model_results = []
    for model in args.models:
        print(f"\n=== Model: {model} ===", flush=True)
        meta = get_model_metadata(args.url, model)
        print(
            f"  metadata: quant={meta.get('quantization_level')}, "
            f"params={meta.get('parameter_size')}, family={meta.get('family')}",
            flush=True,
        )

        # Warm-up calls (excluded from timing statistics)
        for i, rec in enumerate(warmups, 1):
            payload = {
                "model": model,
                "prompt": rec["prompt"],
                "format": ANSWER_SCHEMA,
                "options": opts,
                "stream": False,
                "keep_alive": "10m",
            }
            t0 = time.perf_counter()
            http_json(f"{args.url}/api/generate", payload, timeout=600.0)
            dt = time.perf_counter() - t0
            print(f"  warm-up {i}/{len(warmups)}: {dt:.2f}s (excluded)", flush=True)

        mem_ps = get_loaded_model_ram(args.url, model)
        print(f"  loaded RAM (/api/ps): {mem_ps.get('size_gib')} GiB (VRAM: {mem_ps.get('size_vram_gib')} GiB)", flush=True)

        wall_s_list = []
        total_dur_s = []
        prompt_eval_s = []
        eval_dur_s = []
        eval_toks = []
        valid_count = 0
        stop_count = 0
        calls = []

        for idx, rec in enumerate(timed, 1):
            payload = {
                "model": model,
                "prompt": rec["prompt"],
                "format": ANSWER_SCHEMA,
                "options": opts,
                "stream": False,
                "keep_alive": "10m",
            }
            t0 = time.perf_counter()
            resp = http_json(f"{args.url}/api/generate", payload, timeout=600.0)
            dt = time.perf_counter() - t0

            text = resp.get("response", "")
            ok = parse_valid_answer(text)
            if ok:
                valid_count += 1
            if resp.get("done_reason") == "stop":
                stop_count += 1

            wall_s_list.append(dt)
            td = resp.get("total_duration")
            pd_ns = resp.get("prompt_eval_duration")
            ed = resp.get("eval_duration")
            ec = resp.get("eval_count")
            if isinstance(td, (int, float)):
                total_dur_s.append(td / 1e9)
            if isinstance(pd_ns, (int, float)):
                prompt_eval_s.append(pd_ns / 1e9)
            if isinstance(ed, (int, float)):
                eval_dur_s.append(ed / 1e9)
            if isinstance(ec, (int, float)) and isinstance(ed, (int, float)) and ed > 0:
                eval_toks.append(ec / (ed / 1e9))

            calls.append({
                "index": rec["index"],
                "row_uid": rec["row_uid"],
                "stratum": rec["stratum"],
                "wall_s": round(dt, 6),
                "total_duration_s": (round(td / 1e9, 6) if isinstance(td, (int, float)) else None),
                "prompt_eval_s": (round(pd_ns / 1e9, 6) if isinstance(pd_ns, (int, float)) else None),
                "eval_s": (round(ed / 1e9, 6) if isinstance(ed, (int, float)) else None),
                "prompt_eval_count": resp.get("prompt_eval_count"),
                "eval_count": ec,
                "done_reason": resp.get("done_reason"),
                "valid_json": ok,
            })
            if idx % 10 == 0 or idx == len(timed):
                print(f"  progress: {idx}/{len(timed)} (last={dt:.2f}s, med={statistics.median(wall_s_list):.2f}s)", flush=True)

        # Refresh resident RAM after timed calls if initial read missed it
        mem_after = get_loaded_model_ram(args.url, model)
        if mem_ps.get("size_bytes") is None and mem_after.get("size_bytes") is not None:
            mem_ps = mem_after

        unload_model(args.url, model)

        med_wall = statistics.median(wall_s_list)
        p95_wall = percentile(wall_s_list, 95.0)
        model_results.append({
            "model": model,
            "metadata": meta,
            "memory_ps": mem_ps,
            "valid_json": valid_count,
            "done_stop": stop_count,
            "timing_wall_s": {
                "min": min(wall_s_list),
                "q25": percentile(wall_s_list, 25.0),
                "median": med_wall,
                "mean": statistics.fmean(wall_s_list),
                "q75": percentile(wall_s_list, 75.0),
                "p95": p95_wall,
                "max": max(wall_s_list),
            },
            "slot_300s_ratio": {
                "median_fraction": med_wall / SLOT_SECONDS,
                "p95_fraction": p95_wall / SLOT_SECONDS,
                "median_percent": 100.0 * med_wall / SLOT_SECONDS,
                "p95_percent": 100.0 * p95_wall / SLOT_SECONDS,
            },
            "ollama_internal_s": {
                "median_total_duration_s": (statistics.median(total_dur_s) if total_dur_s else None),
                "p95_total_duration_s": (percentile(total_dur_s, 95.0) if total_dur_s else None),
                "median_prompt_eval_s": (statistics.median(prompt_eval_s) if prompt_eval_s else None),
                "median_eval_s": (statistics.median(eval_dur_s) if eval_dur_s else None),
                "median_eval_tokens_per_s": (statistics.median(eval_toks) if eval_toks else None),
            },
            "calls": calls,
        })

    out = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ollama_version": ollama_ver,
        "hardware": hw,
        "config": {
            "device_mode": device_mode,
            "allow_gpu": bool(args.allow_gpu),
            "n_warmup": len(warmups),
            "n_timed": len(timed),
            "slot_seconds": SLOT_SECONDS,
            "prompts_file": os.path.basename(args.prompts),
            "options": opts,
            "format_schema": ANSWER_SCHEMA,
        },
        "models": model_results,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_fp = os.path.join(args.out_dir, "latency_results.json")
    md_fp = os.path.join(args.out_dir, "latency_summary.md")
    with open(json_fp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
    summary_md = format_summary_md(out)
    with open(md_fp, "w", encoding="utf-8", newline="\n") as f:
        f.write(summary_md)

    print(f"\nSaved:\n  {json_fp}\n  {md_fp}\n")
    print(summary_md)
    return 0


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(
        description="Local CPU latency benchmark for small LLM IoT controllers (Ollama)."
    )
    sub = ap.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("pull", "Download the four benchmark models into local Ollama."),
        ("run", "Run the 2 warm-up + 40 timed C1 prompts per model on CPU."),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--url", default=DEFAULT_URL, help=f"Ollama API URL (default: {DEFAULT_URL})")
        p.add_argument("--models", nargs="+", default=list(MODELS), help="Model tags to process")
        p.add_argument("--dry-run", action="store_true", help="Validate configuration without contacting Ollama")
        if name == "run":
            p.add_argument(
                "--prompts",
                default=os.path.join(here, "prompts_c1_40.jsonl"),
                help="Path to JSONL prompt set (2 warm-up + 40 timed C1 prompts)",
            )
            p.add_argument(
                "--out-dir",
                default=here,
                help="Output directory for latency_results.json and latency_summary.md",
            )
            p.add_argument(
                "--allow-gpu",
                action="store_true",
                help="Allow GPU offload instead of locking CPU-only execution (num_gpu=0)",
            )

    args = ap.parse_args()
    if args.command == "pull":
        return cmd_pull(args)
    return cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
