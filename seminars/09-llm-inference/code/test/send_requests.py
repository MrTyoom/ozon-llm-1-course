#!/usr/bin/env python3
"""Send GPQA requests to an OpenAI-compatible endpoint and show vLLM metrics."""

import argparse
import asyncio
import json
import re
import signal

import httpx
from tqdm import tqdm

SNAPSHOT_NAMES = (
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:time_to_first_token_seconds_sum",
    "vllm:time_to_first_token_seconds_count",
    "vllm:inter_token_latency_seconds_sum",
    "vllm:inter_token_latency_seconds_count",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
    "vllm:request_queue_time_seconds_sum",
    "vllm:request_queue_time_seconds_count",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_prefill_time_seconds_count",
    "vllm:request_decode_time_seconds_sum",
    "vllm:request_decode_time_seconds_count",
    "vllm:request_inference_time_seconds_sum",
    "vllm:request_inference_time_seconds_count",
)


def parse_metrics(text: str) -> dict:
    """Parse Prometheus text format into {bare_metric_name: [values]}.

    Histogram buckets are additionally stored in m["_buckets_"][name]
    as (le, value) pairs so quantiles/max can be estimated.
    """
    m: dict = {"_buckets_": {}}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{", 1)[0]  # strip labels: store by bare metric name
        value = line.rsplit(" ", 1)[-1]
        if name.endswith("_created"):
            continue
        m.setdefault(name, []).append(float(value))
        if name.endswith("_bucket"):
            le_match = re.search(r'le="([^"]+)"', line)
            if le_match:
                le = (
                    float(le_match.group(1))
                    if le_match.group(1) != "+Inf"
                    else float("inf")
                )
                m["_buckets_"].setdefault(name[: -len("_bucket")], []).append(
                    (le, float(value))
                )
    return m


def take_snapshot(stats: dict, m: dict) -> None:
    """Remember the first-seen cumulative values for run-delta computation."""
    for name in SNAPSHOT_NAMES:
        stats.setdefault(f"first_{name}", (sum(m.get(name, [0.0])), None))
    for name, pairs in m.get("_buckets_", {}).items():
        stats.setdefault(f"first_buckets_{name}", dict(pairs))
    stats["m_last"] = m


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="datasets/gpqa_main.jsonl",
        help="JSONL file with chat requests",
    )
    parser.add_argument(
        "--endpoint", required=True, help="OpenAI-compatible endpoint base URL"
    )
    parser.add_argument(
        "--jobs", "-j", type=int, default=4, help="Number of parallel requests"
    )
    parser.add_argument(
        "--limit", "-l", type=int, help="Send only the first N requests"
    )
    parser.add_argument(
        "--max-tokens", type=int, help="Override max_tokens for all requests"
    )
    parser.add_argument(
        "--timeout", type=float, default=600.0, help="Request timeout, seconds"
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high"],
        default="none",
        help="Reasoning effort sent with each request; 'none' disables reasoning",
    )
    return parser.parse_args()


async def metrics_reporter(
    client: httpx.AsyncClient, base_url: str, stop: asyncio.Event, stats: dict
) -> None:
    """Poll /metrics and update the tqdm postfix with vLLM stats."""
    pbar: tqdm | None = None
    while not stop.is_set():
        try:
            resp = await client.get(f"{base_url}/metrics")
            resp.raise_for_status()
            m = parse_metrics(resp.text)

            def gauge(name: str) -> float:
                vals = m.get(name)
                return sum(vals) if vals else float("nan")

            def sum_and(name: str) -> float:
                """Cumulative counter -> recent rate in tok/s."""
                vals = m.get(name, [])
                total = sum(vals)
                prev, prev_t = stats.get(name, (None, None))
                now = asyncio.get_event_loop().time()
                rate = float("nan")
                if prev is not None and now > prev_t:
                    rate = max(0.0, (total - prev) / (now - prev_t))
                stats[name] = (total, now)
                return rate

            def hist_avg(name: str) -> float:
                """Mean of a Prometheus histogram: _sum / _count."""
                total = sum(m.get(f"{name}_sum", [0.0]))
                count = sum(m.get(f"{name}_count", [0.0]))
                return total / count if count else float("nan")

            prompt_tps = sum_and("vllm:prompt_tokens_total")
            gen_tps = sum_and("vllm:generation_tokens_total")
            ttft = hist_avg("vllm:time_to_first_token_seconds")
            itl = hist_avg("vllm:inter_token_latency_seconds")
            e2e = hist_avg("vllm:request_inference_time_seconds") + hist_avg(
                "vllm:request_queue_time_seconds"
            )
            running = gauge("vllm:num_requests_running")
            waiting = gauge("vllm:num_requests_waiting")
            kv_usage = gauge("vllm:kv_cache_usage_perc")

            def frac(num: str, den: str) -> float:
                d = sum(m.get(den, [0.0]))
                return sum(m.get(num, [0.0])) / d if d else float("nan")

            prefix_hit = frac(
                "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"
            )

            # snapshots for the final averages
            take_snapshot(stats, m)
            stats["kv_usage_last"] = kv_usage

            if pbar is None:
                pbar = stats["pbar"]
            if pbar is not None:
                pbar.set_postfix(
                    {
                        "prompt tok/s": f"{prompt_tps:.0f}",
                        "gen tok/s": f"{gen_tps:.0f}",
                        "ttft": f"{ttft:.2f}s",
                        "e2e": f"{e2e:.2f}s",
                        "itl": f"{itl * 1000:.0f}ms",
                        "running": f"{running:.0f}",
                        "waiting": f"{waiting:.0f}",
                        "kv used": f"{kv_usage * 100:.0f}%",
                        "prefix hit": f"{prefix_hit * 100:.0f}%",
                    }
                )
        except Exception:
            pass  # metrics endpoint may hiccup; keep polling
        try:
            await asyncio.wait_for(stop.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            pass


class Aborted(Exception):
    """Raised when the run is aborted early (e.g. endpoint unreachable)."""


async def worker(
    client: httpx.AsyncClient, base_url: str, req: dict, pbar: tqdm, counters: dict
) -> None:
    try:
        t0 = asyncio.get_event_loop().time()
        resp = await client.post(f"{base_url}/v1/chat/completions", json=req)
        resp.raise_for_status()
        counters["ok"] += 1
        latency = asyncio.get_event_loop().time() - t0
        usage = resp.json().get("usage", {})
        counters["latencies"].append(latency)
        counters["prompt_tokens"].append(usage.get("prompt_tokens", 0))
        counters["completion_tokens"].append(usage.get("completion_tokens", 0))
    except Exception as exc:
        counters["failed"] += 1
        if counters["failed"] <= 3:
            pbar.write(f"request failed: {exc}")
    finally:
        pbar.update(1)
        if counters["ok"] == 0 and counters["failed"] >= max(
            5, counters["started"] // 2
        ):
            counters["abort"].set()


async def main() -> None:
    args = parse_args()
    base_url = args.endpoint.rstrip("/")

    requests = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                requests.append(json.loads(line))

    for req in requests:
        if args.max_tokens is not None:
            req["max_tokens"] = args.max_tokens
        if "reasoning_effort" in req:
            # dataset-specified reasoning_effort takes precedence
            continue
        if args.reasoning_effort == "none":
            # Qwen-style models: disable thinking entirely via chat template
            req["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            # the model exposes "high", but accepts only "xhigh" on the wire
            effort = (
                "xhigh" if args.reasoning_effort == "high" else args.reasoning_effort
            )
            req["reasoning_effort"] = effort

    if args.limit is not None:
        requests = requests[: max(0, args.limit)]

    counters = {
        "ok": 0,
        "failed": 0,
        "started": len(requests),
        "abort": asyncio.Event(),
        "latencies": [],
        "prompt_tokens": [],
        "completion_tokens": [],
    }
    stats: dict = {"pbar": None}
    stop = asyncio.Event()
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        with tqdm(total=len(requests), desc="requests", unit="req") as pbar:
            stats["pbar"] = pbar
            reporter = asyncio.create_task(
                metrics_reporter(client, base_url, stop, stats)
            )
            sem = asyncio.Semaphore(args.jobs)

            async def bounded(req: dict) -> None:
                if counters["abort"].is_set():
                    return
                async with sem:
                    if counters["abort"].is_set():
                        return
                    await worker(client, base_url, req, pbar, counters)

            # Ctrl+C stops the run gracefully instead of raising
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(signal.SIGINT, counters["abort"].set)

            try:
                t0 = asyncio.get_event_loop().time()
                pending = [asyncio.create_task(bounded(req)) for req in requests]

                async def run_all() -> None:
                    await asyncio.gather(*pending)

                run_task = asyncio.create_task(run_all())
                abort_wait = asyncio.create_task(counters["abort"].wait())
                # wait for either all requests to finish or an abort (all-failed / Ctrl+C)
                await asyncio.wait(
                    {run_task, abort_wait}, return_when=asyncio.FIRST_COMPLETED
                )
                abort_wait.cancel()
                # cancel whatever is still in flight (incl. open HTTP requests)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                run_task.cancel()
                await asyncio.gather(run_task, return_exceptions=True)
                stats["elapsed"] = asyncio.get_event_loop().time() - t0
                # final fresh snapshot so averages don't rely on a stale 2s poll
                try:
                    resp = await client.get(f"{base_url}/metrics")
                    resp.raise_for_status()
                    m_final = parse_metrics(resp.text)
                    take_snapshot(stats, m_final)
                    stats.setdefault(
                        "kv_usage_last",
                        sum(m_final.get("vllm:kv_cache_usage_perc", [float("nan")])),
                    )
                except Exception:
                    pass  # fall back to the last reporter snapshot
            finally:
                stop.set()
                reporter.cancel()
                await asyncio.gather(reporter, return_exceptions=True)

    interrupted = counters["abort"].is_set() and counters["ok"] + counters[
        "failed"
    ] < len(requests)
    if counters["ok"] == 0:
        print(
            f"all {counters['failed']} requests failed — endpoint {base_url} is unreachable or returning errors"
        )
        return

    # server-side averages over the run (delta between first and last metrics snapshots)
    m_last = stats.get("m_last", {})
    buckets = m_last.get("_buckets_", {})

    def run_delta(name: str) -> float:
        first = stats.get(f"first_{name}")
        if first is None:
            return float("nan")
        return sum(m_last.get(name, [0.0])) - first[0]

    def hist_mean(name: str) -> float:
        count_delta = run_delta(f"{name}_count")
        return (
            run_delta(f"{name}_sum") / count_delta if count_delta > 0 else float("nan")
        )

    def hist_max(name: str) -> float:
        """Upper bound on max value: the smallest bucket boundary whose
        cumulative count delta covers all requests of the run."""
        total = run_delta(f"{name}_count")
        first_b = stats.get(f"first_buckets_{name}")
        if total <= 0 or first_b is None:
            return float("nan")
        for le, val in buckets.get(name, []):
            if val - first_b.get(le, 0.0) >= total:
                return le
        return float("inf")  # values beyond the largest bucket boundary

    def hist_min(name: str) -> float:
        """Lower bound on min value: the first bucket boundary with a nonzero
        cumulative count delta — all values are >= this boundary."""
        first_b = stats.get(f"first_buckets_{name}")
        if first_b is None:
            return float("nan")
        for le, val in buckets.get(name, []):
            if val - first_b.get(le, 0.0) > 0:
                return le
        return float("nan")

    def fmt_dur(v: float) -> str:
        """Duration with sensible unit: ms under 1s, else seconds."""
        if v != v:
            return "nan"
        if v == float("inf"):
            return "inf"
        if v == 0:
            return "0"
        return f"{v * 1000:.1f}ms" if abs(v) < 1.0 else f"{v:.2f}s"

    def hist_fmt(name: str) -> str:
        return f"mean {fmt_dur(hist_mean(name))} / min ≥ {fmt_dur(hist_min(name))} / max ≤ {fmt_dur(hist_max(name))}"

    prefix_hits = run_delta("vllm:prefix_cache_hits_total")
    prefix_queries = run_delta("vllm:prefix_cache_queries_total")
    prefix_hit = prefix_hits / prefix_queries if prefix_queries > 0 else float("nan")

    e2e_mean = hist_mean("vllm:request_inference_time_seconds") + hist_mean(
        "vllm:request_queue_time_seconds"
    )
    e2e_max = hist_max("vllm:request_inference_time_seconds") + hist_max(
        "vllm:request_queue_time_seconds"
    )
    elapsed = stats.get("elapsed")
    prompt_tps = (
        run_delta("vllm:prompt_tokens_total") / elapsed if elapsed else float("nan")
    )
    gen_tps = (
        run_delta("vllm:generation_tokens_total") / elapsed if elapsed else float("nan")
    )

    lat = counters["latencies"]
    ptoks = counters["prompt_tokens"]
    ctoks = counters["completion_tokens"]
    e2e_max_s = "inf" if e2e_max == float("inf") else f"{e2e_max:.2f}s"
    print(
        f"\naverages ({'interrupted by Ctrl+C' if interrupted else 'completed'}):\n"
        f"  latency        : mean {sum(lat) / len(lat):.2f}s / min {min(lat):.2f}s / max {max(lat):.2f}s\n"
        f"  e2e per req    : mean {e2e_mean:.2f}s / max {e2e_max_s} (server: queue + inference)\n"
        f"    queue time   : {hist_fmt('vllm:request_queue_time_seconds')}\n"
        f"    prefill time : {hist_fmt('vllm:request_prefill_time_seconds')}\n"
        f"    decode time  : {hist_fmt('vllm:request_decode_time_seconds')}\n"
        f"  ttft           : {hist_fmt('vllm:time_to_first_token_seconds')}\n"
        f"  itl            : {hist_fmt('vllm:inter_token_latency_seconds')}\n"
        f"  prefix hit rate: {prefix_hit * 100:.1f}%\n"
        f"  kv cache usage : {stats.get('kv_usage_last', float('nan')) * 100:.1f}% (last snapshot)\n"
        f"  elapsed        : {elapsed:.2f}s\n"
        f"  prompt tok/s   : {prompt_tps:.0f}\n"
        f"  gen tok/s      : {gen_tps:.0f}\n"
        f"  prompt tokens  : mean {sum(ptoks) / len(ptoks):.0f} / min {min(ptoks)} / max {max(ptoks)} per req\n"
        f"  completion tok : mean {sum(ctoks) / len(ctoks):.0f} / min {min(ctoks)} / max {max(ctoks)} per req"
    )


if __name__ == "__main__":
    asyncio.run(main())
