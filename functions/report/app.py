"""Report stage: speed-up, Amdahl fit, cost, and everything the web page shows."""
from __future__ import annotations

import difflib
import os

import jobstore

LAMBDA_GB_SECOND_USD = float(os.environ.get("LAMBDA_GB_SECOND_USD", "0.0000166667"))
SANDBOX_MEMORY_GB = float(os.environ.get("SANDBOX_MEMORY_MB", "10240")) / 1024
# On-demand Bedrock prices in USD per million input and output tokens, matched
# on part of the model ID. MODEL_INPUT_USD_PER_MTOK and MODEL_OUTPUT_USD_PER_MTOK
# override them for any other model.
MODEL_PRICES = {
    "nova-2-lite": (0.30, 2.50),
    "claude-sonnet": (3.0, 15.0),
}


def model_rates(model_id: str | None) -> tuple[float, float]:
    if os.environ.get("MODEL_INPUT_USD_PER_MTOK") and os.environ.get("MODEL_OUTPUT_USD_PER_MTOK"):
        return float(os.environ["MODEL_INPUT_USD_PER_MTOK"]), float(os.environ["MODEL_OUTPUT_USD_PER_MTOK"])
    for key, rates in MODEL_PRICES.items():
        if key in (model_id or ""):
            return rates
    return MODEL_PRICES["claude-sonnet"]
PREDICT_CORES = (8, 16, 32, 64)


def amdahl_fit(points: list[tuple[int, float]]) -> dict | None:
    """Fit Amdahl's law T(p) = T(1) * ((1 - f) + f / p) to measured times.

    Rearranged, 1 - T(p)/T(1) = f * (1 - 1/p): a straight line through the
    origin, so least squares gives f directly. Two timings (1 and 2 threads,
    as on a small sandbox) are enough to solve for f, but then there is no
    goodness of fit to report, so r2 is None."""
    t1 = dict(points).get(1)
    if not t1 or len(points) < 2:
        return None
    xs, ys = [], []
    for p, t in points:
        if p == 1:
            continue
        xs.append(1 - 1 / p)
        ys.append(1 - t / t1)
    den = sum(x * x for x in xs)
    if den == 0:
        return None
    f = min(max(sum(x * y for x, y in zip(xs, ys)) / den, 0.0), 1.0)
    preds = [t1 * ((1 - f) + f / p) for p, _ in points]
    actual = [t for _, t in points]
    mean = sum(actual) / len(actual)
    ss_res = sum((a - b) ** 2 for a, b in zip(actual, preds))
    ss_tot = sum((a - mean) ** 2 for a in actual)
    r2 = (1 - ss_res / ss_tot if ss_tot > 0 else 1.0) if len(points) >= 3 else None
    return {"parallel_fraction": round(f, 4), "r2": round(r2, 3) if r2 is not None else None, "t1": t1,
            "thread_counts": [p for p, _ in points]}


def predicted_speedup(serial_s: float, fit: dict, cores: int) -> float:
    t = fit["t1"] * ((1 - fit["parallel_fraction"]) + fit["parallel_fraction"] / cores)
    return round(serial_s / t, 2)


def _attempts(job_id: str, mode: str, max_attempts: int = 3) -> list[dict]:
    out = []
    for n in range(1, max_attempts + 1):
        if not jobstore.exists(job_id, f"verify-{n}.json"):
            break
        ver = jobstore.get_json(job_id, f"verify-{n}.json")
        cand = jobstore.get_json(job_id, f"candidate-{n}.json") if mode == "parallelize" else None
        out.append({"attempt": n, "verify": ver, "candidate": cand})
    return out


def build_report(job_id: str) -> dict:
    job = jobstore.get_json(job_id, "input.json")
    base = jobstore.get_json(job_id, "baseline.json")
    mode = job["mode"]
    attempts = _attempts(job_id, mode)
    final = attempts[-1] if attempts else None
    passed = bool(final and final["verify"].get("passed"))

    if mode == "check":
        status = "check_passed" if passed else "check_failed"
        final_source = job["source"]
    else:
        status = "verified" if passed else "not_safe"
        final_source = final["candidate"]["source"] if final else job["source"]

    report = {
        "jobId": job_id, "mode": mode, "title": job.get("title", ""), "status": status,
        "args": job["args"], "lab_cores": job.get("lab_cores", 32),
        "baseline": {"time_s": base["run"]["time_s"], "stdout": base["run"]["stdout"][:4000],
                     "profile": base.get("profile", []), "cpu_count": base.get("cpu_count")},
        "attempts": [{
            "attempt": a["attempt"], "passed": a["verify"].get("passed"),
            "summary": a["verify"].get("summary"), "checks": a["verify"].get("checks", []),
            "changes": (a["candidate"] or {}).get("changes", []),
            "diff": (a["candidate"] or {}).get("diff", ""),
            "proposer": (a["candidate"] or {}).get("proposer"),
        } for a in attempts],
        "original_source": job["source"],
        "final_source": final_source,
        "diff": "".join(difflib.unified_diff(job["source"].splitlines(True), final_source.splitlines(True),
                                             fromfile="serial.c", tofile="parallel.c", n=2))
        if mode == "parallelize" else "",
    }
    if final and final.get("candidate"):
        c = final["candidate"]
        report.update({"changes": c.get("changes", []), "summary": c.get("summary", ""),
                       "left_serial": c.get("left_serial", []), "logic_changes": c.get("logic_changes", []),
                       "model_id": c.get("model_id")})
    proposers = [(a["candidate"] or {}) for a in attempts if a["candidate"]]
    if proposers:
        last = proposers[-1]
        report["proposer"] = last.get("proposer", "ai")
        if last.get("fallback_reason"):
            report["fallback_reason"] = last["fallback_reason"]

    compute_s = float(base.get("elapsed_s", 0)) + sum(float(a["verify"].get("elapsed_s", 0)) for a in attempts)
    tokens_in = sum((a["candidate"] or {}).get("usage", {}).get("input_tokens", 0) for a in attempts)
    tokens_out = sum((a["candidate"] or {}).get("usage", {}).get("output_tokens", 0) for a in attempts)

    if passed and jobstore.exists(job_id, "benchmark.json"):
        bench = jobstore.get_json(job_id, "benchmark.json")
        if bench.get("ok"):
            compute_s += float(bench.get("elapsed_s", 0))
            serial_s = bench["serial"]["median_s"]
            scaling = [{"threads": p["threads"], "median_s": p["median_s"],
                        "speedup": round(serial_s / p["median_s"], 2),
                        "efficiency": round(serial_s / p["median_s"] / p["threads"], 2)}
                       for p in bench["parallel"]]
            best = min(scaling, key=lambda s: s["median_s"])
            fit = amdahl_fit([(p["threads"], p["median_s"]) for p in bench["parallel"]])
            report["benchmark"] = {
                "serial_s": serial_s, "scaling": scaling, "best": best,
                "cpu_count": bench["cpu_count"], "repeats": bench["repeats"],
                "per_run_usd": round(best["median_s"] * SANDBOX_MEMORY_GB * LAMBDA_GB_SECOND_USD, 6),
            }
            if fit:
                lab = int(job.get("lab_cores", 32))
                report["amdahl"] = {
                    "parallel_fraction": fit["parallel_fraction"], "r2": fit["r2"],
                    "thread_counts": fit["thread_counts"],
                    "predictions": [{"cores": c, "speedup": predicted_speedup(serial_s, fit, c)}
                                    for c in PREDICT_CORES],
                    "lab_cores": lab, "lab_speedup": predicted_speedup(serial_s, fit, lab),
                }

    compute_usd = compute_s * SANDBOX_MEMORY_GB * LAMBDA_GB_SECOND_USD
    model_id = next(((a["candidate"] or {}).get("model_id") for a in attempts
                     if (a["candidate"] or {}).get("model_id")), None)
    rate_in, rate_out = model_rates(model_id)
    model_usd = tokens_in / 1e6 * rate_in + tokens_out / 1e6 * rate_out
    report["cost"] = {
        "sandbox_seconds": round(compute_s, 1), "sandbox_usd": round(compute_usd, 4),
        "tokens_in": tokens_in, "tokens_out": tokens_out, "model_usd": round(model_usd, 4),
        "total_usd": round(compute_usd + model_usd, 4),
        "rates": {"lambda_gb_second_usd": LAMBDA_GB_SECOND_USD, "sandbox_memory_gb": SANDBOX_MEMORY_GB,
                  "model_input_usd_per_mtok": rate_in,
                  "model_output_usd_per_mtok": rate_out},
    }
    return report


def headline(report: dict) -> str:
    if report["status"] in ("verified", "check_passed"):
        b = report.get("benchmark")
        if b:
            return (f"Verified. {b['best']['speedup']}\u00d7 faster with {b['best']['threads']} threads "
                    f"({b['serial_s']:.2f} s to {b['best']['median_s']:.2f} s).")
        return "Verified."
    if report["status"] == "check_failed":
        return "Not safe: the parallel version does not behave like the serial program."
    return "Samantar could not produce a version that passed every check, so it kept your code serial."


def handler(event, context=None):
    job_id = event["jobId"]
    report = build_report(job_id)
    jobstore.put_json(job_id, "report.json", report)
    jobstore.add_event(job_id, "report", "done", headline(report), status="DONE", outcome=report["status"])
    return {"status": report["status"]}
