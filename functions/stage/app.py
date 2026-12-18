"""Baseline, Verify and Benchmark stages.

This function holds the job's data (S3, DynamoDB) and hands code to the
sandbox function, which has no AWS permissions and no network. The sandbox
only ever sees the source code and arguments it needs.
"""
from __future__ import annotations

import json
import os

import boto3
from botocore.config import Config

import jobstore

SANDBOX_FUNCTION = os.environ.get("SANDBOX_FUNCTION", "")
_lambda = boto3.client("lambda", config=Config(read_timeout=905, connect_timeout=10,
                                               retries={"max_attempts": 0}))


class SandboxError(Exception):
    pass


def sandbox(payload: dict) -> dict:
    resp = _lambda.invoke(FunctionName=SANDBOX_FUNCTION, Payload=json.dumps(payload).encode())
    body = json.loads(resp["Payload"].read() or b"{}")
    if resp.get("FunctionError"):
        raise SandboxError(body.get("errorMessage", "sandbox failed"))
    return body


def candidate_source(job_id: str, job: dict, attempt: int) -> str:
    if job["mode"] == "check":
        return job["source"]
    return jobstore.get_json(job_id, f"candidate-{attempt}.json")["source"]


def do_baseline(job_id: str) -> dict:
    job = jobstore.get_json(job_id, "input.json")
    jobstore.add_event(job_id, "baseline", "running", "Compiling and running the serial version")
    res = sandbox({"action": "baseline", "source": job["source"], "args": job["args"],
                   "mode": job["mode"], "profile": job["mode"] == "parallelize"})
    jobstore.put_json(job_id, "baseline.json", res)
    if not res.get("ok"):
        reason = res.get("error") or ("it does not compile" if res.get("stage") == "compile" else "it failed")
        jobstore.add_event(job_id, "baseline", "failed", f"The serial program could not run: {reason}")
        return {"ok": False, "mode": job["mode"]}
    jobstore.add_event(job_id, "baseline", "done",
                       f"Serial run took {res['run']['time_s']} s on one core")
    return {"ok": True, "mode": job["mode"]}


def do_verify(job_id: str, attempt: int) -> dict:
    job = jobstore.get_json(job_id, "input.json")
    base = jobstore.get_json(job_id, "baseline.json")
    jobstore.add_event(job_id, "verify", "running",
                       f"Checking attempt {attempt}: race detector and output comparison")
    res = sandbox({"action": "verify", "source": candidate_source(job_id, job, attempt),
                   "expected_stdout": base["run"]["stdout"], "args": job["args"],
                   "check_args": job.get("check_args") or None})
    res["attempt"] = attempt
    jobstore.put_json(job_id, f"verify-{attempt}.json", res)
    status = "done" if res.get("passed") else "failed"
    jobstore.add_event(job_id, "verify", status, res.get("summary", ""), attempts=attempt)
    return {"passed": bool(res.get("passed")), "attempt": attempt}


def do_benchmark(job_id: str, attempt: int) -> dict:
    job = jobstore.get_json(job_id, "input.json")
    jobstore.add_event(job_id, "benchmark", "running", "Timing the verified version at every thread count")
    res = sandbox({"action": "benchmark", "original_source": job["source"],
                   "candidate_source": candidate_source(job_id, job, attempt),
                   "args": job["args"], "repeats": 3})
    res["attempt"] = attempt
    jobstore.put_json(job_id, "benchmark.json", res)
    if not res.get("ok"):
        jobstore.add_event(job_id, "benchmark", "failed", res.get("error", "benchmark failed"))
        return {"ok": False}
    jobstore.add_event(job_id, "benchmark", "done", "Timings recorded")
    return {"ok": True}


def do_fail(job_id: str, error: dict | None) -> dict:
    cause = ""
    if error:
        cause = str(error.get("Cause") or error.get("Error") or "")[:300]
    jobstore.add_event(job_id, "failed", "failed", "The run stopped: " + (cause or "unexpected error"),
                       status="FAILED")
    return {"ok": False}


def handler(event, context=None):
    stage = event["stage"]
    job_id = event["jobId"]
    attempt = int(event.get("attempt", 1))
    if stage == "baseline":
        return do_baseline(job_id)
    if stage == "verify":
        return do_verify(job_id, attempt)
    if stage == "benchmark":
        return do_benchmark(job_id, attempt)
    if stage == "fail":
        return do_fail(job_id, event.get("error"))
    raise ValueError(f"unknown stage {stage}")
