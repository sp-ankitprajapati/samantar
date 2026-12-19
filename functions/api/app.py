"""HTTP API: start a job and read its progress and report."""
from __future__ import annotations

import json
import os
import re
import uuid

import boto3

import jobstore

STATE_MACHINE_ARN = os.environ.get("STATE_MACHINE_ARN", "")
MAX_SOURCE = 100 * 1024
ARG_PATTERN = re.compile(r"^[A-Za-z0-9_.,=+:-]{1,64}$")

_sfn = boto3.client("stepfunctions")


def _response(status: int, body: dict) -> dict:
    return {"statusCode": status, "headers": {"Content-Type": "application/json"},
            "body": json.dumps(body)}


class BadRequest(Exception):
    pass


def _args(value, field: str) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        value = value.split()
    if not isinstance(value, list) or len(value) > 16:
        raise BadRequest(f"{field} must be a list of at most 16 arguments")
    out = [str(v) for v in value]
    for a in out:
        if not ARG_PATTERN.match(a):
            raise BadRequest(f"argument {a!r} has characters that are not allowed")
    return out


def parse_job(body: dict) -> dict:
    mode = body.get("mode", "parallelize")
    if mode not in ("parallelize", "check"):
        raise BadRequest("mode must be 'parallelize' or 'check'")
    source = body.get("source") or ""
    if not isinstance(source, str) or not source.strip():
        raise BadRequest("source is required")
    if len(source.encode()) > MAX_SOURCE:
        raise BadRequest("source is too large (limit 100 KB, one file)")
    if "main" not in source:
        raise BadRequest("the program needs a main() function")
    if mode == "check" and "#pragma omp" not in source:
        raise BadRequest("check mode needs code that already has OpenMP pragmas")
    try:
        lab_cores = int(body.get("lab_cores", 32))
    except (TypeError, ValueError):
        raise BadRequest("lab_cores must be a number")
    if not 1 <= lab_cores <= 512:
        raise BadRequest("lab_cores must be between 1 and 512")
    title = str(body.get("title") or "My program")[:80]
    proposer = body.get("proposer", "auto")
    if proposer not in ("auto", "rules"):
        raise BadRequest("proposer must be 'auto' (AI agent) or 'rules' (no AI)")
    return {"mode": mode, "source": source, "args": _args(body.get("args"), "args"),
            "check_args": _args(body.get("check_args"), "check_args"),
            "lab_cores": lab_cores, "title": title, "proposer": proposer}


def create_job(body: dict) -> dict:
    job = parse_job(body)
    job_id = uuid.uuid4().hex
    jobstore.put_json(job_id, "input.json", job)
    jobstore.create_job(job_id, job["mode"], job["title"])
    _sfn.start_execution(stateMachineArn=STATE_MACHINE_ARN, name=job_id,
                         input=json.dumps({"jobId": job_id, "mode": job["mode"], "attempt": 1}))
    return {"jobId": job_id}


def get_job(job_id: str) -> dict | None:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id or ""):
        return None
    item = jobstore.get_job(job_id)
    if not item:
        return None
    item.pop("expiresAt", None)
    if item.get("status") == "DONE":
        item["report"] = jobstore.get_json(job_id, "report.json")
    return item


def handler(event, context=None):
    route = event.get("routeKey", "")
    try:
        if route == "POST /jobs":
            body = json.loads(event.get("body") or "{}")
            return _response(202, create_job(body))
        if route == "GET /jobs/{jobId}":
            item = get_job((event.get("pathParameters") or {}).get("jobId", ""))
            return _response(200, item) if item else _response(404, {"error": "job not found"})
        return _response(404, {"error": "not found"})
    except BadRequest as e:
        return _response(400, {"error": str(e)})
    except json.JSONDecodeError:
        return _response(400, {"error": "request body must be JSON"})
