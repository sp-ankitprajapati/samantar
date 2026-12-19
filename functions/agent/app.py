"""Propose stage: an AI agent adds OpenMP to the hot loops.

Built with Strands Agents (AWS's open-source agent SDK) on Amazon Bedrock.
The agent may compile its draft through the sandbox, but it cannot approve
its own work: the separate Verify stage decides whether the code is safe.

If the model cannot be reached because the account has no Bedrock access
(new accounts can be held for a while), or if the job asks for it, a
rule-based proposer with no AI writes the candidate instead. Every candidate,
from either source, goes through the same verifier, and the report says which
one wrote the code.
"""
from __future__ import annotations

import difflib
import json
import os
import time

import boto3
from botocore.config import Config
from pydantic import BaseModel, Field
from strands import Agent, tool
from strands.models.bedrock import BedrockModel

import jobstore
import rules

MODEL_ID = os.environ.get("MODEL_ID", "in.anthropic.claude-sonnet-5")
BEDROCK_REGION = os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION", "ap-south-1")
SANDBOX_FUNCTION = os.environ.get("SANDBOX_FUNCTION", "")
# auto: the AI agent, with the rule-based proposer as a fallback when the model is unavailable.
PROPOSER = os.environ.get("PROPOSER", "auto")

# Messages Bedrock returns when the account or model cannot be used at all.
MODEL_UNAVAILABLE = ("operation not allowed", "being verified", "don't have access", "do not have access",
                     "not authorized to perform", "access denied", "accessdeniedexception",
                     "model access", "is not available", "unrecognizedclientexception")

_lambda = boto3.client("lambda", config=Config(read_timeout=180, retries={"max_attempts": 0}))

SYSTEM_PROMPT = """You are the parallelisation agent in Samantar. You add OpenMP to a \
single-file, serial C program written by a researcher who is not a parallel-programming expert.

Rules:
1. Change as little as possible. Prefer adding #pragma omp lines with the clauses they need \
(private, shared, reduction, schedule, collapse). Add #include <omp.h> only if you call OpenMP functions.
2. Never change what the program computes or prints. Keep every printf format and the order of \
output exactly the same. Do not change algorithms, data types, constants or random-number generation.
3. Only parallelise loops whose iterations are independent, or can be made independent with \
private variables or a reduction. If a loop carries a dependency from one iteration to the next \
(a time-step loop, or a recurrence such as a[i] = a[i-1] + x), leave it serial and parallelise \
the loops inside it instead.
4. Check every variable written inside a parallel loop. Accumulators need a reduction clause. \
Temporaries must be private (declaring them inside the loop body does this). Arrays indexed by a \
value computed in the loop, such as hist[bin]++, need an array reduction such as \
reduction(+:hist[:nbins]) or atomic updates.
5. Use schedule(dynamic) or schedule(guided) only when iterations cost very different amounts, \
such as escape-time loops. Otherwise keep the default static schedule.
6. Do not parallelise loops that call rand(), print, or change global state, unless it is clearly safe.
7. Spend your effort on the hot lines from the profile and ignore loops that take a negligible share of time.
8. Before answering, call compile_check with your complete program. If it reports errors, fix them \
and check again.

A separate verifier compiles your code, runs a data-race detector and compares the output with the \
serial program at several thread counts. Code that fails is rejected, so be careful rather than aggressive.
Write every explanation in plain English for a scientist who has never used OpenMP."""


class Change(BaseModel):
    line: int = Field(description="line number in the ORIGINAL program where this change applies")
    code: str = Field(description="the line you added or changed, for example the full #pragma")
    why: str = Field(description="one or two plain-English sentences: why this is safe and what it does")


class Candidate(BaseModel):
    parallel_source: str = Field(description="the complete parallel C program, without line numbers")
    changes: list[Change] = Field(description="every change you made, in source order")
    left_serial: list[str] = Field(default_factory=list,
                                   description="loops you deliberately left serial, each with a short reason")
    summary: str = Field(description="two or three sentences for the user: what you parallelised and what to expect")


Candidate.model_rebuild()


@tool
def compile_check(source: str) -> str:
    """Compile a complete C program with gcc -O2 -fopenmp and report any errors.

    Args:
        source: the complete C source code to compile
    """
    if not SANDBOX_FUNCTION:
        return "compile check is not configured; skip it"
    resp = _lambda.invoke(FunctionName=SANDBOX_FUNCTION,
                          Payload=json.dumps({"action": "compile_check", "source": source}).encode())
    result = json.loads(resp["Payload"].read())
    if result.get("ok"):
        return "Compiled without errors." + (f" Warnings:\n{result['warnings']}" if result.get("warnings") else "")
    return "Compilation failed:\n" + (result.get("errors") or result.get("error") or "unknown error")


def numbered(source: str) -> str:
    return "\n".join(f"{i:4d}| {line}" for i, line in enumerate(source.splitlines(), start=1))


def describe_failure(verify: dict) -> str:
    """Turn a verifier report into feedback the agent can act on."""
    lines = [f"Verifier result: {verify.get('summary', 'failed')}"]
    for check in verify.get("checks", []):
        if check.get("passed"):
            continue
        name = check["name"]
        if name == "compile":
            lines.append("Compile errors:\n" + str(check.get("detail", ""))[:3000])
        elif name == "race":
            locs = ", ".join(f"line {l['line']} in {l['function']}" for l in check.get("locations", []))
            lines.append(f"Data races detected at: {locs or 'unknown location'} "
                         "(line numbers refer to your previous attempt).")
        elif name == "outputs":
            for pt in check.get("per_thread", []):
                if pt.get("matches"):
                    continue
                if pt.get("error"):
                    lines.append(f"With {pt['threads']} threads the program failed: {pt['error']}")
                for mm in pt.get("mismatches", [])[:3]:
                    lines.append(f"With {pt['threads']} threads: expected {mm.get('expected')!r}, "
                                 f"got {mm.get('actual')!r}")
        elif name == "repeat":
            lines.append("Running twice with the same thread count gave different answers, "
                         "which usually means a data race.")
    return "\n".join(lines)


def build_prompt(job: dict, baseline: dict, previous: list[dict]) -> str:
    profile = baseline.get("profile") or []
    hot = "\n".join(f"  line {p['line']}: {p['percent']}% of run time" for p in profile) or \
        "  (no profile available; judge from the code)"
    parts = [
        f"Program: {job.get('title') or 'user program'}",
        f"It is run as: ./program {' '.join(job.get('args', []))}",
        f"Serial run time on this input: {baseline['run']['time_s']} s on one core. "
        f"The machine has {baseline.get('cpu_count', 6)} cores.",
        "Where the time goes (gprof, by source line):",
        hot,
        "",
        "The serial program, with line numbers for reference only:",
        numbered(job["source"]),
    ]
    for prev in previous:
        parts += [
            "",
            f"Your attempt {prev['attempt']} was rejected. Its changes were:",
            prev["diff"] or "(no diff)",
            describe_failure(prev["verify"]),
            "Fix the problem. If a loop cannot be parallelised safely, leave it serial.",
        ]
    parts += ["", "Return the full parallel program and explain each change."]
    return "\n".join(parts)


def unified_diff(original: str, candidate: str) -> str:
    return "".join(difflib.unified_diff(original.splitlines(keepends=True),
                                        candidate.splitlines(keepends=True),
                                        fromfile="serial.c", tofile="parallel.c", n=2))


def logic_changes(original: str, candidate: str) -> list[str]:
    """Lines the agent changed that are not OpenMP directives or includes.
    A handful is normal (moving a declaration into a loop); many means the
    agent rewrote the program, which the report flags."""
    changed = []
    for line in difflib.ndiff(original.splitlines(), candidate.splitlines()):
        if line[:2] not in ("+ ", "- "):
            continue
        body = line[2:].strip()
        if not body or body.startswith("#pragma omp") or body == "#include <omp.h>":
            continue
        changed.append(line)
    return changed


def strip_fences(source: str) -> str:
    s = source.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s.rstrip() + "\n"


def make_agent() -> Agent:
    model = BedrockModel(model_id=MODEL_ID, region_name=BEDROCK_REGION, temperature=0.2, max_tokens=12000)
    return Agent(model=model, tools=[compile_check], system_prompt=SYSTEM_PROMPT, callback_handler=None)


def model_unavailable(exc: BaseException) -> bool:
    """True when the error means the model cannot be used at all, not that the request was bad."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        text = f"{type(exc).__name__} {exc}".lower()
        if any(marker in text for marker in MODEL_UNAVAILABLE):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def short_error(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return text[:300]


def propose_with_ai(job: dict, baseline: dict, previous: list[dict]) -> dict:
    started = time.time()
    agent = make_agent()
    result = agent(build_prompt(job, baseline, previous), structured_output_model=Candidate,
                   limits={"turns": 12, "structured_output_attempts": 2})
    candidate: Candidate = result.structured_output
    usage = dict(result.metrics.accumulated_usage or {})
    return {
        "proposer": "ai",
        "model_id": MODEL_ID,
        "source": strip_fences(candidate.parallel_source),
        "changes": [c.model_dump() for c in candidate.changes],
        "left_serial": candidate.left_serial,
        "summary": candidate.summary,
        "usage": {"input_tokens": usage.get("inputTokens", 0), "output_tokens": usage.get("outputTokens", 0)},
        "seconds": round(time.time() - started, 1),
    }


def propose_with_rules(job: dict, baseline: dict, attempt: int, reason: str) -> dict:
    started = time.time()
    try:
        cand = rules.propose(job["source"], baseline.get("profile") or [], attempt)
    except rules.RulesError as exc:
        raise RuntimeError(f"Rule-based proposer (no AI): {exc}") from exc
    return {
        "proposer": "rules",
        "model_id": None,
        "fallback_reason": reason,
        "source": cand["parallel_source"].rstrip() + "\n",
        "changes": cand["changes"],
        "left_serial": cand["left_serial"],
        "summary": cand["summary"],
        "usage": {"input_tokens": 0, "output_tokens": 0},
        "seconds": round(time.time() - started, 2),
    }


def handler(event, context=None):
    job_id = event["jobId"]
    attempt = int(event.get("attempt", 1))
    job = jobstore.get_json(job_id, "input.json")
    baseline = jobstore.get_json(job_id, "baseline.json")
    previous, earlier = [], []
    for n in range(1, attempt):
        cand = jobstore.get_json(job_id, f"candidate-{n}.json")
        ver = jobstore.get_json(job_id, f"verify-{n}.json")
        earlier.append(cand)
        previous.append({"attempt": n, "diff": cand.get("diff", ""), "verify": ver})

    requested = job.get("proposer") or PROPOSER
    fallback = next((c.get("fallback_reason") for c in earlier if c.get("proposer") == "rules"), None)
    if requested == "rules":
        fallback = fallback or "Rule-based mode was chosen for this job."
    if fallback:
        jobstore.add_event(job_id, "propose", "running", f"Rule-based proposer (no AI) is writing attempt {attempt}")
        record = propose_with_rules(job, baseline, attempt, fallback)
    else:
        jobstore.add_event(job_id, "propose", "running", f"AI agent is writing attempt {attempt}")
        try:
            record = propose_with_ai(job, baseline, previous)
        except Exception as exc:
            if requested != "auto" or not model_unavailable(exc):
                raise
            reason = f"The AI model could not be used on this AWS account ({short_error(exc)})."
            jobstore.add_event(job_id, "propose", "running",
                               "AI model unavailable on this account, so the rule-based proposer (no AI) "
                               f"is writing attempt {attempt}")
            record = propose_with_rules(job, baseline, attempt, reason)

    record.update({
        "attempt": attempt,
        "diff": unified_diff(job["source"], record["source"]),
        "logic_changes": logic_changes(job["source"], record["source"])[:40],
    })
    jobstore.put_json(job_id, f"candidate-{attempt}.json", record)
    who = "rule-based proposer" if record["proposer"] == "rules" else "AI agent"
    jobstore.add_event(job_id, "propose", "done",
                       f"Attempt {attempt}: {len(record['changes'])} change(s) proposed by the {who}")
    return {"attempt": attempt, "changes": len(record["changes"]), "proposer": record["proposer"]}
