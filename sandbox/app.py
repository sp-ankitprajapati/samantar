"""Lambda entry point for the sandbox.

This function has no AWS permissions and runs in a VPC with no route to the
internet. It only compiles and runs code it is given, and returns results.
"""
import time

from samantar_sandbox import runner

runner.harden_process()

MAX_SOURCE = 200 * 1024
MAX_ARGS = 16
MAX_ARG_LEN = 64


def _clean_args(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.split()
    args = [str(a) for a in value][:MAX_ARGS]
    for a in args:
        if len(a) > MAX_ARG_LEN or "\x00" in a:
            raise ValueError("arguments must be short plain strings")
    return args


def _source(event, key="source") -> str:
    src = event.get(key) or ""
    if not src.strip():
        raise ValueError(f"missing {key}")
    if len(src.encode()) > MAX_SOURCE:
        raise ValueError("source file is too large (limit 200 KB)")
    return src


def handler(event, context=None):
    started = time.perf_counter()
    result = _dispatch(event)
    if isinstance(result, dict):
        result["elapsed_s"] = round(time.perf_counter() - started, 3)
    return result


def _dispatch(event):
    action = event.get("action")
    try:
        args = _clean_args(event.get("args"))
        if action == "baseline":
            return runner.baseline(_source(event), args, mode=event.get("mode", "parallelize"),
                                   with_profile=event.get("profile", True))
        if action == "compile_check":
            return runner.compile_check(_source(event))
        if action == "verify":
            return runner.verify(_source(event), event.get("expected_stdout", ""), args,
                                 check_args=_clean_args(event.get("check_args")) or None,
                                 rtol=float(event.get("rtol", 1e-6)),
                                 atol=float(event.get("atol", 1e-9)))
        if action == "benchmark":
            return runner.benchmark(_source(event, "original_source"), _source(event, "candidate_source"),
                                    args, repeats=int(event.get("repeats", 3)))
        if action == "selftest":
            return {"cpu_count": runner.cpu_count(), "clang": runner.find_clang(),
                    "gprof": bool(runner.shutil.which("gprof")),
                    "archer": runner.find_archer()[0], "race_probe": runner.race_probe()}
        return {"ok": False, "error": f"unknown action {action!r}"}
    except ValueError as e:
        return {"ok": False, "error": str(e)}
