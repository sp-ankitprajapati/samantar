"""Compile, run, check and time C programs inside the sandbox.

Everything here treats the submitted program as untrusted:
  * each job gets a fresh working folder, wiped before and after use
    (Lambda reuses execution environments between invocations);
  * the program runs with a minimal environment, so it never sees AWS
    credentials, and in its own process group so a timeout kills all of it;
  * CPU time, file size and core dumps are capped with rlimits;
  * output goes to files and only the first part is read back.
"""
from __future__ import annotations

import ctypes
import os
import re
import resource
import shutil
import signal
import statistics
import subprocess
import time
import uuid

from .compare import DEFAULT_ATOL, DEFAULT_RTOL, compare_outputs

WORK_ROOT = os.environ.get("SAMANTAR_WORK_ROOT", "/tmp/samantar")
GCC = os.environ.get("SAMANTAR_CC", "gcc")
MAX_STDOUT = 256 * 1024
MAX_STDERR = 16 * 1024
MAX_SANITIZER_LOG = 1024 * 1024
MAX_FILE_MB = 64

SERIAL_FLAGS = ["-O2"]
OPENMP_FLAGS = ["-O2", "-fopenmp"]
PROFILE_FLAGS = ["-O2", "-g", "-pg", "-fno-omit-frame-pointer"]
RACE_FLAGS = ["-O1", "-g", "-fopenmp", "-fsanitize=thread", "-fno-omit-frame-pointer"]
TSAN_OPTIONS = ("ignore_noninstrumented_modules=1:halt_on_error=0:exitcode=66:"
                "report_signal_unsafe=0:history_size=3")


def harden_process() -> None:
    """Make this process non-dumpable so child programs can't read its
    memory or /proc/<pid>/environ (where Lambda keeps credentials)."""
    try:
        libc = ctypes.CDLL(None)
        libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 4
    except Exception:
        pass


def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def find_archer() -> tuple[str | None, str | None]:
    """Locate LLVM's Archer tool and the OpenMP runtime folder next to it.
    Pointing libomp at Archer explicitly avoids depending on where the
    runtime happens to be loaded from."""
    import glob
    for path in sorted(glob.glob("/usr/lib/llvm-*/lib/libarcher.so"), reverse=True) + \
            ["/usr/lib/x86_64-linux-gnu/libarcher.so", "/usr/local/lib/libarcher.so"]:
        if os.path.exists(path):
            return path, os.path.dirname(path)
    return None, None


def find_clang() -> str | None:
    for name in ("clang", "clang-18", "clang-19", "clang-17", "clang-16"):
        if shutil.which(name):
            return name
    return None


class Workspace:
    """A fresh folder for one job. The whole work root is wiped on entry
    and exit, so nothing from a previous job survives."""

    def __enter__(self) -> str:
        shutil.rmtree(WORK_ROOT, ignore_errors=True)
        self.path = os.path.join(WORK_ROOT, uuid.uuid4().hex)
        os.makedirs(self.path, mode=0o700)
        return self.path

    def __exit__(self, *exc) -> None:
        shutil.rmtree(WORK_ROOT, ignore_errors=True)


def _child_env(workdir: str, extra: dict | None = None) -> dict:
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": workdir,
        "TMPDIR": workdir,
    }
    if extra:
        env.update(extra)
    return env


def _read_head(path: str, limit: int) -> tuple[str, bool]:
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            data = f.read(limit)
        return data.decode("utf-8", errors="replace"), size > limit
    except FileNotFoundError:
        return "", False


def run_process(cmd: list[str], workdir: str, *, timeout: float, threads: int = 1,
                extra_env: dict | None = None, stderr_limit: int = MAX_STDERR) -> dict:
    """Run cmd in workdir with limits. Never raises for a bad program."""
    tag = uuid.uuid4().hex[:8]
    out_path = os.path.join(workdir, f".stdout-{tag}")
    err_path = os.path.join(workdir, f".stderr-{tag}")
    cpu_limit = int(timeout * max(threads, 1) + 30)

    def limits() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit + 5))
        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE_MB << 20, MAX_FILE_MB << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    env = _child_env(workdir, extra_env)
    timed_out = False
    start = time.perf_counter()
    with open(out_path, "wb") as out, open(err_path, "wb") as err:
        try:
            proc = subprocess.Popen(cmd, cwd=workdir, env=env, stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=err, preexec_fn=limits,
                                    start_new_session=True)
        except OSError as e:
            return {"exit_code": None, "time_s": 0.0, "stdout": "", "stderr": str(e),
                    "timed_out": False, "stdout_truncated": False}
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    elapsed = time.perf_counter() - start
    stdout, truncated = _read_head(out_path, MAX_STDOUT)
    stderr, _ = _read_head(err_path, stderr_limit)
    for p in (out_path, err_path):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
    code = proc.returncode
    return {
        "exit_code": code,
        "signal": -code if code is not None and code < 0 else None,
        "time_s": round(elapsed, 4),
        "stdout": stdout,
        "stderr": stderr,
        "timed_out": timed_out,
        "stdout_truncated": truncated,
    }


def compile_program(source_path: str, out_path: str, flags: list[str],
                    compiler: str = GCC, timeout: float = 120) -> dict:
    workdir = os.path.dirname(source_path)
    cmd = [compiler, *flags, "-o", out_path, source_path, "-lm"]
    res = run_process(cmd, workdir, timeout=timeout)
    ok = res["exit_code"] == 0 and os.path.exists(out_path)
    return {
        "ok": ok,
        "command": " ".join([compiler, *flags, "-o", os.path.basename(out_path),
                             os.path.basename(source_path), "-lm"]),
        "errors": "" if ok else (res["stderr"] or "compiler timed out")[:8000],
        "warnings": res["stderr"][:4000] if ok else "",
    }


def _write(workdir: str, name: str, text: str) -> str:
    path = os.path.join(workdir, name)
    with open(path, "w") as f:
        f.write(text)
    return path


def _run_ok(res: dict) -> bool:
    return res["exit_code"] == 0 and not res["timed_out"]


def _describe_failure(res: dict) -> str:
    if res["timed_out"]:
        return "the program did not finish within the time limit"
    if res.get("signal"):
        return f"the program crashed (signal {res['signal']})"
    return f"the program exited with code {res['exit_code']}"


# ---------------------------------------------------------------- profiling

_GPROF_LINE = re.compile(
    r"^\s*(?P<pct>\d+(?:\.\d+)?)\s+(?P<cum>\d+(?:\.\d+)?)\s+(?P<self>\d+(?:\.\d+)?)"
    r"(?:\s+\d+\s+\S+\s+\S+)?\s+(?P<name>.+?)\s*$")
_LOCATION = re.compile(r"(?P<func>[^\s(]+)\s*\((?P<file>[^:()]+):(?P<line>\d+)")


def profile_program(source_path: str, args: list[str], workdir: str,
                    timeout: float) -> list[dict]:
    """Line-level hot spots from gprof. Returns [] if gprof isn't available."""
    if not shutil.which("gprof"):
        return []
    binary = os.path.join(workdir, "profiled")
    comp = compile_program(source_path, binary, PROFILE_FLAGS)
    if not comp["ok"]:
        return []
    run = run_process([binary, *args], workdir, timeout=timeout)
    gmon = os.path.join(workdir, "gmon.out")
    if not _run_ok(run) or not os.path.exists(gmon):
        return []
    rep = run_process(["gprof", "-b", "-l", "-p", binary, gmon], workdir, timeout=60,
                      stderr_limit=4096)
    by_line: dict[tuple[str, int], float] = {}
    for line in rep["stdout"].splitlines():
        m = _GPROF_LINE.match(line)
        if not m:
            continue
        loc = _LOCATION.search(m.group("name"))
        if not loc:
            continue
        key = (loc.group("func"), int(loc.group("line")))
        by_line[key] = by_line.get(key, 0.0) + float(m.group("pct"))
    hot = sorted(by_line.items(), key=lambda kv: kv[1], reverse=True)[:10]
    return [{"function": f, "line": ln, "percent": round(p, 1)} for (f, ln), p in hot if p > 0]


# ------------------------------------------------------------- race check

def race_check(source_path: str, args: list[str], workdir: str, *, threads: int = 4,
               timeout: float = 180) -> dict:
    """Build with ThreadSanitizer (Archer is loaded automatically by LLVM's
    OpenMP runtime) and report data races in the submitted source."""
    clang = find_clang()
    if not clang:
        return {"status": "unavailable", "reason": "clang is not installed in this sandbox"}
    binary = os.path.join(workdir, "race_checked")
    comp = compile_program(source_path, binary, RACE_FLAGS, compiler=clang)
    if not comp["ok"]:
        return {"status": "unavailable",
                "reason": "could not build the race-checking version",
                "detail": comp["errors"][:2000]}

    tsan = TSAN_OPTIONS
    archer, llvm_lib = find_archer()
    symbolizer = None
    if llvm_lib:
        candidate = os.path.join(os.path.dirname(llvm_lib), "bin", "llvm-symbolizer")
        symbolizer = candidate if os.path.exists(candidate) else shutil.which("llvm-symbolizer")
    if symbolizer:
        tsan += f":external_symbolizer_path={symbolizer}"
    env = {"OMP_NUM_THREADS": str(threads), "TSAN_OPTIONS": tsan, "ARCHER_OPTIONS": "verbose=1",
           "OMP_TOOL_VERBOSE_INIT": "stderr"}
    if archer:
        env["OMP_TOOL_LIBRARIES"] = archer
        env["LD_LIBRARY_PATH"] = llvm_lib
    res = run_process([binary, *args], workdir, timeout=timeout, threads=threads,
                      extra_env=env, stderr_limit=MAX_SANITIZER_LOG)
    log = res["stderr"]
    if ("FATAL: ThreadSanitizer" in log or "unexpected memory mapping" in log) and shutil.which("setarch"):
        # Some kernels randomise memory too much for TSan; retry with ASLR off.
        res = run_process(["setarch", os.uname().machine, "-R", binary, *args], workdir,
                          timeout=timeout, threads=threads, extra_env=env,
                          stderr_limit=MAX_SANITIZER_LOG)
        log = res["stderr"]
    if "FATAL: ThreadSanitizer" in log:
        return {"status": "unavailable", "reason": "ThreadSanitizer could not start here",
                "detail": log[:1500]}
    if res["timed_out"]:
        return {"status": "inconclusive",
                "reason": "the race check ran out of time; use a smaller test input",
                "time_s": res["time_s"]}

    reports, locations = parse_race_reports(log, os.path.basename(source_path))
    # Archer prints its start-up line on stdout; libomp's tool loader on stderr.
    startup = (res.get("stdout") or "") + "\n" + log
    archer_active = "Archer detected OpenMP application with TSan" in startup
    tool_init = "\n".join(line for line in startup.splitlines()
                          if "archer" in line.lower() or "tool" in line.lower())[:800]
    first = log.find("WARNING: ThreadSanitizer: data race")
    return {
        "status": "failed" if reports else "passed",
        "races": len(locations) or reports,
        "reports": reports,
        "locations": locations[:10],
        "archer_active": archer_active,
        "tool_init": tool_init,
        "symbolized": bool(symbolizer),
        "threads": threads,
        "time_s": res["time_s"],
        "excerpt": log[first:first + 1200] if first >= 0 else "",
    }


_FRAME = re.compile(r"#\d+\s+(?P<func>\S+)\s+(?:\S*/)?(?P<file>[^\s/:]+):(?P<line>\d+)")


def parse_race_reports(log: str, source_name: str) -> tuple[int, list[dict]]:
    """Count ThreadSanitizer race reports and find the source lines involved.
    Each report lists two conflicting accesses with stack frames; the
    first frame in the submitted file is the line to show the user."""
    blocks = log.split("WARNING: ThreadSanitizer: data race")[1:]
    locations, seen = [], set()
    for block in blocks:
        block = block.split("==================")[0]
        for m in _FRAME.finditer(block):
            if m.group("file") != source_name:
                continue
            key = (int(m.group("line")), m.group("func"))
            if key not in seen:
                seen.add(key)
                locations.append({"line": key[0], "function": key[1]})
            break
    return len(blocks), locations


# ----------------------------------------------------------------- actions

def thread_counts_for_checks(cpus: int) -> list[int]:
    return sorted({t for t in (1, 2, 4, cpus) if t <= cpus})


def baseline(source: str, args: list[str], *, mode: str = "parallelize",
             timeout: float = 300, with_profile: bool = True) -> dict:
    """Compile and run the serial program to get the reference output.

    In "check" mode the source already contains OpenMP pragmas; compiling
    without -fopenmp ignores them, which gives the serial meaning of the
    same program."""
    with Workspace() as wd:
        src = _write(wd, "program.c", source)
        binary = os.path.join(wd, "serial")
        comp = compile_program(src, binary, SERIAL_FLAGS)
        if not comp["ok"]:
            return {"ok": False, "stage": "compile", "compile": comp}
        run = run_process([binary, *args], wd, timeout=timeout)
        if not _run_ok(run):
            return {"ok": False, "stage": "run", "compile": comp,
                    "error": _describe_failure(run), "run": run}
        hot = profile_program(src, args, wd, timeout) if with_profile else []
        return {"ok": True, "compile": comp, "run": run, "profile": hot,
                "cpu_count": cpu_count()}


def compile_check(source: str) -> dict:
    with Workspace() as wd:
        src = _write(wd, "candidate.c", source)
        return compile_program(src, os.path.join(wd, "candidate"), OPENMP_FLAGS)


def verify(source: str, expected_stdout: str, args: list[str], *,
           check_args: list[str] | None = None, rtol: float = DEFAULT_RTOL,
           atol: float = DEFAULT_ATOL, timeout: float = 300) -> dict:
    """Decide whether a parallel version is safe to use. The AI that wrote
    it has no say: only these checks do."""
    checks: list[dict] = []
    with Workspace() as wd:
        src = _write(wd, "candidate.c", source)
        binary = os.path.join(wd, "candidate")
        comp = compile_program(src, binary, OPENMP_FLAGS)
        checks.append({"name": "compile", "passed": comp["ok"],
                       "detail": comp["errors"] or "compiled with gcc -O2 -fopenmp"})
        if not comp["ok"]:
            return {"passed": False, "checks": checks, "summary": "The new version does not compile."}

        race = race_check(src, check_args or args, wd)
        checks.append({"name": "race", "passed": race["status"] != "failed", **race})

        cpus = cpu_count()
        per_thread = []
        outputs_ok = True
        for t in thread_counts_for_checks(cpus):
            run = run_process([binary, *args], wd, timeout=timeout, threads=t,
                              extra_env={"OMP_NUM_THREADS": str(t)})
            if not _run_ok(run):
                outputs_ok = False
                per_thread.append({"threads": t, "matches": False, "error": _describe_failure(run),
                                   "stderr": run["stderr"][:1000]})
                continue
            cmp = compare_outputs(expected_stdout, run["stdout"], rtol, atol).to_dict()
            outputs_ok &= cmp["matches"]
            per_thread.append({"threads": t, "time_s": run["time_s"], **cmp})
        checks.append({"name": "outputs", "passed": outputs_ok, "per_thread": per_thread,
                       "rtol": rtol, "atol": atol})

        top = max(thread_counts_for_checks(cpus))
        again = run_process([binary, *args], wd, timeout=timeout, threads=top,
                            extra_env={"OMP_NUM_THREADS": str(top)})
        repeat_ok = _run_ok(again) and compare_outputs(expected_stdout, again["stdout"], rtol, atol).matches
        checks.append({"name": "repeat", "passed": repeat_ok, "threads": top,
                       "detail": "a second run with the most threads also matched" if repeat_ok
                       else "a second run gave a different answer"})

    passed = all(c["passed"] for c in checks)
    if not passed:
        failed = [c["name"] for c in checks if not c["passed"]]
        summary = "Failed: " + ", ".join(failed) + "."
    elif race["status"] != "passed":
        summary = "Outputs match at every thread count, but the race check could not run: " + race.get("reason", "")
    else:
        summary = "No data races found, and the output matches the serial run at every thread count."
    return {"passed": passed, "checks": checks, "summary": summary, "cpu_count": cpus}


def benchmark(original_source: str, candidate_source: str, args: list[str], *,
              repeats: int = 3, timeout: float = 300) -> dict:
    """Time the serial original and the parallel version at 1..N threads."""
    with Workspace() as wd:
        orig = _write(wd, "original.c", original_source)
        cand = _write(wd, "candidate.c", candidate_source)
        serial_bin, par_bin = os.path.join(wd, "serial"), os.path.join(wd, "parallel")
        for src, out, flags in ((orig, serial_bin, SERIAL_FLAGS), (cand, par_bin, OPENMP_FLAGS)):
            comp = compile_program(src, out, flags)
            if not comp["ok"]:
                return {"ok": False, "error": "compile failed", "detail": comp["errors"]}

        def timed(binary: str, threads: int, n: int) -> list[float]:
            times = []
            for _ in range(n):
                r = run_process([binary, *args], wd, timeout=timeout, threads=threads,
                                extra_env={"OMP_NUM_THREADS": str(threads)})
                if not _run_ok(r):
                    raise RuntimeError(_describe_failure(r))
                times.append(r["time_s"])
            return times

        cpus = cpu_count()
        try:
            first = timed(serial_bin, 1, 1)
            # keep the whole benchmark inside Lambda's 15-minute limit
            n = repeats if first[0] * (repeats * 2.5) < 600 else 1
            serial_times = first + timed(serial_bin, 1, n - 1)
            levels = list(range(1, cpus + 1)) if first[0] * n * cpus < 500 else thread_counts_for_checks(cpus)
            parallel = []
            for t in levels:
                times = timed(par_bin, t, n)
                parallel.append({"threads": t, "times": times, "median_s": statistics.median(times)})
        except RuntimeError as e:
            return {"ok": False, "error": str(e)}
        return {
            "ok": True,
            "cpu_count": cpus,
            "repeats": n,
            "serial": {"times": serial_times, "median_s": statistics.median(serial_times)},
            "parallel": parallel,
        }


PROBE_SOURCE = """#include <stdio.h>
int main(void) {
    double sum = 0.0;
#pragma omp parallel for reduction(+:sum)
    for (int i = 0; i < 100000; i++) sum += i * 0.5;
    printf("%.1f\\n", sum);
    return 0;
}
"""


def race_probe() -> dict:
    """Race-check a tiny correct OpenMP program and report how the checker
    started, so a deployment can confirm that Archer is active."""
    with Workspace() as wd:
        src = _write(wd, "probe.c", PROBE_SOURCE)
        res = race_check(src, [], wd, threads=2, timeout=60)
    return {k: res.get(k) for k in ("status", "races", "archer_active", "tool_init", "reason", "detail")}
