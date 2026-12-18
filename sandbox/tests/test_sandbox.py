"""Sandbox tests. Run locally with gcc; in CI they also run inside the
sandbox container image, where clang, libomp and Archer are installed and
the race check must give definite answers (set SAMANTAR_REQUIRE_RACE_CHECK=1)."""
import os
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))

from samantar_sandbox import runner  # noqa: E402
from samantar_sandbox.compare import compare_outputs, tokenize  # noqa: E402

REQUIRE_RACE = os.environ.get("SAMANTAR_REQUIRE_RACE_CHECK") == "1"


def sample(name: str) -> str:
    return (ROOT / "samples" / name).read_text()


def fixture(name: str) -> str:
    return (HERE / "fixtures" / name).read_text()


# ------------------------------------------------------------ comparison

def test_exact_text_and_integers():
    assert compare_outputs("counted 100\n", "counted 100\n").matches
    assert not compare_outputs("counted 100\n", "counted 99\n").matches
    assert not compare_outputs("total heat 1.0\n", "total warmth 1.0\n").matches


def test_float_tolerance():
    ok = compare_outputs("energy 1.2345678901e+00", "energy 1.2345678905e+00")
    assert ok.matches and ok.max_rel_diff > 0
    bad = compare_outputs("energy 1.2345678901e+00", "energy 1.2399999999e+00")
    assert not bad.matches


def test_words_with_digits_are_text():
    kinds = [t.is_number for t in tokenize("x86 v2 value 3.5")]
    assert kinds.count(True) == 1


def test_structure_change_fails():
    assert not compare_outputs("a 1 b 2", "a 1 b").matches


def test_nan_and_inf():
    assert compare_outputs("x nan", "x nan").matches
    assert compare_outputs("x inf", "x inf").matches
    assert not compare_outputs("x inf", "x 1.0").matches


# ---------------------------------------------------------- pipeline

ARGS = {"histogram": ["2000000", "64"], "heat2d": ["256", "50"]}


@pytest.fixture(scope="module")
def histogram_baseline():
    res = runner.baseline(sample("histogram.c"), ARGS["histogram"])
    assert res["ok"], res
    return res


def test_baseline_runs(histogram_baseline):
    assert "counted 2000000" in histogram_baseline["run"]["stdout"]
    assert histogram_baseline["cpu_count"] >= 1


def test_profile_finds_the_hot_loop():
    if not runner.shutil.which("gprof"):
        pytest.skip("gprof not installed")
    # long enough for gprof's 10 ms sampling to see the loop
    res = runner.baseline(sample("histogram.c"), ["40000000", "64"])
    assert res["ok"] and res["profile"], res.get("profile")
    hot_lines = {p["line"] for p in res["profile"][:3]}
    assert hot_lines & set(range(29, 38)), res["profile"]


def test_correct_parallel_version_passes(histogram_baseline):
    res = runner.verify(fixture("histogram_omp.c"), histogram_baseline["run"]["stdout"],
                        ARGS["histogram"])
    assert res["passed"], res
    race = next(c for c in res["checks"] if c["name"] == "race")
    if REQUIRE_RACE:
        assert race["status"] == "passed", race


def test_naive_parallel_version_is_rejected(histogram_baseline):
    if runner.cpu_count() < 2:
        pytest.skip("needs at least two CPUs for the race to show")
    res = runner.verify(sample("histogram_naive_omp.c"), histogram_baseline["run"]["stdout"],
                        ARGS["histogram"])
    assert not res["passed"]
    race = next(c for c in res["checks"] if c["name"] == "race")
    if REQUIRE_RACE:
        assert race["status"] == "failed", race
        assert any(loc["line"] for loc in race["locations"])


def test_check_mode_baseline_ignores_pragmas():
    res = runner.baseline(sample("histogram_naive_omp.c"), ARGS["histogram"], mode="check",
                          with_profile=False)
    assert res["ok"] and "counted 2000000" in res["run"]["stdout"]


def test_float_reduction_within_tolerance():
    base = runner.baseline(sample("heat2d.c"), ARGS["heat2d"], with_profile=False)
    assert base["ok"]
    res = runner.verify(fixture("heat2d_omp.c"), base["run"]["stdout"], ARGS["heat2d"])
    assert res["passed"], res


def test_compile_errors_are_reported():
    res = runner.compile_check("int main( { return 0; }")
    assert not res["ok"] and res["errors"]


def test_benchmark_shape():
    res = runner.benchmark(sample("histogram.c"), fixture("histogram_omp.c"), ARGS["histogram"],
                           repeats=1)
    assert res["ok"], res
    assert res["serial"]["median_s"] > 0
    assert [p["threads"] for p in res["parallel"]][0] == 1


def test_timeout_is_enforced():
    src = "int main(void){ volatile unsigned long i = 0; for(;;) i++; }"
    with runner.Workspace() as wd:
        path = runner._write(wd, "spin.c", src)
        binary = runner.os.path.join(wd, "spin")
        assert runner.compile_program(path, binary, runner.SERIAL_FLAGS)["ok"]
        res = runner.run_process([binary], wd, timeout=1)
    assert res["timed_out"]


def test_child_cannot_see_parent_environment(monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "should-not-leak")
    src = ('#include <stdio.h>\n#include <stdlib.h>\n'
           'int main(void){ const char *s = getenv("AWS_SECRET_ACCESS_KEY");'
           ' printf("%s\\n", s ? s : "none"); return 0; }')
    with runner.Workspace() as wd:
        path = runner._write(wd, "env.c", src)
        binary = runner.os.path.join(wd, "env")
        assert runner.compile_program(path, binary, runner.SERIAL_FLAGS)["ok"]
        res = runner.run_process([binary], wd, timeout=10)
    assert res["stdout"].strip() == "none"


SAMPLE_TSAN_LOG = """Archer detected OpenMP application with TSan, supplying OpenMP synchronization semantics
==================
WARNING: ThreadSanitizer: data race (pid=812)
  Write of size 8 at 0x7b0c00000010 by thread T3:
    #0 main.omp_outlined_debug__ /tmp/samantar/ab12/candidate.c:41:16 (race_checked+0xd2b5)
    #1 main.omp_outlined /tmp/samantar/ab12/candidate.c:34:1 (race_checked+0xd3a0)
    #2 __kmp_invoke_microtask <null> (libomp.so.5+0xd8d82)

  Previous write of size 8 at 0x7b0c00000010 by main thread:
    #0 main.omp_outlined_debug__ /tmp/samantar/ab12/candidate.c:41:16 (race_checked+0xd2b5)

SUMMARY: ThreadSanitizer: data race /tmp/samantar/ab12/candidate.c:41:16 in main.omp_outlined_debug__
==================
==================
WARNING: ThreadSanitizer: data race (pid=812)
  Read of size 8 at 0x7b0c00000018 by thread T1:
    #0 <null> <null> (race_checked+0xd2b5)
SUMMARY: ThreadSanitizer: data race (race_checked+0xd2b5)
==================
"""


def test_parse_race_reports_finds_user_lines():
    reports, locations = runner.parse_race_reports(SAMPLE_TSAN_LOG, "candidate.c")
    assert reports == 2
    assert locations == [{"line": 41, "function": "main.omp_outlined_debug__"}]
