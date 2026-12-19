"""The rule-based proposer (no AI) on the samples and on loops it must refuse."""
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "functions" / "agent"))
import rules  # noqa: E402

HAS_GCC = shutil.which("gcc") is not None


def profile(*lines):
    return [{"line": line, "percent": 40 - k} for k, line in enumerate(lines)]


def run(source: str, args: list[str], tmp_path, name: str, openmp: bool) -> str:
    src = tmp_path / f"{name}.c"
    exe = tmp_path / name
    src.write_text(source)
    cmd = ["gcc", "-O2", "-o", str(exe), str(src), "-lm"] + (["-fopenmp"] if openmp else [])
    subprocess.run(cmd, check=True, capture_output=True)
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    return subprocess.run([str(exe)] + args, check=True, capture_output=True, text=True, env=env).stdout


SAMPLES = [
    ("heat2d", ["128 20"], profile(37, 38), ["35: #pragma omp parallel for"]),
    ("nbody", ["300 2"], profile(54, 58, 59, 84),
     ["51: #pragma omp parallel for", "81: #pragma omp parallel for reduction(+:potential) schedule(dynamic)"]),
    ("mandelbrot", ["160 100 300"], profile(30, 31, 32), ["24: #pragma omp parallel for schedule(dynamic)"]),
    ("histogram", ["2000000 64"], profile(33, 34, 38), ["32: #pragma omp parallel for reduction(+:hist[:bins])"]),
]


@pytest.mark.parametrize("name,args,prof,expected", SAMPLES, ids=[s[0] for s in SAMPLES])
def test_samples_get_the_expected_pragmas(name, args, prof, expected, tmp_path):
    source = (ROOT / "samples" / f"{name}.c").read_text()
    cand = rules.propose(source, prof)
    got = [f"{c['line']}: {c['code']}" for c in cand["changes"]]
    assert got == expected
    assert all(c["why"] for c in cand["changes"])
    assert "no AI" in cand["summary"]
    # only pragma lines were added
    added = [line for line in cand["parallel_source"].split("\n") if line not in source.split("\n")]
    assert added and all(line.strip().startswith("#pragma omp") for line in added)
    if HAS_GCC:
        argv = args[0].split()
        assert run(source, argv, tmp_path, "serial", False) == run(cand["parallel_source"], argv, tmp_path, "par", True)


def test_time_step_loop_is_left_serial_with_a_reason():
    source = (ROOT / "samples" / "heat2d.c").read_text()
    cand = rules.propose(source, profile(37))
    assert any(s.startswith("line 34 (the s loop)") for s in cand["left_serial"])


def test_a_retry_moves_one_loop_inward():
    source = (ROOT / "samples" / "heat2d.c").read_text()
    cand = rules.propose(source, profile(37), attempt=2)
    assert [c["line"] for c in cand["changes"]] == [36]


def test_recurrence_is_refused():
    source = """#include <stdio.h>
int main(void) {
    double a[1000];
    a[0] = 1.0;
    for (int i = 1; i < 1000; i++) {
        a[i] = a[i - 1] * 0.5 + 1.0;
    }
    printf("%f\\n", a[999]);
    return 0;
}
"""
    with pytest.raises(rules.RulesError, match="read at another"):
        rules.propose(source, profile(6))


def test_printing_and_shared_random_state_are_refused():
    printing = """#include <stdio.h>
int main(void) { for (int i = 0; i < 10; i++) { printf("%d\\n", i * i); } return 0; }
"""
    with pytest.raises(rules.RulesError, match="printf"):
        rules.propose(printing, None)
    source = (ROOT / "samples" / "nbody.c").read_text()
    with pytest.raises(rules.RulesError, match="rnd"):
        rules.propose(source, profile(40, 41))   # the set-up loop calls rnd(), which changes a global


def test_reductions_private_and_lastprivate(tmp_path):
    source = """#include <stdio.h>
#include <stdlib.h>
/* a comment with a "quote" and a // inside */
int main(void) {
    int n = 1000000;
    double *a = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++)
        a[i] = (i % 1000) / 3.0;
    double best = -1e9, worst = 1e9, sum = 0, last, scaled;
    long count = 0;
    for (int i = 0; i < n; i++) {
        scaled = a[i] * 2.0; // "not a string // here"
        last = scaled;
        sum += scaled;
        if (scaled > best) best = scaled;
        if (worst > scaled) worst = scaled;
        if (scaled > 100.0) count++;
    }
    printf("%f %f %f %ld %f\\n", best, worst, sum, count, last);
    free(a);
    return 0;
}
"""
    cand = rules.propose(source, profile(12, 13, 14))
    pragma = cand["changes"][0]["code"]
    for clause in ("reduction(+:sum, count)", "reduction(max:best)", "reduction(min:worst)",
                   "private(scaled)", "lastprivate(last)"):
        assert clause in pragma
    if HAS_GCC:
        assert run(source, [], tmp_path, "serial", False) == run(cand["parallel_source"], [], tmp_path, "par", True)


def test_unparseable_program_raises_a_clear_error():
    with pytest.raises(rules.RulesError, match="could not parse"):
        rules.propose("int main(void) { for (;;) { this is not C } }", None)
