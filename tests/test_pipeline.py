"""End-to-end test of the job pipeline without AWS.

S3 and DynamoDB are simulated with moto, the sandbox code runs locally, and
the Bedrock agent is replaced by a scripted stand-in whose first attempt is
the racy histogram, so the retry path is exercised too. The steps follow
statemachine/samantar.asl.json.
"""
import importlib.util
import json
import os
import pathlib
import sys
import types

import boto3
import pytest
from moto import mock_aws

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "functions" / "common"))
sys.path.insert(0, str(ROOT / "sandbox"))
sys.path.insert(0, str(ROOT / "functions" / "agent"))

os.environ.update({
    "AWS_DEFAULT_REGION": "ap-south-1", "AWS_REGION": "ap-south-1",
    "AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing",
    "DATA_BUCKET": "samantar-test-data", "JOBS_TABLE": "samantar-test-jobs",
    "SANDBOX_MEMORY_MB": "10240",
})

SERIAL = (ROOT / "samples" / "histogram.c").read_text()
RACY = (ROOT / "samples" / "histogram_naive_omp.c").read_text()
CORRECT = (ROOT / "sandbox" / "tests" / "fixtures" / "histogram_omp.c").read_text()
ARGS = ["3000000", "64"]


def load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def aws():
    with mock_aws():
        boto3.client("s3").create_bucket(Bucket=os.environ["DATA_BUCKET"],
                                         CreateBucketConfiguration={"LocationConstraint": "ap-south-1"})
        boto3.client("dynamodb").create_table(
            TableName=os.environ["JOBS_TABLE"], BillingMode="PAY_PER_REQUEST",
            AttributeDefinitions=[{"AttributeName": "jobId", "AttributeType": "S"}],
            KeySchema=[{"AttributeName": "jobId", "KeyType": "HASH"}])
        for mod in ("jobstore",):
            sys.modules.pop(mod, None)
        fns = {n: load(f"fn_{n}", ROOT / "functions" / n / "app.py") for n in ("api", "stage", "agent", "report")}
        sandbox_app = load("sandbox_app", ROOT / "sandbox" / "app.py")
        fns["stage"].sandbox = lambda payload: json.loads(json.dumps(sandbox_app.handler(payload)))
        fns["api"]._sfn = types.SimpleNamespace(start_execution=lambda **kw: {"executionArn": "local"})
        yield fns


class FakeAgent:
    """Stands in for the Strands agent: racy code first, then the fix."""
    def __init__(self, fns, attempts):
        self.Candidate, self.Change = fns["agent"].Candidate, fns["agent"].Change
        self.attempts = attempts
        self.prompts = []

    def __call__(self, prompt, **kwargs):
        self.prompts.append(prompt)
        n = len(self.prompts)
        source = RACY if n == 1 else CORRECT
        clause = "" if n == 1 else " reduction(+:hist[:bins])"
        cand = self.Candidate(
            parallel_source=source,
            changes=[self.Change(line=29, code="#pragma omp parallel for" + clause,
                                 why="Each thread counts its own share of the samples.")],
            summary="Parallelised the sampling loop.")
        metrics = types.SimpleNamespace(accumulated_usage={"inputTokens": 1200, "outputTokens": 900})
        return types.SimpleNamespace(structured_output=cand, metrics=metrics)


def run_state_machine(fns, job_id, mode):
    """Python mirror of statemachine/samantar.asl.json."""
    stage, agent, report = fns["stage"], fns["agent"], fns["report"]
    if not stage.handler({"stage": "baseline", "jobId": job_id})["ok"]:
        stage.handler({"stage": "fail", "jobId": job_id, "error": {"Error": "BaselineFailed"}})
        return
    attempt = 1
    while True:
        if mode == "parallelize":
            agent.handler({"jobId": job_id, "attempt": attempt})
        passed = stage.handler({"stage": "verify", "jobId": job_id, "attempt": attempt})["passed"]
        if passed:
            stage.handler({"stage": "benchmark", "jobId": job_id, "attempt": attempt})
            break
        if mode == "parallelize" and attempt < 3:
            attempt += 1
            continue
        break
    report.handler({"jobId": job_id})


def api_post(fns, body):
    resp = fns["api"].handler({"routeKey": "POST /jobs", "body": json.dumps(body)})
    return resp["statusCode"], json.loads(resp["body"])


def api_get(fns, job_id):
    resp = fns["api"].handler({"routeKey": "GET /jobs/{jobId}", "pathParameters": {"jobId": job_id}})
    return resp["statusCode"], json.loads(resp["body"])


def test_parallelize_with_a_rejected_first_attempt(aws):
    fake = FakeAgent(aws, 2)
    aws["agent"].make_agent = lambda: fake
    code, body = api_post(aws, {"mode": "parallelize", "source": SERIAL, "args": " ".join(ARGS),
                                "check_args": "500000 64", "title": "Histogram", "lab_cores": 32})
    assert code == 202
    job_id = body["jobId"]
    run_state_machine(aws, job_id, "parallelize")

    code, job = api_get(aws, job_id)
    assert code == 200 and job["status"] == "DONE"
    rep = job["report"]
    os.makedirs(ROOT / "tests" / "out", exist_ok=True)
    (ROOT / "tests" / "out" / "report-parallelize.json").write_text(json.dumps(job, indent=1))

    assert rep["status"] == "verified"
    assert [a["passed"] for a in rep["attempts"]] == [False, True]
    assert "rejected" in fake.prompts[1] and "Verifier result" in fake.prompts[1]
    assert rep["benchmark"]["serial_s"] > 0 and rep["benchmark"]["scaling"]
    assert rep["cost"]["tokens_in"] == 2400
    assert "reduction(+:hist[:bins])" in rep["diff"]
    stages = [e["stage"] for e in job["events"]]
    assert stages[0] == "baseline" and stages[-1] == "report"


def test_check_mode_rejects_racy_code(aws):
    code, body = api_post(aws, {"mode": "check", "source": RACY, "args": ARGS, "title": "Racy"})
    assert code == 202
    run_state_machine(aws, body["jobId"], "check")
    _, job = api_get(aws, body["jobId"])
    os.makedirs(ROOT / "tests" / "out", exist_ok=True)
    (ROOT / "tests" / "out" / "report-check.json").write_text(json.dumps(job, indent=1))
    assert job["report"]["status"] == "check_failed"
    assert "benchmark" not in job["report"]


def test_api_validation(aws):
    assert api_post(aws, {"source": ""})[0] == 400
    assert api_post(aws, {"source": "int main(){}", "args": "a;rm -rf /"})[0] == 400
    assert api_post(aws, {"mode": "check", "source": "int main(){}"})[0] == 400
    assert api_post(aws, {"mode": "other", "source": "int main(){}"})[0] == 400
    assert api_get(aws, "not-a-job")[0] == 404


def test_amdahl_fit_recovers_known_fraction(aws):
    fit = aws["report"].amdahl_fit([(p, 10 * ((1 - 0.9) + 0.9 / p)) for p in (1, 2, 3, 4, 5, 6)])
    assert abs(fit["parallel_fraction"] - 0.9) < 1e-6 and fit["r2"] > 0.999


def test_baseline_failure_marks_job_failed(aws):
    code, body = api_post(aws, {"mode": "parallelize", "source": "int main( { return 0; }", "args": ""})
    assert code == 202
    run_state_machine(aws, body["jobId"], "parallelize")
    _, job = api_get(aws, body["jobId"])
    assert job["status"] == "FAILED"


def test_model_rates_follow_the_model(aws):
    rates = aws["report"].model_rates
    assert rates("global.amazon.nova-2-lite-v1:0") == (0.30, 2.50)
    assert rates("in.anthropic.claude-sonnet-5") == (3.0, 15.0)
    assert rates(None) == (3.0, 15.0)


class BedrockOnHold:
    """Raises what a new account gets from Bedrock while access is being enabled."""
    def __init__(self, message="An error occurred (ValidationException) when calling the ConverseStream "
                               "operation: Operation not allowed"):
        self.message = message
        self.calls = 0

    def __call__(self, prompt, **kwargs):
        self.calls += 1
        from botocore.exceptions import ClientError
        raise ClientError({"Error": {"Code": "ValidationException", "Message": "Operation not allowed"}},
                          "ConverseStream")


def test_rules_take_over_when_bedrock_is_unavailable(aws):
    blocked = BedrockOnHold()
    aws["agent"].make_agent = lambda: blocked
    code, body = api_post(aws, {"mode": "parallelize", "source": SERIAL, "args": " ".join(ARGS),
                                "check_args": "500000 64", "title": "Histogram"})
    assert code == 202
    run_state_machine(aws, body["jobId"], "parallelize")
    _, job = api_get(aws, body["jobId"])
    rep = job["report"]
    assert job["status"] == "DONE" and rep["status"] == "verified"
    assert rep["proposer"] == "rules"
    assert "Operation not allowed" in rep["fallback_reason"]
    assert "reduction(+:hist[:bins])" in rep["diff"]
    assert rep["cost"]["tokens_in"] == 0 and rep["model_id"] is None
    assert blocked.calls == 1
    assert any("rule-based proposer" in e["message"] for e in job["events"])


def test_other_agent_errors_are_not_hidden(aws):
    def broken():
        def call(prompt, **kwargs):
            raise ValueError("structured output did not validate")
        return call
    aws["agent"].make_agent = broken
    _, body = api_post(aws, {"mode": "parallelize", "source": SERIAL, "args": " ".join(ARGS)})
    aws["stage"].handler({"stage": "baseline", "jobId": body["jobId"]})
    with pytest.raises(ValueError):
        aws["agent"].handler({"jobId": body["jobId"], "attempt": 1})


def test_rules_only_jobs_never_call_the_model(aws):
    def must_not_run():
        raise AssertionError("the model was called for a rules-only job")
    aws["agent"].make_agent = must_not_run
    code, body = api_post(aws, {"mode": "parallelize", "source": SERIAL, "args": " ".join(ARGS),
                                "check_args": "500000 64", "proposer": "rules"})
    assert code == 202
    run_state_machine(aws, body["jobId"], "parallelize")
    _, job = api_get(aws, body["jobId"])
    assert job["report"]["status"] == "verified" and job["report"]["proposer"] == "rules"
    code, err = api_post(aws, {"mode": "parallelize", "source": SERIAL, "proposer": "gpt"})
    assert code == 400 and "proposer" in err["error"]


def test_amdahl_fit_from_two_timings(aws):
    fit = aws["report"].amdahl_fit([(1, 10.0), (2, 6.0)])
    assert fit["parallel_fraction"] == 0.8 and fit["r2"] is None and fit["thread_counts"] == [1, 2]
    assert aws["report"].amdahl_fit([(1, 10.0)]) is None
