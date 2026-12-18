"""Submit one sample to a deployed Samantar and wait for the report.

Usage: python scripts/e2e.py APP_URL SAMPLE_ID [--mode check]
Prints the timeline as it arrives and a short summary at the end.
"""
import json
import pathlib
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]


def call(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def main() -> int:
    app, sample_id = sys.argv[1].rstrip("/"), sys.argv[2]
    catalog = json.loads((ROOT / "frontend" / "catalog.json").read_text())
    sample = next(s for s in catalog if s["id"] == sample_id)
    body = {"mode": sample.get("mode", "parallelize"),
            "source": (ROOT / "samples" / sample["file"]).read_text(),
            "args": sample["args"], "check_args": sample.get("check_args", ""),
            "title": sample["title"], "lab_cores": 32}
    job_id = call(f"{app}/jobs", body)["jobId"]
    print(f"job {job_id}: {app}/#job={job_id}", flush=True)

    seen = 0
    deadline = time.time() + 20 * 60
    while time.time() < deadline:
        job = call(f"{app}/jobs/{job_id}")
        for e in job.get("events", [])[seen:]:
            print(f"  [{e['stage']}] {e['status']}: {e['message']}", flush=True)
        seen = len(job.get("events", []))
        if job["status"] in ("DONE", "FAILED"):
            break
        time.sleep(5)
    else:
        print("timed out waiting for the job")
        return 1

    if job["status"] == "FAILED":
        return 1
    r = job["report"]
    summary = {"status": r["status"], "attempts": [a["passed"] for a in r["attempts"]]}
    if r.get("benchmark"):
        b = r["benchmark"]
        summary.update(serial_s=b["serial_s"], best=b["best"], cpu_count=b["cpu_count"])
    if r.get("amdahl"):
        summary["amdahl"] = {k: r["amdahl"][k] for k in ("parallel_fraction", "r2", "lab_speedup")}
    final = r["attempts"][-1]["checks"] if r["attempts"] else []
    summary["race"] = next(({k: c.get(k) for k in ("status", "races", "locations", "archer_active")}
                            for c in final if c["name"] == "race"), None)
    summary["cost"] = r["cost"]["total_usd"]
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
