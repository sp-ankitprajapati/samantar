# Samantar

Samantar (समांतर, Hindi for "parallel") turns a slow, single-threaded C simulation into a parallel OpenMP version, proves that the new version gives the same answers, and measures how much faster it is.

Built for Winter Hacks 2026 (WeMakeDevs and AWS Builder Center).

## Who it is for

Research students in civil, mechanical, chemical and climate departments write simulations in C that run for hours on one core, while the other cores of the lab server sit idle. OpenMP could make many of these programs several times faster, but most of these students were never taught parallel programming, and they are right to be careful: a data race produces answers that look plausible and are wrong.

Samantar does the parallelisation for them and, more importantly, checks it.

## What it does

1. **Run it as it is.** The serial program is compiled and run once in a sandbox. Its output becomes the reference answer, and gprof finds the source lines where the time goes.
2. **Propose OpenMP changes.** An AI agent (Strands Agents on Amazon Bedrock) adds OpenMP to the slow loops and explains each change in plain English. It can compile its draft through the sandbox while it works. If the model cannot be used (for example while a new AWS account waits for Bedrock access), or if the user picks "Fixed rules only", a rule-based proposer with no AI writes the changes instead, and the report says which one wrote the code.
3. **Check it is safe.** A separate verifier compiles the new version, runs a data-race detector, and compares its output with the serial run at several thread counts up to the sandbox's core count, then once more. If anything fails, the report goes back to the agent, for up to three attempts.
4. **Time it.** The verified version runs on 1 to 6 cores, three times each, and the median is used.
5. **Report.** Speed-up and efficiency, a fit of Amdahl's law with estimates for the user's own lab machine, what the agent changed and why, the diff, and what the run cost on AWS.

Only the verifier can approve code. The agent can propose anything, but a deterministic set of checks decides whether it is safe. If no attempt passes, Samantar keeps the program serial instead of handing over code it could not verify.

A second mode, **Check my OpenMP code**, runs a student's own parallel attempt through the same checks. The serial meaning of that code comes from compiling it without `-fopenmp`, which makes the compiler ignore the pragmas.

## Architecture

![Samantar on AWS: the AI proposes, the verifier decides](docs/architecture.png)

```mermaid
flowchart LR
  U[Browser] --> API[API Gateway HTTP API]
  API --> WEB[Web Lambda: page and samples]
  API --> JOBS[API Lambda: start and read jobs]
  JOBS --> S3[(S3: code and results)]
  JOBS --> DDB[(DynamoDB: status and timeline)]
  JOBS --> SFN[Step Functions workflow]
  SFN --> STAGE[Stage Lambda: baseline, verify, benchmark]
  SFN --> AGENT[Agent Lambda: Strands Agents + Amazon Bedrock]
  SFN --> REPORT[Report Lambda: speed-up, Amdahl fit, cost]
  STAGE --> SANDBOX[Sandbox Lambda container: gcc, clang with ThreadSanitizer and Archer, gprof]
  AGENT -. compile check .-> SANDBOX
```

The Step Functions workflow is: run serial baseline, propose with AI agent, verify safety, try again if it failed (at most three attempts), benchmark threads, write report.

| Part | AWS service | Why |
| --- | --- | --- |
| Web page and API | API Gateway HTTP API, Lambda | One URL for everything, with built-in throttling |
| Workflow | Step Functions (Standard) | Retries, timeouts, and a visible record of every run |
| Agent | Amazon Bedrock (the live demo uses Amazon Nova 2 Lite; any Bedrock model can be set with `MODEL_ID`), Strands Agents | AWS's open-source agent SDK; tools are plain Python functions |
| Fallback proposer | `functions/agent/rules.py`, pycparser | Fixed rules, no AI: works when Bedrock is unavailable, and goes through the same verifier |
| Sandbox | Lambda container image from ECR, 10,240 MB | Isolated microVM with 6 vCPUs, no permissions, no network |
| Storage | S3 and DynamoDB | Job data and live progress, both serverless |
| Deployment | AWS SAM, GitHub Actions with an OIDC role | No AWS keys stored anywhere |

## The fixed-rules proposer (no AI)

`functions/agent/rules.py` parses the program with pycparser and looks at the loops around the hot lines from the profile. It adds `#pragma omp parallel for` only where simple rules say the iterations are independent: every array written in the loop is indexed by the loop variable and read back only at the same position; every outside variable written in the loop is a running total, maximum or minimum (a reduction) or is set before it is read in each iteration (private); and the loop does not print, use `rand()`, leave early or call a function that changes global state. Updates such as `hist[b]++` become an array reduction when the array's length can be read from its `malloc` or `calloc`, and atomic updates otherwise. Rows of very different cost get `schedule(dynamic)`. On a retry it moves one loop inward.

The rules are simple and can be wrong, which is why they get no special trust: the verifier checks their output exactly as it checks the AI agent's. `tests/test_rules.py` checks the pragmas they add to each sample and that the outputs match the serial program. They do not restructure code, so loops that need rewriting first stay serial, with the reason in the report.

## How the checks work

- **Data races.** The candidate is built with `clang -fsanitize=thread -fopenmp`. LLVM's OpenMP runtime loads Archer, which tells ThreadSanitizer about OpenMP's own synchronisation so it does not report false races. Only races in the submitted source count.
- **Same answers.** Output is split into text and numbers. Text and integers must match exactly. Floating-point numbers must agree within a relative tolerance of 1e-6 (plus a tiny absolute tolerance), because a parallel reduction adds numbers in a different order and correct code can differ in the last digits. The largest difference is shown to the user.
- **Every thread count.** The comparison runs at 1, 2, 4 and 6 threads, then repeats at 6, because many races only appear sometimes.
- **Compiles cleanly** with `gcc -O2 -fopenmp`.

## Running untrusted code safely

- The sandbox function has no IAM permissions and runs in a VPC with no internet gateway and no NAT, so submitted code cannot reach anything. The stage function, which holds the job data, passes it the source and receives the results.
- Each program runs with a minimal environment (no AWS credentials), in its own process group, with limits on CPU time, file size and core dumps. The sandbox process makes itself non-dumpable, so a child cannot read its memory or environment.
- Lambda reuses execution environments, so the working folder is wiped at the start and end of every job.

## Performance numbers

Each thread count runs three times and the median is used. Efficiency (speed-up divided by threads) is shown next to speed-up. Amdahl's law, `T(p) = T(1) * ((1 - f) + f / p)`, is fitted to the timings by least squares to estimate the parallel fraction `f`. Estimates for 8 to 64 cores are upper bounds, because memory bandwidth usually limits speed-up first.

## Try it

Pick a sample on the page:

- **Heat diffusion on a plate**: a stencil, limited by memory bandwidth.
- **Gravitational N-body**: O(N²) force sums, scales well.
- **Mandelbrot set**: uneven work per row, which needs dynamic scheduling.
- **Histogram of random samples**: many threads updating the same counters.
- **A risky first attempt** (check mode): the histogram with one naive `#pragma omp parallel for`. It compiles, runs and quietly loses counts.

Your own program should be one C file with a `main()` that prints its results. Give arguments that make it run for a few seconds, and smaller ones for the race check, which is slower.

## Deploy your own

1. Fork this repository.
2. In AWS CloudShell (Mumbai region), run `bash scripts/bootstrap-aws.sh your-name/samantar`. It creates an IAM role that only your repository's main branch can use.
3. In GitHub, add the repository variable `AWS_ROLE_ARN` with the ARN the script prints. Optional variables: `AWS_REGION` (default `ap-south-1`), `MODEL_ID` (default `in.anthropic.claude-sonnet-5`; the live demo uses `global.amazon.nova-2-lite-v1:0`), `BEDROCK_REGION` (default: the stack's region), `SANDBOX_MEMORY` (default `10240`; new AWS accounts may need `3008` until Lambda raises their memory limit).
4. If you use an Anthropic model, open it once in the Bedrock console and submit the use-case form. Amazon Nova models need no form. Until Bedrock works on the account, Samantar uses the fixed rules.
5. Push to `main`. GitHub Actions runs the tests, builds the sandbox image, checks the race detector inside it, and deploys with SAM. The app URL appears in the workflow summary.

Run the tests locally with `pip install -r requirements-dev.txt` and `python -m pytest tests sandbox/tests`.

## Repository layout

| Path | Contents |
| --- | --- |
| `sandbox/` | Sandbox container: compile, race check, compare outputs, profile, benchmark |
| `functions/agent/` | Strands agent on Bedrock that proposes OpenMP changes, and the fixed-rules fallback (`rules.py`) |
| `functions/stage/` | Baseline, verify and benchmark stages |
| `functions/report/` | Speed-up, Amdahl fit, cost |
| `functions/api/`, `frontend/` | HTTP API and the web page |
| `functions/common/` | Shared job storage (Lambda layer) |
| `statemachine/` | Step Functions workflow |
| `samples/` | Demo programs |
| `template.yaml` | AWS SAM template |

## Limitations

- One C file that prints its results to standard output. Output files are not compared yet.
- Loop-level OpenMP only: no MPI, no GPUs.
- Lambda caps the sandbox at 6 vCPUs and 15 minutes per stage, so inputs for the check should run in seconds or minutes, not hours.
- New AWS accounts start with a lower Lambda memory limit, which AWS raises with use. The live demo runs on such an account, so its sandbox has 3,008 MB, about 2 vCPUs: measured speed-ups stop near 2x, and the Amdahl fit estimates what larger machines would give.
- A passing check is strong evidence, not a proof: the race detector only sees the code paths that the test input exercises.

## Credits

See [CREDITS.md](CREDITS.md). Samantar is released under the MIT licence.
