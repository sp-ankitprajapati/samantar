# Credits and licences

Samantar's own code and the sample programs in `samples/` were written for this project and are released under the MIT licence (see `LICENSE`).

## Software Samantar uses

| Component | Used for | Licence |
| --- | --- | --- |
| [Strands Agents](https://github.com/strands-agents/sdk-python) | The agent that proposes OpenMP changes | Apache 2.0 |
| [boto3](https://github.com/boto/boto3) | AWS SDK for Python | Apache 2.0 |
| [Pydantic](https://github.com/pydantic/pydantic) | Structured output from the agent | MIT |
| [pycparser](https://github.com/eliben/pycparser) | Parsing C for the fixed-rules proposer | BSD 3-Clause |
| [AWS Lambda Python Runtime Interface Client](https://github.com/aws/aws-lambda-python-runtime-interface-client) | Runs the sandbox container on Lambda | Apache 2.0 |
| [LLVM, Clang and the LLVM OpenMP runtime with Archer](https://llvm.org/) | Race detection with ThreadSanitizer | Apache 2.0 with LLVM exceptions |
| [GCC and GNU Binutils (gprof)](https://gcc.gnu.org/) | Compiling and profiling inside the sandbox | GPL (used as tools; not redistributed) |
| [Ubuntu 24.04 base image](https://gallery.ecr.aws/docker/library/ubuntu) | Sandbox container base | Ubuntu licence terms |
| [Atkinson Hyperlegible Next and Mono](https://fonts.google.com/specimen/Atkinson+Hyperlegible+Next) by the Braille Institute | Typefaces for the web page | SIL Open Font License 1.1 |
| [pytest](https://pytest.org/), [moto](https://github.com/getmoto/moto), [cfn-lint](https://github.com/aws-cloudformation/cfn-lint) | Tests and template checks | MIT, Apache 2.0, MIT-0 |

## Algorithms

- `splitmix64` (Sebastiano Vigna) and `xorshift64*` (George Marsaglia, Sebastiano Vigna) generate the deterministic random numbers in the histogram and N-body samples.
- Amdahl's law (Gene Amdahl, 1967) is used to estimate the parallel fraction of each program.
