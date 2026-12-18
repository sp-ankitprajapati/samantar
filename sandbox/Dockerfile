# Sandbox image for Lambda: compilers, OpenMP runtime, race detector, profiler.
FROM public.ecr.aws/docker/library/ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      gcc libc6-dev binutils clang-18 libclang-rt-18-dev libomp-18-dev llvm-18 \
      python3 python3-pip ca-certificates util-linux \
 && ln -sf /usr/bin/clang-18 /usr/local/bin/clang \
 && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --break-system-packages awslambdaric==4.2.3

WORKDIR /var/task
COPY samantar_sandbox ./samantar_sandbox
COPY app.py .

ENTRYPOINT ["/usr/bin/python3", "-m", "awslambdaric"]
CMD ["app.handler"]
