FROM ubuntu:24.04

RUN apt-get update \
 && apt-get install -y --no-install-recommends g++-13 python3 \
 && ln -s /usr/bin/g++-13 /usr/local/bin/g++ \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --uid 10001 --no-create-home sandbox
COPY runner.py /opt/runner.py

ENV CP_SANDBOX=1 PYTHONDONTWRITEBYTECODE=1
USER sandbox
WORKDIR /tmp
CMD ["python3", "-I", "/opt/runner.py", "--idle"]
