# Pinned base image (tag + immutable digest). Never `latest`.
FROM python:3.11.9-slim@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317

ENV PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HYPOTHESIS_STORAGE_DIRECTORY=/tmp/.hypothesis \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Dependencies first (layer cache). Every package, incl. transitive, is ==-pinned with hashes;
# pip also checks the lock is complete (a missing transitive pin fails the build).
# Runtime + test deps only: ruff/mypy/stubs live in requirements-dev.lock (smaller, faster cold build).
COPY requirements.lock .
RUN pip install --require-hashes --only-binary=:all: -r requirements.lock

COPY pyproject.toml ./
COPY config ./config
COPY src ./src
COPY data ./data
COPY tests ./tests
COPY benchmarks ./benchmarks

RUN useradd --create-home --uid 1000 app && mkdir -p /app/outputs && chown -R app /app/outputs
USER app

ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["run", "--input", "data/sample/synthetic_bonds.csv", "--out", "outputs"]
