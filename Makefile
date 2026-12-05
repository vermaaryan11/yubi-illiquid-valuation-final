# One-command entry points. `make run` uses Docker when available (the graded path);
# without Docker it falls back to the local Python interpreter (PYTHON=...).
IMAGE   ?= yubi-illiquid-valuation:1.0.0
PYTHON  ?= python
INPUT   ?= data/sample/synthetic_bonds.csv
OUT     ?= outputs
DOCKER  := $(shell command -v docker 2>/dev/null)
export PYTHONHASHSEED = 0
export OMP_NUM_THREADS = 2
export MKL_NUM_THREADS = 2
export OPENBLAS_NUM_THREADS = 2
export MPLBACKEND = Agg

.PHONY: run run-local build test test-local lint bench mutation verify lock sample clean

run:
ifdef DOCKER
	docker build -q -t $(IMAGE) .
	mkdir -p $(OUT)
	docker run --rm --network none --user "$$(id -u):$$(id -g)" -e HOME=/tmp \
		-v "$(CURDIR)/$(OUT):/app/$(OUT)" $(IMAGE) run --input $(INPUT) --out $(OUT)
else
	@echo "docker not found: running locally with $(PYTHON)"
	$(MAKE) run-local
endif

run-local:
	$(PYTHON) -m src.cli run --input $(INPUT) --out $(OUT)

build:
	docker build -t $(IMAGE) .

test:
ifdef DOCKER
	docker build -q -t $(IMAGE) .
	docker run --rm --network none --entrypoint python $(IMAGE) -m pytest
else
	$(MAKE) test-local
endif

test-local:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests benchmarks scripts
	$(PYTHON) -m mypy

bench:
	$(PYTHON) -m benchmarks.bench --out $(OUT)/bench
	$(PYTHON) -m benchmarks.hotspots --out $(OUT)/bench/hotspots.json

mutation:
	$(PYTHON) scripts/mutation_check.py

verify:
	sh scripts/verify_clean_clone.sh

lock:
	$(PYTHON) -m piptools compile --generate-hashes --strip-extras --allow-unsafe -o requirements.lock requirements.in
	$(PYTHON) -m piptools compile --generate-hashes --strip-extras --allow-unsafe -o requirements-dev.lock requirements-dev.in

sample:
	$(PYTHON) -m src.cli generate-sample --out data/sample

clean:
	rm -rf $(OUT)/*.csv $(OUT)/*.json $(OUT)/*.png $(OUT)/bench
