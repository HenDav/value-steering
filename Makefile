.PHONY: install test compat gpu-test lint format build
install:
	pip install -e ".[dev,train]"
test:
	pytest tests/ -q -m "not gpu"
lint:
	ruff check .
format:
	ruff format .
build:
	python -m build && twine check dist/*
compat:
	value-steer-compat
gpu-test:
	@if [ -z "$$VALUE_STEER_TEST_MODEL" ]; then echo "set VALUE_STEER_TEST_MODEL=<small model>"; exit 1; fi
	@# THIS is the default GPU regime: one process per test. vLLM retains ~0.25 GB per in-process
	@# engine that nothing at the Python layer references (measured 2026-09-01: after teardown, 0
	@# live CUDA tensors and 0 live CUDAGraph objects, yet the memory is still allocated), so only
	@# process exit reclaims it. NB the earlier note here -- "lives outside torch's caching
	@# allocator" -- was WRONG: the bulk was ordinary torch memory pinned by
	@# compilation_config.static_forward_context, and tests/test_gpu_behavioral.py's teardown now
	@# releases it (4.90 -> 0.25 GB/engine). One-process-per-test remains right for the residual.
	@rc=0; \
	for t in $$(pytest tests/test_gpu_behavioral.py tests/test_gpu_smoke.py -m gpu --collect-only -q 2>/dev/null | grep '::'); do \
		echo "=== $$t ==="; \
		pytest "$$t" -q -m gpu -p no:cacheprovider || rc=1; \
	done; \
	exit $$rc
