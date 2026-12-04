SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

PYTHON ?= python3
BUILD_DIR ?= $(if $(wildcard build/engine_serve),build,../llm_engine/build)
MODEL ?= $(if $(wildcard models/Qwen3-0.6B-Q8_0.gguf),models/Qwen3-0.6B-Q8_0.gguf,../llm_engine/models/Qwen3-0.6B-Q8_0.gguf)

ENGINE_CPU ?= $(BUILD_DIR)/engine
ENGINE_GPU ?= $(BUILD_DIR)/engine_gpu
ENGINE_SERVE ?= $(BUILD_DIR)/engine_serve

THREADS ?= 8
PORT ?= 18081
BOOST_DIR_FLAG := $(if $(LLM_BOOST_DIR),--llm-boost-dir $(LLM_BOOST_DIR),)

RUN_ID := $(if $(RUN_ID),$(RUN_ID),$(shell date +%Y%m%d-%H%M%S))
OUT_BASE ?= /tmp/llm-boost-smoke
OUT_DIR := $(if $(OUT_DIR),$(OUT_DIR),$(OUT_BASE)/$(RUN_ID))

.PHONY: help prepare test-boost smoke-drvfs smoke-preflight smoke-cpu smoke-boost smoke-no-uac smoke-all

help:
	@echo "Boost integration test & Lenovo LOQ smoke-check targets:"
	@echo "  make test-boost       Run offline unittest suite (Section 6.1)"
	@echo "  make smoke-drvfs      6.2.1: Direct DrvFS cache + powercfg.exe spot-check (no UAC)"
	@echo "  make smoke-preflight  6.2.2: Zero-UAC GPU preflight for prototype & serve harnesses"
	@echo "  make smoke-cpu        6.2.4: Zero-UAC CPU tier PURE_CPU_NO_CUDA invariant"
	@echo "  make smoke-boost      6.2.3: Managed Boost Session with UAC (press Ctrl+C to test restore)"
	@echo "  make smoke-no-uac     Run test-boost + all zero-UAC smoke checks (6.2.1, 6.2.2, 6.2.4)"
	@echo "  make smoke-all        Run smoke-no-uac followed by interactive smoke-boost"
	@echo ""
	@echo "Overrides: OUT_DIR=$(OUT_DIR) BUILD_DIR=$(BUILD_DIR) MODEL=$(MODEL) LLM_BOOST_DIR=<path>"

prepare:
	@mkdir -p "$(OUT_DIR)"
	@ln -sfn "$(OUT_DIR)" "$(OUT_BASE)/latest"
	@echo "Saving outputs to $(OUT_DIR) (symlink: $(OUT_BASE)/latest)"

test-boost: prepare
	$(PYTHON) -m unittest discover -s bench -p "test_*.py" -v 2>&1 | tee "$(OUT_DIR)/00-unittest.log"

smoke-drvfs: prepare
	{ \
		echo "=== [6.2.1] Direct DrvFS cache listing ==="; \
		ls -la /mnt/c/Users/*/AppData/Local/llm-boost 2>&1 || true; \
		echo ""; \
		echo "=== powercfg.exe /getactivescheme ==="; \
		/mnt/c/Windows/System32/powercfg.exe /getactivescheme 2>&1 || true; \
		echo ""; \
		echo "=== BoostController.detect_state() (no UAC) ==="; \
		LLM_BOOST_DIR="$(LLM_BOOST_DIR)" $(PYTHON) -c 'import json, os; from bench.gpu_boost import BoostController; c = BoostController(llm_boost_dir=os.environ.get("LLM_BOOST_DIR") or None); print(json.dumps(c.detect_state(), indent=2))'; \
	} 2>&1 | tee "$(OUT_DIR)/01-drvfs-preflight.txt"

smoke-preflight: prepare
	$(PYTHON) bench/prototype_harness.py \
		--mode engine \
		--engine "$(ENGINE_GPU)" \
		--model "$(MODEL)" \
		--tier gpu \
		--threads $(THREADS) \
		$(BOOST_DIR_FLAG) \
		--json "$(OUT_DIR)/02-proto-gpu.json" \
		2>&1 | tee "$(OUT_DIR)/02-proto-gpu.log"
	$(PYTHON) bench/serve_harness.py \
		--engine "$(ENGINE_SERVE)" \
		--model "$(MODEL)" \
		--port $(PORT) \
		--threads $(THREADS) \
		$(BOOST_DIR_FLAG) \
		--bench \
		--bench-tiers gpu \
		--bench-concurrency 1 \
		--bench-json "$(OUT_DIR)/02-serve-gpu.json" \
		2>&1 | tee "$(OUT_DIR)/02-serve-gpu.log"

smoke-cpu: prepare
	$(PYTHON) bench/prototype_harness.py \
		--mode engine \
		--engine "$(ENGINE_CPU)" \
		--model "$(MODEL)" \
		--tier cpu \
		--threads $(THREADS) \
		$(BOOST_DIR_FLAG) \
		--json "$(OUT_DIR)/04-proto-cpu.json" \
		2>&1 | tee "$(OUT_DIR)/04-proto-cpu.log"

smoke-boost: prepare
	@echo "Launching managed Boost Session (triggers UAC if not boosted). Press Ctrl+C after READY to verify SIGINT + restore."
	@trap ':' INT; \
	set +e; \
	$(PYTHON) bench/run_engine.py \
		--boost \
		--require-boost \
		$(BOOST_DIR_FLAG) \
		"$(ENGINE_SERVE)" \
		"$(MODEL)" \
		--tier gpu \
		--slots 2 \
		--port $(PORT) \
		2>&1 | tee -i "$(OUT_DIR)/03-boost-session.log"; \
	rc=$${PIPESTATUS[0]}; \
	echo "[smoke-boost] run_engine exit code=$$rc" | tee -a "$(OUT_DIR)/03-boost-session.log"; \
	test $$rc -eq 0 -o $$rc -eq 130

smoke-no-uac: test-boost smoke-drvfs smoke-preflight smoke-cpu
	@ls -lh "$(OUT_DIR)" | tee "$(OUT_DIR)/summary.txt"

smoke-all: smoke-no-uac smoke-boost
	@ls -lh "$(OUT_DIR)" | tee "$(OUT_DIR)/summary.txt"
