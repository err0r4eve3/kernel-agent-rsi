PY_ADAPTER_DIRS := examples/_shared examples/flashinfer_trace_adapter examples/atrex_triton_adapter examples/aka_share_kit examples/maca_adapter

.PHONY: build install lint test test-py check-py-scope test-race check release-bundle clean

RUST_BIN := target/release/karsi-verify
GO_BIN   := bin/kernel-agent-rsi
ADAPTER_SPEC ?=
INSTALL_ARGS ?=

build:
	cargo build --release --bin karsi-verify
	rm -f bin/karsi-ctl bin/karsi-relay bin/karsi-rsi
	CGO_ENABLED=0 go build -o $(GO_BIN) ./cmd/kernel-agent-rsi

# PY_ADAPTER_DIRS is the only list of Python directories: test-py runs their tests and
# check-py-scope rejects a Python file anywhere else. CI calls both targets.
test-py:
	@set -e; \
	log_dir=$$(mktemp -d); \
	trap 'rm -rf "$$log_dir"' EXIT; \
	pids=""; \
	for d in $(PY_ADAPTER_DIRS); do \
		log="$$log_dir/$$(printf '%s' "$$d" | tr '/' '_').log"; \
		(echo "python3 -m unittest discover -s $$d" && python3 -m unittest discover -s "$$d" -p 'test_*.py') > "$$log" 2>&1 & \
		pids="$$pids $$!:$$d"; \
	done; \
	failed=0; \
	for entry in $$pids; do \
		pid=$${entry%%:*}; d=$${entry#*:}; \
		log="$$log_dir/$$(printf '%s' "$$d" | tr '/' '_').log"; \
		if wait "$$pid"; then \
			cat "$$log"; \
		else \
			cat "$$log" >&2; failed=1; \
		fi; \
	done; \
	exit "$$failed"

check-py-scope:
	@found=$$(git ls-files --cached --others --exclude-standard -- '*.py' $(foreach d,$(PY_ADAPTER_DIRS),':(exclude)$(d)/')) || exit 1; \
	if [ -n "$$found" ]; then \
		echo "Python files outside PY_ADAPTER_DIRS (Makefile):"; echo "$$found"; exit 1; \
	fi

# General linters for Go, Rust, Shell, and Python. The versions are pinned in scripts/lint.sh.
lint:
	./scripts/lint.sh
	./scripts/lint.sh --selftest

test: build test-py
	cargo test --workspace --lib --bins --tests
	KARSI_TEST_CLI_BIN="$(CURDIR)/$(GO_BIN)" CGO_ENABLED=0 go test -timeout 120s ./internal/... ./cmd/...

test-race: build
	KARSI_TEST_CLI_BIN="$(CURDIR)/$(GO_BIN)" go test -race -timeout 300s ./internal/... ./cmd/...

check: build check-py-scope lint
	./scripts/arch_lint.sh
	./scripts/arch_lint.sh --selftest
	./scripts/real_boundary_audit.sh
	./scripts/real_boundary_audit.sh --selftest
	CGO_ENABLED=0 go vet ./internal/... ./cmd/...
	cargo fmt --all -- --check
	./$(RUST_BIN) selftest > /dev/null
	./$(GO_BIN) leak-check --selftest > /dev/null
	./$(GO_BIN) leak-check .
	./$(GO_BIN) demo

release-bundle: build
	./scripts/package_release.sh --verify

install: build
	@if [ -n "$(ADAPTER_SPEC)" ]; then \
		./scripts/install_codex_bundle.sh --adapter-spec "$(ADAPTER_SPEC)" $(INSTALL_ARGS); \
	else \
		./scripts/install_codex_bundle.sh --adapter-later $(INSTALL_ARGS); \
	fi

clean:
	rm -rf $(GO_BIN) bin/karsi-relay bin/karsi-ctl bin/karsi-rsi coverage.out
	cargo clean
