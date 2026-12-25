.PHONY: build install test test-py test-race check release-bundle clean

RUST_BIN := target/release/karsi-verify
GO_BIN   := bin/kernel-agent-rsi
ADAPTER_SPEC ?=
INSTALL_ARGS ?=

build:
	cargo build --release --bin karsi-verify
	rm -f bin/karsi-ctl bin/karsi-relay bin/karsi-rsi
	CGO_ENABLED=0 go build -o $(GO_BIN) ./cmd/kernel-agent-rsi

test-py:
	python3 -m unittest discover -s examples/_shared -p 'test_*.py'
	python3 -m unittest discover -s examples/flashinfer_trace_adapter -p 'test_*.py'
	python3 -m unittest discover -s examples/atrex_triton_adapter -p 'test_*.py'
	python3 -m unittest discover -s examples/aka_share_kit -p 'test_*.py'
	python3 -m unittest discover -s examples/maca_adapter -p 'test_*.py'

test: build test-py
	cargo test --workspace
	CGO_ENABLED=0 go test -timeout 120s ./...

test-race: build
	go test -race -timeout 300s ./internal/...

check: build
	./scripts/arch_lint.sh
	./scripts/arch_lint.sh --selftest
	./scripts/real_boundary_audit.sh
	./scripts/real_boundary_audit.sh --selftest
	CGO_ENABLED=0 go vet ./...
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
