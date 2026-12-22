.PHONY: build test test-race check release-bundle clean

RUST_BIN := target/release/karsi-verify
GO_BIN   := bin/kernel-agent-rsi

build:
	cargo build --release --bin karsi-verify
	CGO_ENABLED=0 go build -o $(GO_BIN) ./cmd/kernel-agent-rsi
	CGO_ENABLED=0 go build -o bin/karsi-relay ./cmd/karsi-relay
	CGO_ENABLED=0 go build -o bin/karsi-ctl ./cmd/karsi-ctl
	CGO_ENABLED=0 go build -o bin/karsi-rsi ./cmd/karsi-rsi

test: build
	cargo test --workspace
	CGO_ENABLED=0 go test -timeout 120s ./...

test-race: build
	go test -race -timeout 120s ./internal/...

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

clean:
	rm -rf $(GO_BIN) bin/karsi-relay bin/karsi-ctl bin/karsi-rsi coverage.out
	cargo clean
