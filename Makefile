.PHONY: build test test-race check clean

RUST_BIN := target/release/karsi-verify
GO_BIN   := bin/kernel-agent-rsi

build:
	cargo build --release --bin karsi-verify
	CGO_ENABLED=0 go build -o $(GO_BIN) ./cmd/kernel-agent-rsi
	CGO_ENABLED=0 go build -o bin/karsi-relay ./cmd/karsi-relay

test: build
	cargo test --workspace
	CGO_ENABLED=0 go test ./...

test-race: build
	go test -race ./internal/...

check: build
	./$(RUST_BIN) selftest > /dev/null
	./$(GO_BIN) leak-check --selftest > /dev/null
	./$(GO_BIN) leak-check .
	./$(GO_BIN) demo

clean:
	rm -rf $(GO_BIN) coverage.out
	cargo clean
