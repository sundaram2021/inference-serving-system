.PHONY: up down install build test loadtest clean test-real test-distributed test-monitoring test-showcase showcase bench-failover bench-real demo

## Start the full system (gateway + model backend) in one command
up:
	docker compose up --build

down:
	docker compose down -v

## Local development without Docker
export ONNXRUNTIME_NODE_INSTALL_CUDA ?= skip
install:
	cd services/model-backend && npm ci
	cd services/gateway && npm ci

build:
	cd services/model-backend && npm run build
	cd services/gateway && npm run build

test:
	cd services/model-backend && npm test
	cd services/gateway && npm test

## Run real models on temporary loopback ports
test-real: build
	node --test loadtest/real.test.mjs

test-distributed: build
	node --test loadtest/distributed.test.mjs

test-monitoring: build
	node --test loadtest/monitoring.test.mjs

test-showcase: build
	node --test loadtest/showcase.test.mjs

showcase:
	@(cd services/model-backend && npm ls --depth=0 >/dev/null 2>&1) && (cd services/gateway && npm ls --depth=0 >/dev/null 2>&1) || $(MAKE) install
	$(MAKE) build
	TRANSFORMERS_CACHE_DIR="$${TRANSFORMERS_CACHE_DIR:-$(CURDIR)/.hf-cache}" node showcase/server.mjs

bench-failover: build
	SAVE_FAILOVER_REPORT=1 node --test loadtest/distributed.test.mjs

bench-real: build
	MODEL_MODE=real node loadtest/local.mjs --phase matrix --rounds 3

loadtest: build
	node loadtest/local.mjs

demo:
	docker compose -f docker-compose.yml -f docker-compose.demo.yml up --build --abort-on-container-exit --exit-code-from loadtest

clean:
	rm -rf services/gateway/dist services/model-backend/dist

.PHONY: soak soak-local test-chart test-kind
soak: build
	node loadtest/soak.mjs

soak-local: build
	bash ops/soak-local.sh

test-chart:
	bash ops/check-chart.sh

test-kind:
	bash ops/verify-kind.sh
