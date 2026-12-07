.PHONY: test lint eval demo live-demo wear-demo gui clean alfa-data alfa

test:
	uv run --group dev pytest -q

lint:
	uvx ruff check src tests
	uvx ruff format --check src tests

# The learning curve on bench runs, live alerts and wear campaigns; writes docs/results/curve.txt
# and curve.json (about 7 minutes).
eval:
	uv run s1hils eval --out docs/results --steps 12

# Six healthy runs learned, then a run with a degrading motor checked, with its report.
demo:
	rm -rf var/demo
	for s in 1 2 3 4 5 6; do uv run s1hils bench --out var/demo/healthy-$$s --seed $$s; done
	uv run s1hils bench --out var/demo/battery --seed 30 --fault battery_degradation
	uv run s1hils learn var/demo/model.npz var/demo/healthy-1 var/demo/healthy-2 var/demo/healthy-3 --trust
	uv run s1hils learn var/demo/model.npz var/demo/healthy-4 var/demo/healthy-5 var/demo/healthy-6 var/demo/battery
	uv run s1hils bench --out var/demo/motor --seed 43 --fault motor_degradation
	-uv run s1hils check var/demo/model.npz var/demo/motor --report var/demo/motor.html
	@echo "open var/demo/motor.html"

# The demo's model, then a run with a drifting barometer checked live as the bench writes it.
live-demo: demo
	rm -rf var/demo/now
	uv run s1hils bench --out var/demo/now --seed 7 --fault baro_drift --live --speed 10 &
	-uv run s1hils watch var/demo/model.npz var/demo/now --report var/demo/now.html
	@echo "open var/demo/now.html"

# A barometer that wears a little more each run, checked run by run until it fails.
wear-demo:
	rm -rf var/wear && mkdir -p var/wear
	for s in 1 2 3 4 5 6; do uv run s1hils bench --out var/wear/healthy-$$s --seed $$s; done
	uv run s1hils learn var/wear/model.npz var/wear/healthy-1 var/wear/healthy-2 var/wear/healthy-3 --trust
	uv run s1hils learn var/wear/model.npz var/wear/healthy-4 var/wear/healthy-5 var/wear/healthy-6
	for k in $$(seq 0 30); do \
		uv run s1hils bench --out var/wear/run-$$k --seed $$((100 + k)) --wear baro=$$(awk "BEGIN { print $$k * 0.001 }") >/dev/null; \
		uv run s1hils check var/wear/model.npz var/wear/run-$$k || break; \
		uv run s1hils learn var/wear/model.npz var/wear/run-$$k | grep -v '^var/' ; \
	done; true

# Real flights: ALFA (CMU, CC0), 47 fixed-wing flights with faults injected mid-flight.
# alfa-data downloads its processed flights (272 MB) and unpacks their CSVs (333 MB) into var/alfa.
ALFA_URL := https://ndownloader.figshare.com/files/24095870
alfa-data:
	mkdir -p var/alfa/download
	test -f var/alfa/download/processed.zip || curl -fL -o var/alfa/download/processed.zip $(ALFA_URL)
	cd var/alfa && unzip -qo download/processed.zip 'processed/*.csv'

# How well it does on them (about 3 minutes); writes docs/results/alfa.txt and alfa.json.
alfa:
	uv run s1hils alfa eval var/alfa/processed --out docs/results

# The GUI on the wear demo's runs (after make wear-demo).
gui:
	uv run s1hils serve var/wear/model.npz var/wear

clean:
	rm -rf var .pytest_cache .ruff_cache

# --- S2 (optional): the hils-results pack and its policy (needs S2 and S1.a checkouts) ---
#   make test-policy      the results policy's tests (opa, or Docker)
#   make install-policy   copy the policy into S2, then: cd $(S2_DIR) && make policy-reload
#   make apply-pack       apply the hils-results pack to a running S2 (after S1.a's drone-engineering)
#   make ontology-client  regenerate the typed S2 client (src/s1hils/ontology.py)

S2_DIR ?= ../S2
S1A_DIR ?= ../S1.a
OPA_IMAGE ?= openpolicyagent/opa:1.20.2
POLICY := policies/s2/hils

.PHONY: test-policy install-policy apply-pack ontology-client

test-policy:
	@test -f $(S2_DIR)/policies/s2/actions/common.rego || { echo "no S2 checkout at $(S2_DIR); set S2_DIR"; exit 1; }
	@if command -v opa >/dev/null; then opa test -v $(S2_DIR)/policies/s2/actions/common.rego $(POLICY); \
	else docker run --rm -v $(abspath $(S2_DIR))/policies/s2/actions/common.rego:/common.rego:ro \
		-v $(CURDIR)/$(POLICY):/hils:ro $(OPA_IMAGE) test -v /common.rego /hils; fi

install-policy:
	mkdir -p $(S2_DIR)/policies/s2/hils
	cp $(POLICY)/results.rego $(S2_DIR)/policies/s2/hils/
	@echo "installed. Now: cd $(S2_DIR) && make policy-reload"

apply-pack:
	uv run s1hils apply-pack ontologies/hils-results/pack.json

ontology-client:
	cd $(S2_DIR) && uv run s2-codegen python --pack ontologies/core-fleet/pack.yaml \
		--pack $(abspath $(S1A_DIR))/ontologies/drone-engineering/pack.yaml \
		--pack $(CURDIR)/ontologies/hils-results/pack.json \
		-o $(CURDIR)/src/s1hils/ontology.py
