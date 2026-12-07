.PHONY: test lint eval demo live-demo wear-demo gui clean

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

# The GUI on the wear demo's runs (after make wear-demo).
gui:
	uv run s1hils serve var/wear/model.npz var/wear

clean:
	rm -rf var .pytest_cache .ruff_cache
