.PHONY: test lint eval demo live-demo clean

test:
	uv run --group dev pytest -q

lint:
	uvx ruff check src tests
	uvx ruff format --check src tests

# The learning curve on bench runs, then live alerts; writes docs/results/curve.txt and curve.json (a few minutes).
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

clean:
	rm -rf var .pytest_cache .ruff_cache
