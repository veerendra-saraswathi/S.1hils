# S.1hils

Anomaly detection and root-cause analysis for hardware-in-the-loop (HILS) test runs. It
learns from each run it checks.

**Civilian use.** S.1hils is for the HILS benches that test commercial inspection and survey
drones before each software or hardware release. After each bench run it says PASS or FAIL.
For each anomaly it gives:

- when the anomaly started and how long it lasted;
- the subsystem it most likely began in;
- which earlier fault it looks like.

It only reads recorded runs. It sends nothing to a vehicle or a bench.

It runs on a bench PC with Python 3.13 and NumPy, and needs no network, no GPU and no other
service.

## What it does

A HILS system is described as subsystems, each with its channels, and which subsystems feed
which (`system.py`). For each channel, S.1hils learns how that channel follows its inputs in
healthy runs. A fault in a subsystem breaks that relationship in that subsystem first. The
subsystems after it go on responding correctly to the wrong inputs they are given. This is
how it finds where a fault began, not only that one happened.

- **Learns incrementally.** Each healthy run adds to running sums, so nothing is retrained
  from scratch. A run is learned as healthy only if the current model passes it, or if you
  say to trust it.
- **Fault classes.** A labelled fault run teaches a class (its pattern of deviations). Later
  anomalies are named after the nearest class, or "unknown" if none is close enough.
- **Live.** `watch` checks a run while the bench records it, and reports each anomaly about
  a second after it is confirmed. At the end it gives the same verdict as checking the
  finished run, because the scoring only looks backwards.
- **Pass/fail and a report.** `check` exits with status 1 on FAIL. It writes one
  self-contained HTML page: a strip per subsystem against its threshold, plus a table of
  anomalies.

See [docs/design.md](docs/design.md) for how it works and why.

## Results, and what they are measured on

> **These results come from a simulator, not real hardware.** The 5-subsystem multirotor
> bench in `bench.py` (power, propulsion, airframe, sensors, flight controller) and its six
> fault kinds were written for this project, and the detector was tuned on it. The results
> show the method works on that bench. They are not evidence about any real bench, and they
> need measuring again on recorded runs from one.

`make eval` learns healthy runs one at a time, plus one labelled run of each fault per round.
After each step it checks a fixed test set that it never learns from: 10 healthy runs and 30
fault runs. The fault runs have random onsets and severities from 20% to 100%, and their
seeds differ from the training runs' seeds. From
[docs/results/curve.txt](docs/results/curve.txt):

| Healthy runs learned | False alarms | Faults detected | Mean delay | Origin right | Class right |
|---|---|---|---|---|---|
| 3  | 0/10 | 29/30 | 2.4 s | 100% | 97% |
| 4  | 0/10 | 29/30 | 1.6 s | 86%  | 100% |
| 6  | 0/10 | 29/30 | 3.0 s | 100% | 100% |
| 12 | 0/10 | 30/30 | 2.7 s | 100% | 100% |

With fewer than 11 healthy runs learned it misses one or two of the test faults. Origin dips
at 4 healthy runs while the thresholds are still settling.

Checked live, with all 12 healthy runs learned, it raised no false alarms on the 10 healthy
test runs. It alerted on all 30 faulty test runs, on average 3.5 s after the fault began and
0.8 s after the anomaly started. At the moment of the alert, both the most likely origin and
the class were already right for all 30.

## Use

```bash
make test        # the tests
make demo        # learn 6 healthy bench runs, then check a run with a degrading motor
make live-demo   # the same, checked live while the bench writes it (at 10x speed)
make eval        # the learning curve, and the live alerts (a few minutes)
```

```bash
uv run s1hils bench --out var/runs/h1 --seed 1                          # a healthy bench run
uv run s1hils bench --out var/runs/m --seed 43 --fault motor_degradation
uv run s1hils learn var/model.npz var/runs/h1 var/runs/h2 var/runs/h3 --trust
uv run s1hils learn var/model.npz var/runs/h4                           # learned only if it passes
uv run s1hils check var/model.npz var/runs/m --report var/reports/m.html
```

To check a run live, point `watch` at the directory the bench recorder is writing to. Use a
new, empty directory for each run:

```bash
uv run s1hils bench --out var/runs/now --seed 7 --fault baro_drift --live &   # stands in for a bench
uv run s1hils watch var/model.npz var/runs/now --report var/reports/now.html
uv run s1hils replay var/runs/m --out var/runs/again --speed 5             # a recorded run, re-recorded
```

`watch` prints an event when an anomaly is confirmed, when its likely origin or class
changes, and when it goes quiet or resumes. With `--json` it prints JSON lines instead. The run
ends when the recorder creates `done` in the directory, or after `--idle` seconds with no new
rows.

A run is a directory holding `run.json` (the system description and, when known, its labelled
faults) and `data.csv` (t, then one column per channel); see `run.py`. To use your own bench,
write runs in that form with your own system description. A recorder that appends whole
lines to `data.csv` as it goes can be watched live. Fault labels are used only to learn
classes and to evaluate. Detection never reads them.

## Not yet

- Predicting failures before they happen.
- A GUI.
- An adapter to publish verdicts to the Samanvaya platform. It will be optional; S.1hils runs
  without it.
