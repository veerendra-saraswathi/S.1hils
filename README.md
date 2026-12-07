# S.1hils

Anomaly detection and root-cause analysis for hardware-in-the-loop (HILS) test runs. It
learns from each run it checks.

**Civilian use.** S.1hils is for the HILS benches that test commercial inspection and survey
drones before each software or hardware release. After each bench run it says PASS or FAIL.
For each anomaly it gives:

- when the anomaly started and how long it lasted;
- the subsystem it most likely began in;
- which earlier fault it looks like.

It also warns, across runs, when a part is wearing towards a failure, and roughly how many
runs it has left. It only reads recorded runs. It sends nothing to a vehicle or a bench.

It runs on a bench PC with Python 3.13 and NumPy, and needs no network, no GPU and no other
service. Filing its results in the Samanvaya platform (S2) is optional: see *Filing in S2*.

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
- **Wear forecasts.** Every check records how near the run came to failing, measured against
  a fixed *reference* (the model as it stood after its first few healthy runs). When that
  rises steadily run after run, `check` names the subsystem that is wearing and about how many
  runs it has left. A run that shows wear is not learned as healthy, so the model does not
  learn wear as normal. A run past its limit against the reference fails as *worn*. After
  maintenance, `s1hils reference` starts again.
- **Pass/fail and a report.** `check` exits with status 1 on FAIL. It writes one
  self-contained HTML page: a strip per subsystem against its threshold, plus a table of
  anomalies.
- **A bench GUI.** `s1hils serve MODEL RUNS` serves a local web page with the runs and their
  verdicts, each run's report, the wear trend as a chart, and runs being recorded, checked
  live. It only reads, and by default only this machine can open it.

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
| 3  | 0/10 | 29/30 | 1.1 s | 100% | 100% |
| 4  | 0/10 | 29/30 | 1.3 s | 93%  | 100% |
| 6  | 0/10 | 29/30 | 2.9 s | 100% | 100% |
| 12 | 0/10 | 30/30 | 2.7 s | 100% | 100% |

With fewer than 11 healthy runs learned it misses one or two of the test faults. Origin dips
at 4 healthy runs while the thresholds are still settling.

Checked live, with all 12 healthy runs learned, it raised no false alarms on the 10 healthy
test runs. It alerted on all 30 faulty test runs, on average 3.5 s after the fault began and
0.8 s after the anomaly started. At the moment of the alert, both the most likely origin and
the class were already right for all 30.

**Wear.** Each campaign is a series of runs on one bench in which one part wears a little
more every run, until a run fails. Two campaigns were run per part, plus two healthy
campaigns of 40 runs each:

| Wearing part | Failed | Forecast before failing | Warning | Part named right | Failed at run | Without the reference |
|---|---|---|---|---|---|---|
| Motor (PROPULSION) | 2/2 | 2/2 | 2 runs | 2/2 | 11 | failed at run 18 |
| Barometer (SENSORS) | 2/2 | 2/2 | 13 runs | 2/2 | 21.5 | failed at run 21.5 |
| Battery (POWER) | 2/2 | 0/2 | none | – | 11.5 | failed at run 15 |
| None (80 healthy runs) | 0/2 | no false forecasts | | | | |

Battery wear is not forecast. A healthy battery's runs already vary by about 40% of the way
to failing, so the battery crosses its limit at random before its trend is clear. Without
the fixed reference, the model learns the wear as normal, and a worn motor fails 7 runs later
than it should. These are a few campaigns on the simulator; treat them as a demonstration,
not a measured rate.

## Use

```bash
make test        # the tests
make demo        # learn 6 healthy bench runs, then check a run with a degrading motor
make live-demo   # the same, checked live while the bench writes it (at 10x speed)
make wear-demo   # a barometer wearing run after run, until the forecast and then the failure
make gui         # the GUI on the wear demo's runs: http://127.0.0.1:8770/ (run wear-demo first)
make eval        # the learning curve, live alerts and wear campaigns (about 7 minutes)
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

For wear, check every run on the bench, in order. `check` and `watch` record each run's drift
in the model file for the trend; pass `--no-record` to leave a run out. A forecast is printed
with the verdict, and the run still passes. After maintenance (for example, a new motor or a
recalibrated barometer), start the trend again:

```bash
uv run s1hils bench --out var/runs/w5 --seed 5 --wear motor=0.1   # a bench run with a worn motor
uv run s1hils reference var/model.npz                             # after maintenance
```

A run is a directory holding `run.json` (the system description and, when known, its labelled
faults) and `data.csv` (t, then one column per channel); see `run.py`. To use your own bench,
write runs in that form with your own system description. A recorder that appends whole
lines to `data.csv` as it goes can be watched live. Fault labels are used only to learn
classes and to evaluate. Detection never reads them. A recorder should create an empty
`done` file when a run is complete. Until then, the GUI takes a run written to in the last
15 seconds to be still recording.

### The GUI

```bash
uv run s1hils serve var/model.npz var/runs          # then open http://127.0.0.1:8770/
```

| Page | What it shows |
|---|---|
| `/` | The runs, newest first, with each verdict, what was found and any label; the model's state; any wear forecast |
| `/run/NAME` | The run's report |
| `/wear` | Each subsystem's drift across the checked runs against the ±1 limits, with the forecast |
| `/live/NAME` | A run being recorded: each anomaly as it is confirmed, then the verdict |

The GUI never learns a run, records its drift or retakes the reference. Those stay deliberate
steps on the command line, so anyone can open the pages without changing the model. When the
model file changes, the next page load reloads it. It uses only Python's standard library,
fetches nothing from the internet, and listens on 127.0.0.1 unless `--host` says otherwise.

### Filing in S2 (optional)

With `--s2`, `check` and `watch` also file the verdict in S2, as S.1hils's own service
account. Without it, S.1hils never contacts S2.

| S.1hils | Filed in S2 as |
|---|---|
| The run | A completed `TestRun` of kind HILS, with the verdict (id: the run's id) |
| Each anomaly | An `Anomaly` found in that run, detector HILS_MODEL, status OPEN (id: run id-aN) |
| Each worn channel | An `Anomaly` too (id: run id-wN) |
| A wear forecast | A `WearForecast`, one per bench system and subsystem: recorded, updated each run, cleared when the trend no longer holds |

`TestRun` and `Anomaly` come from S1.a's drone-engineering pack. `WearForecast` and the actions
that file these records come from this repository's pack, `ontologies/hils-results`. Its policy,
`policies/s2/hils/results.rego`, lets only S.1hils's service account (role hils-recorder) file
them, and lets that account do nothing else. A person confirms an anomaly's cause and
acknowledges a forecast, from S2's triage queues "HILS anomalies to confirm" and "Bench parts
wearing towards failure".

Filing is idempotent: what S2 already holds is left alone, so filing a run again, or again after
a failure part way through, files only what is missing. Run ids must be unique on a bench.
Forecasts are brought up to date only from runs with nothing found in them. If S2 refuses or
cannot be reached, the verdict is still printed and recorded, and the exit status is 3.

One-time setup on a running S2 (checkouts of S2 and S1.a beside this one, or set `S2_DIR` and
`S1A_DIR`):

```bash
cd ~/S2 && make dev-s1hils-client                       # only for a stack created before S.1hils
cd ~/S.1hils && make install-policy && cd ~/S2 && make policy-reload
cd ~/S2 && export S2_TOKEN=$(make -s token AS=admin)    # an ontology admin
cd ~/S.1hils && make apply-pack                         # after S1.a's drone-engineering pack
```

Then:

```bash
uv run s1hils check var/model.npz var/runs/m --s2
```

| Setting | Default |
|---|---|
| `--s2-api` or `S2_API` | http://localhost:8000 |
| `--s2-token-url` or `S2_TOKEN_URL` | http://localhost:8080/realms/s2/protocol/openid-connect/token |
| `--s2-client-id` | s1hils |
| `S1HILS_SECRET` | the Compose stack's development secret |

`make test-policy` runs the policy's tests (opa, or Docker). `make ontology-client` regenerates
the typed S2 client, `src/s1hils/ontology.py`, after a pack changes.
