# Design

## The system description

A system has subsystems, and each subsystem has channels. `inputs` says which subsystems feed
which one, and `exogenous` lists the channels that are set from outside, such as setpoints.
`dynamic` lists the channels that integrate or carry state; they also use their own last
value. `channel_inputs` lists extra channels within the same subsystem that a channel depends
on (for example, a motor's current depends on its RPM).

Each channel's **sources** are, in order:

1. every channel of the subsystems that feed its subsystem;
2. the exogenous channels;
3. its declared channel inputs;
4. its own last value, if it is dynamic.

A channel is never predicted from the other channels of its own subsystem unless they are
declared. If it were, a fault in that subsystem could explain itself away.

## The model

There is one ridge regression per judged channel (`model.py`). Its features are each source
at lags 0 to 3 samples, plus their squares. Learning a run adds to three sums: X'X, X'y and
y'y. The fit is solved from those sums whenever it is needed. Learning is therefore
incremental, and the fit does not depend on the order in which runs were learned.

A channel's **scale** combines two spreads (their root-sum-square):

- the within-run noise of the residuals;
- the spread, from one run to the next, of each run's mean residual.

The second absorbs small differences between benches and units, such as a motor that is 0.5%
weaker. Without it, every slightly different healthy run is a false alarm.

The **score** is an exponential average of z² over 0.5 s. Each channel's **threshold** is set
from the last 8 healthy runs:

- each run's peak score is taken as measured *before* that run was learned, so it is an
  honest out-of-sample number;
- the threshold is 1.5 × the 80th percentile of those peaks;
- it is never below 9.

## Anomalies

In `detect.py`:

- A channel is flagged where its score passes its threshold.
- Short gaps are bridged, and stretches shorter than 0.5 s are dropped.
- A stretch counts only if it reaches 1.5 × its threshold somewhere (hysteresis).
- Stretches that overlap, or start within 3 s of each other, form one anomaly.

**Root cause.** Each subsystem's evidence is log(1 + peak), halved for every 5 s it starts
after the anomaly's first channel. The subsystem with the most evidence is the likely origin.
The confidence is its share of all the evidence.

**Signature and class** (`classify.py`). An anomaly's first 5 s are summarised as one vector.
For each channel it holds:

- the mean signed z, log-compressed;
- log(max(RMS z, 1)), which catches oscillation.

Labelled fault runs give each class a centroid. An anomaly gets the class with the highest
cosine similarity, or "unknown" if no similarity reaches 0.6.

## Live

The features use the current sample and the 3 before it, and the score is an average that
only looks back, so a run's scores up to any moment do not depend on what comes after.
`live.py` therefore scores each batch of new rows on its own: it carries over the last 3 rows
and the score's running average, and the result matches scoring the whole run to rounding.

After each batch it runs the same anomaly finding (`detect.find`) on the run so far. An
anomaly found then is also found in the finished run: a stretch that has qualified stays
qualified as the run goes on. The alert comes when the stretch qualifies, that is, once it
has lasted 0.5 s and reached 1.5× its threshold. Origin and class can change as more of the
anomaly is seen, and each change is reported. The verdict at the end is the finished run's
check.

`follow` reads `data.csv` as it grows, a whole line at a time. A run ends at `done` or after
an idle time.

## Wear and forecasts

A fault starts during a run; wear is a part a little worse each run. One run with wear looks
healthy until the wear is far on, so wear is judged across runs (`forecast.py`).

**Drift.** Each check measures the run against the model's *reference*: each channel's fit,
scale and threshold, frozen once the model has learned 5 healthy runs (`Model.drift`). The
z against the reference is averaged over 2 s. The drift is its 99th or 1st percentile,
whichever is further from 0, over the z that would fail a run if held: ±1 is where runs
start to fail. It is signed, so a part that varies a little either way from run to run is
told apart from one wearing one way. Checks record each run's drift in the model's history,
replacing any earlier check of the same run.

**Why a reference.** Measured against the model as it learns, the wear is learned too. Each
worn run that passes moves normal a little. On the bench, a worn motor then fails at run 18
instead of 11.

**Forecast.** For each channel, a line is fitted to the last 10 runs' drift. There is a
forecast when all of these hold:

- the slope's t statistic is at least 6;
- the drift has moved at least 0.15 over those runs;
- the line reaches ±1 within 30 runs.

The subsystem whose channel gets there soonest is named. The thresholds were chosen on drift
histories from the bench: 160 healthy runs gave no forecast.

**Learning.** `learn` refuses a run that has a forecast or a drift past 0.7, unless it is
trusted. A run whose drift passes ±1 fails as *worn*. `s1hils reference` retakes the
reference and clears the history, for after maintenance.

**Limit.** Wear is visible only when it moves faster than healthy runs vary. Battery runs on
the bench vary by about 0.4 in drift, so battery wear is not forecast before it fails.

## The GUI

`gui.py` is a small server built on the standard library's `http.server`. The pages are
built on the server as HTML and SVG. The live page alone uses a few lines of script, to ask
for new events each second. Each live run gets a background thread running `live.watch`,
started the first time its page is opened. Verdicts are cached by the run's and the model's
file times.

It only reads. Learning changes what counts as normal, recording changes the wear trend, and
retaking the reference resets it. Each of these should be someone's deliberate step, not the
side effect of opening a page. Run names are looked up among the runs directory's own
children, so a page cannot reach any other file.

The wear chart has a line per subsystem: in each run, its channel with the largest drift. A
run fails at the dashed ±1 lines. Subsystems take the reference palette's categorical
colours in a fixed order, with separate light and dark steps. Each line is labelled at its
end and in the legend, each point has a tooltip, and the table below gives the latest values.

## Filing in S2

`s2.py` files a verdict through the typed client that S2's code generator writes from the packs
(`ontology.py`, not edited by hand). It reuses drone-engineering's `TestRun` and `Anomaly`, so a
HILS result sits in the same engineering record as the builds and requirements it tests. A new
type is used only for what that record has no place for, the wear forecast.

The service account only records. It holds hils-recorder and not operator, so S2's common rules
refuse any other action it requests. In particular, it cannot confirm an anomaly's cause. The
subsystem S.1hils suspects goes in the anomaly's title as a suspicion, and a person confirms it
with drone-engineering's `attributeAnomaly`. S.1hils's fault classes are named by whoever labels
the runs. The two bench names that match a drone-engineering fault class are mapped
(motor_degradation to REDUCED_GAIN, control_delay to TIMING_DRIFT). The others are OTHER, with
S.1hils's name in the title.

Each step checks what S2 holds before it acts: the run, then each anomaly by its id, then the
forecasts. A filing cut short is finished by filing again, and each request carries an
idempotency key, so a retried request is not applied twice. Forecasts follow only runs with no
anomalies. A fault moves the drift off its trend, and a labelled fault run has no forecast, so
filing one would wrongly clear the forecast. The policy asks S2 for the run before an anomaly
is raised against it, and refuses if the run is not on record or is not a HILS run.

## Learning without labels

`learn` checks an unlabelled run before learning it, and learns it as healthy only if it
passes. A labelled fault run teaches its class from the first anomaly that ends after the
labelled onset. The first run, and any run given with `--trust`, is learned without a check. That is
how the model starts.

## A fix in 0.3 (milestone 3): thresholds in the channel's own units

Before 0.3, a threshold came from peak *scores* on unseen healthy runs. A score is measured
in the scale of its day. When later runs narrowed the scale, the stored peaks no longer
meant the same thing, and the thresholds became too tight. Healthy runs then failed where
the fit is least exact: on the bench, at the roll setpoint's steps at 15 s and 110 s, where
`fc_roll_cmd` is otherwise fitted almost exactly. Peaks are now kept as score × scale², in
the channel's own units, and turned into a threshold with the current scale. Models saved
before 0.3 are converted on load.

## Real flights (ALFA)

`alfa.py` reads ALFA's processed CSVs and puts the autopilot's topics on one 10 Hz grid, by
linear interpolation: nav_info (about 19 Hz) for commands, attitude and velocity, rc-out (about
3 Hz) for the servo outputs. Each actuator is a subsystem fed by guidance and the airframe, so a
fault the firmware injects at an output breaks that output's relation first. Outputs are not
declared dynamic. Learned from its own last value, a stuck output would be predicted almost
exactly one sample after it stuck. That choice was made before any result was seen.

Every flight starts as the autopilot takes a new guided setpoint, and its first seconds are a
transient. `settle_s` in the system description leaves a run's first seconds unjudged: their z
is set to 0 before smoothing, so the transient is not carried into the score after them, and
it is left out of thresholds and drift the same way. It defaults to 0 and is then left out of
a saved model, so the bench and older models are unchanged. A HILS bench has the same kind of
warm-up when a test starts.

Healthy data stops 2 s before a fault. Two flights with two surfaces failing together are one
class, with both subsystems as its origin: either counts as right.

Milestone 6 tuned nothing on the flights, and reported its first result. Milestone 7's fix was
chosen on the July and September flights and measured once on October's
(docs/results/alfa-protocol.md). The idea came from milestone 6's diagnosis, which had seen every
flight; the setting did not.

## Known limits

- The model is linear in its features (with squares). A strongly nonlinear subsystem needs
  better features, or a channel declared dynamic.
- Thresholds depend on which runs were learned last, so they move a little as the model
  learns.
- A run with a fault too mild to pass its threshold passes the self-check and is learned as
  healthy, which widens what counts as normal a little.
- Results are from the simulated bench in `bench.py` and from ALFA's real flights, which are
  not bench runs. On ALFA's held-out flights it still raises a false alarm every two or three
  minutes of healthy flight (see the README).
- Root cause and classes depend on how well the system description matches the real system.
  On ALFA there is no airspeed, so wind shows up as error when the aircraft turns.
- Filing in S2 takes the order runs are filed in as the bench's order. Filing an old run after
  newer ones points a forecast's latest run back at it, and can clear a forecast that still
  holds.
