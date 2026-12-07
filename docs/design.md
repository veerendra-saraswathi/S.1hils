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

## Learning without labels

`learn` checks an unlabelled run before learning it, and learns it as healthy only if it
passes. A labelled fault run teaches its class from the first anomaly that ends after the
labelled onset. The first run, and any run given with `--trust`, is learned without a check. That is
how the model starts.

## Known limits

- The model is linear in its features (with squares). A strongly nonlinear subsystem needs
  better features, or a channel declared dynamic.
- Thresholds depend on which runs were learned last, so they move a little as the model
  learns.
- A run with a fault too mild to pass its threshold passes the self-check and is learned as
  healthy, which widens what counts as normal a little.
- All results so far are on the simulated bench in `bench.py`.
