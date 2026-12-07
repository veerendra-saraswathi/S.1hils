# Fixing ALFA's false alarms: the protocol, written before the fix

Milestone 6 measured S.1hils on ALFA's flights untuned, and found far too many false alarms
(docs/results/alfa.txt). Fixes chosen by looking at the same flights would look better than
they are, so the flights are split by day before anything is changed:

| | Days | Flights | Faults | Flights without a fault |
|---|---|---|---|---|
| Development | 2018-07-18, 2018-07-30, 2018-09-11 | 29 | 24 | 5 |
| Held out | 2018-10-05, 2018-10-18 | 17 | 12 | 5 |

1. Every change is chosen by looking only at development flights, checked by a model learned
   only from the other development days. No October flight is read, checked or learned from
   while a change is being chosen.
2. A setting is chosen by a rule fixed here: the smallest value that removes most of the
   development false alarms without missing a fault that was detected before, and without
   delaying any detection.
3. Once the changes are committed, the held-out flights are measured once, each by a model
   learned from every other day (development days included), before and after the changes.
   That one result is reported, whatever it is. If the changes are then revised, the October
   result no longer counts as held out, and the README says so.

The two candidate fixes, from milestone 6's diagnosis:

- **Settling.** Each flight starts as the autopilot switches to a new guided setpoint, and 16
  of the 32 false alarms began in a flight's first 5 seconds. A run is judged only once the
  system has settled (`settle_s` in the system description).
- **Airspeed for the throttle.** ArduPlane sets the throttle partly from airspeed, which the
  system description lacks.

The candidate fixes come from milestone 6's diagnosis, which looked at every flight, October's
included. Their settings are chosen on the development days alone.

## On the development days (written before the held-out flights were measured)

Each development flight checked by a model learned from the other development days only:

| settle_s | Faults detected | Origin right | Class right | False alarms | Fault-free flights passed |
|---|---|---|---|---|---|
| 0 (milestone 6) | 19/24 | 11 | 9 | 10 | 2/5 |
| 3 | 19/24 | 14 | 8 | 8 | 3/5 |
| 5 | 21/24 | 15 | 10 | 8 | 3/5 |
| 8 | 23/24 | 16 | 10 | 10 | 3/5 |
| 10 | 23/24 | 16 | 10 | 13 | 3/5 |
| 15 | 24/24 | 17 | 12 | 9 | 3/5 |
| **20** | **24/24** | **17** | **11** | **6** | **4/5** |
| 25 | 24/24 | 16 | 13 | 7 | 3/5 |
| 30 | 24/24 | 17 | 12 | 8 | 2/5 |

No fault detected at 0 was missed or detected later at any setting. Leaving the first seconds
out also tightens the thresholds learned from healthy flight, so false alarms do not fall
steadily as settle_s grows.

**Chosen: settle_s = 20.** It has the fewest false alarms, but removes 4 of 10, short of the
"most" that rule 2 asked for. No setting met that bar. Of the 6 left: 3 are groundspeed and climb
on the airframe, where wind shows up as an error when the aircraft turns (groundspeed stands in
for airspeed); 2 are short throttle and rudder alarms; 1 is a large elevator alarm in
2018-09-11-15-05-11_2_no_failure, flown straight after an elevator failure in the same session.

**Airspeed for the throttle: not adopted.** The airspeed sensor reads 0 on some July flights as
well as from September on, so its reading cannot be an input. ArduPlane's own fallback, ground
velocity less its wind estimate, matched the sensor worse than groundspeed did, on the July
flights where the sensor works (the middle flight's median error 2.0 m/s against
1.6 m/s). Groundspeed, already an
input, stays.

## Held out: October, measured once (after commit e9118f6)

Each October flight checked by a model learned from every other day:

| | Faults detected | Median delay | Origin right | Class right | False alarms in 24 min | Fault-free flights passed |
|---|---|---|---|---|---|---|
| Before (settle_s 0) | 10/12 | 2.5 s | 9/10 | 7/10 | 13 | 2/5 |
| With settle_s 20 | 11/12 | 2.3 s | 7/11 | 8/11 | 9 | 4/5 |

About a third fewer false alarms, one more fault found, two more wrong origins. Looked at
afterwards (nothing was changed because of it): 7 of the 9 false alarms are climb-rate blips
under a second long on 2018-10-18, and the wrong origins are that day's engine failures, where
the airframe or the elevator shows it first.
