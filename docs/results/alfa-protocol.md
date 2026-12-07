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
