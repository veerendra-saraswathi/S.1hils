"""A simulated HILS bench: a small commercial multirotor (inspection and survey class) as five
subsystems in one closed loop, logged at 50 Hz, with faults that can be injected and are labelled.

    POWER        battery: voltage sags with load and with charge used
    PROPULSION   four motors and their ESCs: speed follows command x voltage, with a lag
    AIRFRAME     the simulated vehicle: height and roll from the motors' thrust
    SENSORS      barometer and IMU: what the flight controller is told
    FC           flight controller: holds the test profile's height and roll

    FC -> PROPULSION -> AIRFRAME -> SENSORS -> FC,   POWER <-> PROPULSION

Like most HILS runs it starts trimmed, hovering at 2 m. The test profile climbs to 25 m,
steps to 40 m, comes down to 15 m, and rolls gently from side to side. A fault starts at its onset and stays to the end of the run:

    battery_degradation   POWER        internal resistance rises (ramp)
    motor_degradation     PROPULSION   motor 3 loses up to 12% of its speed (ramp)
    payload_shift         AIRFRAME     a constant rolling torque, as from a shifted load (step)
    baro_drift            SENSORS      the barometer drifts upwards (ramp)
    imu_bias              SENSORS      the IMU's roll reads high (step)
    control_delay         FC           the flight controller acts on sensor readings up to 0.12 s old (step)

Each spreads round the loop: a drifting barometer makes the FC bring the vehicle down, which
changes the motors' speed and current. Only the subsystem it starts in stops following its
own inputs, which is what root-cause analysis looks for.

Wear (WEAR) is different: a part that is a little worse from the start of each run than the
last. Nothing in one run stands out until the wear is far enough on; the trend across runs
shows it coming (forecast.py). Runs with wear are labelled with "wear" in run.json, not as
faults.

It is a simulation only: nothing here talks to a vehicle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .run import Run
from .system import System

RATE_HZ = 50
DT = 1 / RATE_HZ

MOTORS = range(1, 5)
LEFT = (1, 3)  # motors on the left: more thrust there rolls the vehicle right

SYSTEM = System(
    name="multirotor-hils-5",
    rate_hz=RATE_HZ,
    subsystems={
        "POWER": ["battery_voltage", "battery_current", "battery_soc"],
        "PROPULSION": [
            *(f"motor{i}_rpm" for i in MOTORS),
            *(f"motor{i}_current" for i in MOTORS),
            "esc_temp",
        ],
        "AIRFRAME": ["airframe_altitude", "airframe_vz", "airframe_roll", "airframe_roll_rate"],
        "SENSORS": ["baro_altitude", "imu_roll", "imu_roll_rate"],
        "FC": ["fc_alt_setpoint", "fc_roll_setpoint", "fc_alt_error", "fc_collective", "fc_roll_cmd"],
    },
    inputs={
        "POWER": ["PROPULSION"],
        "PROPULSION": ["FC", "POWER"],
        "AIRFRAME": ["PROPULSION"],
        "SENSORS": ["AIRFRAME"],
        "FC": ["SENSORS"],
    },
    exogenous=["fc_alt_setpoint", "fc_roll_setpoint"],
    dynamic=[
        "battery_soc",
        *(f"motor{i}_rpm" for i in MOTORS),
        "esc_temp",
        "airframe_altitude",
        "airframe_vz",
        "airframe_roll",
        "airframe_roll_rate",
        "fc_collective",
        "fc_roll_cmd",
    ],
    channel_inputs={
        "battery_voltage": ["battery_soc", "battery_current"],
        "battery_soc": ["battery_current"],
        **{f"motor{i}_current": [f"motor{i}_rpm"] for i in MOTORS},
        "esc_temp": [f"motor{i}_current" for i in MOTORS],
        "airframe_altitude": ["airframe_vz"],
        "airframe_roll": ["airframe_roll_rate"],
    },
)


@dataclass(frozen=True)
class Fault:
    origin: str
    ramp_s: float  # 0: a step


# Wear: a part that is a little worse each run, from the start of the run. Each run on its own
# looks healthy until the wear is far enough on; the trend across runs shows it coming
# (forecast.py). The level is in the same units as a fault's severity.
WEAR: dict[str, str] = {"motor": "PROPULSION", "battery": "POWER", "baro": "SENSORS"}

FAULTS: dict[str, Fault] = {
    "battery_degradation": Fault("POWER", 15),
    "motor_degradation": Fault("PROPULSION", 12),
    "payload_shift": Fault("AIRFRAME", 0),
    "baro_drift": Fault("SENSORS", 15),
    "imu_bias": Fault("SENSORS", 0),
    "control_delay": Fault("FC", 0),
}

# The vehicle and its parts.
MASS = 2.0  # kg
G = 9.81
K_THRUST = 0.196  # N per (krpm)^2, per motor: hover at 5 krpm
ARM = 0.15  # m
INERTIA = 0.03  # kg m^2, roll
KV = 0.625  # krpm per volt at full command
MOTOR_TAU = 0.05  # s
DRAG = 0.3  # 1/s, vertical
ROLL_DAMP = 0.5  # 1/s
V_FULL = 16.8  # V
V_SPAN = 2.0  # V lost from full to empty, at no load
R_INT = 0.05  # ohm
CAPACITY_C = 10 * 3600  # 10 Ah
AVIONICS_A = 0.5
I_PER_KRPM2 = 0.12  # A per (krpm)^2
DELAY_SAMPLES = 6  # control_delay: 0.12 s (0.16 s makes the loop unstable)
MOTOR_LOSS = 0.12  # motor_degradation at full severity


def profile(t: float) -> tuple[float, float]:
    """The test profile: height and roll setpoints."""

    def ramp(t0: float, t1: float, a: float, b: float) -> float:
        return a + (b - a) * min(1.0, max(0.0, (t - t0) / (t1 - t0)))

    if t < 50:
        alt = ramp(2, 13.5, 2, 25)
    elif t < 90:
        alt = ramp(50, 57.5, 25, 40)
    else:
        alt = ramp(90, 102.5, 40, 15)
    roll = 0.12 * math.sin(2 * math.pi * t / 7) if 15 <= t <= 110 else 0.0
    return alt, roll


def simulate(
    seconds: float = 120,
    seed: int = 0,
    fault: str | None = None,
    onset_s: float | None = None,
    severity: float | None = None,
    run_id: str | None = None,
    wear: dict[str, float] | None = None,
) -> Run:
    """One run. A fault's onset and severity are drawn from the seed unless given. `wear` is
    how worn each part is for the whole run (WEAR), 0 for new."""
    if fault is not None and fault not in FAULTS:
        raise ValueError(f"unknown fault {fault}; known: {', '.join(FAULTS)}")
    wear = {k: v for k, v in (wear or {}).items() if v}
    if set(wear) - set(WEAR):
        raise ValueError(f"unknown wear {sorted(set(wear) - set(WEAR))}; known: {', '.join(WEAR)}")
    w_motor, w_battery, w_baro = (wear.get(k, 0.0) for k in ("motor", "battery", "baro"))
    rng = np.random.default_rng(seed)
    if fault is not None:
        onset_s = float(rng.uniform(30, 70)) if onset_s is None else onset_s
        severity = float(rng.uniform(0.6, 1.0)) if severity is None else severity
    # The same bench every run, but never quite the same: the motors and battery vary a
    # little from run to run (warm-up, wear), and so do the room and the starting charge.
    kv = KV * (1 + rng.normal(0, 0.002, 5))
    r_int = R_INT * (1 + rng.normal(0, 0.02))
    temp_amb = 25 + rng.normal(0, 1)

    n = round(seconds * RATE_HZ)
    log = {ch: np.zeros(n) for ch in SYSTEM.channels}
    noise_sd = {
        "baro": 0.05,
        "imu_roll": 0.003,
        "imu_rate": 0.01,
        "battery_voltage": 0.02,
        "battery_current": 0.05,
        "esc_temp": 0.05,
        "airframe_altitude": 1e-3,
        "airframe_vz": 1e-3,
        "airframe_roll": 1e-4,
        "airframe_roll_rate": 1e-3,
        **{f"motor{i}_rpm": 0.005 for i in MOTORS},
        **{f"motor{i}_current": 0.05 for i in MOTORS},
    }
    noise = {name: rng.normal(0, sd, n) for name, sd in noise_sd.items()}

    z, vz, roll, rate = 2.0, 0.0, 0.0, 0.0  # trimmed in hover
    soc = 1.0 - rng.uniform(0, 0.05)
    hover = math.sqrt(MASS * G / (4 * K_THRUST))
    rpm = np.full(5, hover)  # index 1..4
    esc_temp = temp_amb
    integ = 0.0
    roll_integ = 0.0
    baro_hist: list[float] = [z] * (DELAY_SAMPLES + 2)
    imu_hist: list[tuple[float, float]] = [(0.0, 0.0)] * (DELAY_SAMPLES + 2)
    vz_est = 0.0
    voltage = V_FULL
    collective = 0.0

    for k in range(n):
        t = k * DT
        level = 0.0
        if fault is not None and t >= onset_s:
            ramp = FAULTS[fault].ramp_s
            level = severity * (1.0 if ramp == 0 else min(1.0, (t - onset_s) / ramp))

        # SENSORS: what the FC is told.
        baro_bias = 0.4 * 15 * (level if fault == "baro_drift" else 0.0) + 0.4 * 15 * w_baro
        roll_bias = 0.06 * level if fault == "imu_bias" else 0.0
        baro = z + baro_bias + noise["baro"][k]
        imu_roll = roll + roll_bias + noise["imu_roll"][k]
        imu_rate = rate + noise["imu_rate"][k]
        baro_hist.append(baro)
        imu_hist.append((imu_roll, imu_rate))

        # FC: hold the profile, on what it is told (late, with control_delay).
        lag = max(1, round(DELAY_SAMPLES * level)) if (fault == "control_delay" and level > 0) else 0
        b_seen = baro_hist[max(0, len(baro_hist) - 1 - lag)]
        r_seen, p_seen = imu_hist[max(0, len(imu_hist) - 1 - lag)]
        b_prev = baro_hist[max(0, len(baro_hist) - 2 - lag)]
        alt_sp, roll_sp = profile(t)
        err = alt_sp - b_seen
        vz_est += 0.1 * ((b_seen - b_prev) / DT - vz_est)
        integ = min(50.0, max(-50.0, integ + err * DT))
        collective = min(0.95, max(0.0, 0.5 + 0.03 * err - 0.05 * vz_est + 0.005 * integ))
        roll_integ = min(2.0, max(-2.0, roll_integ + (roll_sp - r_seen) * DT))
        roll_cmd = 0.05 * (roll_sp - r_seen) - 0.02 * p_seen + 0.03 * roll_integ
        roll_cmd = min(0.2, max(-0.2, roll_cmd))

        # PROPULSION: each motor's speed follows its command x the battery's voltage.
        currents = np.zeros(5)
        for i in MOTORS:
            u = min(1.0, max(0.0, collective + (roll_cmd if i in LEFT else -roll_cmd)))
            k_i = kv[i] * (1 - MOTOR_LOSS * level if (fault == "motor_degradation" and i == 3) else 1.0)
            if i == 3:
                k_i *= 1 - MOTOR_LOSS * w_motor
            target = k_i * u * voltage
            rpm[i] += (target - rpm[i]) * (1 - math.exp(-DT / MOTOR_TAU))
            currents[i] = I_PER_KRPM2 * rpm[i] ** 2
        esc_temp += (0.04 * currents.sum() - 0.02 * (esc_temp - temp_amb)) * DT

        # POWER: the battery under that load.
        r_now = r_int + (0.25 * level if fault == "battery_degradation" else 0.0) + 0.25 * w_battery
        i_total = currents.sum() + AVIONICS_A
        voltage = V_FULL - V_SPAN * (1 - soc) - r_now * i_total
        soc -= i_total * DT / CAPACITY_C

        # AIRFRAME: the vehicle under that thrust.
        thrust = K_THRUST * rpm[1:] ** 2
        torque = ARM * (thrust[0] + thrust[2] - thrust[1] - thrust[3])
        if fault == "payload_shift":
            torque += 0.05 * level
        acc = thrust.sum() * math.cos(roll) / MASS - G - DRAG * vz
        vz += acc * DT
        z += vz * DT
        if z <= 0:  # it hit the ground: only a fault gets it there
            z = 0.0
            vz = max(0.0, vz)
        rate += (torque / INERTIA - ROLL_DAMP * rate) * DT
        roll += rate * DT

        row = {
            "battery_voltage": voltage + noise["battery_voltage"][k],
            "battery_current": i_total + noise["battery_current"][k],
            "battery_soc": soc,
            "esc_temp": esc_temp + noise["esc_temp"][k],
            "airframe_altitude": z + noise["airframe_altitude"][k],
            "airframe_vz": vz + noise["airframe_vz"][k],
            "airframe_roll": roll + noise["airframe_roll"][k],
            "airframe_roll_rate": rate + noise["airframe_roll_rate"][k],
            "baro_altitude": baro,
            "imu_roll": imu_roll,
            "imu_roll_rate": imu_rate,
            "fc_alt_setpoint": alt_sp,
            "fc_roll_setpoint": roll_sp,
            "fc_alt_error": err,
            "fc_collective": collective,
            "fc_roll_cmd": roll_cmd,
        }
        for i in MOTORS:
            row[f"motor{i}_rpm"] = rpm[i] + noise[f"motor{i}_rpm"][k]
            row[f"motor{i}_current"] = currents[i] + noise[f"motor{i}_current"][k]
        for ch, v in row.items():
            log[ch][k] = v

    faults = (
        []
        if fault is None
        else [
            {
                "class": fault,
                "origin": FAULTS[fault].origin,
                "onset_s": round(onset_s, 3),
                "severity": round(severity, 3),
            }
        ]
    )
    rid = run_id or (f"bench-s{seed}" if fault is None else f"bench-s{seed}-{fault}")
    meta = {"source": "s1hils bench", "seed": seed, **({"wear": wear} if wear else {})}
    return Run(rid, SYSTEM, np.arange(n) * DT, log, faults, meta)
