# Run with:  make test-policy
package s2.hils.results_test

import rego.v1

import data.s2.hils.results

recorder := {"id": "svc-s1hils", "type": "service", "roles": ["viewer", "marking:internal", "hils-recorder"], "tenant_id": "t1"}

operator := {"id": "u-operator", "type": "user", "roles": ["operator", "viewer"], "tenant_id": "t1"}

request(actor, action, params, target, context) := {
	"stage": "request",
	"actor": actor,
	"requested_by": actor.id,
	"requested_on_behalf_of": null,
	"action": {"api_name": action, "version": 1, "requires_approval": false, "agent_access": "none"},
	"parameters": params,
	"target": target,
	"context": context,
}

refused(i) := {r | some r in results.deny with input as i}

run_params := {"testRunId": "HILS-1", "name": "Bench run 1", "verdict": "FAIL", "bench": "multirotor-hils-5", "endedAt": "2026-12-07T10:00:00Z"}

anomaly_params := {
	"anomalyId": "HILS-1-A1", "testRunId": "HILS-1", "title": "Suspected PROPULSION", "severity": "WARNING",
	"faultClass": "OTHER", "detectedAt": "2026-12-07T10:00:00Z", "durationS": 12,
}

hils_run := {"run": {"object_type": "TestRun", "primary_key": "HILS-1", "properties": {"kind": "HILS"}}}

unit_run := {"run": {"object_type": "TestRun", "primary_key": "HILS-1", "properties": {"kind": "UNIT"}}}

forecast_params := {
	"forecastId": "multirotor-hils-5:SENSORS", "system": "multirotor-hils-5", "subsystem": "SENSORS",
	"channel": "baro_altitude", "drift": 0.6, "runsLeft": 8, "lastRunId": "HILS-9", "at": "2026-12-07T10:00:00Z",
}

forecast(status) := {"object_type": "WearForecast", "primary_key": "multirotor-hils-5:SENSORS", "properties": {"status": status}}

test_the_recorder_files_a_run if {
	results.allow with input as request(recorder, "fileHilsRun", run_params, null, {})
}

test_no_one_else_files_a_run if {
	not results.allow with input as request(operator, "fileHilsRun", run_params, null, {})
	"only S.1hils's service account may run fileHilsRun: HILS results are filed by the recorder, not by hand" in refused(request(operator, "fileHilsRun", run_params, null, {}))
}

test_an_anomaly_needs_a_hils_run_on_record if {
	results.allow with input as request(recorder, "raiseHilsAnomaly", anomaly_params, null, hils_run)
	"HILS-1 is not on record: file the run first" in refused(request(recorder, "raiseHilsAnomaly", anomaly_params, null, {}))
	"HILS-1 is a UNIT run, not a HILS one" in refused(request(recorder, "raiseHilsAnomaly", anomaly_params, null, unit_run))
}

test_a_forecast_is_one_per_system_and_subsystem if {
	results.allow with input as request(recorder, "recordWearForecast", forecast_params, null, {})
	bad := object.union(forecast_params, {"forecastId": "anything"})
	"a forecast's id is its system and subsystem: multirotor-hils-5:SENSORS, not anything" in refused(request(recorder, "recordWearForecast", bad, null, {}))
}

test_a_forecast_is_updated_or_cleared_only_if_on_record if {
	results.allow with input as request(recorder, "updateWearForecast", forecast_params, forecast("CLEARED"), {})
	clear := {"forecastId": "multirotor-hils-5:SENSORS", "lastRunId": "HILS-10", "at": "2026-12-07T11:00:00Z"}
	results.allow with input as request(recorder, "clearWearForecast", clear, forecast("OPEN"), {})
	"multirotor-hils-5:SENSORS is not on record: record it first" in refused(request(recorder, "clearWearForecast", clear, null, {}))
	"multirotor-hils-5:SENSORS is already cleared" in refused(request(recorder, "clearWearForecast", clear, forecast("CLEARED"), {}))
}

test_the_recorder_requests_nothing_else if {
	not results.allow with input as request(recorder, "attributeAnomaly", {"anomalyId": "HILS-1-A1"}, null, {})
}
