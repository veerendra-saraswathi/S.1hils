# Policy for hils-results: what S.1hils's service account files, and nothing more.
#
# Only S.1hils may run these actions: the caller must hold hils-recorder, a role only its
# service account (Keycloak client s1hils) has. It holds no operator role, so it can request
# nothing else (common.deny_for_own_requester). In particular it cannot confirm an anomaly's
# cause: that is drone-engineering's attributeAnomaly, which a person requests.
#
#   runs        a HILS run is filed once, as a completed TestRun of kind HILS
#   anomalies   are raised only against a HILS run on record
#   forecasts   one per bench system and subsystem (forecastId is system:subsystem);
#               updated or cleared only if on record; a cleared one is not cleared again
#
# Served by S2's OPA as s2/hils/results. `make install-policy` in S.1hils copies it.
package s2.hils.results

import rego.v1

import data.s2.actions.common

actions := {"fileHilsRun", "raiseHilsAnomaly", "recordWearForecast", "updateWearForecast", "clearWearForecast"}

name := input.action.api_name

governs if name in actions

p := object.get(input, "parameters", {})

target := object.get(input, ["target", "properties"], null)

run := object.get(input, ["context", "run", "properties"], null)

# --- the decision ------------------------------------------------------------------

deny contains reason if some reason in common.deny_for_own_requester

deny contains "this policy does not govern that action" if not governs

deny contains sprintf("only S.1hils's service account may run %v: HILS results are filed by the recorder, not by hand", [name]) if {
	governs
	not common.has_role("hils-recorder")
}

deny contains sprintf("%v is not on record: file the run first", [p.testRunId]) if {
	name == "raiseHilsAnomaly"
	run == null
}

deny contains sprintf("%v is a %v run, not a HILS one", [p.testRunId, run.kind]) if {
	name == "raiseHilsAnomaly"
	run != null
	run.kind != "HILS"
}

deny contains sprintf("a forecast's id is its system and subsystem: %v, not %v", [want, p.forecastId]) if {
	name in {"recordWearForecast", "updateWearForecast"}
	want := concat(":", [p.system, p.subsystem])
	p.forecastId != want
}

deny contains sprintf("%v is not on record: record it first", [p.forecastId]) if {
	name in {"updateWearForecast", "clearWearForecast"}
	target == null
}

deny contains sprintf("%v is already cleared", [p.forecastId]) if {
	name == "clearWearForecast"
	target != null
	target.status == "CLEARED"
}

default allow := false

allow if {
	common.well_formed
	governs
	count(deny) == 0
}
