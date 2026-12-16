---
name: optix-service-tuning
description: Run OptiX service tuning for authorized mixed and PD deployments with Tuner and AISBench.
---

Use the original handoff brief and active Hyperparam lease from the task prompt.
Tuner has prepared trials/inputs.json in the task workspace. Use that exact
file for every trial. Read the method cards and compatibility rules from the
directory named by TUNER_OPTIX_KNOWLEDGE. Read the approved parameter types
from the inputs document. The examples use workspace-relative paths.

Map parameter names without their leading '--' to value, switch, or boolean. Use value for scalar and JSON options, switch for a presence-only flag, and boolean where the backend supports both the positive and '--no-' forms. Only include backend options approved for tuning service behavior. Keep the endpoint, routing,
leased nodes, and all service ports as supplied by Tuner. Search TP and DP
within the declared placement. Use flags to change service arguments, env to set
or remove service environment values (null removes), and cards for an authorized
PD service placement. A DP run must use any required RPC port already reserved
by the main deployment plan. Respect all brief prohibitions.

Read the baseline recipe, brief objectives and read-only knowledge directory. Reference the relevant method cards and combination constraints in each candidate. Provide real paths and explain how the preceding trial informed each choice. Use a separate candidate JSON for each attempt.

    {"id":"base","phase":"baseline","changes":{}}

    {"id":"search-01","phase":"search","changes":{"decode":{"flags":{"max-num-seqs":{"op":"set","value":32}},"env":{"OMP_NUM_THREADS":"8"}}},"reason":"Describe the previous observation and hypothesis","method_cards":["path/to/applicable-card.md"]}

Use the actual service IDs from deployment.services. A mixed deployment generated from a single-service configuration uses model. Use {"op":"remove"} to remove an option. Concurrency is an optional top-level integer on a search candidate when optix.allow_concurrency_search is enabled.

Run the baseline, then read each candidate receipt before proposing another.

    "$TUNER_PYTHON" -m domain_agents.optix.trial --brief handoff_brief.json --inputs trials/inputs.json measure candidate.json

Read trials/<id>/trial.json for measured metrics, failure reasons and cleanup status. A started search attempt counts even when it fails. Complete the configured search_trials before independent verification or delivery. It already includes the default when optix.search_trials was omitted. Use convergence to choose another legal direction. If the Tuner search deadline has passed, finish the in-flight trial and proceed to verification and delivery with available evidence. Stop dispatching when cleanup is uncertain. Reconcile a leftover deployment using the owner's workspace:

    "$TUNER_PYTHON" -m domain_agents.optix.trial --brief handoff_brief.json cleanup

Take the best measured, SLO-compliant search candidate with service changes for independent verification. A concurrency-only trial can inform search but cannot be exported as a deployment change. Submit verify_baseline with empty changes and verify_winner with the exact chosen service changes and source_id set to the search trial ID. Both use baseline concurrency. For PD submit at least two valid measurements of each side using fresh trial IDs. If the first pair cannot establish a valid comparison, report the evidence gap or perform another pair with fresh IDs when resources permit. Once the matched pair has completed, use deliver to create the proposal and the selection receipt.

    "$TUNER_PYTHON" -m domain_agents.optix.trial --brief handoff_brief.json --inputs trials/inputs.json deliver --stop-reason "search target reached"

Always run deliver before returning a normal negative result too, even when no
service candidate is eligible for verification or selection. When search found
a different SLO-compliant concurrency with higher observed throughput,
deliver writes workload-recommendation.json independently of the proposal.
The summary in trials/summary.json includes trial count and the verified
candidate comparison where available.

Use the task's report_progress tool for preparation, baseline, search,
verification, and delivery. If deliver returns a proposal, submit that single
relative path in the normal Hyperparam result. Match the result file and the SDK
structured response to the brief. If deliver has no proposal, report the actual
reason using the existing negative result convention. Keep output token/s in
the proposal metrics and never put it in a requests/s field.
