---
name: optix-service-tuning
description: Run OptiX service tuning for authorized mixed and PD deployments with Tuner and AISBench.
---

Use the original handoff brief and active Hyperparam lease from the task prompt.
Tuner has prepared trials/inputs.json in the task workspace. Use that exact
file for every trial. Read the method cards and compatibility rules from the
directory named by TUNER_OPTIX_KNOWLEDGE. Read the runtime-discovered parameter types for each service ID from the inputs document. Use the knowledge base to choose the relevant options and their values. The examples use workspace-relative paths.

Map parameter names without their leading '--' to value, switch, or boolean. Use value for scalar and JSON options, switch for a presence-only flag, and boolean where the backend supports both the positive and '--no-' forms. Use backend options available for that service. Select values and combinations from the current workload, method cards and measured behavior. Keep the endpoint, routing,
leased nodes, and all service ports as supplied by Tuner. Search TP, DP, EP and DCP within the declared placement and backend/model constraints. DCP must divide TP; PD DCP requires matching explicit KV interleave and block size. PP changes remain blocked by the Tuner deployment contract. Use flags to change service arguments, env to set
or remove service environment values (null removes), and cards for an authorized
PD service placement. A DP run must use any required RPC port already reserved
by the main deployment plan. Respect all brief prohibitions.

## Generate the next candidate from evidence

1. Before every search candidate (including after resume), read
   trials/method-history.json, the frozen baseline, objective, active SLOs,
   and latest trial receipt. The history is rebuilt automatically from
   archived candidates and measurements. Use its methods index to find
   prior trials for each method card and inspect the complete combinations.
   Metrics is optional, enabled by optix.metrics_enabled. If observation_status
   records a skipped collection, use other evidence. When an entry has
   observation_ref (workspace-relative), read the per-instance summary and
   metric catalog (TYPE, HELP, UNIT, available series). Select relevant
   metric families dynamically; use filtered JSON reads for the series
   associated with your hypothesis. Consider latency, throughput, scheduler,
   cache and workload, according to actual availability.
   Inspect data quality first: valid, missing and invalid samples, time
   coverage and gaps. Nominal sample count is an estimate, not proof of
   complete collection. Missing values are unknown. Keep labels and P/D
   instances separate; compare the same metric, labels, role and comparable
   workload across trial references. A changed concurrency is a whole
   configuration experiment, and a changed topology may change label identity.
   Use counter deltas/rates only when the observed series has no reset and
   enough finite samples. Gauge trends show magnitude and timing;
   sample_p95 is a percentile of sampled values, not request latency.
   Use AISBench for request latency and throughput acceptance.
   Record what was observed, the proposed bottleneck, supporting evidence,
   counterevidence, and any next evidence that would distinguish alternatives.
   Read raw samples for unresolved timing or label questions. Treat
   unverified captures or conflicting metadata as unknown and avoid deriving
   a bottleneck from an isolated metric. Cite relevant metric evidence and
   trial IDs in the next candidate reason.
   Compare with the best comparable prior trial at the same load. Record what
   moved in throughput, TTFT and TPOT, and inspect available benchmark or
   service evidence for queueing, KV pressure, prefill/decode interference, or
   other relevant symptoms. Label the suspected bottleneck as a hypothesis
   when those signals are missing. Use failed trials to rule out incompatible
   combinations or inform recovery.
2. Apply the Metrics-guided diagnosis and method routing reference supplied with this role.
   Match actual metric families to diagnosis modes and check counterevidence before
   routing to applicable cards. Revise contradicted hypotheses using prior results.
   Use the knowledge base's diagnosis and method routing to find a mechanism
   that fits the observed symptom, model, topology and workload. Read the
   applicable method cards and check their prerequisites and the knowledge
   base's combination rules. Choose the highest-information experiment that
   fits the remaining budget. Include a reversible switch only when there is
   evidence or a specific diagnostic question that justifies testing it.
3. Treat a candidate as one hypothesis. Group related changes when they must
   work together or jointly address the same bottleneck. Explain what each
   change contributes and where a regression may show up. Use a single-change
   control when attribution would change the next decision. If a group wins,
   isolate individual contributions only when needed for adoption or risk.
4. Reuse the history. Before choosing a direction, compare earlier trials
   using the applicable method cards, their parameter combinations, load,
   measured outcomes and failure reasons. Distinguish a combination's gain
   from evidence about an individual method: never attribute a combined
   gain to every referenced card. Missing or interrupted measurements are
   unknown, and a different concurrency represents a whole-configuration
   comparison. After a flat or negative result, change direction or
   narrow the next test based on the observed signal. Revisit a losing
   direction when new observations or a changed load/combination support
   another hypothesis; explain the reason and relevant trial IDs. Choose
   freely from applicable knowledge and runtime capabilities.
   When concurrency search is enabled, tune concurrency and service parameters
   together. Compare whole configurations against the objective and SLO.
   Use same-concurrency controls when needed to attribute a parameter's effect.

For the baseline, use a candidate with phase baseline and empty changes.
For each search attempt write a fresh candidate JSON with id, phase, changes,
reason and method_cards. In reason cite the prior trial ID or baseline, its
relevant readings, the bottleneck hypothesis, the rationale for each edit,
and what outcome would support or reject it. In method_cards include the
actual paths read from the knowledge base. Use the existing trial input
contract for multiple edits in one candidate. Use the actual service IDs from
deployment.services. A mixed deployment generated from a single-service
configuration uses model. The operation remove removes an option. Concurrency
is an optional top-level integer when optix.allow_concurrency_search is enabled.

Run the baseline, then read each candidate receipt before proposing another.
Prepare the frozen trial with:

    "$TUNER_PYTHON" -m domain_agents.optix.trial --brief handoff_brief.json --inputs trials/inputs.json dispatch candidate.json

Delegate the returned prompt directly to the registered aisbench-agent subagent.
Wait for it to complete deployment, evaluation and release. Then collect:

    "$TUNER_PYTHON" -m domain_agents.optix.trial --brief handoff_brief.json --inputs trials/inputs.json collect <trial-id>

If delegation fails or is interrupted, run abort <trial-id> with the same
brief and inputs. Do not dispatch another candidate before collecting or
aborting the outstanding trial. Resume a dispatched trial by inspecting its
original native receipts; never start a replacement deployment for that task.

Read trials/<id>/trial.json for measured metrics, failure reasons and cleanup status. A started search attempt counts even when it fails. Complete the configured search_trials before independent verification or delivery. It already includes the default when optix.search_trials was omitted. Use convergence to choose another legal direction. If the Tuner search deadline has passed, finish the in-flight trial and proceed to verification and delivery with available evidence. Stop dispatching when cleanup is uncertain. Reconcile a leftover deployment using the owner's workspace:

    "$TUNER_PYTHON" -m domain_agents.optix.trial --brief handoff_brief.json cleanup

Take the best measured, SLO-compliant complete search candidate for independent
verification, including a concurrency-only candidate. Submit verify_baseline
with empty changes at baseline concurrency and verify_winner with the exact
service changes and source_id of the search trial. The runner uses the
candidate's original concurrency. For PD submit at least two valid measurements of each side using fresh trial IDs. If the first pair cannot establish a valid comparison, report the evidence gap or perform another pair with fresh IDs when resources permit. Once the matched pair has completed, use deliver to create the proposal and the selection receipt.

    "$TUNER_PYTHON" -m domain_agents.optix.trial --brief handoff_brief.json --inputs trials/inputs.json deliver --stop-reason "search target reached"

Always run deliver before returning a normal negative result too, even when no
service candidate is eligible for verification or selection. A verified and selected winner with a concurrency change writes
workload-recommendation.json. Joint winners bind the recommendation to
the service proposal. Concurrency-only winners deliver it independently. For a concurrency-only
delivery, copy status=exhausted, proposals=[] and status_detail from deliver
into the formal result.json and the SDK structured response. A selected
workload recommendation is described in status_detail; it is not a service
proposal or a completed/partial domain result. Leave claimed service proposal
and gain empty. The workload file remains available to FINAL_BENCH.
The summary in trials/summary.json includes trial count and the verified
candidate comparison where available.

Use the task's report_progress tool for preparation, baseline, search,
verification, and delivery. If deliver returns a proposal, submit that single
relative path in the normal Hyperparam result. Match the result file and the SDK
structured response to the brief. If deliver has no proposal, report the actual
reason using the existing negative result convention. Keep output token/s in
the proposal metrics and never put it in a requests/s field.
