# Epic #2 atomic #61 — direct/manual hypothesis proposal trust boundary

A completed #57 hardened the LLM exploration API, but the separately
exposed manual/third-party rfa-hypotheses route could still copy an
unvalidated proposer object containing fake human approval, broker permission
and even apparent tool calls. It also quietly coerced nested dict objects
to strings and forwarded a prior document's approval narrative and orders.
That breaks the research-versus-execution trust boundary even without
making an actual broker call.

This focused Python 3.12 boundary now requires a trusted matching RFA
case ID; proposer is strictly a bounded string-only name/model/effort
self-claim, NEVER an attested operator. The hypothesis list has bounded
IDs/prior/text/structured prediction/source fields and finite probabilities,
unknown executable or top-level policy keys are rejected, and the installed
CLI's strict mode rejects legacy inline approved/posterior/tradeable fields.
The older direct validate_proposal compatibility mode may **discard** its
three known inline aliases and records their count; neither mode forwards
those fields. All natural-language text remains untrusted data only.

Attaching any new proposal clears stale previous answer, Bayes posterior,
exploration and brief; overwrites gate/plan/execution_gate authorizations,
drops previously queued paper intents, preserves caller policy unchanged, and
sets tool/new-risk/broker permission false. It never calls a broker, a model
or a network API itself. The CLI and direct API are adversarially tested
with malformed nested values, forged case/proposer, huge arrays, NaN/bool
priors, reused approval and order documents and instruction-like strings.

## Skeptical principal quant limitations

The case ID is asserted by the calling research document, not externally
signed. This boundary proves local data-shape/authority separation only.
It cannot attest source-family independence, original news PIT, calibrated
likelihoods or human approval. The unchanged evidence list of a historical
case needs separate source integrity/likelihood validation at the Bayesian
scorer (#5/#24), rather than silently presumed safe. Full dynamic tool
capability isolation remains parent #13/#24; source custody #25 and
human go-no-go #27 remain separate. Passing tests never certifies alpha
or broker/paper order permission.
