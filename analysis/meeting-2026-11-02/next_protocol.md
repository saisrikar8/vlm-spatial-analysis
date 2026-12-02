# One experiment, one primary question

Status: proposed protocol for the next run. Existing results are development data. Agree on this scope before generation; record changes explicitly rather than silently modifying it.

**Question:** On figures with a specified shared numerical ambiguity, do repeated complete A/B readings retain dependence that improves the distribution of A−B over the same readings independently recombined?

**Primary contrast:** intact versus independently recombined extracted readings. Same image, same prompt, same retained samples, same calculator, same marginal samples. This isolates the contribution of pairing to the downstream answer under the stated sample protocol.

**Smallest useful dataset:** programmatically rendered two-location numerical maps, one fixed sequential legend, one layout and one value scale. Save the renderer, native values, masks, pixel coordinates, displayed color-bin intervals and exact ambiguity specification. Use independent underlying fields as source groups. Choose source count and repeats after a tiny development pilot shows sample diversity and runtime; freeze them before evaluating the fresh test sources.

**Three conditions:** readable values; a specified shared additive offset ambiguity; independent local ambiguities with the same marginal ranges as a negative control. The construction must explicitly define what numerical information is omitted and what the image likelihood supports. Do not merely blur an image and declare a posterior. If probabilities are used, declare the synthetic generative model and prior; otherwise evaluate feasible bounds without calling them calibrated distributions.

**One concrete oracle case:** valid pairs (A,B) are (10,15) and (20,25). Under an explicitly stipulated equal-probability construction, intact A−B is always −5. Independent recombination gives −15, −5, +5 with probabilities 1/4, 1/2, 1/4. Validate this calculation and an independent-ambiguity control before calling any model. A model must infer the ambiguity from a documented rendering rule; telling it the answer set changes the task.

**Methods:** point extraction plus calculation; repeated complete extraction, intact; exactly the same retained readings, full Cartesian recombination; direct answers as a secondary baseline. Use one pinned model and generation configuration. Extraction prompts are query-independent and identical across the intact/recombined conditions. A/B order is randomized and frozen. No prompt selection on test performance.

**Queries:** A−B primary; A>B secondary. Omit ratios, larger summaries, extra model families and prompt sweeps until this experiment yields an interpretable result.

**Outputs:** per-source/pair validity counts; format compliance and null counts separately; normalized point error as a descriptive diagnostic; CRPS for scalar predictive distributions against reference values; paired intact-minus-recombined CRPS, averaged within source then equally across independent sources. If a reference distribution is known, also compare predicted and reference distributions to distinguish a lucky point target from correct uncertainty. Ordering probability/Brier is secondary. Include an oracle and an appropriate constant-probability ordering reference.

**Missing outputs:** both dependence conditions use exactly the same complete finite readings and retain their sample IDs. Report all exclusions and a prespecified minimum sample requirement; if a source fails it, mark the source unscorable and include it in completion counts. State that the dependence score conditions on usable extraction. Do not hide failures or compare valid-only scores across methods as if their scopes matched. Accept unambiguous bare JSON scalars for direct numeric outputs under a frozen parser; report strict-wrapper compliance separately.

**Inference:** source is the unit, not the repeated sample or query. Inspect source-level paired effects. Use an uncertainty interval over independent sources only when source count supports it. No per-map binomial significance panels. No calibrated-coverage claim in this initial experiment; that needs separate calibration/test source groups and a stated coverage target.

**Acceptance gate before test generation:** oracle behaves as expected; displayed targets correspond to native values and color bins; readable controls are actually readable; output parsing and arithmetic pass fixtures including nulls and ties; truth/membership/protocol identities are enforced; renderer, prompts, parser, model revision and evaluation specification are frozen. Visual checks support the gate but do not replace known renderer provenance.

**Interpretation:** if the oracle benefits but model pairing does not, there is evidence of a gap under this controlled protocol. If model pairing helps, quantify which conditions and calculations support it. If the oracle does not benefit on the selected task, the task does not test the intended mechanism. None of these outcomes alone establishes a new method or a broad claim about all VLMs.

**ILAMB follow-up:** validate per-source registration and visible support before reuse. Select transfer examples using image/native-data checks without consulting model errors. Freeze the resulting collection as a new dataset version. Do not retrospectively filter the current figures and present the result as a fresh confirmatory test.
