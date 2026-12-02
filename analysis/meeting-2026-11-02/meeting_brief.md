# Meeting brief — November 2, 2026

**Updated audit:** Read `experiment_review.md` first. A subsequent raw/input audit found 358/600 nearly gray target centers, a visually confirmed off-globe target, differing globe frames, and widespread bare-number direct answers rejected by the strict parser. The scores below are development diagnostics and cannot yet support a model-capability or dependence claim. `next_protocol.md` defines a simpler proposed experiment.

## Assessment

There is a working data and inference pipeline, but the experiment has drifted from the research question. Current results compare explicit A/B extraction plus calculation against direct relationship answers. They do not establish calibrated uncertainty or useful dependence under documented visual ambiguity. Poor map accuracy alone does not establish the proposed research gap.

## Verified local status

- Frozen dataset: 30 maps, 300 A/B pairs, 21 source groups. References include native values and approximate projected pixel locations.
- Qwen2.5-VL-7B-Instruct, pinned revision cc594898137f460bfe9f0759e9844b3ce807cfb5, clean-plus-marked presentation.
- Full single-repeat run: `runs3/random-40147869`, 30 prediction files, 600 method/pair rows. Its prediction files exactly duplicate the copy in runs2; these are not independent runs.
- Repeated run: `runs3/random-40182581`, 10 locally available maps, 100 pairs, 10 repeats, 2,000 method/pair/trial rows. Do not assume the other 20 maps were never run remotely.
- No controlled shared-ambiguity benchmark, held-out uncertainty calibration, or demonstrated new method found in the inspected current workflow.

## Preliminary ordering results

Invalid attempted answers count as incorrect in this table. Percentages are descriptive, not independent-trial statistical evidence.

| Local run | Extract A/B then calculate | Direct answer | Always false |
| --- | ---: | ---: | ---: |
| 300 pairs, one repeat | 134/300 = 44.7% | 146/300 = 48.7% | 155/300 = 51.7% |
| 100 pairs, ten repeats, all outputs | 466/1,000 = 46.6% | 486/1,000 = 48.6% | 530/1,000 = 53.0% |

Extraction produced valid ordering answers on 230/300 and 815/1,000 attempts respectively; direct ordering answers were valid on all attempts. The repeated outputs do not increase the count of independent source examples. Always-false is a descriptive class-frequency reference, not a proposed deployable method or prespecified null.

## New CPU diagnostic: does keeping A/B paired help?

For each of the 100 repeated-run pairs, retain only complete finite A/B readings. Compare ordering probability computed from intact readings against all Cartesian combinations of those same A values and B values. Both conditions therefore have exactly the same empirical marginals and valid subset. This tests useful dependence in the saved outputs without extra generation.

- 815/1,000 readings retained, across 10 maps and 8 source groups.
- Pairing changes the predicted ordering probability on 75/100 examples.
- Mean Brier score, intact: **0.3025**.
- Mean Brier score, independently recombined: **0.2914**.
- Intact minus independent: **+0.0112**, where lower is better.

The observed pairing is not beneficial on average for ordering in this subset. This is a small descriptive result, not proof that dependencies never help. Both scores condition on successful extraction; do not compare them directly with an unconditional failure-penalized score. No confidence interval or calibration claim is made. A fair-coin probability of 0.5 has Brier score 0.25 for every binary target. These model-derived probabilities are worse than that reference here.

Reproduce from the project root:

```bash
python3 analysis/meeting-2026-11-02/dependence_check.py
```

Outputs: `dependence_ordering.csv` and `dependence_summary.json`, including input prediction hashes. The script checks truth membership, reference checksums, CSV/reference agreement, run manifest identities, completed run status, and repeat membership. It does not validate geographic registration, reparse every raw generation, or repair the production evaluator.

## What to say

“I have built the ILAMB data and inference pipeline and completed an initial 300-pair comparison. Explicit value extraction does not currently improve ordering over direct answers. I also checked the available repeated readings: preserving their pairing does not improve ordering Brier score on this subset. The remaining question is whether this reflects poor visual extraction, incorrect registration, or a lack of useful dependence. I want to resolve that with a small validated control before expanding the experiment.”

## Priorities before the meeting

1. Inspect 3–5 marked map/legend examples alongside native values. Verify marker location, projected registration, units, legend bounds, missing cells, and whether the displayed colors can support the reference ordering. Log examples where this cannot be established. This is the highest-priority measurement check.
2. Select one readable success, one clear failure, and one invalid extraction from saved responses. Show the image, native A/B values, extracted values, and direct answer. Use the examples to identify a concrete failure mechanism; do not choose examples as estimates of overall performance.
3. Present the two tables/diagnostic above and explicitly state the scope. Keep the original research question about relationships under numerical ambiguity.
4. Ask the mentor to agree on the next decision experiment: a tiny controlled shared-offset/shared-scale case plus clear and independent-ambiguity controls. First validate the oracle joint versus independent calculations. Then test the same model with repeated complete readings and direct answers.

Do not spend the remaining preparation time launching a larger model sweep or tuning prompts against these scores. More samples will not resolve an uncertain measurement setup.

## Next work after the meeting

Resolve the result-integrity findings in `audit/2026-10-31-review.md`: ground-truth binding and complete membership, mandatory run provenance, protocol/code fingerprints, and trial constraints. Add registration acceptance checks and matched-valid numerical comparisons. Establish development/calibration/test source groups before formal coverage claims. Use the controlled results to decide whether a new method is warranted; preserving joint uncertainty alone is not a novelty claim.

Suggested mentor decision: should the next week prioritize validating the dependence hypothesis on controlled figures, with ILAMB as a transfer setting? If oracle dependence helps but model pairing does not, that provides a sharper method target. If the oracle comparison shows no benefit on the selected tasks, redesign the tasks before additional inference.
