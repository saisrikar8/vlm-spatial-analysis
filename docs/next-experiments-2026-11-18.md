# Ordered next experiments — November 18, 2026

Status: proposed protocol; no new HPC run launched.

## 1. Continuous numerical prediction with MAE

Replace six numbered choices with a continuous colorbar with numerical ticks. Ask for the numerical value at the marked point. Ground truth must come from the array used to render that exact map, with its coordinates, projection, mask, color normalization and colorbar limits recorded. Existing screenshots without a verified array-to-pixel mapping cannot supply this ground truth.

Do not compute MAE on option numbers 1–6: their ordering is arbitrary. The existing numerical-reading pilot also is not this experiment: it used six discrete values, not a continuous field.

Primary outcome: mean absolute error, mean(abs(predicted value − reference value)), in native units within each variable. For comparisons across variables, also report normalized MAE using the fixed displayed colorbar range, then average within each independent source map before averaging across maps. Keep out-of-range predictions in scoring. Report invalid/missing responses separately and report the valid-response denominator; never silently drop them or assign zero error. Define any capped failure-inclusive metric separately before running.

Use one fixed base-model checkpoint and one numerical prompt. Repeat the existing scale (1×/3×/4×/5×), context (65/129/257 pixels/full map) and processor-resolution interventions on paired points. Keep legend, numerical range, point and source rendering unchanged within each comparison. Centered scale and native-position context remain separate comparisons. Pilot rendering/scoring on development maps before freezing the evaluation protocol.

## 2. Larger paired evaluation

Proposed starting target: 30 independent source maps × 20 valid land points = 600 points, each evaluated in every condition. This is a planning target, not a power calculation. Seek independent source datasets rather than many correlated panels from one dataset. Record source dependencies and distinct map/source counts.

Freeze maps, points, prompt, conditions and exclusions before inference. Retain a separate development set for debugging. Show paired differences and uncertainty computed over independent source groups. More points alone do not resolve systematic dataset differences or establish a mechanism. Do not tune zoom based on evaluation outputs.

## 3. Finer-grid location and value diagnosis

Render verified georeferenced arrays with a land mask; sample finite land cells, with markers and evaluation neighborhoods away from coastlines and grid boundaries. Clip the displayed grid to map support and clearly mask ocean. Audit the projection and coordinate-to-pixel transform before model inference.

Use the same points at 6×4, 12×8 and 24×16 grid sizes. First ask only for the marked point's grid cell. Score exact-cell accuracy and distance from the predicted cell center to the true point, normalized by map dimensions. This measures localization precision at cell resolution, not exact coordinate recovery.

Separately ask for the numerical value. Report value MAE and relate it to localization success. A wrong location with a plausible value near that location is suggestive, not proof, of a location error: repeated field values can make such attribution ambiguous. Keep marker localization distinct from a possible later coordinate-to-location task.

## 4. Literature review

After the protocol above is fixed, review primary papers on spatial grounding, scientific chart/map reading, resolution/token budgets and global/local visual processing in potential conference proceedings. Record task, data, intervention, evaluation, findings and relevance in a comparison table. Verify current venue scopes and dates before suggesting a submission target. Do not claim architectural novelty from these diagnostics alone.
