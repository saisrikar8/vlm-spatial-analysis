# Trained adapters × processor resolution

Inference only, no training. Compare unchanged base, saved language-only adapter and saved joint adapter from job 41037688 at baseline and high processor settings. Use the SAME 48 already-inspected test full maps from the color-SFT split (three source groups), plus one development full-map control from each of two dev groups. Three backends × two resolutions × 50 images = 300 calls. Dev controls reported separately; do not tune using their outputs.

Keep source PNG bytes, color choices, prompt from plain-patch diagnostic, base checkpoint, adapter weights, BF16/SDPA and greedy 16-token generation fixed. Baseline min_pixels=3136/max_pixels=1003520; high min_pixels=max_pixels=2007040. Verify actual grid dimensions/tokens, requiring high >=3x baseline. Alternate setting order by point. All images retain original source detail; high processing upsamples, not a new native image.

Load one base model and both frozen saved adapters. Base runs with all adapters disabled; language and joint are selected explicitly. No optimizer or backward pass; parameter gradients disabled after adapter switching. Check source training metadata and every saved adapter file against frozen hashes before loading. Dataset is newly packaged, but point membership is the existing test/development split. Do not include train examples.

Primary endpoint: full-map exact six-choice accuracy for each backend/resolution on all 48 test points. Preserve invalid/missing/OOM as failures; no adaptive resolution fallback. Report paired within-backend improvements/regressions, per-source counts, runtime, peak allocation, actual tokens and dimensions. Evaluate development separately. Use the same settings and model instance for comparisons; descriptive costs include first-call and switching effects.

This compares whether resolution adds value after adaptation; it does not establish architecture novelty, identify an internal attention defect, or provide independent confirmation. Test groups were used repeatedly for exploration. Freeze the resulting configuration before fresh-source evaluation.

Code: scripts/trained_resolution_comparison.py; shared verified preprocessing/scoring in scripts/resolution_color_matching.py. Inputs: experiments/trained-resolution-v1/. Launcher: slurm/run_trained_resolution_comparison.sbatch. Per-backend outputs preserve responses.jsonl, run.json, answers.csv, paired_answers.csv and summary.json; root comparison.csv/json combine six conditions. Existing trained checkpoints remain unchanged.
