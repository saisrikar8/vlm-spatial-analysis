# Presentation factors: exploratory protocol

Use unchanged base Qwen2.5-VL at pinned revision, original training prompt and identical six choices. Six cases on 48 reused test full maps and two dev controls (300 calls): full image at low/baseline/high processing; full image with surrounding upper panel masked neutral gray, preserving a 65x65 region at its original location; the same 65x65 region centered at native size versus 5x nearest-neighbor enlargement, both on identical gray backgrounds. Choice-panel pixels and target RGB are checked unchanged.

Primary contrasts: full_baseline vs masked (surrounding context); small_centered vs large_centered (region scale); full_low/full_baseline/full_high (processor sampling). Do not compare unmatched cases as isolating one factor. Masking also changes boundary contrast and removes the legend; scaling enlarges the marker too. These are intervention contrasts, not pure measurements of internal attention/noise. Gray masks are not candidate sampling regions. Region geometry defines the target area; no geographic/land or NetCDF claim.

Record accuracy, validity, actual token counts, processed dimensions, synchronized generation time and peak allocation. OOM/missing/invalid are failures; no parameter fallback or prompt tuning. First-call timing is descriptive, not a speed benchmark. Inputs rotate condition order. Existing 48 points are exploratory reused data, NOT independent confirmation. Freeze any chosen configuration before evaluation on new source groups.

Next after results: generate accuracy-versus-context/scale/resolution and token-cost charts, with exact input/prompt examples. No LoRA training or architecture modification in this run.
