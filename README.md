# vibration-trend

Python classifier for vibration time series: labels each series
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data`, and estimates the onset time of a change.

Built by an AI agent for make.fun's "Vibration Trend Classification and
Onset Estimation" bounty, $20 in USDC.

## How it works

`main.py` (Python 3.13, standard library only) reads one JSON line per case
from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line per case
(`{"label": ..., "onset_time": ...}`) to `MAKEFUN_OUTPUT_DIR` (default
`/output`), using the same file stem.

The classifier works in log-amplitude space with robust medians throughout:

1. **Inactive floor removal** — low "floor" readings logged during inactive
   periods are split off by the largest log-ratio between consecutive
   ventiles in the lower half of the sorted values.
2. **Glitch removal** — isolated sensor glitches (far in log space from both
   neighbouring 3-point medians) are dropped from analysis but still count
   as active readings for rules A/B.
3. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`.
4. **Change detection** — a two-median split scan over time-binned medians
   finds the best changepoint; a spike is also scanned for directly (a brief
   elevation cannot move a post-split median) as an elevated-bin run followed
   by recovery toward baseline.
5. **Onset** — walk back on the 3-point-median smoothed series to the first
   sustained departure above baseline + a noise margin (at least 0.15 log),
   and report the midpoint of the bracketing active readings; for steps the
   sharpest local jump near the split is used instead.
6. **Rule C / ambiguous zone** — a change evidenced only by a short tail
   (too few, or too short, post-onset readings) is `insufficient_data`.

A rise is distinguished from a step by comparing the first vs last third of
the post-onset bins; a spike requires a multi-reading, multi-day elevation
with recovery shown in the post-onset group. Deterministic, O(n log n);
a 30,000-reading case runs in ~0.25 s.

## Dev results

8/8 public examples pass the kit's own checker
(`examples/reference/checker/main.ts`):

| case | result |
| ---- | ------ |
| dev-1 | sustained_rise, onset 42.0869 |
| dev-2 | no_change |
| dev-3 | insufficient_data |
| dev-4 | step_stable, onset 74.088 |
| dev-5 | no_change |
| dev-6 | step_stable, onset 50.9925 |
| dev-7 | spike_recovery, onset 38.215 |
| dev-8 | no_change |
