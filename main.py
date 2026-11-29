#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input),
writes {"label": ..., "onset_time": ...} per case to MAKEFUN_OUTPUT_DIR.

Approach (log-amplitude space, robust medians throughout):
  1. Split off low inactive "floor" readings by the largest log-gap in the
     lower half of the sorted values; the rest are active readings.
  2. Drop isolated sensor glitches (deviate strongly from both neighbours).
  3. Rules A/B: <15 active readings, or active span <14 days -> insufficient.
  4. Scan binned medians for the best two-level split; a clear upward jump
     (with a spike-recovery check and a rise-vs-step check on the post
     segment) is a change, else no_change.
  5. Onset: walk back from the change on the 3-point-median smoothed series
     to the first sustained departure above baseline + noise margin, and
     report the midpoint of the bracketing active readings.
  6. A change evidenced only by a short tail (too few / too short post-onset
     readings) is insufficient_data (rule C / ambiguous zone).
Standard library only; deterministic; O(n log n).
"""
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def mad_sigma(xs, centre):
    if not xs:
        return 0.05
    return max(0.02, 1.4826 * median([abs(x - centre) for x in xs]))


def floor_split(vals):
    """Return a boolean list: True for active readings.

    Inactive periods log low 'floor' readings, far below the active level
    in log space. A few intermediate readings can bridge the gap between
    adjacent sorted values, so compare ventiles (20 quantiles) instead:
    the largest log-ratio between consecutive ventile values in the lower
    half marks the floor/active boundary.
    """
    n = len(vals)
    sv = sorted(vals)
    med = median(vals)
    q = [sv[min(n - 1, (j * n) // 20)] for j in range(21)]
    best = None  # (gap, lo, hi)
    for j in range(20):
        lo, hi = q[j], q[j + 1]
        if lo <= 0 or lo >= 0.5 * med or hi <= lo:
            continue
        gap = math.log(hi / lo)
        if best is None or gap > best[0]:
            best = (gap, lo, hi)
    if best is not None and best[0] >= 0.55:
        low = [v for v in vals if v <= best[1]]
        if len(low) >= 2 and median(low) <= 0.3 * med:
            cut = math.sqrt(best[1] * best[2])
            return [v > cut for v in vals]
    return [True] * n


def flag_glitches(ys):
    """Flag isolated points far (log) from both the preceding and following
    3-point medians. Returns a boolean list (True = keep)."""
    n = len(ys)
    keep = [True] * n
    for i in range(n):
        pre = ys[max(0, i - 3):i]
        post = ys[i + 1:i + 4]
        if len(pre) < 2 or len(post) < 2:
            continue
        if (abs(ys[i] - median(pre)) > 0.8
                and abs(ys[i] - median(post)) > 0.8):
            keep[i] = False
    return keep


def bins_of(ts, ys):
    """Time bins (width ~ span/50, at least 2 days): (t_mid, y_med, count,
    t_first, t_last)."""
    if not ts:
        return []
    span = ts[-1] - ts[0]
    w = max(2.0, span / 50.0)
    out = []
    j = 0
    n = len(ts)
    while j < n:
        start = ts[j]  # anchor each bin at its first reading, so a long
        edge = start + w  # gap cannot desynchronise later bins
        k = j
        while k < n and ts[k] < edge:
            k += 1
        if k == j:
            k = j + 1
        out.append((median(ts[j:k]), median(ys[j:k]), k - j,
                    ts[j], ts[k - 1]))
        j = k
    return out


def best_split(bins):
    """Best two-median split of the binned series by weighted SSE.
    Returns (sse_gain, k, pre_med, post_med) or None."""
    m = len(bins)
    if m < 7:
        return None
    vals = [b[1] for b in bins]
    wts = [float(b[2]) for b in bins]
    tot_w = sum(wts)
    all_med = median(vals)
    null_sse = sum(w * (v - all_med) ** 2 for v, w in zip(vals, wts))
    # prefix sums for fast segment means (used only to centre SSE;
    # medians are recomputed for the chosen split)
    best = None
    for k in range(3, m - 3):
        pre = vals[:k]
        post = vals[k:]
        pm, qm = median(pre), median(post)
        sse = (sum(w * (v - pm) ** 2 for v, w in zip(pre, wts[:k]))
               + sum(w * (v - qm) ** 2 for v, w in zip(post, wts[k:])))
        gain = null_sse - sse
        if best is None or gain > best[0]:
            best = (gain, k, pm, qm)
    return best


def smooth3(ys):
    n = len(ys)
    out = []
    for i in range(n):
        lo = max(0, i - 1)
        hi = min(n, i + 2)
        out.append(median(ys[lo:hi]))
    return out


def find_onset(ts, ys, base, margin, lo=0, hi=None):
    """Earliest index i (>=6 pts, >=10 d before it) where the smoothed series
    stays above base+margin for the next readings. Returns index or None."""
    sm = smooth3(ys)
    thr = base + margin
    n = len(ts)
    for i in range(max(lo, 0), n if hi is None else min(hi, n)):
        if i < 6 or ts[i - 1] - ts[0] < 10.0:
            continue
        if sm[i] <= thr:
            continue
        nxt = sm[i + 1:i + 4]
        if nxt and any(v <= thr for v in nxt):
            continue
        tail = ys[i:i + 5]
        if tail and median(tail) <= thr:
            continue
        return i
    return None


def find_spike(ct, cy, bins, base, margin):
    """Independent spike scan: a brief elevation cannot move the post-split
    median, so look directly for a run of elevated bins followed by a
    return toward baseline. Returns the onset index or None."""
    bvals = [b[1] for b in bins]
    thr = base + 0.20
    m = len(bins)
    j = 0
    while j < m:
        if bvals[j] < thr:
            j += 1
            continue
        k = j
        while k + 1 < m and bvals[k + 1] >= thr:
            k += 1
        peak = max(bvals[j:k + 1])
        if peak - base >= 0.25:
            hi_thr = base + 0.5 * (peak - base)
            t0, t1 = bins[j][3], bins[k][4]
            elev = [(t, y) for t, y in zip(ct, cy)
                    if t0 <= t <= t1 and y >= hi_thr]
            after = [b for b in bins[k + 1:] if b[1] <= hi_thr]
            pre = [(t, y) for t, y in zip(ct, cy) if t < t0]
            post = [(t, y) for t, y in zip(ct, cy) if t >= t0]
            if (len(elev) >= 6 and elev
                    and elev[-1][0] - elev[0][0] >= 2.0
                    and len(after) >= 2
                    and len(pre) >= 6 and pre[-1][0] - pre[0][0] >= 10.0
                    and len(post) >= 7 and post[-1][0] - post[0][0] >= 14.0):
                first = next(i for i, t in enumerate(ct) if t >= t0)
                oi = find_onset(ct, cy, base, margin,
                                max(6, first - 5), first + 3)
                return first if oi is None else oi
        j = k + 1
    return None


def jump_onset(ts, ys, lo_i, hi_i):
    """Boundary between consecutive readings (indices lo_i..hi_i) with the
    largest local jump: median of up to 5 readings after vs before.
    Returns the midpoint time of that bracketing pair, or None."""
    best = None
    for i in range(max(1, lo_i), min(len(ts), hi_i + 1)):
        pre = ys[max(0, i - 5):i]
        post = ys[i:i + 5]
        if len(pre) < 3 or len(post) < 3:
            continue
        jump = median(post) - median(pre)
        # >= : among tied boundaries (e.g. an overshoot's leading edge),
        # the latest is the step's true start.
        if best is None or jump >= best[0]:
            best = (jump, 0.5 * (ts[i - 1] + ts[i]), i)
    return best


def classify(ts, vs):
    ys = [math.log(v) for v in vs]
    active = floor_split(vs)
    at = [t for t, a in zip(ts, active) if a]
    ay = [y for y, a in zip(ys, active) if a]
    # Rule A: fewer than 15 active readings (glitches count).
    if len(at) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitch timestamps count).
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    keep = flag_glitches(ay)
    ct = [t for t, k in zip(at, keep) if k]
    cy = [y for y, k in zip(ay, keep) if k]
    if len(ct) < 10:
        ct, cy = at, ay
    bins = bins_of(ct, cy)
    if len(bins) < 7:
        return "no_change", None
    bvals = [b[1] for b in bins]
    base = sorted(bvals)[max(0, len(bvals) // 4 - 1)]  # ~25th pct
    # Noise from the early bins' medians (binning averages out cycles and
    # density bursts); the onset margin is one such sigma, at least 0.15:
    # smaller margins lock onto operating-level wobbles (dev-1), larger
    # ones miss the start of a gradual rise.
    early_bins = bvals[:max(3, len(bvals) // 3)]
    sigma = mad_sigma(early_bins, median(early_bins))
    margin = max(0.15, 1.0 * sigma)

    split = best_split(bins)
    # A brief spike barely moves the post-split median, so scan for one
    # directly before trusting the step logic.
    sp = find_spike(ct, cy, bins, base, margin)
    if sp is not None:
        onset = 0.5 * (ct[sp - 1] + ct[sp]) if sp > 0 else ct[0]
        return "spike_recovery", onset
    if split is None:
        return "no_change", None
    _gain, k, pre_med, post_med = split
    jump = post_med - pre_med
    # counts / spans around the split (bin k starts the post segment)
    post_n = sum(b[2] for b in bins[k:])
    post_span = bins[-1][4] - bins[k][3]
    pre_n = sum(b[2] for b in bins[:k])
    pre_span = bins[k - 1][4] - bins[0][3]

    def tail_departure():
        """Last 2-5 clean readings clearly elevated, rest flat."""
        for kk in (5, 4, 3, 2):
            if len(cy) <= kk:
                continue
            tail = cy[-kk:]
            rest = cy[:-kk]
            if (median(tail) - median(rest) > max(0.15, 3.0 * sigma)
                    and len(rest) >= 15):
                return kk
        return 0

    if jump < 0.14:
        if tail_departure():
            return "insufficient_data", None
        return "no_change", None

    # Spike check: peak well above baseline, end back near baseline.
    pk_i = k + max(range(len(bvals) - k), key=lambda i: bvals[k + i])
    peak = bvals[pk_i]
    end_med = median(bvals[-3:])
    hi_thr = pre_med + 0.5 * (peak - pre_med)
    elev = [(t, y) for t, y in zip(ct, cy)
            if t >= bins[k][3] and y >= hi_thr]
    is_spike = (peak - pre_med >= 0.25
                and end_med - pre_med <= 0.5 * (peak - pre_med)
                and pk_i < len(bvals) - 2
                and sum(1 for v in bvals[k:] if v >= hi_thr) >= 2
                and len(elev) >= 6
                and elev and elev[-1][0] - elev[0][0] >= 2.0)
    label = "spike_recovery" if is_spike else None

    oi = find_onset(ct, cy, base, margin)
    # Sharpest local jump near the split: the right onset for an abrupt step,
    # and the fallback when the walk-back never fires (small step).
    lo_i = next((i for i, t in enumerate(ct) if t >= bins[max(0, k - 3)][3]),
                0)
    hi_i = next((i for i, t in enumerate(ct) if t > bins[min(len(bins) - 1, k + 3)][4]),
                len(ct) - 1)
    jb = jump_onset(ct, cy, lo_i, hi_i)
    if oi is None:
        if jb is None or jb[0] < 0.10:
            return "insufficient_data", None
        oi = jb[2]
        onset = jb[1]
    else:
        onset = 0.5 * (ct[oi - 1] + ct[oi]) if oi > 0 else ct[0]
    on_pre_n = oi
    on_pre_span = ct[oi - 1] - ct[0] if oi >= 1 else 0.0
    on_post_n = len(ct) - oi
    on_post_span = ct[-1] - ct[oi]
    if (on_pre_n < 6 or on_pre_span < 10.0
            or on_post_n < 7 or on_post_span < 14.0):
        return "insufficient_data", None
    if label == "spike_recovery":
        return label, onset
    # Rise vs step: compare first vs last third of the post-onset bins.
    post_bins = [b for b in bins if b[4] >= ct[oi]]
    if len(post_bins) >= 3:
        third = max(1, len(post_bins) // 3)
        first = median([b[1] for b in post_bins[:third]])
        last = median([b[1] for b in post_bins[-third:]])
        total = post_med - pre_med
        if last - first >= max(0.20, 0.35 * total):
            return "sustained_rise", onset
    # A step is abrupt: trust the sharpest local jump near the split over
    # the walk-back, which can fire late on noise when the step barely
    # exceeds its threshold. Keep the walk-back onset unless the jump is
    # at least half the split's step size and its confirmation counts hold.
    if (jb is not None and jb[0] >= 0.5 * jump
            and jb[2] >= 6 and ct[jb[2] - 1] - ct[0] >= 10.0
            and len(ct) - jb[2] >= 7 and ct[-1] - ct[jb[2]] >= 14.0):
        onset = jb[1]
    return "step_stable", onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
        label, onset = classify(ts, vs)
        out = {"label": label,
               "onset_time": (round(onset, 4) if onset is not None else None)}
        path = os.path.join(out_dir, name[:-3] + ".out")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
        os.chmod(path, 0o644)


if __name__ == "__main__":
    main()
