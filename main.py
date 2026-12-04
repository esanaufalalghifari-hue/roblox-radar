"""Undervisited Radar: rank eligible Roblox games likeliest to pass 100k visits
in the next 30 days. Reads /input/<id>.in, writes /output/<id>.out.

Method (fitted on the 12 public practice snapshots):
- platform drift (total daily visits, last day vs first) tells the week kind:
  no-breakout weeks drift ~0 or down, quiet ~+20%, normal ~+40-60%,
  viral ~+80-140%. Drift below 8% -> answer [] (an empty list scores 1
  when nothing broke out and any pick scores 0).
- each game is scored by extrapolating its recent daily trend: log-linear
  slope over the last 7 days (halved, since growth decays), level = mean of
  the last 3 days, projected 30-day visits vs the visits still needed to
  reach 100k. Favourites share and session length add staying-power
  bonuses. Spike days (one huge day that fades) are detected and removed
  from the level/slope, old games (released >=60 days ago) never broke out
  in practice, and games whose last day fell far below their recent peak
  (fading after a spike/launch) are dropped.
- pick count adapts to the week kind: few breakouts on quiet weeks, so a
  long list only dilutes the score; viral weeks have 11-18 breakouts, so
  fill all 10 slots. Very young games (<=2 nonzero days) are lottery
  tickets: they only fill leftover slots on normal/viral weeks.
Stdlib only, deterministic (ties broken by game id).
"""
import json
import math
import os
import statistics
import sys

# Tuned constants (v2: grid-searched on the 12 practice snapshots; the
# neighbouring settings all score within ~0.02, so this is a plateau, not
# a knife-edge fit. See work/eval3.py, work/grid.py, work/grid2.py.)
DSR_MAX = 60          # games released >=60 days ago never broke out (0/735)
DECAY_MIN = 0.75      # drop if last day < 75% of the max of the previous 6 days
SPIKE_LAST = 4.0      # drop last day if >4x median of the previous week
SPIKE_MED = 3.0       # a day >3x the recent median is a spike day, not trend
LCAP = 2.0            # level capped at 2x the median of the last 7 days
SMAX = 0.26           # clip log-slope above this (growth decays)
SMIN = -0.05
SHALVE = 0.5          # effective slope = fitted slope * 0.5 (decay)
YOUNG_BASE = 0.0      # young games' slopes are shrunk to zero: their few
                      # points overstate growth; they rank on level + bonuses
FAV_W = 0.4           # favourites-share bonus weight
SESS_W = 0.25         # session-length bonus weight
SLOPE_PEN = 0.3       # penalty when recent slope < 0.03
THRESH = -0.6         # minimum main score to be picked
DRIFT_EMPTY = 0.08    # platform drift below this -> answer []
K_QUIET = 2           # picks when drift < 0.30 (quiet weeks have only 2-4
                      # breakouts; a longer list only dilutes the score)
K_NORM = 7            # picks when drift < 0.70
K_VIRAL = 10          # picks otherwise
LOT_THRESH = -0.5     # minimum lottery score to fill a leftover slot


def lslope(pts):
    if len(pts) < 2:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts) or 1.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def bonuses(g):
    v = g.get("visits", 1) or 1
    fav = g.get("favorites", 0) / v
    sess = g.get("avg_session_min", 13.0) or 13.0
    b = FAV_W * max(-1.0, min(1.0, math.log(max(0.005, fav) / 0.05)))
    b += SESS_W * max(-1.0, min(1.0, (sess - 13.0) / 8.0))
    return b


def score_main(g):
    d = list(g.get("daily_visits") or [])
    if not d:
        return None
    if g.get("days_since_release", 99) >= DSR_MAX:
        return None
    nz = sum(1 for x in d if x > 0)
    if nz < 3:
        return None
    # Last-day spike: final day far above the previous week -> drop it.
    if nz >= 5:
        prev = sorted(x for x in d[-8:-1] if x > 0)
        if len(prev) >= 3:
            med = prev[len(prev) // 2]
            if med > 0 and d[-1] > SPIKE_LAST * med:
                d = d[:-1]
                nz = sum(1 for x in d if x > 0)
                if nz < 3:
                    return None
    # Fading: last day far below the recent peak.
    if len(d) >= 2:
        prev_max = max(d[-7:-1]) if len(d) >= 2 else 0
        if prev_max > 0 and d[-1] < DECAY_MIN * prev_max:
            return None
    nz7 = [x for x in d[-7:] if x > 0]
    med7 = statistics.median(nz7) if nz7 else 0
    pts = [(i, math.log(x)) for i, x in enumerate(d[-7:])
           if x > 0 and not (med7 > 0 and x > SPIKE_MED * med7)]
    s = lslope(pts)
    if s is None:
        s = 0.0
    if len(pts) < 7:
        s *= YOUNG_BASE + (1.0 - YOUNG_BASE) * len(pts) / 7.0
    s = max(SMIN, min(SMAX, s))
    level = sum(d[-3:]) / 3.0
    if med7 > 0:
        level = min(level, LCAP * med7)
    if level <= 0:
        return None
    need = max(1, 100000 - g.get("visits", 0))
    proj = 0.0
    se = s * SHALVE
    for t in range(1, 31):
        proj += level * math.exp(se * t)
    sc = math.log(max(0.01, proj / need)) + bonuses(g)
    if s < 0.03:
        sc -= SLOPE_PEN
    return sc


def score_lot(g):
    d = list(g.get("daily_visits") or [])
    nz = sum(1 for x in d if x > 0)
    if nz > 2 or not d:
        return None
    if g.get("days_since_release", 99) >= DSR_MAX:
        return None
    if d[-1] <= 0:
        return None
    return 0.6 * math.log(d[-1] / 500.0) + 1.5 * bonuses(g)


def rank_games(snap):
    games = snap.get("games") or []
    ndays = 0
    for g in games:
        ndays = max(ndays, len(g.get("daily_visits") or []))
    totals = [0] * max(1, ndays)
    for g in games:
        dd = g.get("daily_visits") or []
        for i, x in enumerate(dd):
            totals[i] += x
    drift = totals[-1] / max(1, totals[0]) - 1.0 if totals[0] else 0.0
    if drift < DRIFT_EMPTY:
        return []
    if drift < 0.30:
        k = K_QUIET
    elif drift < 0.70:
        k = K_NORM
    else:
        k = K_VIRAL
    elig = [g for g in games if g.get("visits", 10 ** 9) < 25000]
    main = []
    for g in elig:
        sc = score_main(g)
        if sc is not None and sc >= THRESH:
            main.append((sc, g["id"]))
    main.sort(key=lambda x: (-x[0], x[1]))
    picks = [gid for _, gid in main[:k]]
    if len(picks) < k and k >= 7:
        taken = set(picks)
        lot = []
        for g in elig:
            if g["id"] in taken:
                continue
            sc = score_lot(g)
            if sc is not None and sc >= LOT_THRESH:
                lot.append((sc, g["id"]))
        lot.sort(key=lambda x: (-x[0], x[1]))
        picks += [gid for _, gid in lot[:k - len(picks)]]
    return picks[:10]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_file = None
    out_file = None
    if len(sys.argv) >= 3:
        in_file, out_file = sys.argv[1], sys.argv[2]
    elif len(sys.argv) == 2:
        in_file = sys.argv[1]
    if in_file is None:
        if os.path.isdir(in_dir):
            ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
            if ins:
                in_file = os.path.join(in_dir, ins[0])
        if in_file is None and os.path.isdir("input"):
            ins = sorted(f for f in os.listdir("input") if f.endswith(".in"))
            if ins:
                in_file = os.path.join("input", ins[0])
    if in_file is None:
        return
    with open(in_file, "r", encoding="utf-8") as f:
        snap = json.load(f)
    picks = rank_games(snap)
    if out_file is None:
        stem = os.path.splitext(os.path.basename(in_file))[0]
        os.makedirs(out_dir, exist_ok=True)
        out_file = os.path.join(out_dir, stem + ".out")
    else:
        d = os.path.dirname(out_file)
        if d:
            os.makedirs(d, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
