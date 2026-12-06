#!/usr/bin/env python3
"""Slow Bloom Radar — Undervisited Radar entry (AUG3-stab final fit).

Scores every eligible game as a 3-way percentile blend:
    0.4 * pct(hazard P_cross) + 0.5 * pct(logistic z) + 0.1 * pct(v23)
The logistic leg uses only the 15 stability-selected features locked by
the team gatekeeper (lam 0.01, pi >= 0.8, B=50, seed 20261206; refit GD
6000 iters on the 9 breakout snapshots, dead weeks excluded):
kept = pf1, pfa3, proj_g, log_last1, log_mean3, favshare, session,
fade, hz_s_nz, log_m3, d3, last1_prev, cr_max_l3, exc_cum, exc_l3.
Dead-week gate: platform g3 < 1.08 and g77 < 0.07 -> empty list.
List length by platform g3: quiet (<1.28) 2 / normal (<1.48) 5 / viral 10.
Output is always JSON {"ranked": [...]} (empty list included).
Stdlib only; deterministic; no network.
"""
import json
import math
import os

# --- locked final-fit parameters (kept 15, full float64) -------------------
KEPT_W = [0.2023526639784907, 0.2521508082670695, 0.7033516129943707,
          0.2896040493091988, 0.1223576198368757, 0.5963351871141342,
          0.27829354059874034, 0.6970665597430599, 0.9482853695594916,
          0.1223576198368757, -0.48809103028636125, 0.5752281664661613,
          0.5984484575324741, -1.2027147706085843, -1.190383864407303]
KEPT_B = -4.263518408547252
KEPT_MU = [-3.350027631997867, -3.3349263976445873, -1.9282426178086092,
           4.728957184117463, 4.704185912890798, 0.5212584891830373,
           1.3809739130434784, 0.6583698169099773, 0.027106233076985124,
           4.704185912890798, 1.0610101165411296, 1.1896149782315795,
           5.822652881184215, 2.797831780755742, 1.1244118132578418]
KEPT_SD = [1.6650466381239701, 1.6490304089357737, 2.0682013891929003,
           1.5911477060182344, 1.5584126808543455, 0.2967688616340336,
           0.7650484360250651, 0.21494030233910372, 0.09943173252144052,
           1.5584126808543455, 0.4744812362873997, 0.8471655062236562,
           1.5934456569854738, 7.552849273751575, 5.304098697808146]
# Kept feature names, in the same order as the weight vectors above.
KEPT_NAMES = ["pf1", "pfa3", "proj_g", "log_last1", "log_mean3", "favshare",
              "session", "fade", "hz_s_nz", "log_m3", "d3", "last1_prev",
              "cr_max_l3", "exc_cum", "exc_l3"]

# Hazard leg constants (fixed by the H85 design).
HZ_RHO, HZ_S0, HZ_TAU, HZ_H = 0.99, 0.25, 0.10, 8
GATE_G3, GATE_G77 = 1.08, 0.07
LEN_QUIET, LEN_NORMAL, LEN_VIRAL = 2, 5, 10
G3_QUIET, G3_NORMAL = 1.28, 1.48
BLEND_HZ, BLEND_LOGI, BLEND_V23 = 0.4, 0.5, 0.1


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _linfit_slope(ys):
    """Slope + residual sd + slope se of log-values against time 0..m-1."""
    m = len(ys)
    if m < 3:
        return 0.0, 0.5, 1.0
    xm = (m - 1) / 2.0
    ym = sum(ys) / m
    sxx = sum((i - xm) ** 2 for i in range(m))
    sxy = sum((i - xm) * (v - ym) for i, v in enumerate(ys))
    slope = sxy / sxx if sxx > 0 else 0.0
    resid = [v - (ym + slope * (i - xm)) for i, v in enumerate(ys)]
    s_res = math.sqrt(sum(r * r for r in resid) / max(1, m - 2))
    se = s_res / math.sqrt(sxx) if sxx > 0 else 1.0
    return slope, s_res, se


def _base_features(g):
    """The 21 first-half features (projection / level / shape)."""
    dv = g["daily_visits"]
    n = len(dv)
    visits = g["visits"]
    gap = 100000 - visits
    f3 = sum(dv[:3])
    l3 = sum(dv[-3:])
    f7 = sum(dv[:7])
    l7 = sum(dv[-7:])
    mean3 = l3 / 3.0
    mean7 = l7 / 7.0
    last1 = dv[-1]
    nz3 = sum(1 for x in dv[-3:] if x > 0)
    nz7 = sum(1 for x in dv[-7:] if x > 0)
    act3 = l3 / nz3 if nz3 else 0.0
    act7 = l7 / nz7 if nz7 else 0.0
    days = g.get("days_since_release") or 0
    life = visits / days if days > 0 else 0.0

    def proj_frac(rate):
        return math.log(max(rate * 30.0, 1e-9) / gap) if gap > 0 else 0.0

    if f3 > 0 and l3 > 0:
        r = (mean3 / (f3 / 3.0)) ** (1.0 / 11.0)
    else:
        r = 1.0
    r = _clip(r, 0.90, 1.30)
    if r == 1.0:
        proj30 = mean3 * 30.0
    else:
        proj30 = mean3 * r * (r ** 30 - 1.0) / (r - 1.0)
    proj_g = math.log(max(visits + proj30, 1.0) / 100000.0)

    logslope, _, _ = _linfit_slope([math.log1p(x) for x in dv[-7:]])
    if n >= 7:
        prev4 = sum(dv[-7:-3]) / 4.0
    elif n > 3:
        prev4 = sum(dv[:-3]) / max(1, n - 3)
    else:
        prev4 = 0.0
    if prev4 > 0:
        accel = mean3 / prev4
    else:
        accel = 2.0 if mean3 > 0 else 0.0
    peak = max(dv) if dv else 0
    med = _median(dv)
    favshare = (g["favorites"] / visits) if visits > 0 else 0.0
    total = sum(dv)
    return {
        "pf1": proj_frac(last1),
        "pf3": proj_frac(mean3),
        "pf7": proj_frac(mean7),
        "pfa3": proj_frac(act3),
        "pfa7": proj_frac(act7),
        "pflife": proj_frac(life),
        "proj_g": proj_g,
        "log_last1": math.log1p(last1),
        "log_mean3": math.log1p(mean3),
        "last1_ratio": _clip(last1 / (total / n), 0, 5) if total > 0 else 0.0,
        "lg3": math.log(_clip(l3 / f3, 0.05, 20.0)) if f3 > 0 else 0.0,
        "lg7": math.log(_clip(l7 / f7, 0.05, 20.0)) if f7 > 0 else 0.0,
        "logslope": _clip(logslope, -0.6, 0.6),
        "accel": _clip(math.log(max(accel, 1e-9)), -2, 2),
        "favshare": favshare * 10,
        "session": (g.get("avg_session_min") or 0.0) / 10.0,
        "log_days": math.log1p(days),
        "young": 1.0 if 1 <= days <= 4 else 0.0,
        "new_track": 1.0 if f3 == 0 else 0.0,
        "fade": (mean3 / peak) if peak > 0 else 0.0,
        "peak_ratio": _clip(math.log(max(peak / med, 1e-9)), -3, 3) if med > 0 else 0.0,
    }


def _rich_features(games, g3):
    """Second-half features (hazard internals, streaks, creator, ...).

    Returns {game_id: {name: value}} for eligible games only, with the
    full 43-feature set in the canonical order.
    """
    g_plat = math.log(max(g3, 1e-9)) / 11.0 if g3 > 0 else 0.0
    by_creator = {}
    for g in games:
        by_creator.setdefault(g.get("creator"), []).append(g)
    out = {}
    for g in games:
        if g["visits"] >= 25000:
            continue
        dv = g["daily_visits"]
        n = len(dv)
        base = _base_features(g)
        slope, s_res, se = _linfit_slope([math.log1p(x) for x in dv[-7:]])
        m3 = sum(dv[-3:]) / min(3, n) if n else 0.0
        nz_idx = [i for i, x in enumerate(dv) if x > 0]
        n_nz = len(nz_idx)
        first_nz = nz_idx[0] if nz_idx else n
        if n_nz >= 2:
            yy = [math.log1p(dv[i]) for i in nz_idx]
            mm = len(yy)
            xm = (mm - 1) / 2.0
            ym = sum(yy) / mm
            sxx = sum((i - xm) ** 2 for i in range(mm))
            s_nz = (sum((i - xm) * (v - ym) for i, v in enumerate(yy)) / sxx
                    if sxx > 0 else 0.0)
        else:
            s_nz = 0.0
        last1 = dv[-1] if n else 0
        prev1 = dv[-2] if n >= 2 else 0
        if n >= 2 and dv[-2] > 0:
            d2 = dv[-1] / dv[-2]
        else:
            d2 = 2.0 if last1 > 0 else 0.0
        if n >= 3 and dv[-3] > 0:
            d3 = dv[-2] / dv[-3]
        else:
            d3 = 2.0 if n >= 3 and dv[-2] > 0 else 0.0
        peak = max(dv) if dv else 0
        pidx = dv.index(peak) if peak > 0 else -1
        streak = 0
        for x in reversed(dv):
            if x > 0:
                streak += 1
            else:
                break
        days = g.get("days_since_release") or 0
        gap = 100000 - g["visits"]
        sibs = by_creator.get(g.get("creator"), [])
        cr_n = len(sibs)
        cr_l3 = sum(sum(x["daily_visits"][-3:]) for x in sibs)
        cr_f3 = sum(sum(x["daily_visits"][:3]) for x in sibs)
        cr_g3 = (cr_l3 / cr_f3) if cr_f3 > 0 else 0.0
        f = dict(base)
        f.update({
            "hz_s": slope,
            "hz_s_res": s_res,
            "hz_se": se,
            "hz_s_nz": s_nz,
            "m3": m3,
            "log_m3": math.log1p(m3),
            "n_nz": float(n_nz),
            "first_nz": float(first_nz),
            "age_vs_nz": float(days - n_nz),
            "d2": _clip(d2, 0, 4),
            "d3": _clip(d3, 0, 4),
            "last1_prev": _clip(last1 / max(prev1, 1), 0, 5),
            "peak_pos": float(pidx) / max(n - 1, 1),
            "peak_age": float(n - 1 - pidx),
            "streak": float(streak),
            "log_gap": math.log(max(gap, 1)),
            "visits_frac": g["visits"] / 100000.0,
            "cr_n": float(cr_n),
            "cr_g3": _clip(math.log(max(cr_g3, 0.05)), -3, 3) if cr_f3 > 0 else 0.0,
            "cr_max_l3": (math.log1p(max(sum(x["daily_visits"][-3:]) for x in sibs))
                          if sibs else 0.0),
            "s_x_days": slope * math.log1p(days),
            "s_x_new": slope * base["new_track"],
        })
        out[g["id"]] = f
    return out


def _hazard_pcross(dv, visits, g_plat):
    """Probability the game crosses 100k visits in 30 days (fixed hazard)."""
    n = len(dv)
    m3 = sum(dv[-3:]) / min(3, n) if n else 0.0
    if m3 <= 0:
        return 0.0
    slope, s_res, se = _linfit_slope([math.log1p(x) for x in dv[-7:]])
    w = 1.0 / (se ** 2 + 1e-12)
    wp = 1.0 / (HZ_TAU ** 2)
    s_star = (slope * w + g_plat * wp) / (w + wp)
    s_star = max(-0.6, min(0.6, s_star))
    total = 0.0
    acc = 0.0
    for t in range(1, 31):
        acc += HZ_RHO ** (t - 1)
        total += m3 * math.exp(s_star * acc)
    sd = math.sqrt(max(s_res, 0.05) ** 2 * HZ_H + HZ_S0 ** 2)
    gap = 100000 - visits
    return _phi((math.log(total) - math.log(max(gap, 1.0))) / sd)


def _excess_features(games):
    """Excess growth vs the established-games drift (guarded for short
    daily series, e.g. the 7-day example). Returns {id: (cum, l3, z)}."""
    est = [g for g in games if g["visits"] >= 25000]
    drift = []
    drift_sd = []
    for t in range(1, 14):
        ratios = [g["daily_visits"][t] / g["daily_visits"][t - 1]
                  for g in est
                  if len(g["daily_visits"]) > t and g["daily_visits"][t - 1] > 0]
        if ratios:
            drift.append(_median(ratios))
            if len(ratios) > 1:
                mean_r = sum(ratios) / len(ratios)
                var = sum((r - mean_r) ** 2 for r in ratios) / len(ratios)
                drift_sd.append(math.sqrt(var))
            else:
                drift_sd.append(0.5)
        else:
            drift.append(1.0)
            drift_sd.append(0.5)
    sd_l3 = sum(drift_sd[10:13]) / 3.0 if len(drift_sd) >= 13 else 0.5
    out = {}
    for g in games:
        dv = g["daily_visits"]
        e_all = []
        e_l3 = []
        for t in range(1, min(13, len(dv) - 1) + 1):
            if dv[t - 1] <= 0:
                continue
            e = dv[t] / dv[t - 1] - drift[t - 1]
            e_all.append(e)
            if t >= 11:
                e_l3.append(e)
        exc_cum = sum(e_all)
        if len(dv) <= 11:
            exc_l3 = 0.0
            exc_z = 0.0
        else:
            exc_l3 = sum(e_l3)
            n3 = len(e_l3)
            exc_z = exc_l3 / max(sd_l3 * math.sqrt(max(n3, 1)), 1e-9)
        out[g["id"]] = (exc_cum, exc_l3, exc_z)
    return out


def _is_faded_spike(daily, last3):
    if len(daily) < 4:
        return False
    peak = max(daily)
    if peak <= 0:
        return False
    idx = daily.index(peak)
    others = daily[:idx] + daily[idx + 1:]
    return peak > 3.0 * max(_median(others), 1.0) and last3 < 0.5 * peak


def _peak_isolation(daily):
    if len(daily) < 2:
        return 1.0
    peak = max(daily)
    if peak <= 0:
        return 1.0
    idx = daily.index(peak)
    neigh = []
    if idx > 0:
        neigh.append(daily[idx - 1])
    if idx + 1 < len(daily):
        neigh.append(daily[idx + 1])
    if not neigh:
        return 1.0
    return peak / max(_median(neigh), 1.0)


def _v23_scores(games):
    """Two-track percentile-merge scores (v23 config B). Higher is better."""
    pool = []
    for g in games:
        visits = g.get("visits", 0)
        if visits >= 25000:
            continue
        daily = g.get("daily_visits") or []
        f3 = sum(daily[:3])
        l3 = sum(daily[-3:])
        f7 = sum(daily[:7])
        l7 = sum(daily[-7:])
        if _is_faded_spike(daily, l3):
            continue
        room = 100000 - visits
        need = ((l3 / 3.0) * 30.0) / room if (l3 > 0 and room > 0) else 0.0
        try:
            days = max(1, int(g.get("days_since_release") or 1))
        except (TypeError, ValueError):
            days = 1
        pool.append({
            "id": str(g.get("id")),
            "first3": f3,
            "growth": (l7 / f7) if f7 > 0 else 0.0,
            "favshare": (g.get("favorites", 0) / visits) if visits > 0 else 0.0,
            "session": float(g.get("avg_session_min", 0.0)),
            "need": need,
            "youth": -days,
            "last3": l3,
            "isolated": _peak_isolation(daily) > 2.0,
        })
    new_w = {"need": 2.0, "last3": 1.0, "favshare": 2.0, "session": 2.0}
    mat_w = {"growth": 2.0, "need": 2.0, "favshare": 1.0,
             "session": 1.0, "youth": 1.0}
    pct = {}
    for is_new, weights in ((True, new_w), (False, mat_w)):
        members = [p for p in pool if (p["first3"] == 0) == is_new]
        if not members:
            continue
        rank_sum = {p["id"]: 0.0 for p in members}
        for col, wgt in weights.items():
            order = sorted(members, key=lambda p: (-p[col], p["id"]))
            for pos, p in enumerate(order):
                rank_sum[p["id"]] += wgt * pos
        order = sorted(members, key=lambda p: (rank_sum[p["id"]], p["id"]))
        denom = max(len(members) - 1, 1)
        for i, p in enumerate(order):
            pct[p["id"]] = i / denom
    for p in pool:
        if p["isolated"]:
            pct[p["id"]] = min(1.0, pct[p["id"]] + 0.25)
    return {p["id"]: 1.0 - pct[p["id"]] for p in pool}


def _pct(values):
    n = len(values)
    if n <= 1:
        return [0.5] * n
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    for pos, i in enumerate(order):
        ranks[i] = pos / (n - 1)
    return ranks


def solve(games):
    f3 = sum(sum(g.get("daily_visits", [])[:3]) for g in games)
    l3 = sum(sum(g.get("daily_visits", [])[-3:]) for g in games)
    f7 = sum(sum(g.get("daily_visits", [])[:7]) for g in games)
    l7 = sum(sum(g.get("daily_visits", [])[-7:]) for g in games)
    g3 = (l3 / 3.0) / max(f3 / 3.0, 1.0)
    g77 = ((l7 - f7) / f7) if f7 > 0 else (1.0 if l7 > 0 else 0.0)
    if g3 < GATE_G3 and g77 < GATE_G77:
        return []
    g_plat = math.log(max(g3, 1e-9)) / 11.0 if g3 > 0 else 0.0
    elig = [g for g in games if g.get("visits", 0) < 25000]
    if not elig:
        return []
    feats = _rich_features(games, g3)
    exc = _excess_features(games)
    hz = {g["id"]: _hazard_pcross(g["daily_visits"], g["visits"], g_plat)
          for g in elig}
    vs = _v23_scores(games)
    zs = []
    for g in elig:
        f = feats[g["id"]]
        vals = [f[name] for name in KEPT_NAMES[:13]]
        vals.append(exc[g["id"]][0])  # exc_cum
        vals.append(exc[g["id"]][1])  # exc_l3
        z = KEPT_B
        for j in range(15):
            z += KEPT_W[j] * (vals[j] - KEPT_MU[j]) / KEPT_SD[j]
        zs.append(z)
    ids = [g["id"] for g in elig]
    ph = _pct([hz[i] for i in ids])
    pl = _pct(zs)
    pv = _pct([vs.get(i, -1.0) for i in ids])
    scored = [(ids[i], BLEND_HZ * ph[i] + BLEND_LOGI * pl[i] + BLEND_V23 * pv[i])
              for i in range(len(ids))]
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    if g3 < G3_QUIET:
        k = LEN_QUIET
    elif g3 < G3_NORMAL:
        k = LEN_NORMAL
    else:
        k = LEN_VIRAL
    return [gid for gid, _s in scored[:k]]


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outdir, exist_ok=True)
    for name in sorted(os.listdir(indir)):
        if not name.endswith(".in"):
            continue
        out_path = os.path.join(outdir, name[:-3] + ".out")
        try:
            with open(os.path.join(indir, name), encoding="utf-8") as fh:
                data = json.load(fh)
            picks = solve(data["games"])
        except Exception:
            picks = []
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": picks}, fh)


if __name__ == "__main__":
    main()
