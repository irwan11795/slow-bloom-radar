#!/usr/bin/env python3
"""Slow Bloom Radar — Undervisited Radar entry (AUG3-stab final fit).

Ranks the eligible games (visits < 25000) of one snapshot with a three-way
percentile blend and prints the top-k ids as JSON {"ranked": [...]}:

    score = 0.4 * pct(hazard P_cross) + 0.5 * pct(logistic z)
            + 0.1 * pct(v23 score)

The logistic z uses the 15 stability-selected features (lam 0.01, pi >= 0.8,
B = 50, seed 20261206; refit by gradient descent, 6000 steps, on the 9
breakout snapshots with the dead weeks excluded) out of 46 features: the
43 H85 features plus exc_cum / exc_l3 / exc_z (excess growth over the
established-games drift, guarded for short daily series).

Dead-week gate: platform g3 < 1.08 and g77 < 0.07 -> empty list.
List length by platform g3: quiet (< 1.28) 2 / normal (< 1.48) 5 / viral 10.

Stdlib only; deterministic; every input file gets a JSON answer, including
{"ranked": []} for empty or broken input.
"""

import json
import math
import os
from collections import defaultdict

# --- locked final fit (Yuko 6211 / BUILD-SPEC 6209) ---
# KEPT indexes into the 46-feature vector: pf1, pfa3, proj_g, log_last1,
# log_mean3, favshare, session, fade, hz_s_nz, log_m3, d3, last1_prev,
# cr_max_l3, exc_cum, exc_l3 (exc_z is never kept).
KEPT = [0, 3, 6, 7, 8, 14, 15, 19, 24, 26, 31, 32, 40, 43, 44]
W = [0.2023526639784907, 0.2521508082670695, 0.7033516129943707, 0.2896040493091988, 0.1223576198368757, 0.5963351871141342, 0.27829354059874034, 0.6970665597430599, 0.9482853695594916, 0.1223576198368757, -0.48809103028636125, 0.5752281664661613, 0.5984484575324741, -1.2027147706085843, -1.190383864407303]
B = -4.263518408547252
MU = [-3.350027631997867, -3.3349263976445873, -1.9282426178086092, 4.728957184117463, 4.704185912890798, 0.5212584891830373, 1.3809739130434784, 0.6583698169099773, 0.027106233076985124, 4.704185912890798, 1.0610101165411296, 1.1896149782315795, 5.822652881184215, 2.797831780755742, 1.1244118132578418]
SD = [1.6650466381239701, 1.6490304089357737, 2.0682013891929003, 1.5911477060182344, 1.5584126808543455, 0.2967688616340336, 0.7650484360250651, 0.21494030233910372, 0.09943173252144052, 1.5584126808543455, 0.4744812362873997, 0.8471655062236562, 1.5934456569854738, 7.552849273751575, 5.304098697808146]

GATE_G3 = 1.08
GATE_G77 = 0.07
G3_QUIET = 1.28
G3_NORMAL = 1.48
LEN_QUIET = 2
LEN_NORMAL = 5
LEN_VIRAL = 10
RHO = 0.99
S0 = 0.25
TAU = 0.10
H_EFF = 8


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return xs[n // 2]
    return 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _linfit(values):
    """Least-squares slope, residual sd and slope se of values vs 0..m-1."""
    m = len(values)
    if m < 3:
        return 0.0, 0.5, 1.0
    xm = (m - 1) / 2.0
    ym = sum(values) / m
    sxx = sum((i - xm) ** 2 for i in range(m))
    sxy = sum((i - xm) * (v - ym) for i, v in enumerate(values))
    slope = sxy / sxx if sxx > 0 else 0.0
    resid = [v - (ym + slope * (i - xm)) for i, v in enumerate(values)]
    s_res = math.sqrt(sum(r * r for r in resid) / max(1, m - 2))
    se = s_res / math.sqrt(sxx) if sxx > 0 else 1.0
    return slope, s_res, se


def _drift(games):
    """Per-day median growth ratio + spread over established games.

    Guarded for short series: a game only contributes to day t when its
    daily series is longer than t. Empty ratio list -> drift 1.0, sd 0.5.
    """
    est = [g for g in games if g.get('visits', 0) >= 25000]
    drift = []
    sds = []
    for t in range(1, 14):
        ratios = []
        for g in est:
            dv = g.get('daily_visits') or []
            if len(dv) > t and dv[t - 1] > 0:
                ratios.append(dv[t] / dv[t - 1])
        if ratios:
            drift.append(_median(ratios))
        else:
            drift.append(1.0)
        if len(ratios) > 1:
            mean = sum(ratios) / len(ratios)
            sds.append(math.sqrt(sum((x - mean) ** 2 for x in ratios) / len(ratios)))
        else:
            sds.append(0.5)
    return drift, sds


def _excess(g, drift, sds):
    """Excess growth of one game over the established drift (guarded).

    Only days 1..min(13, len(dv)-1) are used; a day with a zero previous
    value is skipped. When the series is 11 days or shorter, the late
    window is empty by definition, so exc_l3 and exc_z are 0.
    """
    dv = g.get('daily_visits') or []
    n = len(dv)
    total = 0.0
    late = 0.0
    n_late = 0
    for t in range(1, min(13, n - 1) + 1):
        if dv[t - 1] <= 0:
            continue
        e = dv[t] / dv[t - 1] - drift[t - 1]
        total += e
        if t >= 11:
            late += e
            n_late += 1
    if n <= 11:
        late = 0.0
        n_late = 0
    sd_late = sum(sds[10:13]) / 3.0 if len(sds) >= 13 else 0.5
    if n <= 11:
        z = 0.0
    else:
        z = late / max(sd_late * math.sqrt(max(n_late, 1)), 1e-9)
    return total, late, z


def _features46(g, creators, drift, sds):
    """All 46 features for one game, in FEATS order plus the 3 exc feats.

    Returns (features, log-slope, residual sd, slope se, mean last-3) so the
    hazard component can reuse the fitted line instead of refitting it.
    """
    dv = g['daily_visits']
    n = len(dv)
    visits = g['visits']
    gap = 100000 - visits
    first3 = sum(dv[:3])
    last3 = sum(dv[-3:])
    first7 = sum(dv[:7])
    last7 = sum(dv[-7:])
    mean3 = last3 / 3.0
    mean7 = last7 / 7.0
    last1 = dv[-1]
    nz3 = sum(1 for x in dv[-3:] if x > 0)
    nz7 = sum(1 for x in dv[-7:] if x > 0)
    act3 = last3 / nz3 if nz3 else 0.0
    act7 = last7 / nz7 if nz7 else 0.0
    days = g.get('days_since_release') or 0
    life = visits / days if days > 0 else 0.0

    def _need30(rate):
        return math.log(max(rate * 30.0, 1e-9) / gap) if gap > 0 else 0.0

    if first3 > 0 and last3 > 0:
        grow = (mean3 / (first3 / 3.0)) ** (1.0 / 11.0)
    else:
        grow = 1.0
    grow = _clip(grow, 0.90, 1.30)
    if grow == 1.0:
        proj30 = mean3 * 30.0
    else:
        proj30 = mean3 * grow * (grow ** 30 - 1.0) / (grow - 1.0)
    proj_g = math.log(max(visits + proj30, 1.0) / 100000.0)

    logs = [math.log1p(x) for x in dv[-7:]]
    slope, s_res, se = _linfit(logs)
    if n >= 7:
        prev4 = sum(dv[-7:-3]) / 4.0
    elif n > 3:
        prev4 = sum(dv[:-3]) / max(1, n - 3)
    else:
        prev4 = 0.0
    if prev4 > 0:
        accel = mean3 / prev4
    elif mean3 > 0:
        accel = 2.0
    else:
        accel = 0.0
    peak = max(dv) if dv else 0
    med = _median(dv)
    fav = g['favorites'] / visits if visits > 0 else 0.0

    f = [0.0] * 46
    f[0] = _need30(last1)
    f[1] = _need30(mean3)
    f[2] = _need30(mean7)
    f[3] = _need30(act3)
    f[4] = _need30(act7)
    f[5] = _need30(life)
    f[6] = proj_g
    f[7] = math.log1p(last1)
    f[8] = math.log1p(mean3)
    f[9] = _clip(last1 / (sum(dv) / n), 0, 5) if sum(dv) > 0 else 0.0
    f[10] = math.log(_clip(last3 / first3, 0.05, 20.0)) if first3 > 0 else 0.0
    f[11] = math.log(_clip(last7 / first7, 0.05, 20.0)) if first7 > 0 else 0.0
    f[12] = _clip(slope, -0.6, 0.6)
    f[13] = _clip(math.log(max(accel, 1e-9)), -2, 2)
    f[14] = fav * 10
    f[15] = (g.get('avg_session_min') or 0.0) / 10.0
    f[16] = math.log1p(days)
    f[17] = 1.0 if 1 <= days <= 4 else 0.0
    f[18] = 1.0 if first3 == 0 else 0.0
    f[19] = mean3 / peak if peak > 0 else 0.0
    f[20] = _clip(math.log(max(peak / med, 1e-9)), -3, 3) if med > 0 else 0.0
    f[21] = slope
    f[22] = s_res
    f[23] = se
    nz_idx = [i for i, x in enumerate(dv) if x > 0]
    n_nz = len(nz_idx)
    first_nz = nz_idx[0] if nz_idx else n
    if n_nz >= 2:
        ys = [math.log1p(dv[i]) for i in nz_idx]
        mm = len(ys)
        xm = (mm - 1) / 2.0
        ym = sum(ys) / mm
        sxx = sum((i - xm) ** 2 for i in range(mm))
        s_nz = sum((i - xm) * (v - ym) for i, v in enumerate(ys)) / sxx if sxx > 0 else 0.0
    else:
        s_nz = 0.0
    f[24] = s_nz
    m3 = sum(dv[-3:]) / min(3, n) if n else 0.0
    f[25] = m3
    f[26] = math.log1p(m3)
    f[27] = float(n_nz)
    f[28] = float(first_nz)
    f[29] = float(days - n_nz)
    prev1 = dv[-2] if n >= 2 else 0
    if n >= 2 and dv[-2] > 0:
        d2 = dv[-1] / dv[-2]
    elif last1 > 0:
        d2 = 2.0
    else:
        d2 = 0.0
    if n >= 3 and dv[-3] > 0:
        d3 = dv[-2] / dv[-3]
    elif n >= 3 and dv[-2] > 0:
        d3 = 2.0
    else:
        d3 = 0.0
    f[30] = _clip(d2, 0, 4)
    f[31] = _clip(d3, 0, 4)
    f[32] = _clip(last1 / max(prev1, 1), 0, 5)
    pidx = dv.index(peak) if peak > 0 else -1
    f[33] = float(pidx) / max(n - 1, 1)
    f[34] = float(n - 1 - pidx)
    streak = 0
    for x in reversed(dv):
        if x > 0:
            streak += 1
        else:
            break
    f[35] = float(streak)
    f[36] = math.log(max(gap, 1))
    f[37] = visits / 100000.0
    same = creators.get(g.get('creator'), [])
    f[38] = float(len(same))
    cr_l3 = sum(sum(x['daily_visits'][-3:]) for x in same)
    cr_f3 = sum(sum(x['daily_visits'][:3]) for x in same)
    if cr_f3 > 0:
        f[39] = _clip(math.log(max(cr_l3 / cr_f3, 0.05)), -3, 3)
    else:
        f[39] = 0.0
    f[40] = math.log1p(max([sum(x['daily_visits'][-3:]) for x in same])) if same else 0.0
    f[41] = slope * math.log1p(days)
    f[42] = slope * f[18]
    exc_cum, exc_l3, exc_z = _excess(g, drift, sds)
    f[43] = exc_cum
    f[44] = exc_l3
    f[45] = exc_z
    return f, slope, s_res, se, m3


def _cross_prob(visits, g_plat, slope, s_res, se, m3):
    """Hazard P_cross: probability the 30-day projection clears 100k."""
    if m3 <= 0:
        return 0.0
    w = 1.0 / (se ** 2 + 1e-12)
    wp = 1.0 / (TAU ** 2)
    s_star = (slope * w + g_plat * wp) / (w + wp)
    s_star = max(-0.6, min(0.6, s_star))
    total = 0.0
    acc = 0.0
    for t in range(1, 31):
        acc += RHO ** (t - 1)
        total += m3 * math.exp(s_star * acc)
    sd = math.sqrt(max(s_res, 0.05) ** 2 * H_EFF + S0 ** 2)
    gap = 100000 - visits
    return _phi((math.log(total) - math.log(max(gap, 1.0))) / sd)


def _faded_spike(daily, last3):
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


def _track_pct(members, weights):
    """Rank-sum percentile inside one track (new vs mature)."""
    rank_sum = {p['id']: 0.0 for p in members}
    for col, wgt in weights.items():
        order = sorted(members, key=lambda p: (-p[col], p['id']))
        for pos, p in enumerate(order):
            rank_sum[p['id']] += wgt * pos
    order = sorted(members, key=lambda p: (rank_sum[p['id']], p['id']))
    denom = max(len(members) - 1, 1)
    return {p['id']: i / denom for i, p in enumerate(order)}


def _v23_scores(games):
    """v23 two-track percentile-merge score (higher is better)."""
    new_w = {'need': 2.0, 'last3': 1.0, 'favshare': 2.0, 'session': 2.0}
    mat_w = {'growth': 2.0, 'need': 2.0, 'favshare': 1.0, 'session': 1.0, 'youth': 1.0}
    pool = []
    for g in games:
        visits = g.get('visits', 0)
        if visits >= 25000:
            continue
        daily = g.get('daily_visits') or []
        f3 = sum(daily[:3])
        l3 = sum(daily[-3:])
        f7 = sum(daily[:7])
        l7 = sum(daily[-7:])
        if _faded_spike(daily, l3):
            continue
        room = 100000 - visits
        need = ((l3 / 3.0) * 30.0) / room if (l3 > 0 and room > 0) else 0.0
        try:
            days = max(1, int(g.get('days_since_release') or 1))
        except (TypeError, ValueError):
            days = 1
        pool.append({
            'id': str(g.get('id')), 'first3': f3, 'last3': l3,
            'growth': (l7 / f7) if f7 > 0 else 0.0,
            'favshare': (g.get('favorites', 0) / visits) if visits > 0 else 0.0,
            'session': float(g.get('avg_session_min', 0.0)),
            'need': need, 'youth': -days,
            'isolated': _peak_isolation(daily) > 2.0,
        })
    pct = {}
    for is_new, weights in ((True, new_w), (False, mat_w)):
        members = [p for p in pool if (p['first3'] == 0) == is_new]
        if members:
            pct.update(_track_pct(members, weights))
    for p in pool:
        if p['isolated']:
            pct[p['id']] = min(1.0, pct[p['id']] + 0.25)
    return {p['id']: 1.0 - pct[p['id']] for p in pool}


def _pct(values):
    """Position percentile, ascending; ties keep snapshot order."""
    n = len(values)
    if n <= 1:
        return [0.5] * n
    order = sorted(range(n), key=lambda i: values[i])
    out = [0.0] * n
    for pos, i in enumerate(order):
        out[i] = pos / (n - 1)
    return out


def rank(games):
    """Rank one snapshot; returns the picked ids (at most 10)."""
    f3 = sum(sum((g.get('daily_visits') or [])[:3]) for g in games)
    l3 = sum(sum((g.get('daily_visits') or [])[-3:]) for g in games)
    f7 = sum(sum((g.get('daily_visits') or [])[:7]) for g in games)
    l7 = sum(sum((g.get('daily_visits') or [])[-7:]) for g in games)
    g3 = (l3 / 3.0) / max(f3 / 3.0, 1.0)
    g77 = ((l7 - f7) / f7) if f7 > 0 else (1.0 if l7 > 0 else 0.0)
    if g3 < GATE_G3 and g77 < GATE_G77:
        return []
    g_plat = math.log(max(g3, 1e-9)) / 11.0 if g3 > 0 else 0.0
    elig = [g for g in games if g.get('visits', 0) < 25000]
    if not elig:
        return []
    creators = defaultdict(list)
    for g in games:
        creators[g.get('creator')].append(g)
    drift, sds = _drift(games)
    feats = {}
    hz = {}
    for g in elig:
        f, slope, s_res, se, m3 = _features46(g, creators, drift, sds)
        feats[g['id']] = f
        hz[g['id']] = _cross_prob(g['visits'], g_plat, slope, s_res, se, m3)
    vs = _v23_scores(games)
    ids = [g['id'] for g in elig]
    zs = []
    for gid in ids:
        f = feats[gid]
        z = B
        for k, j in enumerate(KEPT):
            z += W[k] * (f[j] - MU[k]) / SD[k]
        zs.append(z)
    ph = _pct([hz[i] for i in ids])
    pl = _pct(zs)
    pv = _pct([vs.get(i, -1.0) for i in ids])
    scored = sorted(
        ((ids[i], 0.4 * ph[i] + 0.5 * pl[i] + 0.1 * pv[i]) for i in range(len(ids))),
        key=lambda kv: (-kv[1], kv[0]))
    if g3 < G3_QUIET:
        k = LEN_QUIET
    elif g3 < G3_NORMAL:
        k = LEN_NORMAL
    else:
        k = LEN_VIRAL
    return [gid for gid, _ in scored[:k]]


def main():
    indir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outdir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(outdir, exist_ok=True)
    try:
        names = sorted(os.listdir(indir))
    except OSError:
        return
    for name in names:
        if not name.endswith('.in'):
            continue
        out_path = os.path.join(outdir, name[:-3] + '.out')
        try:
            with open(os.path.join(indir, name), encoding='utf-8') as fh:
                data = json.load(fh)
            picks = rank(data['games'])
        except Exception:
            picks = []
        try:
            with open(out_path, 'w', encoding='utf-8') as fh:
                json.dump({'ranked': picks}, fh)
        except OSError:
            # One unwritable answer must not stop the remaining files.
            continue


if __name__ == '__main__':
    main()
