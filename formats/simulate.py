"""Side project: what if Elitedivisionen used another match format?

Standalone: reads formats/strengths.json (a snapshot of the twelve team
strengths, no team names) and writes formats/results.json. Needs numpy.

A format is "k x N": each of the 4 players meets one opponent and plays k
matches to N points against them, so a team match has 4k individual matches.
Today's format is 1 x 17 (4 x 17p per team match).

Model (same assumptions as the main simulation, apart from the format):
* P(win a match to N points) from the DBgF rating formula,
      P_upset = 1 / (10^(D*sqrt(N)/2000) + 1),  D = rating difference.
  All players of a team play at the team's strength.
* Every individual match gives 1 EKV. Team match: 2 MP for more EKV than the
  opponent, 1 MP each when level, 0 for fewer.
* Season from scratch: double round robin (22 team matches each), ranked by
  EKV, MP, head-to-head (EKV, then MP between the tied teams), random draw.
  Top 4 play a final four (each meets the other three once, points added);
  the leader is champion. Places 10-12 after the regular season go down.
* Typical duration of a player's evening:
      k * (MIN_PER_POINT * N + MIN_PER_MATCH) minutes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

PLAYERS = 4
TIME_LIMIT_MIN = 240
MIN_PER_POINT = 6.5      # typical playing time per point of match length
MIN_PER_MATCH = 5.0      # setting up, changeover, short break
MATCH_LENGTHS = (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25, 31, 35)
FINAL_FOUR = 4
RELEGATED = 3
N_SIMS = 200_000
SEED = 20261207


def duration(k: int, n: int) -> float:
    return k * (MIN_PER_POINT * n + MIN_PER_MATCH)


def win_prob(d: float, n: int) -> float:
    """P(the player rated d points higher wins a match to n points)."""
    return 1.0 - 1.0 / (10 ** (d * math.sqrt(n) / 2000) + 1.0)


def binom_pmf(g: int, p: float) -> list[float]:
    return [math.comb(g, i) * p ** i * (1 - p) ** (g - i) for i in range(g + 1)]


def team_match(d: float, k: int, n: int) -> tuple[float, float, float]:
    """P(win, draw, loss) of a team match for the team rated d points higher."""
    g = PLAYERS * k
    pmf = binom_pmf(g, win_prob(d, n))
    half = g // 2
    return sum(pmf[half + 1:]), pmf[half], sum(pmf[:half])


def rank(ekv, pts, he, hm, rng):
    """Order per sim (best first). ekv, pts: (S, T); he, hm: (S, T, T) head-to-head."""
    key = ekv.astype(np.int64) * 1000 + pts
    tied = key[:, :, None] == key[:, None, :]
    e = (he * tied).sum(axis=2)
    m = (hm * tied).sum(axis=2)
    full = (key * 10000 + e) * 1000 + m         # h2h diagonal is 0, so no self term
    noise = rng.random(key.shape)
    return np.argsort(-(full + noise), axis=1, kind="stable")


def simulate(strengths: list[float], k: int, n: int, sims: int, rng) -> dict:
    t = len(strengths)
    g = PLAYERS * k
    ekv = np.zeros((sims, t), np.int32)
    pts = np.zeros((sims, t), np.int32)
    he = np.zeros((sims, t, t), np.int32)
    hm = np.zeros((sims, t, t), np.int32)
    for a in range(t):
        for b in range(a + 1, t):
            p = win_prob(strengths[a] - strengths[b], n)   # a is the stronger team
            for _ in range(2):                              # home and away
                x = rng.binomial(g, p, sims).astype(np.int32)
                y = g - x
                ma = np.where(x > y, 2, np.where(x == y, 1, 0)).astype(np.int32)
                ekv[:, a] += x; ekv[:, b] += y
                pts[:, a] += ma; pts[:, b] += 2 - ma
                he[:, a, b] += x; he[:, b, a] += y
                hm[:, a, b] += ma; hm[:, b, a] += 2 - ma
    order = rank(ekv, pts, he, hm, rng)
    pos = np.argsort(order, axis=1)                         # pos[s, team] = place (0 = first)

    # Final four between the top four of each simulation.
    f4 = order[:, :FINAL_FOUR]
    s_arr = np.asarray(strengths)
    rows = np.arange(sims)
    fe = np.take_along_axis(ekv, f4, 1).copy()
    fp = np.take_along_axis(pts, f4, 1).copy()
    fhe = he[rows[:, None, None], f4[:, :, None], f4[:, None, :]].copy()
    fhm = hm[rows[:, None, None], f4[:, :, None], f4[:, None, :]].copy()
    for i in range(FINAL_FOUR):
        for j in range(i + 1, FINAL_FOUR):
            d = s_arr[f4[:, i]] - s_arr[f4[:, j]]
            p = 1.0 - 1.0 / (10 ** (np.abs(d) * math.sqrt(n) / 2000) + 1.0)
            p = np.where(d >= 0, p, 1.0 - p)
            x = rng.binomial(g, p).astype(np.int32)
            y = g - x
            mi = np.where(x > y, 2, np.where(x == y, 1, 0)).astype(np.int32)
            fe[:, i] += x; fe[:, j] += y
            fp[:, i] += mi; fp[:, j] += 2 - mi
            fhe[:, i, j] += x; fhe[:, j, i] += y
            fhm[:, i, j] += mi; fhm[:, j, i] += 2 - mi
    forder = rank(fe, fp, fhe, fhm, rng)
    champion = np.take_along_axis(f4, forder[:, :1], 1)[:, 0]

    title = np.bincount(champion, minlength=t) / sims
    final4 = (pos < FINAL_FOUR).mean(axis=0)
    releg = (pos >= t - RELEGATED).mean(axis=0)
    # Spearman correlation between true strength order (team index) and final place.
    idx = np.arange(t)
    d2 = ((pos - idx) ** 2).sum(axis=1)
    spearman = float((1 - 6 * d2 / (t * (t * t - 1))).mean())
    return dict(
        title=[round(float(v), 4) for v in title],
        final4=[round(float(v), 4) for v in final4],
        relegated=[round(float(v), 4) for v in releg],
        best_first_regular=round(float((pos[:, 0] == 0).mean()), 4),
        top4_correct=round(float((pos[:, :FINAL_FOUR] < FINAL_FOUR).sum(axis=1).mean()), 3),
        bottom3_correct=round(float((pos[:, t - RELEGATED:] >= t - RELEGATED).sum(axis=1).mean()), 3),
        spearman=round(spearman, 4),
        mean_abs_place_error=round(float(np.abs(pos - idx).mean()), 3),
    )


def main() -> None:
    snap = json.loads((HERE / "strengths.json").read_text())
    strengths = sorted(snap["strengths"], reverse=True)
    t = len(strengths)
    pairs = [(a, b) for a in range(t) for b in range(a + 1, t)]
    rng = np.random.default_rng(SEED)
    formats = []
    for n in MATCH_LENGTHS:
        k = 1
        while duration(k, n) <= TIME_LIMIT_MIN:
            tm = [team_match(strengths[a] - strengths[b], k, n) for a, b in pairs]
            f = dict(
                k=k, n=n, games=PLAYERS * k, points=k * n, minutes=round(duration(k, n), 1),
                p_game_avg=round(sum(win_prob(strengths[a] - strengths[b], n) for a, b in pairs) / len(pairs), 4),
                match_avg=[round(sum(x[i] for x in tm) / len(tm), 4) for i in range(3)],
                match_top2=[round(v, 4) for v in team_match(strengths[0] - strengths[1], k, n)],
                match_extremes=[round(v, 4) for v in team_match(strengths[0] - strengths[-1], k, n)],
            )
            f.update(simulate(strengths, k, n, N_SIMS, rng))
            formats.append(f)
            print(f"{k:>2} x {n:>2}p  {f['minutes']:>5} min  title best {f['title'][0]:.3f}  "
                  f"rho {f['spearman']:.3f}", flush=True)
            k += 1
    out = dict(
        snapshot_date=snap["snapshot_date"], strengths=strengths, n_sims=N_SIMS,
        players=PLAYERS, time_limit_min=TIME_LIMIT_MIN, min_per_point=MIN_PER_POINT,
        min_per_match=MIN_PER_MATCH, final_four=FINAL_FOUR, relegated=RELEGATED,
        formats=formats,
    )
    (HERE / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
