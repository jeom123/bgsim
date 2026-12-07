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
* Bonus: the six highest-rated players who have played this season form an
  all-star team (strength = their average rating), added as a 13th team.
* The title is also computed for other endings of the season (PLAYOFFS):
  no play-off, and a double final four (the top four meet twice).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

PLAYERS = 4
# (k, N): matches per player, match length. Team-match notation: 4k x Np.
FORMATS = ((1, 17), (1, 15), (1, 19), (3, 5), (2, 7), (2, 9), (2, 11))
FINAL_FOUR = 4
# Play-off variants: name -> (teams, times they meet each other). Points are
# carried over from the regular season. "final4" is today's structure.
PLAYOFFS = {"none": (0, 0), "final4": (4, 1), "final4_double": (4, 2)}
RELEGATED = 3
N_SIMS = 200_000
SEED = 20261207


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

    s_arr = np.asarray(strengths)
    rows = np.arange(sims)

    def playoff(size: int, rounds: int):
        """Champion per sim after the top `size` meet each other `rounds` times, points carried over."""
        if not size:
            return order[:, 0]
        top = order[:, :size]
        fe = np.take_along_axis(ekv, top, 1).copy()
        fp = np.take_along_axis(pts, top, 1).copy()
        fhe = he[rows[:, None, None], top[:, :, None], top[:, None, :]].copy()
        fhm = hm[rows[:, None, None], top[:, :, None], top[:, None, :]].copy()
        for i in range(size):
            for j in range(i + 1, size):
                d = s_arr[top[:, i]] - s_arr[top[:, j]]
                p = 1.0 - 1.0 / (10 ** (np.abs(d) * math.sqrt(n) / 2000) + 1.0)
                p = np.where(d >= 0, p, 1.0 - p)
                for _ in range(rounds):
                    x = rng.binomial(g, p).astype(np.int32)
                    y = g - x
                    mi = np.where(x > y, 2, np.where(x == y, 1, 0)).astype(np.int32)
                    fe[:, i] += x; fe[:, j] += y
                    fp[:, i] += mi; fp[:, j] += 2 - mi
                    fhe[:, i, j] += x; fhe[:, j, i] += y
                    fhm[:, i, j] += mi; fhm[:, j, i] += 2 - mi
        forder = rank(fe, fp, fhe, fhm, rng)
        return np.take_along_axis(top, forder[:, :1], 1)[:, 0]

    # All play-off variants are run on the same simulated regular seasons.
    variants = {key: [round(float(v), 4) for v in np.bincount(playoff(size, rounds), minlength=t) / sims]
                for key, (size, rounds) in PLAYOFFS.items()}
    final4 = (pos < FINAL_FOUR).mean(axis=0)
    releg = (pos >= t - RELEGATED).mean(axis=0)
    ahead = (pos[:, :1] < pos[:, 1:]).mean(axis=0)          # P(strongest finishes above team i)
    # Spearman correlation between true strength order (team index) and final place.
    idx = np.arange(t)
    d2 = ((pos - idx) ** 2).sum(axis=1)
    spearman = float((1 - 6 * d2 / (t * (t * t - 1))).mean())
    return dict(
        title=variants["final4"], playoffs=variants,
        final4=[round(float(v), 4) for v in final4],
        relegated=[round(float(v), 4) for v in releg],
        ahead_of_second=round(float(ahead[0]), 4),
        ahead_of_other=round(float(ahead.mean()), 4),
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
    for k, n in FORMATS:
        tm = [team_match(strengths[a] - strengths[b], k, n) for a, b in pairs]
        f = dict(
            k=k, n=n, games=PLAYERS * k, points=k * n,
            p_game_avg=round(sum(win_prob(strengths[a] - strengths[b], n) for a, b in pairs) / len(pairs), 4),
            match_avg=[round(sum(x[i] for x in tm) / len(tm), 4) for i in range(3)],
            match_top2=[round(v, 4) for v in team_match(strengths[0] - strengths[1], k, n)],
            match_extremes=[round(v, 4) for v in team_match(strengths[0] - strengths[-1], k, n)],
        )
        f.update(simulate(strengths, k, n, N_SIMS, rng))
        formats.append(f)
        print(f"{PLAYERS * k:>2} x {n:>2}p  " + "  ".join(f"{key} {v[0]:.3f}" for key, v in f["playoffs"].items()), flush=True)
    # Bonus: an all-star team of the six highest-rated players in the division,
    # each playing equally often, added as a 13th team in today's format.
    stars = snap["allstar_ratings"]
    star = sum(stars) / len(stars)
    res = simulate([star] + strengths, 1, 17, N_SIMS, rng)
    allstar = dict(
        ratings=stars, strength=round(star, 1), k=1, n=17,
        title=res["playoffs"]["final4"][0], title_none=res["playoffs"]["none"][0],
        title_double=res["playoffs"]["final4_double"][0], final4=res["final4"][0],
        others_title=res["playoffs"]["final4"][1:],
        p_game_vs_best=round(win_prob(star - strengths[0], 17), 4),
        p_game_vs_avg=round(sum(win_prob(star - x, 17) for x in strengths) / t, 4),
        match_vs_best=[round(v, 4) for v in team_match(star - strengths[0], 1, 17)],
        match_vs_avg=[round(sum(team_match(star - x, 1, 17)[i] for x in strengths) / t, 4) for i in range(3)],
    )
    print("all-star", allstar, flush=True)
    out = dict(
        snapshot_date=snap["snapshot_date"], strengths=strengths, n_sims=N_SIMS,
        players=PLAYERS, final_four=FINAL_FOUR, relegated=RELEGATED,
        formats=formats, allstar=allstar,
    )
    (HERE / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
