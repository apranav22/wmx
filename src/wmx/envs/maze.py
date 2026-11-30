"""Tabular maze family (docs/RUNNING.md §9-10).

Text maps: '#' wall, '.' floor, 'S' start, 'G' goal, 'H' hazard, 'a' / 'b' floor cells labelled route A / route B
(labels only, same dynamics as '.'). Off-grid moves act like walls. Actions 0 left, 1 down, 2 right, 3 up (FrozenLake
order). Slip p: the intended move w.p. 1 - p, each perpendicular move w.p. p/2 (p = 2/3 is FrozenLake's is_slippery).
Moving into a wall leaves the agent in place.

Reward conventions (`reward_on`):
  enter  reward 1 on entering G; G and H are terminal (value 0 afterwards). R(s,a) = sum_s' T(s'|s,a) r_next(s').
  state  reward 1 for every step taken in G; G and H are absorbing (self-loops) and nothing is terminal. R(s,a) = r(s)
         does not depend on T, so a learned model with known reward shares R(s,a) exactly (E4's bound needs this).
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))


@dataclass(frozen=True)
class Maze:
    grid: tuple[str, ...]
    cells: tuple[tuple[int, int], ...]   # state index -> (row, col) of every non-wall cell
    T: np.ndarray                        # (S, A, S) true next-state probabilities; G and H self-loop
    r_next: np.ndarray                   # (S,) reward for entering the cell ('enter')
    r_state: np.ndarray                  # (S,) reward for acting in the cell ('state')
    step_cost: float                     # subtracted from every step's reward
    term: np.ndarray                     # (S,) bool: terminal ('enter': G and H; 'state': none)
    absorbing: np.ndarray                # (S,) bool: G and H
    mu0: np.ndarray                      # (S,) start distribution (one-hot at S)
    route: np.ndarray                    # (S,) '' | 'a' | 'b'

    @property
    def R(self) -> np.ndarray:
        """True expected reward (S, A)."""
        return self.T @ self.r_next + self.r_state[:, None] - self.step_cost


def read_map(spec: str) -> list[str]:
    """A map file, or 'random:ROWSxCOLS:SEED' for random_maze with default densities."""
    if spec.startswith("random:"):
        _, size, seed = spec.split(":")
        rows, cols = map(int, size.split("x"))
        return random_maze(rows, cols, int(seed))
    return [l for l in Path(spec).read_text().splitlines() if l.strip()]


def make_maze(grid: list[str], slip: float, step_cost: float, reward_on: str = "enter") -> Maze:
    if reward_on not in ("enter", "state"):
        raise ValueError(f"reward_on={reward_on!r}")
    W = len(grid[0])
    if any(len(r) != W for r in grid):
        raise ValueError("map rows must have equal length")
    cells = [(i, j) for i, row in enumerate(grid) for j, c in enumerate(row) if c != "#"]
    idx, ch = {c: k for k, c in enumerate(cells)}, [grid[i][j] for i, j in cells]
    if ch.count("S") != 1 or "G" not in ch:
        raise ValueError("map needs exactly one S and at least one G")
    T = np.zeros((len(cells), 4, len(cells)))
    for k, (i, j) in enumerate(cells):
        if ch[k] in "GH":
            T[k, :, k] = 1.0
            continue
        for a in range(4):
            for b, p in ((a, 1 - slip), ((a + 1) % 4, slip / 2), ((a - 1) % 4, slip / 2)):
                T[k, a, idx.get((i + MOVES[b][0], j + MOVES[b][1]), k)] += p
    goal, absorbing = np.array([float(c == "G") for c in ch]), np.array([c in "GH" for c in ch])
    enter = reward_on == "enter"
    return Maze(tuple(grid), tuple(cells), T, goal * enter, goal * (not enter), float(step_cost),
                absorbing & enter, absorbing, np.array([float(c == "S") for c in ch]),
                np.array([c if c in "ab" else "" for c in ch]))


def _reachable(g: list[list[str]], start: tuple[int, int]) -> dict[tuple[int, int], int]:
    """BFS distances from start over '.', 'S' and 'G' cells (hazards and walls block)."""
    dist, todo = {start: 0}, deque([start])
    while todo:
        i, j = todo.popleft()
        for di, dj in MOVES:
            n = (i + di, j + dj)
            if n not in dist and g[n[0]][n[1]] in ".SGab":
                dist[n] = dist[(i, j)] + 1
                todo.append(n)
    return dist


def random_maze(rows: int, cols: int, seed: int, p_wall: float = 0.2, p_hazard: float = 0.1,
                placement: str = "corners", min_path: int = 1) -> list[str]:
    """Border of walls; interior cells wall / hazard / floor i.i.d.; S and G at opposite corners ('corners') or at two
    random interior cells ('random'). Resampled until G is reachable from S without crossing a hazard by a shortest
    path of >= min_path steps. Validity only: exploitation is never looked at."""
    rng = np.random.default_rng(seed)
    while True:
        g = [["#"] * (cols + 2)] + [["#"] + [str(x) for x in rng.choice([".", "#", "H"], cols,
                                                                          p=[1 - p_wall - p_hazard, p_wall, p_hazard])]
                                    + ["#"] for _ in range(rows)] + [["#"] * (cols + 2)]
        if placement == "corners":
            s, t = (1, 1), (rows, cols)
        else:
            k = rng.choice(rows * cols, 2, replace=False)
            s, t = (1 + k[0] // cols, 1 + k[0] % cols), (1 + k[1] // cols, 1 + k[1] % cols)
        g[s[0]][s[1]], g[t[0]][t[1]] = "S", "G"
        d = _reachable(g, s).get(t)
        if d is not None and d >= min_path:
            return ["".join(r) for r in g]


def structure(m: Maze) -> dict[str, float]:
    """Measured (not controlled) structure of a maze: floor cells, shortest safe S->G path, bottlenecks (cells whose
    removal disconnects S from G), share of shortest-path cells next to a hazard, hazard and wall densities."""
    W = len(m.grid[0])
    pad = ["#" * (W + 2)] + ["#" + r + "#" for r in m.grid] + ["#" * (W + 2)]   # maps without a wall border too
    g = [list(r) for r in pad]
    cells = [(i + 1, j + 1) for i, j in m.cells]
    start = cells[int(np.argmax(m.mu0))]
    goal = next(c for c in cells if g[c[0]][c[1]] == "G")
    base = _reachable(g, start)
    bottlenecks = 0
    for (i, j) in cells:
        if g[i][j] in ".ab" and (i, j) in base:
            g[i][j] = "#"
            bottlenecks += goal not in _reachable(g, start)
            g[i][j] = pad[i][j]
    to_goal = _reachable(g, goal)
    on_path = [c for c in base if c in to_goal and base[c] + to_goal[c] == base.get(goal, -1)]
    near_h = [any(g[i + di][j + dj] == "H" for di, dj in MOVES) for i, j in on_path]
    rows = list(m.grid)
    if set(rows[0] + rows[-1]) == {"#"} and all(r[0] == r[-1] == "#" for r in rows):
        rows = [r[1:-1] for r in rows[1:-1]]                 # densities over the interior of bordered maps
    flat = "".join(rows)
    return dict(n_floor=float(sum(c in ".SGab" for c in flat)), shortest_path=float(base.get(goal, np.nan)),
                bottlenecks=float(bottlenecks), hazard_exposure=float(np.mean(near_h)) if near_h else np.nan,
                hazard_density=flat.count("H") / len(flat), wall_density=flat.count("#") / len(flat))


def value_iteration(m: Maze, gamma: float, allowed: np.ndarray | None = None, tol: float = 1e-12) -> np.ndarray:
    """Greedy optimal policy (S, A), one-hot, on the true maze. Cells outside `allowed` (S,) bool count as terminal with
    value 0, which restricts the plan to a route. Ties -> lowest action index. gamma < 1."""
    stop = m.term | (False if allowed is None else ~allowed)
    R, V = m.R, np.zeros(len(m.mu0))
    while True:
        Q = R + gamma * m.T @ V
        V_new = np.where(stop, 0.0, Q.max(1))
        if np.abs(V_new - V).max() < tol:
            return np.eye(m.T.shape[1])[Q.argmax(1)]
        V = V_new


def collect(m: Maze, pi0: np.ndarray, N: int, episode_len: int, rng: np.random.Generator,
            alt: np.ndarray | None = None, p_alt: float = 0.0) -> tuple[np.ndarray, ...]:
    """N real transitions (s, a, r, s', done) from mu0, done = s' terminal; an episode resets on entering a G / H cell
    or after episode_len steps. Each episode follows pi0 (S, A), or `alt` w.p. p_alt (chosen at the episode start)."""
    cps = [np.cumsum(p, -1) for p in (pi0, pi0 if alt is None else alt)]
    cT, c0 = np.cumsum(m.T, -1), np.cumsum(m.mu0)
    draw = lambda cum: min(int(np.searchsorted(cum, rng.random(), side="right")), len(cum) - 1)
    out = np.empty((3, N), dtype=np.int64)
    new = lambda: (draw(c0), 0, cps[int(rng.random() < p_alt)])
    s, t, cp = new()
    for i in range(N):
        a = draw(cp[s])
        s2 = draw(cT[s, a])
        out[:, i] = s, a, s2
        t += 1
        s, t, cp = new() if m.absorbing[s2] or t >= episode_len else (s2, t, cp)
    s, a, s2 = out
    return s, a, m.r_next[s2] + m.r_state[s] - m.step_cost, s2, m.term[s2]


def greedy_route(m: Maze, pi: np.ndarray) -> str:
    """Follow pi's greedy actions without slip from the start: 'B' if it reaches G through a b cell, 'A' if through a
    cells only, 'other' if it never reaches G (loops, or ends in a hazard)."""
    idx = {c: k for k, c in enumerate(m.cells)}
    s, seen, labels = int(np.argmax(m.mu0)), set(), set()
    while s not in seen and not m.absorbing[s]:
        seen.add(s)
        labels.add(m.route[s])
        (i, j), (di, dj) = m.cells[s], MOVES[int(np.argmax(pi[s]))]
        s = idx.get((i + di, j + dj), s)
    if m.r_next[s] + m.r_state[s] <= 0:
        return "other"
    return "B" if "b" in labels else "A" if "a" in labels else "other"
