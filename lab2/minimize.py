"""One-dimensional minimization by function comparisons."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, copysign, isfinite, sqrt, ulp

Function = Callable[[float], float]
Interval = tuple[float, float]
Probe = tuple[float, float]
RHO = (sqrt(5) - 1) / 2
GRID_LIMIT = 100_000


@dataclass(frozen=True)
class Step:
    before: Interval
    probes: tuple[Probe, ...]
    after: Interval
    kind: str


@dataclass(frozen=True)
class Result:
    x: float | None
    fx: float | None
    interval: Interval
    nfev: int
    reason: str
    history: tuple[Step, ...]
    required_nodes: int | None = None

    @property
    def length(self) -> float:
        return self.interval[1] - self.interval[0]

    @property
    def iterations(self) -> int:
        return len(self.history)


def _midpoint(a: float, b: float) -> float:
    return a + (b - a) / 2


class _Run:
    def __init__(self, f: Function, a: float, b: float, eps: float | None, budget: int | None):
        if not isfinite(b - a) or not a < b:
            raise ValueError("expected a finite interval with a < b")
        if eps is not None and (not isfinite(eps) or eps <= 0):
            raise ValueError("eps must be positive and finite")
        if budget is not None and budget < 3:
            raise ValueError("budget must cover the endpoints and final evaluation")
        if eps is None and budget is None:
            raise ValueError("specify an accuracy or a budget")
        self.f, self.a, self.b = f, a, b
        self.eps, self.budget = eps, budget
        self.values = {a: f(a), b: f(b)}
        self.history: list[Step] = []

    def value(self, x: float) -> float:
        if x not in self.values:
            self.values[x] = self.f(x)
        return self.values[x]

    def can_probe(self, *xs: float) -> bool:
        new = len(set(xs) - self.values.keys())
        return self.budget is None or len(self.values) + new < self.budget

    def accurate(self) -> bool:
        return self.eps is not None and self.b - self.a <= 2 * self.eps

    def record(self, after: Interval, probes: tuple[Probe, ...], kind: str) -> None:
        self.history.append(Step((self.a, self.b), probes, after, kind))
        self.a, self.b = after

    def compare(self, c: float, d: float, kind: str) -> bool:
        fc, fd = self.value(c), self.value(d)
        keep_left = fc <= fd
        after = (self.a, d) if keep_left else (c, self.b)
        self.record(after, ((c, fc), (d, fd)), kind)
        return keep_left

    def finish(self, reason: str | None = None, nodes: int | None = None) -> Result:
        x = _midpoint(self.a, self.b)
        fx = self.value(x)
        reason = reason or ("accuracy" if self.accurate() else "budget")
        return Result(x, fx, (self.a, self.b), len(self.values), reason, tuple(self.history), nodes)


def grid(f: Function, a: float, b: float, eps: float | None = None, *, budget: int | None = None) -> Result:
    length = b - a
    valid_accuracy = a < b and isfinite(length) and eps is not None and isfinite(eps) and eps > 0
    required = None
    if budget is None and valid_accuracy:
        required = ceil(Fraction(str(length)) / Fraction(str(eps))) + 1
        # Leave room for roundoff in the actual spacing and the final midpoint call.
        cells = required - 1
        if cells < GRID_LIMIT and length / cells + 2 * max(ulp(a), ulp(b)) > eps:
            cells += 1
        if cells + 2 > GRID_LIMIT:
            return Result(None, None, (a, b), 0, "grid_limit", (), required)
    run = _Run(f, a, b, eps, budget)
    if budget is not None:
        cells = budget - 2
    spacing = length / cells
    points = [a, *(a + i * spacing for i in range(1, cells)), b]
    if any(x >= y for x, y in zip(points, points[1:])):
        return run.finish("rounding", required)
    probes = tuple((x, run.value(x)) for x in points)
    best = min(range(len(probes)), key=lambda i: probes[i][1])
    run.record((points[max(0, best - 1)], points[min(cells, best + 1)]), probes, "grid")
    reason = "rounding" if budget is None and not run.accurate() else None
    return run.finish(reason, len(points))


def dichotomy(f: Function, a: float, b: float, eps: float | None = None, *,
              budget: int | None = None, delta: float | None = None) -> Result:
    run = _Run(f, a, b, eps, budget)
    delta = (eps / 2 if eps is not None else 5e-7) if delta is None else delta
    if not isfinite(delta) or delta <= 0 or (eps is not None and delta >= eps):
        raise ValueError("expected 0 < delta < eps for an accuracy run")
    while not run.accurate():
        mid = _midpoint(run.a, run.b)
        c, d = mid - delta, mid + delta
        if not run.a < c < d < run.b:
            return run.finish("rounding")
        if not run.can_probe(c, d):
            break
        run.compare(c, d, "dichotomy")
    return run.finish()


def _golden_probes(a: float, b: float) -> Interval:
    return b - RHO * (b - a), a + RHO * (b - a)


def golden(f: Function, a: float, b: float, eps: float | None = None, *, budget: int | None = None) -> Result:
    run = _Run(f, a, b, eps, budget)
    c, d = _golden_probes(a, b)
    while not run.accurate():
        if not run.a < c < d < run.b:
            return run.finish("rounding")
        if not run.can_probe(c, d):
            break
        if run.compare(c, d, "golden"):
            c, d = _golden_probes(run.a, run.b)[0], c
        else:
            c, d = d, _golden_probes(run.a, run.b)[1]
    return run.finish()


def fibonacci(f: Function, a: float, b: float, eps: float | None = None, *, budget: int | None = None) -> Result:
    run = _Run(f, a, b, eps, budget)
    if run.accurate():
        return run.finish()
    max_order = max(4, budget - 2) if budget is not None else None
    eta = eps / 4 if eps is not None else min(5e-7, (b - a) / 8)
    fib = [0, 1, 1, 2, 3]
    while (eps is None or (b - a) / fib[-1] > 2 * eps - eta) and len(fib) - 1 != max_order:
        fib.append(fib[-1] + fib[-2])
    order = len(fib) - 1

    def probe(n):
        return run.a + (run.b - run.a) * (fib[n] / fib[order])

    c, d = probe(order - 2), probe(order - 1)
    while order > 3 and not run.accurate():
        if not run.a < c < d < run.b:
            return run.finish("rounding")
        if not run.can_probe(c, d):
            return run.finish("budget")
        keep_left = run.compare(c, d, "fibonacci")
        order -= 1
        if keep_left:
            c, d = probe(order - 2), c
        else:
            c, d = d, probe(order - 1)
    if not run.accurate():
        # At order 3 one old probe is the midpoint, up to rounding.
        mid = c if c in run.values else d
        other = mid + min(eta, (run.b - mid) / 2)
        if not run.a < mid < other < run.b:
            return run.finish("rounding")
        if not run.can_probe(mid, other):
            return run.finish("budget")
        run.compare(mid, other, "fibonacci_final")
    reason = "rounding" if budget is None and not run.accurate() else None
    return run.finish(reason)


def _vertex(run: _Run, x: float, w: float, v: float) -> float | None:
    if len({x, w, v}) < 3:
        return None
    left, mid, right = sorted((x, w, v))
    fl, fm, fr = (run.values[t] for t in (left, mid, right))
    slope_left = (fm - fl) / (mid - left)
    slope_right = (fr - fm) / (right - mid)
    quadratic = (slope_right - slope_left) / (right - left)
    if quadratic <= 0 or not isfinite(quadratic):
        return None
    linear = slope_left - quadratic * (mid - left)
    return left - (linear / quadratic) / 2


def brent(f: Function, a: float, b: float, eps: float) -> Result:
    run = _Run(f, a, b, eps, None)
    if run.accurate():
        return run.finish()
    x = w = v = _golden_probes(a, b)[0]
    if not a < x < b:
        return run.finish("rounding")
    run.value(x)
    move = span = 0.0
    while not run.accurate():
        a, b = run.a, run.b
        guard = max(eps / 8, 4 * ulp(max(abs(a), abs(b))))
        u = _vertex(run, x, w, v)
        if (u is not None and a + guard < u < b - guard
                and guard <= abs(u - x) < abs(span) / 2):
            kind = "parabolic"
            span, move = move, u - x
        else:
            kind = "golden"
            span = (b if x < _midpoint(a, b) else a) - x
            move = copysign(max((1 - RHO) * abs(span), guard), span)
            u = x + move
        if not a < u < b or u == x:
            return run.finish("rounding")
        c, d = sorted((x, u))
        keep_left = run.compare(c, d, kind)
        if u == (c if keep_left else d):
            v, w, x = w, x, u
        elif w == x or run.values[u] <= run.values[w]:
            v, w = w, u
        elif v in (x, w) or run.values[u] <= run.values[v]:
            v = u
    return run.finish()
