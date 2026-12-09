from collections import Counter
from math import log
from pathlib import Path
from platform import machine, python_version
from signal import ITIMER_REAL, SIGALRM, setitimer, signal
from statistics import linear_regression, median
from timeit import Timer

from reporting import number, plot, point, save, table

from .counts import (
    condition, count_fastpow, count_iter, count_naive,
    count_sp_fastpow, count_sp_iter, count_sp_naive,
    neighbors, sample, sensitivity,
)

FULL = (count_naive, count_fastpow, count_iter)
SPARSE = (count_sp_naive, count_sp_fastpow, count_sp_iter)
NAMES = ("Наивный", "Быстрые степени", "Итеративный")
STYLES = ("blue,mark=*", "orange!85!black,mark=square*", "teal,mark=triangle*")
CHECKS = {
    (2, 7, 4): (2, (2, 5)), (2, 7, 3): (0, ()), (3, 11, 1): (3, (0, 5, 10)),
    (0, 7, 0): (6, (1, 2, 3, 4, 5, 6)), (0, 7, 1): (1, (0,)),
}
SMALL_POINTS = (
    (2, 7, 1), (2, 7, 3), (2, 7, 4), (3, 11, 1), (3, 11, 2),
    (3, 13, 1), (5, 13, 1), (5, 17, 1), (0, 7, 0), (0, 7, 1),
)
HEAD = ("Точка $p$", "$N(p)$")
PERTURBATIONS = ("a-1", "a+1", "b-1", "b+1", "c-1", "c+1")


def _checked(counters, p, expected):
    values = [counter(*p) for counter in counters]
    if values != [expected] * len(counters):
        raise ValueError(f"{p}: expected {expected}, got {values}")
    return values


def _correctness():
    rows = []
    for p, (expected, solutions) in CHECKS.items():
        values = _checked(FULL, p, expected)
        if solutions:
            solutions = r"$\{" + ", ".join(map(str, solutions)) + r"\}$"
        else:
            solutions = r"$\varnothing$"
        rows.append([*p, *values, solutions])

    sparse_rows = []
    for p in ((0, 7, 0), (2, 1000, 1), (1, 1000, 1), (2, 10_000, 3),
              (0, 100_000, 0), (2, 100_000, 1), (99_999, 100_000, 99_999)):
        a, b, c = p
        expected = sum(pow(a, y, b) == c for y in sample(b))
        values = _checked(SPARSE, p, expected)
        sparse_rows.append([a, number(b), c, *values])
    return {
        "CheckTable": table(("$a$", "$b$", "$c$", *NAMES, "Решения $y$"),
                            rows),
        "SparseCheckTable": table(("$a$", "$b$", "$c$", *NAMES),
                                  sparse_rows),
    }


def _timeout(_signum, _frame):
    raise TimeoutError("60-second measurement limit")


def _measure(counter, b):
    timer = Timer(lambda: counter(2, b, 1))
    setitimer(ITIMER_REAL, 60)
    try:
        first = timer.timeit(number=1)
        if first > 1:
            return first
        repeats = max(1, min(10_000, round(0.015 / max(first, 1e-9))))
        return median(timer.repeat(repeat=3, number=repeats)) / repeats
    finally:
        setitimer(ITIMER_REAL, 0)


def _timings():
    full_sizes = (100, 300, 1000, 3000, 10_000)
    sparse_sizes = (1000, 100_000, 10**7, 10**9, 10**12, 10**15)
    signal(SIGALRM, _timeout)
    full = [[_measure(method, b) for b in full_sizes] for method in FULL]
    prior = [None] * len(SPARSE)
    sparse_rows = []
    for b in sparse_sizes:
        values = []
        for i, method in enumerate(SPARSE):
            work = sum(sample(b)) if i == 0 else b - 1
            estimate = prior[i][0] * work / prior[i][1] if prior[i] else None
            value = None
            if i == 1 or estimate is None or estimate <= 60:
                try:
                    value = _measure(method, b)
                except TimeoutError:
                    estimate = max(60, estimate or 0)
            if value is None:
                values.append(r"\skiptime{" + number(estimate, 3) + "}")
            else:
                prior[i] = value, work
                values.append(number(value, 3))
        sparse_rows.append([number(b), *values])

    return {
        "FullTimeTable": table(("$b$", *NAMES), (
            (b, *(number(t, 3) for t in times)) for b, times in zip(full_sizes, zip(*full))
        )),
        "FullTimePlot": plot(
            r"width=.82\linewidth,height=6.3cm,xmode=log,ymode=log,xlabel={$b$},ylabel={Время, с},legend pos=north west",
            [(name, style, zip(full_sizes, times)) for name, style, times in zip(NAMES, STYLES, full)],
        ),
        "SparseTimeTable": table(("$b$", *NAMES), sparse_rows),
        "FullSlowdown": number(full[0][-1] / full[2][-1], 3),
        "FullForecast": number(full[0][-1] * (100_000 * 99_999) / (10_000 * 9999), 3),
        "FullSlopes": ", ".join(number(linear_regression(list(map(log, full_sizes)), list(map(log, times))).slope, 3)
                               for times in full),
        "PowSpeedups": number(full[0][0] / full[1][0], 3) + " и " + number(full[0][-1] / full[1][-1], 3),
    }


def _perturbations():
    def analyze(p, counter):
        before = counter(*p)
        nearby = {key: (counter(*q), q) for key, q in neighbors(p)}
        key, value = max(((key, sensitivity(p, q, before, after))
                          for key, (after, q) in nearby.items()), key=lambda item: item[1])
        return [point(p), before, number(float(value)), f"${key}$"], {key: pair[0] for key, pair in nearby.items()}

    jumps = []
    for p, key in (((2, 7, 3), "c+1"), ((3, 11, 2), "a-1"), ((2, 7, 0), "b+1")):
        q = dict(neighbors(p))[key]
        before, after = count_iter(*p), count_iter(*q)
        if before != 0 or after == 0:
            raise ValueError(f"Expected a jump from 0 for {p} -> {q}")
        jumps.append([point(p), point(q), before, after, number(float(sensitivity(p, q, before, after)))])

    sparse_rows = []
    for b in (10**6, 10**9, 10**12):
        row, nearby = analyze((2, b, 1), count_sp_fastpow)
        sparse_rows.append([number(b), row[1], *(nearby[key] for key in PERTURBATIONS), *row[2:]])
    return {
        **{"Prime" + name: _prime_table(b) for b, name in (
            (7, "Seven"), (11, "Eleven"), (13, "Thirteen"), (17, "Seventeen")
        )},
        "ConditionTable": table((*HEAD, r"$\kappa_{\rm lab}$", "Макс. шаг"), (analyze(p, count_iter)[0] for p in SMALL_POINTS)),
        "ZeroJumpTable": table(("$p$", "$p'$", "$N(p)$", "$N(p')$", "$S$"), jumps),
        "SparseConditionTable": table(
            ("$b$", "$N_{sp}$", *(f"${key}$" for key in PERTURBATIONS), r"$\kappa_{\rm lab}$", "Макс. шаг"), sparse_rows
        ),
    }


def _prime_table(b):
    bases = (2, 3, 5)

    def cell(a, c):
        p = a, b, c
        nearby = dict(neighbors(p))
        return point([count_iter(*p), *(count_iter(*nearby[key]) for key in PERTURBATIONS)])

    return table(
        (rf"$c\ (b={b})$", *(f"$a={a}$" for a in bases)),
        ((c, *(cell(a, c) for a in bases)) for c in range(b)),
    )


def _exhaustive():
    # One histogram of powers per (a,b) gives all c at once.
    counts = {(a, b): Counter(pow(a, y, b) for y in range(b))
              for b in range(2, 52) for a in range(b)}

    def lookup(a, b, c):
        return counts[a, b][c]

    histogram = Counter()
    fractions = []
    best = (0, None)
    stable = None
    ties = 0
    for b in range(2, 51):
        changed = 0
        for a in range(b):
            for c in range(b):
                p = a, b, c
                histogram[lookup(*p)] += 1
                kappa = condition(p, lookup)
                changed += kappa > 0
                if kappa > best[0]:
                    best, ties = (kappa, p), 1
                elif kappa == best[0]:
                    ties += 1
                if stable is None and b > 2 and a not in (0, 1) and kappa == 0:
                    stable = p
        fractions.append((b, changed / b**2))

    return {
        "ZeroCount": number(histogram[0]),
        "MultipleCount": number(sum(frequency for n, frequency in histogram.items() if n >= 2)),
        "TotalCount": number(sum(histogram.values())),
        "MaxCondition": number(float(best[0])),
        "MaxPoint": point(best[1]),
        "MaxTies": number(ties),
        "StablePoint": point(stable),
        "StableValue": number(lookup(*stable)),
        "HistogramPlot": plot(
            r"width=.88\linewidth,height=5.5cm,ybar,bar width=3pt,ymode=log,log origin=infty,ymin=.7,xmin=-1,xmax=51,xlabel={$N$},ylabel={Число точек}",
            [("", "fill=blue!55,draw=blue!60!black", sorted(histogram.items()))],
        ),
        "FractionPlot": plot(
            r"width=.88\linewidth,height=5.5cm,xlabel={$b$},ylabel={Доля точек},ymin=0,ymax=1",
            [("", "teal,mark=*,mark size=1pt", fractions)],
        ),
    }


def main():
    print("Проверка и замеры…", flush=True)
    checks = _correctness()
    timings = _timings()
    save(Path(__file__).with_name("results.tex"), **checks, **timings,
         **_perturbations(), **_exhaustive(),
         Environment=f"CPython {python_version()}, {machine().replace('_', '-')}")
    print("lab1/results.tex")


if __name__ == "__main__":
    main()
