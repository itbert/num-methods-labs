"""Reproduce the minimization experiments and write the report data."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from reporting import number, plot, save, table

from .minimize import Function, Interval, Result, brent, dichotomy, fibonacci, golden, grid

A, B, C, R = -2.0, 2.0, 0.37, 0.4
METHODS = (grid, dichotomy, golden, fibonacci)
NAMES = ("Сетка", "Дихотомия", "Золотое", "Фибоначчи", "Брент")
STYLES = ("gray!80!black,mark=diamond*", "blue,mark=*", "orange!85!black,mark=square*", "teal,mark=triangle*")
ACCURACIES = (1e-2, 1e-4, 1e-6)
BUDGETS = (10, 20, 40)
ACCURACY_LABELS = ("Two", "Four", "Six")
REASONS = {
    "accuracy": "по длине",
    "budget": "бюджет",
    "rounding": "округление",
    "grid_limit": "превышен лимит",
}
HEAD = ("$N_f$", "$L$", r"$\hat x$", "$E_x$", "$E_f$", "Остановка")


@dataclass(frozen=True)
class Case:
    label: str
    f: Function
    minimizers: Interval
    minimum: float

    def errors(self, result: Result) -> tuple[float, float]:
        left, right = self.minimizers
        return max(left - result.x, 0, result.x - right), result.fx - self.minimum


CASES = (
    Case("$f_1$", lambda x: x, (A, A), A),
    Case("$f_2$", lambda x: -x, (B, B), -B),
    Case("$f_3$", lambda x: (x - C)**2, (C, C), 0),
    Case("$f_4$", lambda x: abs(x - C), (C, C), 0),
    Case("$f_5$", lambda x: (x - C)**4, (C, C), 0),
    Case("$f_6$", lambda x: max(abs(x - C) - R, 0)**2, (C - R, C + R), 0),
)
SPECIAL = (
    Case("$f_0$", lambda x: 1.0, (A, B), 1),
    Case("$(x-2)^2$", lambda x: (x - B)**2, (B, B), 0),
)
NONUNIMODAL = Case("$g$", lambda x: min((x - 1.2)**2, (x + 0.8)**2 + 0.15), (1.2, 1.2), 0)


def _row(case: Case, result: Result):
    if result.x is None:
        nodes = f"$0\\ ({result.required_nodes:,})$".replace(",", r"\,")
        return [nodes, "--", "--", "--", "--", REASONS[result.reason]]
    return [result.nfev, number(result.length), number(result.x, 9),
            *(number(value) for value in case.errors(result)), REASONS[result.reason]]


def _style(axis: str, title: str = "", width: str = r".86\linewidth"):
    return rf"width={width},height=5.15cm,grid=major,title={{{title}}},{axis}"


def _contraction():
    f = CASES[2].f
    label = r"xlabel={Итерация $k$}"
    lengths, ratios = [], []
    for method, name, style in zip(METHODS[1:], NAMES[1:], STYLES[1:]):
        r = method(f, A, B, 1e-4)
        values = [B - A, *(s.after[1] - s.after[0] for s in r.history)]
        lengths.append((name, style, enumerate(values)))
        ratios.append((name, style, enumerate(y / x for x, y in zip(values, values[1:]))))
    return {
        "ContractionPlot": plot(_style(label + r",ymode=log,ylabel={$L_k$},legend pos=south west"), lengths),
        "RatioPlot": plot(_style(label + r",ylabel={$L_{k+1}/L_k$},ymin=.45,ymax=.79,legend pos=north west"), ratios),
    }


def _precision_and_budget():
    parts = {}
    precision_costs = {method: set() for method in METHODS}
    for eps, suffix in zip(ACCURACIES, ACCURACY_LABELS):
        rows = []
        for case in CASES:
            for method, name in zip(METHODS, NAMES):
                result = method(case.f, A, B, eps)
                rows.append([case.label, name, *_row(case, result)])
                if result.x is not None:
                    precision_costs[method].add((eps, result.nfev))
        parts["Accuracy" + suffix] = table(("Функция", "Метод", *HEAD), rows, "llrrrrrl")

    parts["SpecialTable"] = table(("Функция", "Метод", *HEAD), (
        (case.label, name, *_row(case, method(case.f, A, B, 1e-4)))
        for case in SPECIAL for method, name in zip(METHODS, NAMES)
    ), "llrrrrrl")
    parts["AccuracyCostPlot"] = plot(
        _style(r"xmode=log,ymode=log,x dir=reverse,xlabel={Требуемая точность $\varepsilon_x$},"
               r"ylabel={$N_f$},legend pos=north west"),
        [(name, style + ",only marks", sorted(precision_costs[method]))
         for method, name, style in zip(METHODS, NAMES, STYLES)]
        + [(r"Сетка, расчёт", "gray,only marks,mark=diamond", [(1e-6, 4_000_001)])],
    )

    for case, suffix in ((CASES[2], "Three"), (CASES[5], "Six")):
        rows = []
        measurements = {method: [] for method in METHODS}
        for budget in BUDGETS:
            for method, name in zip(METHODS, NAMES):
                result = method(case.f, A, B, budget=budget)
                rows.append([budget, name, *_row(case, result)])
                ex, ef = case.errors(result)
                measurements[method].append((result.nfev, result.length, ex or 1e-16, ef or 1e-32))
        parts["Budget" + suffix] = table(("$N$", "Метод", *HEAD), rows, "rlrrrrrl")
        for column, (key, ylabel) in enumerate((
            ("BudgetLength", "$L$"), ("BudgetError", "$E_x$"), ("BudgetValueError", "$E_f$")
        ), 1):
            axis = rf"ymode=log,xlabel={{$N_f$}},ylabel={{{ylabel}}},xtick={{10,20,40}},legend pos=north east"
            parts[key + suffix] = plot(_style(axis, case.label, r".48\linewidth"), [
                (name if suffix == "Three" else "", style, [(row[0], row[column]) for row in measurements[method]])
                for method, name, style in zip(METHODS, NAMES, STYLES)
            ])
    return parts


def _nonunimodality():
    case = NONUNIMODAL
    rows, losses, parts = [], [], {}
    for a, suffix in ((A, "Wide"), (0.5, "Narrow")):
        history_columns = []
        for method, name in zip(METHODS, NAMES):
            result = method(case.f, a, B, 1e-4)
            rows.append([_interval((a, B), 2), name, *_row(case, result)])
            if method is grid:
                continue
            history_columns.append([(a, B), *(s.after for s in result.history)])
            for k, step in enumerate(result.history, 1):
                if not step.after[0] <= 1.2 <= step.after[1]:
                    ((left, fl), (right, fr)) = step.probes
                    losses.append([name, k, number(left), number(right), number(fl),
                                   number(fr), _interval(step.after)])
                    break
        parts["History" + suffix] = table(("$k$", *NAMES[1:4]), (
            [k, *(_interval(trace[k]) if k < len(trace) else "--" for trace in history_columns)]
            for k in range(max(map(len, history_columns)))
        ))

        def points(function):
            return [(x, function(x)) for i in range(181) if (x := a + (B - a) * i / 180) <= B]

        parts["Function" + suffix] = plot(_style(
            r"xlabel={$x$},ylabel={$g(x)$},legend pos=north east", _interval((a, B), 2), r".48\linewidth"
        ), [
            (r"$g(x)$" if suffix == "Wide" else "", "blue,thick", points(case.f)),
            ("", "teal,only marks,mark=*", [(1.2, 0)]),
        ])
    parts["NonunimodalTable"] = table(("Отрезок", "Метод", *HEAD), rows, "llrrrrrl")
    parts["LossTable"] = table((
        "Метод", "$k$", "$c_k$", "$d_k$", "$g(c_k)$", "$g(d_k)$", "Новый отрезок"
    ), losses)
    return parts


def _interval(bounds, digits=8):
    return "$[" + ";".join(f"{x:.{digits}g}" for x in bounds) + "]$"


def _scaling():
    def sign(value):
        return (value > 0) - (value < 0)

    rows, witnesses = [], []
    for case, degree in ((CASES[2], 2), (CASES[4], 4)):
        for scale in (1e-12, 1, 10**12):
            for shift in (0, 10**16):
                result = golden(lambda x: scale * case.f(x) + shift, A, B, 1e-6)
                mismatches = []
                for k, step in enumerate(result.history, 1):
                    ((left, fl), (right, fr)) = step.probes
                    delta = ((Fraction(left) - Fraction(37, 100))**degree
                             - (Fraction(right) - Fraction(37, 100))**degree)
                    if sign(fl - fr) != sign(delta):
                        mismatches.append(k)
                        if len(mismatches) == 1:
                            witnesses.append([
                                case.label, number(scale), k, number(left, 8), number(right, 8),
                                number(float(delta)), number(fl - fr),
                            ])
                ex = abs(result.x - C)
                rows.append([
                    case.label, number(scale), number(shift), result.nfev, _interval(result.interval, 9),
                    number(result.x, 9), number(ex), number(case.f(result.x)),
                    number(result.fx - shift), len(mismatches),
                ])
    return {
        "ScalingTable": table((
            "$f$", "$A$", "$B$", "$N_f$", "$[a_k;b_k]$", r"$\hat x$", "$E_x$",
            "$E_f$", r"$\widetilde E_f$", r"$m$"
        ), rows),
        "ScaleWitness": table((
            "$f$", "$A$", "$k$", "$c_k$", "$d_k$", r"$f(c_k)-f(d_k)$",
            r"$\tilde f(c_k)-\tilde f(d_k)$"
        ), witnesses),
    }


def _brent():
    rows, traces = [], []
    for i in (2, 3, 4):
        case = CASES[i]
        for eps in ACCURACIES[1:]:
            for method, name in ((golden, NAMES[2]), (brent, NAMES[4])):
                result = method(case.f, A, B, eps)
                rows.append([case.label, number(eps), name, *_row(case, result)])
                if method is brent:
                    trace = "".join("P" if step.kind == "parabolic" else "G" for step in result.history)
                    traces.append([case.label, number(eps), trace.count("P"), trace.count("G"),
                                   r"\texttt{" + trace + "}"])
    return {
        "BrentTable": table(("Функция", r"$\varepsilon_x$", "Метод", *HEAD), rows, "lrlrrrrrl"),
        "BrentSteps": table(("$f$", r"$\varepsilon_x$", "$P$", "$G$", "Принятые шаги"), traces, "lrrrl"),
    }


def main():
    save(Path(__file__).with_name("results.tex"), **_contraction(), **_precision_and_budget(),
         **_nonunimodality(), **_scaling(), **_brent())
    print("lab2/results.tex")


if __name__ == "__main__":
    main()
