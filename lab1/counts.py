from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction

Point = tuple[int, int, int]
CountFunction = Callable[[int, int, int], int]
SAMPLE_SIZE = 500


def _naive(a: int, b: int, c: int, exponents: Iterable[int]) -> int:
    count = 0
    for y in exponents:
        residue = 1
        for _ in range(y):
            residue = residue * a % b
        count += residue == c
    return count


def count_naive(a: int, b: int, c: int) -> int:
    return _naive(a, b, c, range(b))


def count_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in range(b))


def count_iter(a: int, b: int, c: int) -> int:
    residue = 1
    count = int(c == residue)
    for _ in range(1, b):
        residue = residue * a % b
        count += residue == c
    return count


def sample(b: int) -> set[int]:
    return {i * (b - 1) // (SAMPLE_SIZE - 1) for i in range(SAMPLE_SIZE)}


def count_sp_naive(a: int, b: int, c: int) -> int:
    return _naive(a, b, c, sample(b))


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in sample(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    exponents = sample(b)
    residue = 1
    count = int(c == residue)
    for y in range(1, b):
        residue = residue * a % b
        count += y in exponents and residue == c
    return count


def neighbors(p: Point) -> Iterator[tuple[str, Point]]:
    a, b, c = p
    for shift in (-1, 1):
        yield f"a{shift:+d}", ((a + shift) % b, b, c)
        yield f"c{shift:+d}", (a, b, (c + shift) % b)
        modulus = b + shift
        if modulus >= 2:
            yield f"b{shift:+d}", (a % modulus, modulus, c % modulus)


def sensitivity(p: Point, q: Point, before: int, after: int) -> Fraction:
    change = max(Fraction(abs(y - x), max(abs(x), 1)) for x, y in zip(p, q))
    return Fraction(abs(after - before), max(before, 1)) / change if change else Fraction(0)


def condition(p: Point, counter: CountFunction = count_iter) -> Fraction:
    before = counter(*p)
    return max(sensitivity(p, q, before, counter(*q)) for _, q in neighbors(p))
