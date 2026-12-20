"""Exact certificate for the high-girth vertex colouring lemma and degree bounds.
Run with Python 3.10+ using only the standard library. No random simulation.
All interval endpoints are integers in units of 1/SCALE.  See the accompanying
manuscript for the tree recursion and the proof of the directed roundings.
"""
from math import comb, factorial

GRID = 4096
SCALE = GRID * 10**15
ONE_STEP = SCALE // GRID
LENGTH = 700
RADIUS = 710
INTERIOR = 16000
GIRTH = 38688


def rounded(n, d, upper):
    assert n >= 0 and d > 0
    return (n + (d - 1 if upper else 0)) // d


def format_interval(a, b):
    def endpoint(x, up):
        return str(rounded(10**9 * x, SCALE, up)).zfill(10)
    s, t = endpoint(a, False), endpoint(b, True)
    return "[" + s[:-9] + "." + s[-9:] + ", " + t[:-9] + "." + t[-9:] + "]"


def coefficients(children, tables, upper):
    """Coefficients by the total number of children coloured previously."""
    p = [SCALE] + [0]*children
    for phase in tables:
        q = [0]*(children+1)
        for j, x in enumerate(p):
            if not x:
                continue
            for k in range(1, children-j+1):
                q[j+k] += comb(children-j, k)*x*phase[upper][j][k]
        p = [rounded(y, SCALE, upper) for y in q]
    return p


def path_failure(degree, phases):
    n = degree-1
    tables = []
    v = [SCALE, SCALE]
    print("r =", degree, "a =", phases)
    for i in range(1, phases+1):
        A = [coefficients(n, tables, up) for up in (0, 1)]
        # F is cumulative in the lexicographic order of (m,u).
        F = [0, 0]
        samples = []
        for m in range(n+1):
            b = n-m
            assert 0 <= A[0][m] <= A[1][m]
            # The two one-step maps are increasing on [0,1].
            assert b*A[1][m] <= GRID*SCALE
            den = GRID*SCALE**b
            left, right = [], []
            if A[1][m] == 0:
                samples.append([[F[0]]*GRID, [F[1]]*GRID])
                continue
            for _ in range(GRID):
                left.append(F[0])
                for up in (0, 1):
                    shift = 0 if up else ONE_STEP
                    z = max(0, v[up] - F[up] - shift)
                    F[up] += rounded(A[up][m]*z**b, den, up)
                assert 0 <= F[0] <= F[1] <= SCALE
                right.append(F[1])
            samples.append([left, right])
        print("  c", i, " in ", format_interval(*F), sep="")
        table = []
        for up in (0, 1):
            c = F[up]
            mat = [[0]*(n+1) for _ in range(n+1)]
            for m in range(n+1):
                xs = samples[m][up]
                assert len(xs) == GRID and max(xs) <= c
                for k in range(1, n-m+1):
                    numerator = GRID*c**k - sum((c-x)**k for x in xs)
                    mat[m][k] = rounded(numerator, GRID*SCALE**(k-1), up)
            table.append(mat)
        tables.append(table)
        v = [v[0] - F[1], v[1] - F[0]]
        assert 0 <= v[0] <= v[1] <= SCALE
    bounds = []
    for up in (0, 1):
        d = degree-2
        p = coefficients(d, tables, up)
        value = sum(x*v[up]**(d-j)*SCALE**j for j, x in enumerate(p))
        bounds.append(rounded(value, SCALE**d, up))
    print("  path probability in", format_interval(*bounds))
    print("  (r-1) times probability in", format_interval(*(n*x for x in bounds)))
    assert 0 <= bounds[0] <= bounds[1]
    assert n*bounds[1]*100 < 79*SCALE
    return bounds


def localization():
    # Probability of a backward dependence chain with LENGTH same-round steps.
    assert 1000*9**4 * 216**LENGTH < factorial(LENGTH)
    assert RADIUS >= LENGTH+2*3+2
    assert INTERIOR+1+2*RADIUS+1 < GIRTH//2
    # 0.79 + (r-1)/1000 < 0.8.  The count includes the path itself.
    assert 3*(INTERIOR+2)**2*8**(2*RADIUS+2)*4**INTERIOR < 5**INTERIOR
    print("Local dependence tail < 1/1000 and the path local lemma holds.")


def all_degrees():
    # The cost for a part of capacity t is a vertex-colouring bound at degree t-1.
    cost = (0, 1, 2, 3, 3, 4, 4, 5, 5)
    assert 4*96*95 <= GIRTH
    for d in range(5, 97):
        blocks, rest = divmod(2*d-1, 9)
        colours = 5*blocks + cost[rest]
        used = d*colours+1
        target = d*d+(d//2)**2
        assert used <= target, d
        if d <= 18:
            print("  D=%2d  per matching=%2d   total=%3d   target=%3d" %
                  (d, colours, used, target))
    print("All integer cases 5 through 96 passed.")
    # For d>=97, compare (97d/96+2)(10d+35)/9 against (5d^2-2d)/4.
    # Multiply both sides by 864 to obtain 110d^2-5747d-6720 >= 0.
    a = 5*216 - 97*10
    b = 2*216 + 97*35 + 192*10
    c = 192*35
    assert (a, b, c) == (110, 5747, 6720)
    assert a > 0 and a*97**2-b*97-c > 0 and 2*a*97-b > 0
    print("All D >= 97 passed by the increasing quadratic bound.")



def check_quartic():
    """Enumerate the two sides of one first layer, including missing edges.
    The two centers can interact only across the root edge.  A side without
    a center has up to three branches.  Extra capacity gives a safe lower bound.
    """
    from itertools import product

    def expand(center, opposite):
        result = []
        for groups in product(range(3), repeat=3):
            # If present the central edge occupies a position in branch zero.
            if center and groups[0] > 1:
                continue
            d = center + sum(groups)
            inside = [[] for _ in range(3)]
            if center:
                inside[0].append(d-1+opposite)
            for j, s in enumerate(groups):
                inside[j].extend([s-1+center]*s)
            if any(t > 4 for branch in inside for t in branch):
                continue
            result.append((d, groups, [x for x in inside if x]))
        return result

    def count(branches, degrees):
        at = 0
        value = 0
        for br in branches:
            k = 0
            for v in br:
                t = degrees[at]-1-v
                if t < 0:
                    return None
                k = max(k, t)
                at += 1
            value += k+(k > 0)
        assert at == len(degrees)
        return value

    targets = ((0, 5, 4, 9, 8, 13, 12),
               (None, 5, 4, 6, 7, 6, None),
               (None, 4, 4, 5, 7, None, None))
    for i, (u, v) in enumerate(((0, 0), (1, 0), (1, 1))):
        row = [None]*7
        for d, _, br in expand(u, v):
            contribution = count(br, (5,)*d)
            if row[d] is None or row[d] > contribution:
                row[d] = contribution
        assert tuple(row) == targets[i]
        print("  branch row", i+1, row)

    valid = exceptional = 0
    for left, right in product(range(2), repeat=2):
        for dl, gl, bl in expand(left, right):
            for dr, gr, br in expand(right, left):
                d = dl+dr
                if d not in (4, 5, 6):
                    continue
                for seq in product((4, 5), repeat=d):
                    number = count(bl+br, seq)
                    if number is None:
                        continue
                    valid += 1
                    h = seq.count(5)
                    margin = (1+d+number) - (2*(d-4+h)+1)
                    if margin < 0:
                        exceptional += 1
                        assert d == h == 5 and margin == -1
                        assert (dl == 0 and right and gr == (0, 2, 2)) or (
                            dr == 0 and left and gl == (0, 2, 2))
    assert exceptional == 2
    print("  labelled layer data:", valid, "boundary cases:", exceptional)
    t = 11
    for _ in range(3):
        t = 8 + 3*t
    assert t == 401
    assert max(12-b+b*(7+4*t) for b in (5, 6)) == 9672
    assert 4*9672 <= GIRTH and GIRTH//2 > 85
    print("Quartic counting inequalities passed.")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O: assertions are part of this verifier.")
    path_failure(5, 2)
    path_failure(8, 3)
    localization()
    all_degrees()
    check_quartic()
    print("PASS")


if __name__ == "__main__":
    main()

