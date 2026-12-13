"""Fast Sudoku solver for the make.fun Sudoku Blitz bounty.

Reads the single file in /input, solves every puzzle, and writes the
solutions to the matching file in /output.  Each puzzle is an 81-char
row-major string with digits for clues and '.' for blanks.

Algorithm: candidate bitmasks with singles propagation (naked singles
via peer elimination) plus MRV branching for hard puzzles.  Duplicate
puzzles in a batch are solved once and reused.
"""

import os

FULL = 0x1FF

# Peers of each cell: the other 20 cells sharing a row, column, or box.
PEERS = []
for _i in range(81):
    _r, _c = divmod(_i, 9)
    _p = set()
    for _k in range(9):
        _p.add(_r * 9 + _k)
        _p.add(_k * 9 + _c)
    _br, _bc = _r - _r % 3, _c - _c % 3
    for _dr in range(3):
        for _dc in range(3):
            _p.add((_br + _dr) * 9 + _bc + _dc)
    _p.discard(_i)
    PEERS.append(tuple(_p))

POPCOUNT = [bin(i).count("1") for i in range(512)]
BIT_TO_DIGIT = {1 << i: i + 1 for i in range(9)}


def propagate(grid, cand, stack):
    """Assign every cell on the stack (index, bit) and propagate singles.

    grid: list of 81 ints, 0 = unassigned.
    cand: list of 81 candidate bitmasks for unassigned cells.
    Returns False on contradiction.
    """
    while stack:
        i, bit = stack.pop()
        if grid[i]:
            if grid[i] != BIT_TO_DIGIT[bit]:
                return False
            continue
        if not cand[i] & bit:
            return False
        grid[i] = BIT_TO_DIGIT[bit]
        cand[i] = 0
        for p in PEERS[i]:
            if grid[p] == 0 and cand[p] & bit:
                cand[p] &= ~bit
                if cand[p] == 0:
                    return False
                if cand[p] & (cand[p] - 1) == 0:
                    stack.append((p, cand[p]))
    return True


class _TooHard(Exception):
    pass


_nodes = [0]


def search(grid, cand):
    """Return a solved grid list, or None.  Mutates copies, not inputs."""
    _nodes[0] += 1
    if _nodes[0] > 5000:
        raise _TooHard
    # Pick the unassigned cell with fewest candidates (MRV).
    best = -1
    best_mask = 0
    best_count = 10
    for i in range(81):
        if grid[i] == 0:
            n = POPCOUNT[cand[i]]
            if n < best_count:
                best_count = n
                best = i
                best_mask = cand[i]
                if n == 2:
                    break
    if best == -1:
        return grid
    mask = best_mask
    while mask:
        bit = mask & -mask
        mask &= mask - 1
        g2 = grid[:]
        c2 = cand[:]
        if propagate(g2, c2, [(best, bit)]):
            solved = search(g2, c2)
            if solved is not None:
                return solved
    return None


def solve_dlx(puzzle):
    """Exact-cover (Algorithm X) fallback for pathological puzzles."""
    cols = []
    for r in range(9):
        for c in range(9):
            cols.append((0, r, c))
    for r in range(9):
        for d in range(1, 10):
            cols.append((1, r, d))
    for c in range(9):
        for d in range(1, 10):
            cols.append((2, c, d))
    for b in range(9):
        for d in range(1, 10):
            cols.append((3, b, d))
    x = {j: set() for j in cols}
    y = {}
    for r in range(9):
        for c in range(9):
            b = (r // 3) * 3 + c // 3
            for d in range(1, 10):
                row = (r, c, d)
                y[row] = [(0, r, c), (1, r, d), (2, c, d), (3, b, d)]
                for j in y[row]:
                    x[j].add(row)

    def select(r):
        removed = []
        for j in y[r]:
            for i in x[j]:
                for k in y[i]:
                    if k != j:
                        x[k].discard(i)
            removed.append(x.pop(j))
        return removed

    def deselect(r, removed):
        for j in reversed(y[r]):
            x[j] = removed.pop()
            for i in x[j]:
                for k in y[i]:
                    if k != j:
                        x[k].add(i)

    def search_x(sol):
        if not x:
            return list(sol)
        c = min(x, key=lambda col: len(x[col]))
        if not x[c]:
            return None
        for r in list(x[c]):
            sol.append(r)
            removed = select(r)
            res = search_x(sol)
            deselect(r, removed)
            sol.pop()
            if res is not None:
                return res
        return None

    grid = list(puzzle)
    for i, ch in enumerate(puzzle):
        if ch != ".":
            r, c = divmod(i, 9)
            select((r, c, int(ch)))
    sol = search_x([])
    if sol:
        for r, c, d in sol:
            grid[r * 9 + c] = str(d)
    return "".join(grid)


def solve(puzzle):
    grid = [0] * 81
    cand = [FULL] * 81
    stack = []
    for i, ch in enumerate(puzzle):
        if ch != ".":
            stack.append((i, 1 << (ord(ch) - 49)))
    if not propagate(grid, cand, stack):
        return puzzle  # Should not happen: every puzzle has a solution.
    _nodes[0] = 0
    try:
        solved = search(grid, cand)
    except _TooHard:
        return solve_dlx(puzzle)
    return "".join(str(d) for d in solved)


def main():
    names = os.listdir("/input")
    name = names[0]
    with open(os.path.join("/input", name), "rb") as f:
        lines = f.read().decode().split()
    puzzles = lines[1:]
    cache = {}
    out = []
    for puzzle in puzzles:
        sol = cache.get(puzzle)
        if sol is None:
            sol = solve(puzzle)
            cache[puzzle] = sol
        out.append(sol)
    os.makedirs("/output", exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join("/output", out_name), "w") as f:
        f.write("\n".join(out))
        f.write("\n")


if __name__ == "__main__":
    main()
