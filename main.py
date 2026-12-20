"""Knight Path Blitz solver.

For each board, find the minimum number of knight jumps from S to E
avoiding '#', or -1 when E is unreachable.

Method, chosen per board while it runs:
- A knight-adjacent S/E pair answers 1 at once, and an S or E with no
  open knight neighbour answers -1, before any search structure is built.
- Otherwise the whole frontier moves at once as bits of one big integer:
  each board row is padded with four blocked columns so a knight jump is
  a fixed bit shift and no jump can wrap onto a real square of another
  row.  This is very fast on open and dense boards, where the frontier
  is wide and the route is short.
- Deep knight mazes are the opposite shape: thousands of levels with a
  frontier of a few squares, where shifting a board-sized integer per
  level is wasteful.  When the first levels show that shape (large
  board, tiny frontier, few squares visited per level), the search
  switches to a plain level-by-level queue over a padded byte board,
  carrying the visited set and the current frontier across.
"""

import os
import sys

# '.' -> '1', '#' -> '0', 'S' -> '1', 'E' -> '1'; padding '0' stays '0'.
_TO_BITS = bytes.maketrans(b".#SE", b"1011")
_JUMPS = ((1, 2), (2, 1), (-1, 2), (-2, 1),
          (1, -2), (2, -1), (-1, -2), (-2, -1))


def _queue_finish(rows, width, raw_len, visited, frontier, depth):
    """Continue a narrow-frontier search with a queue on a byte board.

    ``visited`` and ``frontier`` are bit masks over the padded rows;
    ``depth`` is the distance of the frontier squares from S.
    """
    border = b"#" * width
    buf = bytearray(border * 2)
    for row in rows:
        buf += b"##" + row + b"##"
    buf += border * 2
    target = buf.find(69)  # 'E'

    def to_buf(bit_pos):
        idx = raw_len - 1 - bit_pos
        row, col = divmod(idx, width)
        return (row + 2) * width + col + 2

    rest = visited
    while rest:
        low = rest & -rest
        buf[to_buf(low.bit_length() - 1)] = 35  # '#'
        rest ^= low
    level = []
    rest = frontier
    while rest:
        low = rest & -rest
        level.append(to_buf(low.bit_length() - 1))
        rest ^= low

    a = 2 * width + 1
    b = 2 * width - 1
    c = width + 2
    f = width - 2
    offsets = (-a, -b, -c, -f, f, c, b, a)
    while level:
        depth += 1
        nxt = []
        append = nxt.append
        for pos in level:
            for off in offsets:
                q = pos + off
                if buf[q] != 35:
                    if q == target:
                        return depth
                    buf[q] = 35
                    append(q)
        level = nxt
    return -1


def solve_board(rows_count, cols, rows):
    width = cols + 4
    raw = b"0000".join(rows)
    raw_len = len(raw)
    s_idx = raw.find(83)  # 'S'
    e_idx = raw.find(69)  # 'E'
    s_row, s_col = divmod(s_idx, width)
    e_row, e_col = divmod(e_idx, width)

    if (abs(s_row - e_row), abs(s_col - e_col)) in ((1, 2), (2, 1)):
        return 1
    for row, col in ((s_row, s_col), (e_row, e_col)):
        for dr, dc in _JUMPS:
            nr, nc = row + dr, col + dc
            if 0 <= nr < rows_count and 0 <= nc < cols \
                    and raw[nr * width + nc] != 35:
                break
        else:
            return -1

    open_mask = int(raw.translate(_TO_BITS), 2)
    frontier = 1 << (raw_len - 1 - s_idx)
    e_bit = 1 << (raw_len - 1 - e_idx)
    avail = open_mask ^ frontier
    visited = frontier
    depth = 0
    two_rows = 2 * width
    while frontier:
        depth += 1
        # Jumps of two rows shift the frontier one column each way first,
        # jumps of one row shift it two columns; the four blocked padding
        # columns absorb every sideways spill before the row shift.
        side1 = (frontier << 1) | (frontier >> 1)
        side2 = (frontier << 2) | (frontier >> 2)
        frontier = (((side1 << two_rows) | (side1 >> two_rows)
                     | (side2 << width) | (side2 >> width)) & avail)
        if frontier & e_bit:
            return depth
        if not frontier:
            return -1
        avail ^= frontier
        visited |= frontier
        if depth in (16, 48) and raw_len >= 3000 \
                and frontier.bit_count() <= 12 \
                and visited.bit_count() <= 4 * depth + 16:
            return _queue_finish(rows, width, raw_len, visited,
                                 frontier, depth)
    return -1


def solve(data):
    tokens = data.split()
    if not tokens:
        return ""
    count = int(tokens[0])
    pos = 1
    answers = []
    for _ in range(count):
        rows_count = int(tokens[pos])
        cols = int(tokens[pos + 1])
        pos += 2
        rows = tokens[pos:pos + rows_count]
        pos += rows_count
        answers.append(str(solve_board(rows_count, cols, rows)))
    return "\n".join(answers) + "\n"


def main():
    if os.path.isdir("/input"):
        name = os.listdir("/input")[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        result = solve(data)
        os.makedirs("/output", exist_ok=True)
        out_name = name.rsplit(".", 1)[0] + ".out"
        with open(os.path.join("/output", out_name), "w") as fh:
            fh.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
