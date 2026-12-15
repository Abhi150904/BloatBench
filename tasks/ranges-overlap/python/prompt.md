`ranges_overlap(a_start, a_end, b_start, b_end)` in `ranges.py` should say whether the closed ranges `[a_start, a_end]` and `[b_start, b_end]` share at least one point.

It is wrong when the ranges only touch at an end: `ranges_overlap(1, 5, 5, 9)` returns `False`, but both ranges contain 5. Fix it.
