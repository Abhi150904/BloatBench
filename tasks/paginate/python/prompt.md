`paginate(items, page, size)` in `pagination.py` should return the items on page `page` when showing `size` items per page, with pages numbered from 1.

It returns the wrong items: `paginate(list(range(10)), 1, 3)` gives `[3, 4, 5]` instead of `[0, 1, 2]`, and the last page, `[9]`, can never be reached. Fix it.
