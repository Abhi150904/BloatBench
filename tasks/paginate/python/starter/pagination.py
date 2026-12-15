def paginate(items: list, page: int, size: int) -> list:
    """The items on `page` (numbered from 1), showing `size` items per page."""
    start = page * size
    return items[start : start + size]
