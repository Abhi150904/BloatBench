VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def roman_to_int(s: str) -> int:
    values = [VALUES[c] for c in s]
    return sum(-v if v < next_ else v for v, next_ in zip(values, values[1:] + [0]))
