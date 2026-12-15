import pytest

from csv_total import total_column


def write(tmp_path, text):
    path = tmp_path / "data.csv"
    path.write_text(text, newline="")
    return str(path)


def test_sums_a_column(tmp_path):
    path = write(tmp_path, "name,amount\na,1\nb,2.5\nc,-0.5\n")
    assert total_column(path, "amount") == pytest.approx(3.0)


def test_picks_the_named_column(tmp_path):
    path = write(tmp_path, "qty,price,id\n2,10.25,7\n1,4.5,8\n")
    assert total_column(path, "price") == pytest.approx(14.75)
    assert total_column(path, "qty") == pytest.approx(3)
    assert total_column(path, "id") == pytest.approx(15)


def test_quoted_fields_with_commas(tmp_path):
    path = write(tmp_path, 'item,price\n"Widget, large",10.5\n"Gadget ""Pro""",4.5\n')
    assert total_column(path, "price") == pytest.approx(15.0)


def test_windows_line_endings_and_exponents(tmp_path):
    path = write(tmp_path, "x,y\r\n1,1e3\r\n2,2.5E-1\r\n")
    assert total_column(path, "y") == pytest.approx(1000.25)


def test_header_only(tmp_path):
    assert total_column(write(tmp_path, "a,b\n"), "a") == 0
