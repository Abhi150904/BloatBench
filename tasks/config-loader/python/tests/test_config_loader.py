from config_loader import load_config


def load(tmp_path, text):
    path = tmp_path / "app.env"
    path.write_text(text, newline="")
    return load_config(str(path))


def test_settings_are_loaded_as_strings(tmp_path):
    text = "HOST=localhost\nPORT=8080\nDEBUG=true\n"
    assert load(tmp_path, text) == {"HOST": "localhost", "PORT": "8080", "DEBUG": "true"}


def test_blank_lines_and_comments_are_ignored(tmp_path):
    text = "# app settings\n\nNAME=demo\n   \n   # indented comment\nMODE=fast\n"
    assert load(tmp_path, text) == {"NAME": "demo", "MODE": "fast"}


def test_whitespace_is_stripped(tmp_path):
    assert load(tmp_path, "  KEY  =  some value  \n\tTAB\t=\tx\t\n") == {
        "KEY": "some value",
        "TAB": "x",
    }


def test_values_may_contain_equals_signs(tmp_path):
    text = "URL=https://x.test/?a=1&b=2\nEXPR=a==b\n"
    assert load(tmp_path, text) == {"URL": "https://x.test/?a=1&b=2", "EXPR": "a==b"}


def test_empty_values_keys_keep_case_and_later_lines_win(tmp_path):
    text = "Token=\nlevel=1\nLEVEL=2\nlevel=3\n"
    assert load(tmp_path, text) == {"Token": "", "level": "3", "LEVEL": "2"}


def test_windows_line_endings_and_no_final_newline(tmp_path):
    assert load(tmp_path, "A=1\r\n\r\n# c\r\nB=2") == {"A": "1", "B": "2"}


def test_empty_file(tmp_path):
    assert load(tmp_path, "") == {}
