from detector.prepare import prepare


def test_unifies_line_endings_and_drops_bom():
    assert prepare("\ufeffa = 1\r\nb = 2\rc = 3", "python") == "a = 1\nb = 2\nc = 3"


def test_realigns_a_method_cut_out_of_a_class():
    cut = "bool Equals(X x)\n        {\n            return x;\n        }"
    assert prepare(cut, "csharp") == "bool Equals(X x)\n{\n    return x;\n}"


def test_leaves_ordinary_code_alone():
    code = "def f():\n    if x:\n        return 1\n    return 2"
    assert prepare(code, "python") == code
