"""Code normalisation applied before feature extraction, in training and in the service."""

MIN_CODE_CHARS = 50


def prepare(code: str, language: str) -> str:
    """Unify line endings, drop a byte order mark and realign a snippet cut from a class."""
    code = code.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    return realign_cut_snippet(code, language)


def _indent(line: str) -> str:
    return line[:len(line) - len(line.lstrip(" \t"))]


def realign_cut_snippet(code: str, language: str) -> str:
    """Shift back the body of a snippet cut out of a deeper scope.

    Function-level extracts (DroidCollection's TheVault part) strip the first line but
    keep the class-level indentation of the rest, which would read as deep indentation.
    In brace languages the closing brace goes back to the first line's column; elsewhere
    the body keeps one level. Shallow shifts are left alone: they are usually style
    (chained calls, continuation lines), not a cut.
    """
    lines = code.split("\n")
    body = [line for line in lines[1:] if line.strip()]
    if not body or not lines[0].strip() or _indent(lines[0]):
        return code
    prefix = _indent(body[0])
    for line in body[1:]:
        indent = _indent(line)
        while not indent.startswith(prefix):
            prefix = prefix[:-1]
    if not prefix:
        return code
    width = len(prefix.expandtabs(4))
    if language != "python" and body[-1].lstrip().startswith("}"):
        if width < 4:
            return code
    else:
        # Without a closing brace the true depth is unknown: only a body two or more
        # levels deep is a cut, and it keeps one level.
        if width < 8:
            return code
        level = "\t" if prefix.startswith("\t") else "    "
        prefix = prefix[:len(prefix) - len(level)]
    cut = len(prefix)
    return "\n".join([lines[0]] + [line[cut:] if line.strip() else line.lstrip(" \t")
                                   for line in lines[1:]])
