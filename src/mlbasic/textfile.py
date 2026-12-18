"""Writing and reading saved models as readable text, with no imports.

The format is the same as JSON for the values a model holds: dicts with
text keys, lists, text, numbers, true, false and null. It is written and
read here with plain loops, so saving works in stage 1.
"""


def write(value, indent=0):
    """Turn lists, dicts, text and numbers into readable text."""
    pad = "  " * indent
    inner = "  " * (indent + 1)
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:
            return '"nan"'
        if value in (float("inf"), float("-inf")):
            return '"inf"' if value > 0 else '"-inf"'
        return repr(value)
    if isinstance(value, str):
        return _quote(value)
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        if all(not isinstance(item, (list, tuple, dict)) for item in value):
            return "[" + ", ".join(write(item) for item in value) + "]"
        return "[\n" + ",\n".join(inner + write(item, indent + 1) for item in value) + "\n" + pad + "]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        parts = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("saved dicts need text keys")
            parts.append(f"{inner}{_quote(key)}: {write(item, indent + 1)}")
        return "{\n" + ",\n".join(parts) + "\n" + pad + "}"
    raise TypeError(f"cannot save a value of type {type(value).__name__}")


def _quote(text):
    out = ['"']
    for ch in text:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif ord(ch) < 32:
            out.append("\\u" + format(ord(ch), "04x"))
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


class _Reader:
    def __init__(self, text):
        self.text = text
        self.at = 0

    def fail(self, message):
        line = self.text.count("\n", 0, self.at) + 1
        raise ValueError(f"this model file is damaged near line {line}: {message}")

    def skip(self):
        while self.at < len(self.text) and self.text[self.at] in " \t\r\n":
            self.at += 1

    def value(self):
        self.skip()
        if self.at >= len(self.text):
            self.fail("it ends too early")
        ch = self.text[self.at]
        if ch == "{":
            return self.mapping()
        if ch == "[":
            return self.listing()
        if ch == '"':
            return self.string()
        for word, result in (("null", None), ("true", True), ("false", False)):
            if self.text.startswith(word, self.at):
                self.at += len(word)
                return result
        return self.number()

    def mapping(self):
        self.at += 1
        result = {}
        self.skip()
        if self.text[self.at] == "}":
            self.at += 1
            return result
        while True:
            self.skip()
            key = self.string()
            self.skip()
            if self.text[self.at] != ":":
                self.fail("expected ':'")
            self.at += 1
            result[key] = self.value()
            self.skip()
            if self.text[self.at] == ",":
                self.at += 1
                continue
            if self.text[self.at] == "}":
                self.at += 1
                return result
            self.fail("expected ',' or '}'")

    def listing(self):
        self.at += 1
        result = []
        self.skip()
        if self.text[self.at] == "]":
            self.at += 1
            return result
        while True:
            result.append(self.value())
            self.skip()
            if self.text[self.at] == ",":
                self.at += 1
                continue
            if self.text[self.at] == "]":
                self.at += 1
                return result
            self.fail("expected ',' or ']'")

    def string(self):
        if self.text[self.at] != '"':
            self.fail("expected text in quotes")
        self.at += 1
        out = []
        while True:
            if self.at >= len(self.text):
                self.fail("text is not closed")
            ch = self.text[self.at]
            if ch == '"':
                self.at += 1
                break
            if ch == "\\":
                code = self.text[self.at + 1]
                if code == "u":
                    out.append(chr(int(self.text[self.at + 2 : self.at + 6], 16)))
                    self.at += 6
                    continue
                out.append({"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "/": "/"}.get(code, code))
                self.at += 2
                continue
            out.append(ch)
            self.at += 1
        text = "".join(out)
        return {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}.get(text, text)

    def number(self):
        start = self.at
        while self.at < len(self.text) and self.text[self.at] in "+-0123456789.eE":
            self.at += 1
        piece = self.text[start : self.at]
        if not piece:
            self.fail(f"unexpected {self.text[start]!r}")
        try:
            return int(piece)
        except ValueError:
            return float(piece)


def read(text):
    """Turn saved text back into lists, dicts, text and numbers."""
    reader = _Reader(text)
    result = reader.value()
    reader.skip()
    if reader.at != len(text):
        reader.fail("there is extra text at the end")
    return result
