"""Minimal BibTeX reading and writing (standard library only)."""
import re, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIB = HERE / "papers.bib"

def parse(text):
    """Return a list of dicts with keys 'type', 'key' and the lower-cased fields."""
    entries, i = [], 0
    while True:
        m = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,").search(text, i)
        if not m:
            return entries
        entry, i = {"type": m.group(1).lower(), "key": m.group(2)}, m.end()
        while True:
            f = re.compile(r"\s*([\w-]+)\s*=\s*").match(text, i)
            if not f:
                break
            i = f.end()
            if text[i] in '{"':
                opening, depth, j = text[i], 0, i
                while True:
                    j += 1
                    c = text[j]
                    if c == "{":
                        depth += 1
                    elif c == "}" and opening == "{" and depth == 0:
                        break
                    elif c == "}":
                        depth -= 1
                    elif c == '"' and opening == '"' and depth == 0 and text[j - 1] != "\\":
                        break
                value, i = text[i + 1:j], j + 1
            else:
                g = re.compile(r"[^,}\n]*").match(text, i)
                value, i = g.group(0), g.end()
            entry[f.group(1).lower()] = " ".join(value.split())
            i = re.compile(r"\s*,?").match(text, i).end()
        entries.append(entry)

def load():
    return parse(BIB.read_text(encoding="utf8"))

def dump_entry(entry):
    lines = [f"@{entry['type']}{{{entry['key']},"]
    lines += [f"  {k} = {{{v}}}," for k, v in entry.items() if k not in ("type", "key")]
    return "\n".join(lines) + "\n}\n"

ACCENTS = {"'": "\u0301", "`": "\u0300", '"': "\u0308", "^": "\u0302", "~": "\u0303",
           "c": "\u0327", "v": "\u030c", "u": "\u0306", "=": "\u0304", ".": "\u0307", "H": "\u030b"}
LETTERS = {"o": "ø", "O": "Ø", "l": "ł", "L": "Ł", "ss": "ß", "i": "i", "ae": "æ", "AA": "Å", "aa": "å"}

def plain(s):
    """LaTeX markup to readable Unicode, enough for names and titles."""
    s = re.sub(r"\\([`'\"^~=.])\s*\{?\\?([A-Za-z])\}?", lambda m: m.group(2) + ACCENTS[m.group(1)], s)
    s = re.sub(r"\\([cvuH])(?:\s+|\{)\\?([A-Za-z])\}?", lambda m: m.group(2) + ACCENTS[m.group(1)], s)
    s = re.sub(r"\\(ss|ae|aa|AA|o|O|l|L|i)(?![A-Za-z])\s*", lambda m: LETTERS[m.group(1)], s)
    s = s.replace("``", "“").replace("''", "”").replace("--", "–").replace("\\&", "&")
    s = re.sub(r"[{}$\\]", "", s).replace("~", " ")
    return unicodedata.normalize("NFC", " ".join(s.split()))
