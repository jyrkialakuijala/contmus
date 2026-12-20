"""Splitting a text into paragraphs and sentences (no model, no downloads)."""
import re

ABBREV = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|st|inc|ltd|co|corp|no|nos|sec|art|para|fig|eq|ref|vs|v|al|etc|e\.g|i\.e|cf|approx|"
                    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|u\.s|u\.k|ph\.d)|\b[A-Za-z])\.$", re.I)
END = re.compile(r"(?<=[.!?;])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])")

END_LOWER = re.compile(r"(?<=[.!?;])[\"')\]]*\s+(?=[\"'(\[]*[a-z0-9])")


def paragraphs(text):
    """Blocks separated by blank lines; without any, lines, if they average at least 80 characters."""
    p = [q.strip() for q in re.split(r"\n\s*\n", text) if q.strip()]
    if len(p) < 2:
        q = [r.strip() for r in text.split("\n") if r.strip()]
        if len(q) > 1 and sum(map(len, q)) / len(q) >= 80:
            p = q
    return p or [text]


def sentences(par, least=3):
    """Sentences of a paragraph; pieces under `least` words are joined to the sentence before."""
    out, a = [], 0
    lower = len(par) > 40 and par == par.lower()        # lowercased data (patents): no capital to look for
    for m in (END_LOWER if lower else END).finditer(par):
        if ABBREV.search(par[a:m.start()]):
            continue
        out.append(par[a:m.start()].strip())
        a = m.end()
    out.append(par[a:].strip())
    res = []
    for s in filter(None, out):
        if res and len(s.split()) < least:
            res[-1] += " " + s
        else:
            res.append(s)
    return res or [par]
