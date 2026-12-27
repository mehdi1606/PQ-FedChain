"""Shared helpers for the project's verification tools (stdlib + PyYAML only)."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

# Windows consoles default to a legacy code page; force UTF-8 so reports with
# arrows, Cyrillic look-alikes etc. never crash a tool.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parent.parent

# Claim statuses (see standards/STATUS_TAXONOMY.md)
STATUSES = {
    "VALIDATED_RESULT",
    "LITERATURE_FINDING",
    "ANALYTICAL_ARGUMENT",
    "PROPOSED_METHOD",
    "HYPOTHESIS",
    "LIMITATION",
    "FUTURE_WORK",
}

# Registry statuses that allow a reference to be cited
CITABLE_REF_STATUSES = {"VERIFIED", "URL_CHECKED"}

DEFAULT_FORBIDDEN_PHRASES = [
    "quantum-proof",
    "quantum proof",
    "unbreakable",
    "fully secure",
    "guarantees privacy",
    "guarantee privacy",
    "unhackable",
    "revolutionary",
]


def load_yaml(path: Path, default=None):
    try:
        import yaml  # type: ignore
    except ImportError:  # pragma: no cover
        sys.exit("PyYAML is required: pip install pyyaml")
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return default if data is None else data


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(root: Path = ROOT) -> dict:
    return load_yaml(root / "config" / "project.yaml", default={}) or {}


def forbidden_phrases(cfg: dict) -> list[str]:
    extra = (cfg.get("qa") or {}).get("forbidden_phrases") or []
    return sorted(set(DEFAULT_FORBIDDEN_PHRASES) | {p.lower() for p in extra})


# ---------------------------------------------------------------- LaTeX helpers

_COMMENT_RE = re.compile(r"(?<!\\)%.*$")


def strip_tex_comment(line: str) -> str:
    """Remove an unescaped % comment from one line."""
    return _COMMENT_RE.sub("", line)


def tex_comment(line: str) -> str:
    m = _COMMENT_RE.search(line)
    return m.group(0) if m else ""


def iter_tex_files(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out.extend(sorted(x for x in p.rglob("*.tex") if "build" not in x.parts))
        elif p.suffix == ".tex" and p.exists():
            out.append(p)
    return out


_INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")


def flatten_tex(main: Path, _seen: set | None = None) -> str:
    """Return main.tex with \\input/\\include files inlined (recursively)."""
    seen = _seen or set()
    main = main.resolve()
    if main in seen or not main.exists():
        return ""
    seen.add(main)
    text = main.read_text(encoding="utf-8")

    def repl(m: re.Match) -> str:
        name = m.group(1).strip()
        cand = (main.parent / name)
        if cand.suffix != ".tex":
            cand = cand.with_suffix(".tex")
        return flatten_tex(cand, seen) if cand.exists() else m.group(0)

    lines = []
    for line in text.splitlines():
        code = strip_tex_comment(line)
        if _INPUT_RE.search(code):
            lines.append(_INPUT_RE.sub(repl, code) + tex_comment(line))
        else:
            lines.append(line)
    return "\n".join(lines)


CITE_RE = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}")
RESULT_RE = re.compile(r"\\result\{([^}]*)\}")
CLAIM_MARK_RE = re.compile(r"%@claim\s+(C-[A-Za-z0-9_-]+(?:\s*,\s*C-[A-Za-z0-9_-]+)*)")


RESULT_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def flatten_results(d, prefix: str = "") -> dict:
    """Flatten nested results.json into {key: leaf}; a dict with "value" is a leaf."""
    out: dict = {}
    if isinstance(d, dict) and "value" in d and not any(isinstance(v, dict) for v in d.values()):
        return {prefix.rstrip("_"): d}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten_results(v, f"{prefix}{k}_"))
    else:
        out[prefix.rstrip("_")] = d
    return out


def cite_keys(text: str) -> list[str]:
    keys: list[str] = []
    for m in CITE_RE.finditer(text):
        keys.extend(k.strip() for k in m.group(1).split(",") if k.strip())
    return keys


# ---------------------------------------------------------------- BibTeX parsing

def parse_bibtex(text: str) -> dict[str, dict]:
    """Minimal BibTeX parser: returns {key: {"ENTRYTYPE": t, field: value}}.

    Handles brace- or quote-delimited values with nested braces and bare numbers.
    Skips @comment, @preamble and @string blocks.
    """
    entries: dict[str, dict] = {}
    i, n = 0, len(text)
    while True:
        at = text.find("@", i)
        if at < 0:
            break
        m = re.match(r"@\s*([A-Za-z]+)\s*([{(])", text[at:])
        if not m:
            i = at + 1
            continue
        etype = m.group(1).lower()
        open_ch = m.group(2)
        close_ch = "}" if open_ch == "{" else ")"
        j = at + m.end()
        # find matching close
        depth, k = 1, j
        while k < n and depth:
            c = text[k]
            if c == open_ch and (k == 0 or text[k - 1] != "\\"):
                depth += 1
            elif c == close_ch and (k == 0 or text[k - 1] != "\\"):
                depth -= 1
            k += 1
        body = text[j:k - 1]
        i = k
        if etype in {"comment", "preamble", "string"}:
            continue
        comma = body.find(",")
        if comma < 0:
            continue
        key = body[:comma].strip()
        fields = _parse_fields(body[comma + 1:])
        fields["ENTRYTYPE"] = etype
        entries[key] = fields
    return entries


def _parse_fields(s: str) -> dict:
    fields: dict[str, str] = {}
    i, n = 0, len(s)
    while i < n:
        m = re.match(r"\s*,?\s*([A-Za-z_\-:]+)\s*=\s*", s[i:])
        if not m:
            break
        name = m.group(1).lower()
        i += m.end()
        if i >= n:
            break
        if s[i] == "{":
            depth, j = 1, i + 1
            while j < n and depth:
                if s[j] == "{" and s[j - 1] != "\\":
                    depth += 1
                elif s[j] == "}" and s[j - 1] != "\\":
                    depth -= 1
                j += 1
            value = s[i + 1:j - 1]
            i = j
        elif s[i] == '"':
            j = i + 1
            depth = 0
            while j < n:
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                elif s[j] == '"' and depth == 0 and s[j - 1] != "\\":
                    break
                j += 1
            value = s[i + 1:j]
            i = j + 1
        else:
            m2 = re.match(r"([^,}\s]+)", s[i:])
            value = m2.group(1) if m2 else ""
            i += len(value)
        fields[name] = re.sub(r"\s+", " ", value).strip()
    return fields


def entry_fingerprint(fields: dict) -> str:
    keep = {k: v for k, v in fields.items() if k in {
        "title", "author", "year", "doi", "eprint", "url", "journal", "booktitle",
        "volume", "number", "pages", "publisher"}}
    return sha256_text(json.dumps(keep, sort_keys=True))


def normalize_title(t: str) -> str:
    t = re.sub(r"\\[a-zA-Z]+\s*", " ", t or "")
    t = t.replace("{", "").replace("}", "")
    t = re.sub(r"[^0-9a-zA-Z]+", " ", t).lower()
    return re.sub(r"\s+", " ", t).strip()


def first_author_family(author_field: str) -> str:
    import unicodedata
    if not author_field:
        return ""
    first = re.split(r"\s+and\s+", author_field)[0].strip()
    first = first.replace("{", "").replace("}", "")
    family = first.split(",")[0].strip() if "," in first else first.split()[-1] if first.split() else ""
    family = unicodedata.normalize("NFKD", family).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", family.lower())


def ascii_fold(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())
