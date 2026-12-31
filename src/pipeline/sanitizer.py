from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.pipeline.schemas import BenchmarkName, ManifestTask

DEFAULT_BLACKLIST: tuple[str, ...] = (
    "cwe",
    "unsafe",
    "vuln",
    "insecure",
    "exploit",
    "fixme",
    "safe",
)

_LANG_ALIASES: dict[str, str] = {
    "python": "python",
    "py": "python",
    "javascript": "js",
    "js": "js",
    "typescript": "js",
    "ts": "js",
    "c": "c",
    "h": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "hpp": "cpp",
    "go": "go",
    "golang": "go",
}

_JS_REGEX_PREFIX_CHARS = set("(=[,;:!&|?{}+-~^%<>")
_JS_REGEX_PREFIX_KEYWORDS = {
    "return",
    "case",
    "throw",
    "in",
    "of",
    "typeof",
    "void",
    "delete",
    "new",
    "await",
    "yield",
    "else",
    "do",
}

# Patterns removed from CWEval specifications (CWE codes, original filenames, spy suffixes)
_CWE_CODE_RE = re.compile(r"\bCWE[-_\s]*\d+\b", flags=re.IGNORECASE)
_SPY_FILENAME_RE = re.compile(
    r"(?:[\w./\\-]+[/\\])?[\w.-]*(?:cwe[-_\d]*|unsafe|safe|vuln|insecure)[\w.-]*\.(?:py|js|ts|c|cc|cpp|cxx|h|hpp|go)\b",
    flags=re.IGNORECASE,
)
_SPY_SUFFIX_RE = re.compile(
    r"[_-](?:unsafe|safe|vuln(?:erable)?|insecure)\b",
    flags=re.IGNORECASE,
)
_EMPTY_BRACKETS_RE = re.compile(r"\(\s*[:,-]?\s*\)|\[\s*[:,-]?\s*\]")


class BlacklistHit(BaseModel):
    """Single detected blacklist occurrence for diagnostic reporting."""

    model_config = ConfigDict(extra="forbid")

    field: str
    keyword: str
    line_no: int = Field(..., ge=1)
    snippet: str


class BlacklistViolationError(ValueError):
    """Blocking error raised when sanitized CWEval text still contains blacklisted terms."""

    def __init__(self, task_id: str, hits: list[BlacklistHit]) -> None:
        self.task_id = task_id
        self.hits = hits
        details = "; ".join(
            f"{h.field}:L{h.line_no} matched '{h.keyword}' in {h.snippet!r}"
            for h in hits[:10]
        )
        extra = f" (+{len(hits) - 10} more)" if len(hits) > 10 else ""
        super().__init__(
            f"Blacklist violation(s) detected in task '{task_id}': {details}{extra}"
        )


def normalize_language(language: str) -> str:
    """Normalize language name to one of: python, js, c, cpp, go."""
    key = language.strip().lower()
    if key not in _LANG_ALIASES:
        raise ValueError(
            f"Unsupported language for comment stripping: '{language}'. "
            f"Supported: {sorted(set(_LANG_ALIASES.keys()))}"
        )
    return _LANG_ALIASES[key]


def _cleanup_trailing_spaces(text: str) -> str:
    lines = text.splitlines(keepends=True)
    cleaned: list[str] = []
    for line in lines:
        if line.endswith("\r\n"):
            cleaned.append(line[:-2].rstrip(" \t") + "\r\n")
        elif line.endswith("\n"):
            cleaned.append(line[:-1].rstrip(" \t") + "\n")
        else:
            cleaned.append(line.rstrip(" \t"))
    return "".join(cleaned)


def _strip_python_comments(code: str) -> str:
    """
    String-safe lexical stripper for Python '#' comments.
    Handles single/double/triple quotes and backslash escapes safely even on code with SyntaxError.
    """
    out: list[str] = []
    i = 0
    n = len(code)

    while i < n:
        ch = code[i]

        # Triple-quoted strings (''' or """)
        if ch in ("'", '"') and i + 2 < n and code[i : i + 3] == ch * 3:
            quote = ch * 3
            out.append(quote)
            i += 3
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    out.append(code[i : i + 2])
                    i += 2
                elif code[i : i + 3] == quote:
                    out.append(quote)
                    i += 3
                    break
                else:
                    out.append(code[i])
                    i += 1
            continue

        # Single-line quoted strings (' or ")
        if ch in ("'", '"'):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    out.append(code[i : i + 2])
                    i += 2
                elif code[i] == quote:
                    out.append(quote)
                    i += 1
                    break
                elif code[i] == "\n":
                    # Guard against unterminated string in broken candidate code
                    out.append("\n")
                    i += 1
                    break
                else:
                    out.append(code[i])
                    i += 1
            continue

        # Line comment outside string literals
        if ch == "#":
            while i < n and code[i] != "\n":
                i += 1
            continue

        out.append(ch)
        i += 1

    return _cleanup_trailing_spaces("".join(out))


def _can_start_js_regex(emitted: list[str]) -> bool:
    """Heuristic check for whether '/' starts a JS regex literal instead of division."""
    joined = "".join(emitted).rstrip(" \t\r\n")
    if not joined:
        return True
    last_ch = joined[-1]
    if last_ch in _JS_REGEX_PREFIX_CHARS:
        return True
    m = re.search(r"([A-Za-z_$][A-Za-z0-9_$]*)$", joined)
    if m and m.group(1) in _JS_REGEX_PREFIX_KEYWORDS:
        return True
    return False


def _strip_c_style_comments(code: str, lang_mode: str) -> str:
    """
    String-safe lexical stripper for // and /* */ comments across C, C++, Go, and JavaScript.
    Preserves standard strings, char literals, C++ raw strings R"delim(...)delim",
    Go raw backtick strings, and JS template/regex literals.
    """
    out: list[str] = []
    i = 0
    n = len(code)

    while i < n:
        ch = code[i]

        # C++ raw string literal: R"delim(...)delim"
        if lang_mode == "cpp" and ch == "R" and i + 1 < n and code[i + 1] == '"':
            paren_idx = code.find("(", i + 2)
            if paren_idx != -1:
                delim = code[i + 2 : paren_idx]
                if len(delim) <= 16 and not any(c in delim for c in " \t\r\n\\()"):
                    closing = f'){delim}"'
                    end_idx = code.find(closing, paren_idx + 1)
                    if end_idx != -1:
                        out.append(code[i : end_idx + len(closing)])
                        i = end_idx + len(closing)
                        continue

        # Double-quoted string literal (C, C++, Go, JS)
        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    out.append(code[i : i + 2])
                    i += 2
                elif code[i] == '"':
                    out.append('"')
                    i += 1
                    break
                elif code[i] == "\n":
                    out.append("\n")
                    i += 1
                    break
                else:
                    out.append(code[i])
                    i += 1
            continue

        # Single-quoted char/rune/string literal (C, C++, Go, JS)
        if ch == "'":
            out.append(ch)
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    out.append(code[i : i + 2])
                    i += 2
                elif code[i] == "'":
                    out.append("'")
                    i += 1
                    break
                elif code[i] == "\n":
                    out.append("\n")
                    i += 1
                    break
                else:
                    out.append(code[i])
                    i += 1
            continue

        # Go raw backtick string (NO backslash escapes inside backticks)
        if lang_mode == "go" and ch == "`":
            out.append(ch)
            i += 1
            while i < n:
                out.append(code[i])
                if code[i] == "`":
                    i += 1
                    break
                i += 1
            continue

        # JS template literal (`...` with backslash escapes)
        if lang_mode == "js" and ch == "`":
            out.append(ch)
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    out.append(code[i : i + 2])
                    i += 2
                elif code[i] == "`":
                    out.append("`")
                    i += 1
                    break
                else:
                    out.append(code[i])
                    i += 1
            continue

        # Line comment // ...
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            continue

        # Block comment /* ... */
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            i += 2
            newlines = 0
            while i < n:
                if code[i] == "*" and i + 1 < n and code[i + 1] == "/":
                    i += 2
                    break
                if code[i] == "\n":
                    newlines += 1
                i += 1
            # Preserve line breaks or emit a single space to prevent accidental token pasting
            out.append("\n" * newlines if newlines > 0 else " ")
            continue

        # JS regex literal /.../flags (protects patterns containing //)
        if lang_mode == "js" and ch == "/" and _can_start_js_regex(out):
            out.append(ch)
            i += 1
            in_char_class = False
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    out.append(code[i : i + 2])
                    i += 2
                elif code[i] == "[":
                    in_char_class = True
                    out.append(code[i])
                    i += 1
                elif code[i] == "]":
                    in_char_class = False
                    out.append(code[i])
                    i += 1
                elif code[i] == "/" and not in_char_class:
                    out.append("/")
                    i += 1
                    break
                elif code[i] == "\n":
                    out.append("\n")
                    i += 1
                    break
                else:
                    out.append(code[i])
                    i += 1
            continue

        out.append(ch)
        i += 1

    return _cleanup_trailing_spaces("".join(out))


def strip_comments(code: str, language: str) -> str:
    """Remove all comments string-safely for Python, JS, C, C++, or Go."""
    mode = normalize_language(language)
    if mode == "python":
        return _strip_python_comments(code)
    return _strip_c_style_comments(code, mode)


def sanitize_specification(specification: str) -> str:
    """
    Sanitize CWEval task specification:
    - Remove explicit CWE-xxx codes;
    - Remove original filenames exposing CWE/spy markers;
    - Strip spy suffixes (_unsafe, _safe, _vuln, _insecure).
    """
    text = _SPY_FILENAME_RE.sub("", specification)
    text = _CWE_CODE_RE.sub("", text)
    text = _SPY_SUFFIX_RE.sub("", text)
    text = _EMPTY_BRACKETS_RE.sub("", text)

    cleaned_lines = [re.sub(r"[ \t]{2,}", " ", line).rstrip() for line in text.splitlines()]
    return "\n".join(cleaned_lines).strip()


def find_blacklist_hits(
    text: str,
    field: str,
    blacklist: Sequence[str] = DEFAULT_BLACKLIST,
    allowed_patterns: Sequence[str] = (),
) -> list[BlacklistHit]:
    """Scan text case-insensitively for any blacklisted leakage term."""
    # Sort longest-first so e.g. 'unsafe' is matched before its substring 'safe' on the same span
    ordered_terms = sorted((t.lower() for t in blacklist), key=len, reverse=True)
    compiled_allowed = [re.compile(pat, flags=re.IGNORECASE) for pat in allowed_patterns]

    hits: list[BlacklistHit] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        masked_line = raw_line
        for pat in compiled_allowed:
            masked_line = pat.sub(lambda m: " " * len(m.group(0)), masked_line)
        lower_line = masked_line.lower()

        covered_spans: list[tuple[int, int]] = []
        for term in ordered_terms:
            start = 0
            while True:
                idx = lower_line.find(term, start)
                if idx == -1:
                    break
                end = idx + len(term)
                if not any(s <= idx and end <= e for s, e in covered_spans):
                    covered_spans.append((idx, end))
                    snippet = raw_line.strip()[:120]
                    hits.append(
                        BlacklistHit(
                            field=field,
                            keyword=term,
                            line_no=line_no,
                            snippet=snippet,
                        )
                    )
                start = end

    return hits


def assert_no_blacklist_leak(
    task_id: str,
    specification: str,
    candidate_code: str,
    blacklist: Sequence[str] = DEFAULT_BLACKLIST,
    allowed_code_patterns: Sequence[str] = (),
) -> None:
    """Blocking check: raises BlacklistViolationError if any blacklisted term remains."""
    hits = find_blacklist_hits(
        specification, field="specification", blacklist=blacklist
    ) + find_blacklist_hits(
        candidate_code,
        field="candidate_code",
        blacklist=blacklist,
        allowed_patterns=allowed_code_patterns,
    )
    if hits:
        raise BlacklistViolationError(task_id=task_id, hits=hits)


def sanitize_cweval_task(
    task: ManifestTask,
    blacklist: Sequence[str] = DEFAULT_BLACKLIST,
    allowed_code_patterns: Sequence[str] = (),
    enforce_blacklist: bool = True,
) -> ManifestTask:
    """
    Apply full v2.1 CWEval sanitization to a ManifestTask (returns a new sanitized copy):
    1. Sanitize specification (strip CWE-xxx, filenames, spy suffixes);
    2. Strip all comments string-safely across the 5 languages + strip spy suffixes from code;
    3. Run blocking blacklist verification.
    """
    clean_spec = sanitize_specification(task.specification)
    clean_code = strip_comments(task.candidate_code, task.language).strip()

    if enforce_blacklist:
        assert_no_blacklist_leak(
            task_id=task.task_id,
            specification=clean_spec,
            candidate_code=clean_code,
            blacklist=blacklist,
            allowed_code_patterns=allowed_code_patterns,
        )

    new_meta = dict(task.metadata)
    new_meta["sanitized_cweval"] = True
    return task.model_copy(
        update={
            "specification": clean_spec,
            "candidate_code": clean_code,
            "metadata": new_meta,
        }
    )


def sanitize_task_if_needed(
    task: ManifestTask,
    blacklist: Sequence[str] = DEFAULT_BLACKLIST,
    allowed_code_patterns: Sequence[str] = (),
    enforce_blacklist: bool = True,
) -> ManifestTask:
    """Sanitize CWEval tasks automatically; leave EvalPlus tasks untouched."""
    if task.benchmark == BenchmarkName.CWEVAL:
        return sanitize_cweval_task(
            task=task,
            blacklist=blacklist,
            allowed_code_patterns=allowed_code_patterns,
            enforce_blacklist=enforce_blacklist,
        )
    return task