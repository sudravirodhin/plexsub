#!/usr/bin/env python3
"""Generate a compact .cache/codebase_index.md map with Shared Helpers & Duplicate Radar."""

from __future__ import annotations

import argparse
import collections
import fnmatch
import os
import re
import sys

SOURCE_EXTS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".lua",
    ".rs",
    ".go",
    ".cs",
    ".ps1",
    ".c",
    ".cpp",
    ".cc",
    ".h",
    ".hpp",
}

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".cache",
    "node_modules",
    "target",
    "dist",
    "build",
    "out",
    ".next",
    ".venv",
    "venv",
    "__pycache__",
    "vendor",
    "third_party",
    "models",
    "tools",
}

HELPER_PATH_HINT = re.compile(
    r"(?:^|/)(?:utils?|helpers?|shared|common|lib|core|config|models|sync|db)(?:/|_|\.)",
    re.I,
)

LIFECYCLE_EXPORTS = {
    "init",
    "setup",
    "reset",
    "clear",
    "clearcache",
    "create",
    "destroy",
    "show",
    "hide",
    "toggle",
    "isvalid",
    "isalive",
    "isshowing",
    "update",
    "tick",
    "sync",
    "render",
    "draw",
    "ensureui",
    "main",
    "new",
}

LUA_EXPORT_RE = re.compile(
    r"^\s*(?:local\s+)?function\s+((?:[A-Za-z_]\w*[.:])?[A-Za-z_]\w+)\s*\("
    r"|^\s*([A-Z]\w*\.[A-Za-z_]\w+)\s*="
)
PY_SYM_RE = re.compile(r"^(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)\s*[:(]")
JS_SYM_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?"
    r"(?:function|class|interface|type)\s+([A-Za-z_$][\w$]*)\b"
    r"|^\s*export\s+(?:const|let)\s+([A-Za-z_$][\w$]*)\s*="
)
RS_SYM_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait)\s+([A-Za-z_]\w*)\b"
)
GO_SYM_RE = re.compile(
    r"^\s*func\s+(?:\([^)]*\)\s+)?([A-Za-z_]\w*)\s*\("
    r"|^\s*type\s+([A-Za-z_]\w*)\s+(?:struct|interface)\b"
)
PS_SYM_RE = re.compile(r"^\s*function\s+([A-Za-z_][\w-]*)\b")
C_SYM_RE = re.compile(r"^(?:[\w:*&<>]+\s+)+([A-Za-z_]\w*)\s*\([^;]*$")


def load_ignore_globs(root: str) -> list[str]:
    """Load ignore patterns from <root>/.ignore."""
    p = os.path.join(root, ".ignore")
    if not os.path.isfile(p):
        return []
    globs: list[str] = []
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip().rstrip("/")
            if s and not s.startswith("#"):
                globs.append(s)
    return globs


def is_excluded(rel: str, globs: list[str]) -> bool:
    """Return True if normalized relative path matches any ignore glob."""
    for g in globs:
        if (
            fnmatch.fnmatch(rel, g)
            or fnmatch.fnmatch(os.path.basename(rel), g)
            or rel.startswith(g + "/")
        ):
            return True
    return False


def _match_symbol(raw: str, ext: str) -> str | None:
    if ext == ".lua":
        m = LUA_EXPORT_RE.match(raw)
        if m:
            cand = m.group(1) or m.group(2)
            if cand and (not raw.lstrip().startswith("local ") or "." in cand or ":" in cand):
                return cand
        return None
    if ext == ".py":
        m = PY_SYM_RE.match(raw)
        return m.group(1) if (m and not m.group(1).startswith("_")) else None
    if ext in (".ts", ".tsx", ".js", ".jsx"):
        m = JS_SYM_RE.match(raw)
        return (m.group(1) or m.group(2)) if m else None
    if ext == ".rs":
        m = RS_SYM_RE.match(raw)
        return m.group(1) if m else None
    if ext == ".go":
        m = GO_SYM_RE.match(raw)
        return (m.group(1) or m.group(2)) if m else None
    if ext == ".ps1":
        m = PS_SYM_RE.match(raw)
        return m.group(1) if m else None
    if ext in (".c", ".cpp", ".cc", ".h", ".hpp", ".cs"):
        m = C_SYM_RE.match(raw)
        if m and m.group(1) not in ("if", "for", "while", "switch", "catch"):
            return m.group(1)
    return None


def extract_module_info(path: str, ext: str) -> tuple[int, list[tuple[str, int]]]:
    """Return line count and public (symbol, line_number) pairs for a source module."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return 0, []

    syms: list[tuple[str, int]] = []
    seen: set[str] = set()
    for ln, raw in enumerate(lines, 1):
        s = raw.strip()
        if not s or s.startswith(("--", "//", "#", "/*")):
            continue
        name = _match_symbol(raw, ext)
        if name and name not in seen:
            seen.add(name)
            syms.append((name, ln))
    return len(lines), syms


def detect_src_dirs(root: str, src_arg: str) -> list[str]:
    """Resolve source directories from --src or standard repo roots."""
    candidates = (
        [os.path.abspath(os.path.join(root, s.strip())) for s in src_arg.split(",") if s.strip()]
        if src_arg
        else [
            os.path.join(root, c)
            for c in ("src", "app", "lib", "pkg", "cmd", "scripts", "Scripts")
        ]
    )
    found: list[str] = []
    seen_dirs: set[str] = set()
    for path in candidates:
        norm = os.path.normcase(os.path.realpath(path))
        if norm not in seen_dirs and os.path.isdir(path):
            seen_dirs.add(norm)
            found.append(path)
    return found or [root]


def render_markdown(
    modules: list[tuple[str, int, list[tuple[str, int]]]],
    max_per_mod: int,
    max_dups: int,
) -> str:
    """Format Shared Helpers, Duplicate Symbol Radar, and Module Map into Markdown."""
    total_loc = sum(loc for _, loc, _ in modules)
    lines = [
        "# Codebase Index",
        (
            f"Auto-generated map of `{len(modules)}` source files ({total_loc:,} LOC). "
            "Read target `sym:Line` slices instead of whole files; reuse **Shared Helpers** "
            "before adding new utilities."
        ),
        "",
        "## 1. Shared Helpers & Canonical Utilities",
    ]

    helpers = [m for m in modules if HELPER_PATH_HINT.search(m[0]) and m[2]]
    if not helpers:
        lines.append("- *(none matched helper/shared/config/models/sync/db paths)*")
    else:
        for rel, loc, syms in helpers:
            fmt = ", ".join(f"`{s}:{ln}`" for s, ln in syms[:max_per_mod])
            if len(syms) > max_per_mod:
                fmt += f" *(+{len(syms) - max_per_mod})*"
            lines.append(f"- `{rel}` ({loc}L): {fmt}")

    bare_map: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    for rel, _, syms in modules:
        for sym, ln in syms:
            bare = sym.split(".")[-1].split(":")[-1]
            if (
                len(bare) >= 4
                and bare.lower() not in LIFECYCLE_EXPORTS
                and not bare.startswith(("call_", "_call_"))
            ):
                bare_map[bare].append((rel, ln))

    dups = [
        (len({r for r, _ in locs}), sym, locs)
        for sym, locs in bare_map.items()
        if len({r for r, _ in locs}) >= 2
    ]
    dups.sort(key=lambda x: (-x[0], x[1].lower()))

    lines.extend(["", "## 2. Duplicate Symbol Radar (Consolidation Candidates)"])
    if not dups:
        lines.append("- *(no non-lifecycle cross-module symbol duplicates detected)*")
    else:
        for cnt, sym, locs in dups[:max_dups]:
            loc_str = ", ".join(f"`{r}:{ln}`" for r, ln in locs[:4])
            if len(locs) > 4:
                loc_str += f" (+{len(locs) - 4})"
            lines.append(f"- `{sym}` ({cnt}x): {loc_str}")

    lines.extend(["", "## 3. Module Map"])
    for rel, loc, syms in modules:
        if syms:
            fmt = ", ".join(f"`{s}:{ln}`" for s, ln in syms[:max_per_mod])
            if len(syms) > max_per_mod:
                fmt += f" *(+{len(syms) - max_per_mod})*"
            lines.append(f"- `{rel}` ({loc}L): {fmt}")
        else:
            lines.append(f"- `{rel}` ({loc}L)")

    return "\n".join(lines) + "\n"


def main() -> int:
    """CLI entrypoint generating .cache/codebase_index.md within byte budget."""
    ap = argparse.ArgumentParser(description="Generate a compact .cache/codebase_index.md.")
    ap.add_argument("--root", default=".", help="Repository root")
    ap.add_argument(
        "--src", default="", help="Comma-separated source subdirs (auto-detected if omitted)"
    )
    ap.add_argument(
        "--out", default="", help="Output markdown path (default <root>/.cache/codebase_index.md)"
    )
    ap.add_argument(
        "--max-bytes", type=int, default=8000, help="Target byte cap (auto-compacts exports)"
    )
    ap.add_argument("--exclude", default="", help="Extra comma-separated fnmatch exclusions")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(f"Error: root not found: {root}", file=sys.stderr)
        return 1

    out_path = (
        os.path.abspath(args.out) if args.out else os.path.join(root, ".cache", "codebase_index.md")
    )
    ignores = load_ignore_globs(root)
    if args.exclude:
        ignores.extend(e.strip() for e in args.exclude.split(",") if e.strip())

    scan_dirs = detect_src_dirs(root, args.src)
    modules: list[tuple[str, int, list[tuple[str, int]]]] = []
    seen_paths: set[str] = set()

    for sdir in scan_dirs:
        for cur_dir, dirnames, filenames in os.walk(sdir):
            dirnames[:] = sorted(
                d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
            )
            for fn in sorted(filenames):
                ext = os.path.splitext(fn)[1].lower()
                if ext not in SOURCE_EXTS or fn.endswith((".min.js", ".min.css")):
                    continue
                fp = os.path.join(cur_dir, fn)
                norm_fp = os.path.normcase(os.path.realpath(fp))
                if norm_fp in seen_paths:
                    continue
                rel = os.path.relpath(fp, root).replace("\\", "/")
                if is_excluded(rel, ignores):
                    continue
                seen_paths.add(norm_fp)
                loc, syms = extract_module_info(fp, ext)
                modules.append((rel, loc, syms))

    modules.sort(key=lambda m: m[0])

    md = ""
    for cap_syms, cap_dups in ((20, 15), (12, 12), (8, 10), (5, 8), (3, 6)):
        md = render_markdown(modules, cap_syms, cap_dups)
        if len(md.encode("utf-8")) <= args.max_bytes:
            break

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(md.encode("utf-8"))

    b = os.path.getsize(out_path)
    print(f"Wrote {out_path} ({b} bytes / ~{(b + 3) // 4} tok, {len(modules)} modules)")
    if b > args.max_bytes:
        print(
            f"Warning: {b} bytes exceeds --max-bytes={args.max_bytes}; split or narrow --src.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
