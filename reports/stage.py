#!/usr/bin/env python3
"""Zero-dependency build & staging script for Zeroberry Technical Reports.

Reads `reports/manifest.json`, renders the `/reports/` index page from entries
with `"published": true`, and optionally stages ONLY published reports + shared
static assets into a target directory (e.g., `web/app/dist/reports`) for GitHub
Pages deployment.

Draft reports (either omitted from `manifest.json` or marked `"published": false`)
can be freely committed to `master` and previewed locally via:
    python3 -m http.server 8765 --directory reports
without ever being published or linked on `zeroberry.jezng.com/reports/`.

Usage:
    # Refresh committed reports/index.html locally after updating manifest.json
    python3 reports/stage.py --render-index

    # Stage ONLY published reports into GitHub Pages output
    python3 reports/stage.py --out web/app/dist/reports
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = REPORTS_DIR / "manifest.json"
SHARED_DIR = REPORTS_DIR / "shared"
CSS_VERSION = "9"

# Files/directories inside a report folder that are published as static assets.
# Markdown notes (BRIEF.md, OUTLINE.md, AGENTS.md, etc.) and dotfiles are never copied.
PUBLISHED_EXTENSIONS = {
    ".html",
    ".css",
    ".js",
    ".mjs",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".json",
    ".woff2",
}


def load_manifest() -> list[dict]:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    reports = data.get("reports", [])
    if not isinstance(reports, list):
        raise ValueError("manifest.json must contain a 'reports' list")
    return reports


def render_index_html(published: list[dict]) -> str:
    cards: list[str] = []
    for r in published:
        slug = r["slug"]
        num = html.escape(str(r.get("number", "")))
        title = html.escape(r["title"])
        subtitle = html.escape(r.get("subtitle", ""))
        summary = html.escape(r.get("summary", ""))
        date = html.escape(r.get("date", ""))
        topics = html.escape(r.get("topics", ""))

        meta_parts = []
        if num:
            meta_parts.append(f'<span class="report-card-num">Report {num}</span>')
        if date:
            meta_parts.append(f"<span>{date}</span>")
        if topics:
            meta_parts.append('<span class="byline-sep">&middot;</span>')
            meta_parts.append(f"<span>{topics}</span>")
        meta_html = "\n            ".join(meta_parts)

        subtitle_html = (
            f'\n          <p class="report-card-subtitle">{subtitle}</p>'
            if subtitle
            else ""
        )
        summary_html = (
            f'\n          <p class="report-card-summary">{summary}</p>'
            if summary
            else ""
        )

        cards.append(
            f"""      <li>
        <a class="report-card" href="./{html.escape(slug)}/">
          <div class="report-card-meta">
            {meta_html}
          </div>
          <h2 class="report-card-title">{title}</h2>{subtitle_html}{summary_html}
          <span class="report-card-cta">Read report &rarr;</span>
        </a>
      </li>"""
        )

    cards_html = "\n".join(cards)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Zeroberry — Technical Reports</title>
  <link rel="icon" type="image/svg+xml" href="./shared/zeroberry-logo.svg" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link
    href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap"
    rel="stylesheet"
  />
  <link rel="stylesheet" href="./shared/styles.css?v={CSS_VERSION}" />
</head>
<body>
  <nav class="site-nav" aria-label="Site navigation">
    <a class="site-brand" href="../">
      <img class="brand-logo" src="./shared/zeroberry-logo.svg" alt="" width="24" height="24" />
      Zeroberry
    </a>
    <div class="site-nav-right">
      <a class="site-meta-pill" href="../">Play Demo</a>
      <a
        class="site-repo-link"
        href="https://github.com/int3/zeroberry"
        target="_blank"
        rel="noopener"
        aria-label="Zeroberry repository on GitHub"
      >
        <svg class="github-icon" viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true">
          <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8Z"/>
        </svg>
        <span>GitHub</span>
      </a>
    </div>
  </nav>

  <header class="article-header" id="top">
    <p class="article-kicker">Zeroberry</p>
    <h1 class="article-title">Technical Reports</h1>
    <p class="article-subtitle">
      Architecture, reinforcement learning, and systems engineering notes from building a
      zero-prior neural crossword engine
    </p>
  </header>

  <main class="reports-index-main">
    <ul class="reports-list">
{cards_html}
    </ul>

    <footer class="article-footer">
      <span>Zeroberry · Technical Reports</span>
      <span>Strictly zero-prior self-play</span>
    </footer>
  </main>

  <script>
    window.goatcounter = {{
      path: function (p) {{
        return location.host + p;
      }},
    }};
  </script>
  <script
    data-goatcounter="https://jezng.goatcounter.com/count"
    async
    src="//gc.zgo.at/count.js"
  ></script>
</body>
</html>
"""


def copy_static_tree(src: Path, dst: Path) -> int:
    count = 0
    for item in sorted(src.rglob("*")):
        rel = item.relative_to(src)
        if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        if item.is_dir():
            continue
        if item.suffix.lower() not in PUBLISHED_EXTENSIONS:
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
        count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage published Zeroberry technical reports.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Target output directory (e.g., web/app/dist/reports) to stage published reports.",
    )
    parser.add_argument(
        "--render-index",
        action="store_true",
        help="Regenerate committed reports/index.html from manifest.json.",
    )
    args = parser.parse_args(argv)

    if not args.out and not args.render_index:
        parser.error("Specify --out <dir> and/or --render-index")

    entries = load_manifest()
    published = [r for r in entries if r.get("published") is True]
    drafts = [r["slug"] for r in entries if not r.get("published")]

    # Validate published entries exist
    for r in published:
        slug = r["slug"]
        report_dir = REPORTS_DIR / slug
        if not (report_dir / "index.html").is_file():
            print(f"ERROR: published report '{slug}' missing {report_dir / 'index.html'}", file=sys.stderr)
            return 1

    index_html = render_index_html(published)

    if args.render_index:
        (REPORTS_DIR / "index.html").write_text(index_html, encoding="utf-8")
        print(f"Rendered {REPORTS_DIR / 'index.html'} ({len(published)} published report(s))")

    if args.out is not None:
        out_dir = args.out.resolve()
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        (out_dir / "index.html").write_text(index_html, encoding="utf-8")
        shared_n = copy_static_tree(SHARED_DIR, out_dir / "shared")

        total_files = 1 + shared_n
        for r in published:
            slug = r["slug"]
            n = copy_static_tree(REPORTS_DIR / slug, out_dir / slug)
            total_files += n
            print(f"Staged published report: /reports/{slug}/ ({n} file(s))")

        # Also note any unlisted report directories on disk that were intentionally skipped
        known_slugs = {r["slug"] for r in entries}
        unlisted = sorted(
            p.name
            for p in REPORTS_DIR.iterdir()
            if p.is_dir() and p.name not in {"shared", "__pycache__"} and not p.name.startswith(".") and p.name not in known_slugs
        )
        skipped = drafts + unlisted
        if skipped:
            print(f"Skipped unpublished draft(s): {', '.join(skipped)}")
        print(f"Done: staged {total_files} file(s) into {out_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
