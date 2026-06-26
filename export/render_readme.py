#!/usr/bin/env python3
"""Render the project READMEs -> standalone, styled HTML (GitHub-like, offline)."""
import markdown

P = "/Users/jasonwan1/Work/code/stylus-nanogpt"

CSS = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0; background: #f6f8fa; }
.md {
  max-width: 880px; margin: 0 auto; padding: 48px 44px 80px;
  background: #ffffff; color: #1f2328; line-height: 1.6;
  font: 16px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  border-left: 1px solid #d0d7de; border-right: 1px solid #d0d7de; min-height: 100vh;
}
.md h1, .md h2 { border-bottom: 1px solid #d8dee4; padding-bottom: .3em; margin-top: 1.6em; }
.md h1 { font-size: 2em; margin-top: .2em; }
.md h2 { font-size: 1.5em; }
.md h3 { font-size: 1.25em; margin-top: 1.4em; }
.md a { color: #0969da; text-decoration: none; }
.md a:hover { text-decoration: underline; }
.md code {
  font: 13px/1.45 ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
  background: rgba(129,139,152,.18); padding: .2em .4em; border-radius: 6px;
}
.md pre {
  background: #f6f8fa; padding: 16px; border-radius: 8px; overflow-x: auto;
  border: 1px solid #d0d7de; line-height: 1.45;
}
.md pre code { background: none; padding: 0; font-size: 12.5px; }
.md table { border-collapse: collapse; margin: 1em 0; display: block; overflow-x: auto; }
.md th, .md td { border: 1px solid #d0d7de; padding: 7px 13px; text-align: left; }
.md th { background: #f6f8fa; font-weight: 600; }
.md tr:nth-child(2n) td { background: #f6f8fa; }
.md blockquote {
  margin: 1em 0; padding: 0 1em; color: #59636e; border-left: .25em solid #d0d7de;
}
.md hr { border: 0; border-top: 1px solid #d8dee4; margin: 2em 0; }
.md ul, .md ol { padding-left: 2em; }
.md li { margin: .25em 0; }
@media (prefers-color-scheme: dark) {
  body { background: #010409; }
  .md { background: #0d1117; color: #e6edf3; border-color: #30363d; }
  .md h1, .md h2 { border-color: #21262d; }
  .md a { color: #4493f8; }
  .md code { background: rgba(110,118,129,.4); }
  .md pre, .md th { background: #161b22; border-color: #30363d; }
  .md pre { border-color: #30363d; }
  .md td, .md th { border-color: #30363d; }
  .md tr:nth-child(2n) td { background: #161b22; }
  .md blockquote { color: #9198a1; border-color: #30363d; }
  .md hr { border-color: #21262d; }
}
"""


def render(md_rel, html_rel, title):
    body = markdown.markdown(
        open(f"{P}/{md_rel}").read(),
        extensions=["tables", "fenced_code", "sane_lists", "toc"],
    )
    html = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{title}</title><style>" + CSS + "</style></head>"
        "<body><article class='md'>" + body + "</article></body></html>"
    )
    open(f"{P}/{html_rel}", "w").write(html)
    print(f"wrote {P}/{html_rel} ({len(html):,} bytes)")


render("README.md", "README.html", "stylus-nanogpt")
render("benchmark-compare/README.md", "benchmark-compare/README.html", "stylus-nanogpt — benchmarks")
render("benchmark-compare/solana/README.md", "benchmark-compare/solana/README.html", "solana-nanogpt")
