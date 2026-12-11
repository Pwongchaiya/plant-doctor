"""Fix repo-only links in the built docs site, then check every internal link.

Usage: python tests/check_site.py <site folder>. Exits with an error on a broken link.
"""
import re
import sys
from pathlib import Path
from urllib.parse import unquote

BASE = "/plant-doctor/"
REPO = "https://github.com/Pwongchaiya/plant-doctor/blob/main/"
PRIVATE = ("PLAN", "poster-deck")


def fix(html):
    """Take page HTML. Return it with .md and ../src links that work on the site."""
    html = re.sub(r'href="(?:\.\./)+src/', f'href="{REPO}src/', html)
    html = re.sub(r'href="((?:\.\./)*)README\.md', r'href="\1index.html', html)
    return re.sub(r'href="((?!https?:)[^"#]+)\.md(?=["#])', r'href="\1.html', html)


def _has_anchor(html, anchor):
    """Take page HTML and an anchor. Return True if the page has that id, or routes hashes in JS."""
    # ponytail: a page with a hashchange handler owns its hashes (tabs, #case/step), so trust it.
    return f'id="{anchor}"' in html or "hashchange" in html


def broken_links(site):
    """Take the site folder. Return a list of "page: link" strings that do not resolve."""
    bad = []
    for page in site.rglob("*.html"):
        # Comments and scripts hold example text, not links.
        html = re.sub(r"<!--.*?-->|<script.*?</script>", "", page.read_text("utf-8"), flags=re.S)
        for link in re.findall(r'(?:href|src)="([^"]+)"', html):
            if re.match(r"(?:[a-z]+:|//)", link):
                continue
            path, _, anchor = unquote(link).split("?")[0].partition("#")
            if not path:
                target = page
            elif path.startswith("/"):
                target = site / path.removeprefix(BASE).lstrip("/")
            else:
                target = page.parent / path
            if target.is_dir():
                target /= "index.html"
            if not target.is_file():
                bad.append(f"{page.name}: {link}")
            elif anchor and not _has_anchor(target.read_text("utf-8"), anchor):
                bad.append(f"{page.name}: {link} (no such heading)")
    return bad


if __name__ == "__main__" and len(sys.argv) == 1:
    assert _has_anchor('<h2 id="a">', "a") and not _has_anchor("<h2>", "a")
    assert _has_anchor('<script>addEventListener("hashchange", f)</script>', "tab")
    print("self-check passed")

if __name__ == "__main__" and len(sys.argv) > 1:
    site = Path(sys.argv[1])
    pages = list(site.rglob("*.html"))
    assert len(pages) >= 10, f"expected at least 10 pages, found {len(pages)}"
    for page in pages:
        page.write_text(fix(page.read_text("utf-8")), "utf-8", newline="\n")
    leaked = [p.name for p in site.rglob("*") if any(word in p.name for word in PRIVATE)]
    assert not leaked, f"these files must not be on the site: {leaked}"
    bad = broken_links(site)
    assert not bad, "broken links:\n" + "\n".join(bad)
    print(f"{len(pages)} pages, all internal links work")
