# /// script
# requires-python = ">=3.12"
# dependencies = ["skills-ref==0.1.1", "markdown-it-py==4.4.0", "mdit-py-plugins==0.5.0"]
# ///
"""Validate the project guides and exercise the cluster runner without a scheduler."""

import argparse
import subprocess
import sys
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

import skills_ref
from markdown_it import MarkdownIt
from mdit_py_plugins.anchors import anchors_plugin
from mdit_py_plugins.front_matter import front_matter_plugin

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".agents/skills"
MARKDOWN = MarkdownIt().enable("table").use(front_matter_plugin).use(anchors_plugin, max_level=6)


@cache
def tokens(page: Path):
    return MARKDOWN.parse(page.read_text(encoding="utf-8"))


def check_links(page: Path) -> int:
    count = 0
    for block in tokens(page):
        for item in block.children or ():
            link = item.attrGet("href") or item.attrGet("src")
            if not link:
                continue
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (page.parent / unquote(url.path)).resolve() if url.path else page
            where = f"{page.relative_to(ROOT)}:{block.map[0] + 1}"
            if not target.is_relative_to(ROOT) or not target.exists():
                sys.exit(f"{where}: broken local link {link}")
            fragment = unquote(url.fragment)
            if fragment and target.suffix == ".md" and not any(t.attrGet("id") == fragment for t in tokens(target)):
                sys.exit(f"{where}: missing heading in {link}")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills-only", action="store_true", help="skip the CMake and CTest smoke check")
    args = parser.parse_args()

    skills = sorted(path for path in SKILLS.glob("*") if path.is_dir())
    if not skills:
        sys.exit("No skills found in .agents/skills")
    for skill in skills:
        if errors := skills_ref.validate(skill):
            sys.exit(f"{skill.name}: {'; '.join(errors)}")
        page = skill / "SKILL.md"
        if not page.is_file() or not any(token.type != "front_matter" for token in tokens(page)):
            sys.exit(f"{skill.name}: missing or empty SKILL.md body")
    skills_ref.to_prompt(skills)
    links = check_links(ROOT / "AGENTS.md") + sum(check_links(page) for page in sorted(SKILLS.rglob("*.md")))
    print(f"Validated {len(skills)} skills and {links} local links.", flush=True)
    if not args.skills_only:
        subprocess.run(["bash", SKILLS / "atomiverse-cluster/scripts/check_jobs.sh"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
