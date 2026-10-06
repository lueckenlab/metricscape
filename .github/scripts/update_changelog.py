"""Add the PR that produced a commit on main to the ``[Unreleased]`` section of CHANGELOG.md.

Run by ``.github/workflows/changelog.yaml``. Reads ``GITHUB_REPOSITORY``, ``GITHUB_SHA`` and
``GITHUB_TOKEN`` from the environment and exits without changes if the commit has no merged PR,
the PR is labelled ``skip-changelog``, was opened by a bot, or is already listed.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from pathlib import Path

CHANGELOG = Path("CHANGELOG.md")
UNRELEASED = "## [Unreleased]"
#: Keep a Changelog section order.
SECTIONS = ["Added", "Changed", "Deprecated", "Removed", "Fixed", "Security"]
#: PR label -> changelog section; unlabelled PRs go to "Changed".
LABEL_SECTIONS = {
    "enhancement": "Added",
    "feature": "Added",
    "deprecation": "Deprecated",
    "removal": "Removed",
    "bug": "Fixed",
    "fix": "Fixed",
    "security": "Security",
}
SKIP_LABELS = {"skip-changelog", "no-changelog"}


def section_for(labels: list[str]) -> str:
    """Pick the changelog section from the PR labels."""
    found = {LABEL_SECTIONS[label] for label in labels if label in LABEL_SECTIONS}
    return next((s for s in SECTIONS if s in found), "Changed")


def add_entry(text: str, section: str, entry: str) -> str:
    """Append ``entry`` to ``### section`` under ``## [Unreleased]``, creating either heading if missing."""
    if UNRELEASED not in text:
        # insert before the first version heading, or at the end
        m = re.search(r"^## ", text, flags=re.MULTILINE)
        pos = m.start() if m else len(text.rstrip()) + 1
        text = f"{text[:pos].rstrip()}\n\n{UNRELEASED}\n\n{text[pos:].lstrip()}".rstrip() + "\n"

    start = text.index(UNRELEASED) + len(UNRELEASED)
    m = re.search(r"^## ", text[start:], flags=re.MULTILINE)
    end = start + m.start() if m else len(text)
    block = text[start:end]

    m = re.search(rf"^### {section}\n", block, flags=re.MULTILINE)
    if m:
        # end of this subsection: next ### heading or end of block
        nxt = re.search(r"^### ", block[m.end() :], flags=re.MULTILINE)
        sub_end = m.end() + nxt.start() if nxt else len(block)
        body = block[m.end() : sub_end].rstrip()
        block = f"{block[: m.end()]}{body}\n{entry}\n\n{block[sub_end:].lstrip()}"
    else:
        # insert the new subsection before the first one that comes later in SECTIONS
        later = SECTIONS[SECTIONS.index(section) + 1 :]
        positions = [p.start() for s in later if (p := re.search(rf"^### {s}\n", block, flags=re.MULTILINE))]
        pos = min(positions) if positions else len(block.rstrip())
        block = f"{block[:pos].rstrip()}\n\n### {section}\n\n{entry}\n\n{block[pos:].lstrip()}"

    return text[:start] + "\n\n" + block.strip() + ("\n\n" if end < len(text) else "\n") + text[end:]


def merged_pr(repo: str, sha: str, token: str) -> dict | None:
    """Return the merged PR that introduced commit ``sha``, if any."""
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/commits/{sha}/pulls",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(req) as resp:
        prs = json.load(resp)
    return next((pr for pr in prs if pr.get("merged_at")), None)


def main() -> int:
    """Update CHANGELOG.md for the current commit."""
    pr = merged_pr(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_SHA"], os.environ["GITHUB_TOKEN"])
    if pr is None:
        print("No merged PR for this commit, skipping.")
        return 0
    labels = [label["name"] for label in pr["labels"]]
    author = pr["user"]["login"]
    if SKIP_LABELS & set(labels) or pr["user"]["type"] == "Bot":
        print(f"Skipping #{pr['number']} (labels: {labels}, author: {author}).")
        return 0

    text = CHANGELOG.read_text()
    unreleased = text.split(UNRELEASED, 1)[-1].split("\n## ", 1)[0] if UNRELEASED in text else ""
    if f"[#{pr['number']}]" in unreleased:
        print(f"#{pr['number']} already in changelog, skipping.")
        return 0

    entry = f"- {pr['title'].strip()} ([#{pr['number']}]({pr['html_url']})) [@{author}](https://github.com/{author})"
    CHANGELOG.write_text(add_entry(text, section_for(labels), entry))
    print(f"Added to {section_for(labels)}: {entry}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
