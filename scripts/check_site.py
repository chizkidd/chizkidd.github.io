#!/usr/bin/env python3
"""Validate built Jekyll site: search.json, post tags front matter, and internal links."""
import glob
import json
import os
import re
import sys

SITE_DIR = sys.argv[1] if len(sys.argv) > 1 else "_site"

# External sub-sites hosted under chizkidd.github.io/<repo>/ (not in this repo's _site)
EXTERNAL_PREFIXES = (
    "/fastai/",
    "/Karpathy-Neural-Networks-Zero-to-Hero/",
    "/huggingface-deep-RL-course/",
    "/deep-learning-models/",
    "/transformers-from-scratch/",
    "/mnielsen-neural-networks-and-deep-learning/",
    "/rl-sutton-barto-notes/",
    "/flappybird-game/",
    "/tetris-game/",
    "/ml-viz/",
)

errors = []

# 1. Validate _posts/*.md front matter has non-empty tags
posts = sorted(glob.glob("_posts/*.md"))
for p in posts:
    with open(p, "r", encoding="utf-8") as f:
        txt = f.read()
    m = re.match(r"^---\r?\n(.*?)\r?\n---", txt, re.S)
    if not m:
        errors.append(f"Missing front matter in {p}")
        continue
    if not re.search(r"^tags:\s*\[.+\]", m.group(1), re.M):
        errors.append(f"Missing non-empty 'tags: [...]' in {p}")

# 2. Validate search.json
search_path = os.path.join(SITE_DIR, "search.json")
if not os.path.exists(search_path):
    errors.append(f"Missing {search_path}")
else:
    try:
        with open(search_path, "r", encoding="utf-8") as f:
            docs = json.load(f)
        if not isinstance(docs, list) or len(docs) != len(posts):
            errors.append(f"search.json has {len(docs)} entries, expected {len(posts)}")
    except Exception as e:
        errors.append(f"Invalid search.json: {e}")

# 3. Validate internal href="/..." and src="/..." links in built HTML
html_files = glob.glob(os.path.join(SITE_DIR, "**", "*.html"), recursive=True)
attr_re = re.compile(r'(?:href|src)=["\'](/[^"\'#?]*)')
for hf in html_files:
    with open(hf, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    for path in attr_re.findall(content):
        if path.startswith("//") or any(path.startswith(pfx) for pfx in EXTERNAL_PREFIXES):
            continue
        rel = path.lstrip("/")
        if not rel:
            target = os.path.join(SITE_DIR, "index.html")
            if not os.path.exists(target):
                errors.append(f"Broken root link '/' in {hf}")
            continue
        cand1 = os.path.join(SITE_DIR, rel)
        cand2 = os.path.join(SITE_DIR, rel, "index.html")
        cand3 = os.path.join(SITE_DIR, rel.rstrip("/") + ".html")
        if not (os.path.exists(cand1) or os.path.exists(cand2) or os.path.exists(cand3)):
            errors.append(f"Broken internal path '{path}' in {hf}")

if errors:
    print("Site check failed:")
    for err in sorted(set(errors)):
        print(" -", err)
    sys.exit(1)

print(f"Site check passed: {len(posts)} posts, {len(html_files)} HTML files, search.json valid.")
