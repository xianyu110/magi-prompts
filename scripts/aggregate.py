#!/usr/bin/env python3
"""Aggregate MAGI-2 / MAGI-2.5 prompts from curated GitHub repositories.

Zero third-party dependencies (Python 3.9+ standard library only).
Reads sources.json, mirrors source files into collected/, normalizes prompt
entries into data/prompts.json, and regenerates README.md + catalog/*.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES_FILE = ROOT / "sources.json"
COLLECTED_DIR = ROOT / "collected"
DATA_DIR = ROOT / "data"
CATALOG_DIR = ROOT / "catalog"

TOKEN = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
API_BASE = "https://api.github.com"
RAW_BASE = "https://raw.githubusercontent.com"
SHA_FILE = DATA_DIR / "source-sha.json"

MAX_WORKERS = 3
TIMEOUT = 15
RETRIES = 2

ARGS = argparse.Namespace(offline_cache=False)
SHA_CACHE: dict[str, dict[str, str]] = {}
TREE_CACHE: dict[str, dict[str, str]] = {}


def log(msg: str) -> None:
    print(f"[aggregate] {msg}", flush=True)


def http_get(url: str, *, api: bool = False, binary: bool = False):
    headers = {
        "User-Agent": "awesome-magi-prompts-aggregator/1.0",
        "Accept": "application/vnd.github+json" if api else "*/*",
    }
    if api and TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"
    last_err = None
    for attempt in range(1, RETRIES + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                raw = resp.read()
                return raw if binary else raw.decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (403, 429) and api:
                log(f"API rate limited on {url}; retry {attempt}/{RETRIES}")
                time.sleep(2 * attempt)
                continue
            if exc.code == 404:
                raise
            log(f"HTTP {exc.code} on {url}; retry {attempt}/{RETRIES}")
            time.sleep(1.5 * attempt)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            log(f"Request failed ({exc}) on {url}; retry {attempt}/{RETRIES}")
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def gh_api(path: str):
    return json.loads(http_get(API_BASE + path, api=True))


def write_if_changed(rel_path: str, content: str) -> Path:
    target = COLLECTED_DIR / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_text(encoding="utf-8", errors="replace") == content:
        return target
    target.write_text(content, encoding="utf-8")
    return target


def raw_url(src: dict, file_path: str) -> str:
    return f"{RAW_BASE}/{src['owner']}/{src['repo']}/{src['branch']}/{file_path}"


def blob_url(src: dict, file_path: str) -> str:
    return f"https://github.com/{src['owner']}/{src['repo']}/blob/{src['branch']}/{urllib.parse.quote(file_path)}"


def source_home(src: dict) -> str:
    return f"https://github.com/{src['owner']}/{src['repo']}"


def tree_sha_map(src: dict) -> dict[str, str]:
    """Fetch blob SHA map for one repository (one API call)."""
    key = f"{src['owner']}/{src['repo']}@{src['branch']}"
    if key in TREE_CACHE:
        return TREE_CACHE[key]
    try:
        tree = gh_api(
            f"/repos/{src['owner']}/{src['repo']}/git/trees/"
            f"{urllib.parse.quote(src['branch'])}?recursive=1"
        )
        if tree.get("truncated"):
            log(f" WARNING: git tree truncated for {key}")
        result = {item["path"]: item.get("sha", "") for item in tree.get("tree", []) if item.get("type") == "blob"}
    except Exception as exc:  # noqa: BLE001
        log(f" tree SHA API failed for {key}: {exc}")
        result = {}
    TREE_CACHE[key] = result
    return result


def list_files(src: dict) -> list[tuple[str, str]]:
    """Return (path, blob_sha) pairs for files to mirror from a source."""
    prefix = src["path"].rstrip("/")
    suffix = src.get("suffix", "")
    max_files = int(src.get("max_files", 300))
    sha_map = tree_sha_map(src)

    # Some repositories publish a machine-readable index of the exact files to fetch.
    if src.get("path_from_json"):
        index = json.loads(http_get(raw_url(src, src["path_from_json"])))
        template = src.get("path_template", "{slug}.md")
        cases = index.get("cases", index) if isinstance(index, dict) else index
        candidates = [template.format(**item) for item in cases if isinstance(item, dict) and "{slug}" in template]
        candidates = sorted(set(candidates))
        if len(candidates) > max_files:
            candidates = candidates[:max_files]
        if src.get("extra_files"):
            candidates = sorted(set(candidates) | set(src["extra_files"]))
        return [(p, sha_map.get(p, "")) for p in candidates]

    if not src.get("recursive", False):
        candidates = [prefix]
    else:
        candidates = [
            p for p, sha in sha_map.items()
            if p.startswith(prefix + "/") and p.endswith(suffix)
        ]
        if not candidates:
            log(f" tree API unavailable for {src['id']}, falling back to contents API")
            contents = gh_api(
                f"/repos/{src['owner']}/{src['repo']}/contents/"
                f"{urllib.parse.quote(prefix)}?ref={urllib.parse.quote(src['branch'])}"
            )
            candidates = [
                item["path"] for item in contents
                if item.get("type") == "file" and item["path"].endswith(suffix)
            ]

    candidates = sorted(candidates)
    if len(candidates) > max_files:
        log(f" {src['id']}: {len(candidates)} files found, capping at {max_files}")
        candidates = candidates[:max_files]
    if src.get("extra_files"):
        candidates = sorted(set(candidates) | set(src["extra_files"]))
    return [(p, sha_map.get(p, "")) for p in candidates]


def pick(data, *keys, default=""):
    for key in keys:
        if isinstance(data, dict) and data.get(key) not in (None, ""):
            return data[key]
    return default


def local_text(value, lang: str = "en") -> str:
    if isinstance(value, str):
        return value.strip()
    if not isinstance(value, dict):
        return ""
    for key in (lang, "en", "zh-CN", "zh", "zh-TW", "ja"):
        if isinstance(value.get(key), str) and value[key].strip():
            return value[key].strip()
    for val in value.values():
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def prompt_hash(text: str) -> str:
    return hashlib.sha256(normalize_prompt(text).encode("utf-8")).hexdigest()[:16]


def make_entry(src: dict, *, title: str, prompt: str, category: str = "",
               language: str = "", author: str = "", original_url: str = "",
               file_path: str = "", image: str = "", extra_tags: list | None = None) -> dict | None:
    prompt = (prompt or "").strip()
    if len(prompt) < 20:
        return None
    title = (title or "").strip() or Path(file_path).stem.replace("-", " ").replace("_", " ").title()
    return {
        "id": f"{src['id']}:{prompt_hash(prompt)}",
        "model": src["model"],
        "kind": src.get("kind", "case"),
        "source_id": src["id"],
        "source_repo": f"{src['owner']}/{src['repo']}",
        "source_url": blob_url(src, file_path) if file_path else source_home(src),
        "original_url": original_url,
        "title": title,
        "category": (category or "uncategorized").strip(),
        "language": language or "",
        "author": author or "",
        "image": (image or "").strip(),
        "tags": extra_tags or [],
        "prompt": prompt,
        "prompt_hash": prompt_hash(prompt),
        "also_in": [],
    }


def raw_asset_url(src: dict, rel_path: str) -> str:
    """Resolve a relative asset path inside an upstream repository."""
    rel_path = (rel_path or "").strip()
    if not rel_path:
        return ""
    if rel_path.startswith(("http://", "https://", "data:")):
        return rel_path
    return f"{RAW_BASE}/{src['owner']}/{src['repo']}/{src['branch']}/{rel_path.lstrip('/')}"


def clean_sandbase_prompt(text: str) -> str:
    """Extract the actual prompt from a shared social post body."""
    text = (text or "").strip()
    if not text:
        return ""
    for marker in ("Prompt 👇", "Prompt👇", "Prompt:", "提示词："):
        idx = text.rfind(marker)
        if idx >= 0:
            candidate = re.sub(r"^[\s:：\-–—]+", "", text[idx + len(marker):].strip())
            if len(candidate) >= 40:
                return candidate
    return text


def parse_json_entries(src: dict, text: str, file_path: str) -> list[dict]:
    data = json.loads(text)
    fmt = src["format"]
    entries = []

    if fmt == "caho1_cases":
        items = data.get("cases", []) if isinstance(data, dict) else data
        for item in items:
            post_id = item.get("source_post_id")
            preview = item.get("preview") or {}
            image = raw_asset_url(src, pick(preview, "animated", "poster")) if isinstance(preview, dict) else ""
            entries.append(make_entry(
                src,
                title=local_text({"en": item.get("title_en"), "zh": item.get("title_zh")})
                or pick(item, "title", "title_en", "title_zh"),
                prompt=pick(item, "prompt", "structured_prompt"),
                category=pick(item, "category"),
                language=pick(item, "language"),
                author=pick(item, "author", "creator"),
                original_url=f"https://x.com/i/status/{post_id}" if post_id else "",
                file_path=file_path,
                image=image,
            ))
    elif fmt == "caho1_templates":
        items = data.get("templates", []) if isinstance(data, dict) else data
        for item in items:
            entries.append(make_entry(
                src,
                title=pick(item, "title"),
                prompt=pick(item, "prompt", "structured_prompt"),
                category=pick(item, "category"),
                language=pick(item, "language"),
                file_path=file_path,
                extra_tags=[item.get("mode")] if item.get("mode") else [],
            ))
    elif fmt == "beatapi_videos":
        items = data if isinstance(data, list) else data.get("videos", [])
        for item in items:
            title = local_text(item.get("title")) or pick(item, "slug")
            desc = local_text(item.get("description"))
            author = ""
            m = re.search(r"@([A-Za-z0-9_]+)", desc)
            if m:
                author = "@" + m.group(1)
            entries.append(make_entry(
                src,
                title=title,
                prompt=pick(item, "prompt", "full_prompt"),
                category=pick(item, "category", "categoryLabel"),
                language="en",
                author=author,
                original_url=pick(item, "post_url", "source_url", "video_url"),
                file_path=file_path,
                image=pick(item, "thumbnail", "poster"),
                extra_tags=[t for t in (item.get("duration"), item.get("aspectRatio")) if t],
            ))
    elif fmt == "raphael_prompts":
        items = data if isinstance(data, list) else data.get("prompts", [])
        for item in items:
            preview = item.get("preview") or {}
            image = raw_asset_url(src, pick(preview, "path")) if isinstance(preview, dict) else ""
            entries.append(make_entry(
                src,
                title=local_text(item.get("title")),
                prompt=pick(item, "structured_prompt", "short_prompt", "prompt"),
                category=pick(item, "category"),
                language=pick(item, "prompt_language"),
                original_url=pick(item, "source_url", "video_url", "post_url"),
                file_path=file_path,
                image=image,
                extra_tags=item.get("tags", []) if isinstance(item.get("tags"), list) else [],
            ))
    elif fmt == "beatapi25_showcases":
        items = data if isinstance(data, list) else data.get("showcases", [])
        for item in items:
            clips = item.get("clips") or []
            poster = pick(clips[0], "poster") if clips and isinstance(clips[0], dict) else ""
            for lang in ("en", "zh"):
                block = item.get(lang)
                if not isinstance(block, dict) or not block.get("prompt"):
                    continue
                entries.append(make_entry(
                    src,
                    title=block.get("title", ""),
                    prompt=block.get("prompt", ""),
                    category="example",
                    language="zh" if lang == "zh" else "en",
                    file_path=file_path,
                    image=poster,
                    extra_tags=[item.get("specs")] if item.get("specs") else [],
                ))
    elif fmt == "freebeatfit_prompts":
        items = data if isinstance(data, list) else data.get("prompts", [])
        for item in items:
            entries.append(make_entry(
                src,
                title=pick(item, "title"),
                prompt=pick(item, "prompt"),
                category=pick(item, "category"),
                language=pick(item, "language"),
                author=pick(item, "creator"),
                original_url=pick(item, "post_url", "source_url"),
                file_path=file_path,
                image=pick(item, "thumbnail", "poster"),
            ))
    elif fmt == "sandbase_videos":
        items = data if isinstance(data, list) else data.get("videos", [])
        for item in items:
            if not item.get("promptShared") and not item.get("promptText"):
                continue
            author_obj = item.get("author") or {}
            author = (author_obj.get("name") or author_obj.get("handle") or "") if isinstance(author_obj, dict) else str(author_obj)
            entries.append(make_entry(
                src,
                title=local_text({"en": item.get("title"), "zh": item.get("title_zh")}) or pick(item, "title"),
                prompt=clean_sandbase_prompt(pick(item, "promptText")),
                category=pick(item, "category"),
                author=author,
                original_url=pick(item, "postUrl", "labUrl"),
                file_path=file_path,
                image=pick(item, "poster"),
            ))
    elif fmt == "generic_json_prompts":
        items = data if isinstance(data, list) else (data.get("samples") or data.get("prompts") or data.get("cases") or [])
        for item in items:
            entries.append(make_entry(
                src,
                title=pick(item, "name", "title"),
                prompt=pick(item, "prompt", "structured_prompt"),
                category=pick(item, "category"),
                language=pick(item, "language"),
                author=pick(item, "author", "creator"),
                original_url=pick(item, "source_url", "post_url"),
                file_path=file_path,
                image=raw_asset_url(src, pick(item, "image", "preview")),
            ))
    return [e for e in entries if e]


def parse_csv_entries(src: dict, text: str, file_path: str) -> list[dict]:
    entries = []
    for row in csv.DictReader(io.StringIO(text)):
        prompt = (row.get("prompt_template") or "").strip()
        if prompt:
            entries.append(make_entry(
                src,
                title=pick(row, "shot_type", "title"),
                prompt=prompt,
                category="template",
                language="en",
                file_path=file_path,
                extra_tags=[f"{row[k]}s" for k in ("duration_sec",) if row.get(k)],
            ))
    return [e for e in entries if e]


def parse_markdown_entries(src: dict, text: str, file_path: str,
                           image_map: dict | None = None) -> list[dict]:
    if src["format"] == "zty5678_prompt_txt":
        meta = (image_map or {}).get(file_path, {})
        entry = make_entry(
            src,
            title=pick(meta, "title", default=Path(file_path).stem.replace("-", " ").title()),
            prompt=text,
            category=pick(meta, "category"),
            author=pick(meta, "author"),
            original_url=pick(meta, "original_prompt_post_url", "original_video_post_url"),
            file_path=file_path,
            image=pick(meta, "poster_url"),
        )
        return [entry] if entry else []
    title = ""
    for line in text.splitlines():
        m = re.match(r"^#\s+(.+?)\s*$", line)
        if m:
            title = m.group(1).strip()
            break
    category = ""
    m = re.search(r"\*\*Category:\*\*\s*(.+)", text)
    if m:
        category = m.group(1).strip()
    author = ""
    m = re.search(r"\*\*(?:Posting account|Creator|Author):\*\*\s*\[@?([^\]]+)\]", text)
    if m:
        author = "@" + m.group(1).strip()
    else:
        m = re.search(r"\*\*(?:Posting account|Creator|Author):\*\*\s*(.+)", text)
        if m:
            author = m.group(1).strip()
    original_url = ""
    for label in ("Original source", "Watch full video", "Source", "Post"):
        m = re.search(rf"\[{label}\]\((https?://[^)]+)\)", text)
        if m:
            original_url = m.group(1)
            break

    prompt = ""
    idx = text.find("## Prompt")
    if idx >= 0:
        tail = text[idx:]
        blocks = re.findall(r"```[^\n]*\n(.*?)\n```", tail, re.S)
        if blocks:
            prompt = blocks[0].strip()
        else:
            section = re.split(r"\n##\s+", tail, maxsplit=1)[0]
            section = re.sub(r"^##\s*Prompt\s*\n", "", section).strip()
            if len(section) >= 20:
                prompt = section
    if not prompt:
        blocks = re.findall(r"```[^\n]*\n(.*?)\n```", text, re.S)
        if blocks:
            prompt = blocks[0].strip()

    slug = Path(file_path).stem
    image = ""
    if image_map and slug in image_map:
        image = pick(image_map[slug], "preview", "poster")
    if not image:
        m = re.search(r'<img\s+[^>]*src=["\'](https?://[^"\']+)["\']', text)
        if m:
            image = m.group(1)
    entry = make_entry(
        src,
        title=title,
        prompt=prompt,
        category=category or src.get("kind", "guide"),
        language="en" if re.search(r"[A-Za-z]{4}", prompt[:200]) else "zh",
        author=author,
        original_url=original_url,
        file_path=file_path,
        image=image,
    )
    return [entry] if entry else []


def fetch_source_files(src: dict) -> list[tuple[str, str]]:
    items = list_files(src)
    rel_root = f"{src['owner']}__{src['repo']}"
    src_shas = SHA_CACHE.setdefault(src["id"], {})
    tasks = []

    def work(item: tuple[str, str]):
        file_path, sha = item
        rel_path = f"{rel_root}/{file_path}"
        cached = COLLECTED_DIR / rel_path
        unchanged = bool(sha) and sha == src_shas.get(file_path) and cached.is_file()
        if unchanged or (ARGS.offline_cache and cached.is_file()):
            return file_path, sha, cached.read_text(encoding="utf-8", errors="replace")
        content = http_get(raw_url(src, file_path))
        write_if_changed(rel_path, content)
        return file_path, sha, content

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(work, item): item[0] for item in items}
        for fut in as_completed(futures):
            p = futures[fut]
            try:
                file_path, sha, content = fut.result()
                tasks.append((file_path, content))
                if sha:
                    src_shas[file_path] = sha
            except Exception as exc:  # noqa: BLE001
                log(f" SKIP {src['id']}:{p} ({exc})")
    tasks.sort(key=lambda x: x[0])
    return tasks


def esc(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ").strip()


def pick_showcase(prompts: list[dict], model: str, limit: int) -> list[dict]:
    """Pick diverse entries for inline display in README (illustrated first)."""
    candidates = [
        e for e in prompts
        if e["model"] == model and 60 <= len(e["prompt"]) <= 8000
    ]

    def round_robin(pool: list[dict], cap: int) -> list[dict]:
        if cap <= 0:
            return []
        by_src = defaultdict(list)
        for e in pool:
            by_src[e["source_id"]].append(e)
        for lst in by_src.values():
            lst.sort(key=lambda x: (x["category"], x["title"].lower()))
        keys = sorted(by_src, key=lambda k: -len(by_src[k]))
        picked = []
        while len(picked) < cap and any(by_src[k] for k in keys):
            for k in keys:
                if by_src[k] and len(picked) < cap:
                    picked.append(by_src[k].pop(0))
        return picked

    illustrated = round_robin([e for e in candidates if e.get("image")], limit)
    plain = round_robin([e for e in candidates if not e.get("image")], limit - len(illustrated))
    return illustrated + plain


def render_showcase(prompts: list[dict], model: str, limit: int) -> list[str]:
    selected = pick_showcase(prompts, model, limit)
    illustrated = sum(1 for e in selected if e.get("image"))
    lines = [f"### {model}（展示 {len(selected)} 条，其中 {illustrated} 条含预览图）", ""]
    for idx, e in enumerate(selected, 1):
        lines += [f"#### {idx}. {esc(e['title'])}", ""]
        if e.get("image"):
            lines += [f"![{esc(e['title'])}]({e['image']})", ""]
        lines += [
            "````text",
            e["prompt"],
            "````",
            "",
        ]
    return lines


def render_readme(meta: dict, sources_status: list[dict], prompts: list[dict] | None = None) -> str:
    by_model = meta["by_model"]
    by_source = meta["by_source"]
    by_category = meta["by_category"]
    lines = [
        "# Awesome MAGI-2 & MAGI-2.5 Prompts",
        '<p align="center"><a href="https://linux.do" alt="LINUX DO"><img src="https://img.shields.io/badge/LINUX-DO-FFB003.svg?logo=data:image/svg%2bxml;base64,DQo8c3ZnIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgd2lkdGg9IjEwMCIgaGVpZ2h0PSIxMDAiPjxwYXRoIGQ9Ik00Ni44Mi0uMDU1aDYuMjVxMjMuOTY5IDIuMDYyIDM4IDIxLjQyNmM1LjI1OCA3LjY3NiA4LjIxNSAxNi4xNTYgOC44NzUgMjUuNDV2Ni4yNXEtMi4wNjQgMjMuOTY4LTIxLjQzIDM4LTExLjUxMiA3Ljg4NS0yNS40NDUgOC44NzRoLTYuMjVxLTIzLjk3LTIuMDY0LTM4LjAwNC0yMS40M1EuOTcxIDY3LjA1Ni0uMDU0IDUzLjE4di02LjQ3M0MxLjM2MiAzMC43ODEgOC41MDMgMTguMTQ4IDIxLjM3IDguODE3IDI5LjA0NyAzLjU2MiAzNy41MjcuNjA0IDQ2LjgyMS0uMDU2IiBzdHlsZT0ic3Ryb2tlOm5vbmU7ZmlsbC1ydWxlOmV2ZW5vZGQ7ZmlsbDojZWNlY2VjO2ZpbGwtb3BhY2l0eToxIi8+PHBhdGggZD0iTTQ3LjI2NiAyLjk1N3EyMi41My0uNjUgMzcuNzc3IDE1LjczOGE0OS43IDQ5LjcgMCAwIDEgNi44NjcgMTAuMTU3cS00MS45NjQuMjIyLTgzLjkzIDAgOS43NS0xOC42MTYgMzAuMDI0LTI0LjM4N2E2MSA2MSAwIDAgMSA5LjI2Mi0xLjUwOCIgc3R5bGU9InN0cm9rZTpub25lO2ZpbGwtcnVsZTpldmVub2RkO2ZpbGw6IzE5MTkxOTtmaWxsLW9wYWNpdHk6MSIvPjxwYXRoIGQ9Ik03Ljk4IDcwLjkyNmMyNy45NzctLjAzNSA1NS45NTQgMCA4My45My4xMTNRODMuNDI2IDg3LjQ3MyA2Ni4xMyA5NC4wODZxLTE4LjgxIDYuNTQ0LTM2LjgzMi0xLjg5OC0xNC4yMDMtNy4wOS0yMS4zMTctMjEuMjYyIiBzdHlsZT0ic3Ryb2tlOm5vbmU7ZmlsbC1ydWxlOmV2ZW5vZGQ7ZmlsbDojZjlhZjAwO2ZpbGwtb3BhY2l0eToxIi8+PC9zdmc+" alt="LINUX DO Community" height="22" /></a></p>',
        "",
        "",
        "> 自动聚合 GitHub 上精选的 Sand.ai **MAGI-2** / **MAGI-2.5** 视频生成提示词仓库，每日同步更新、统一格式、去重索引。",
        "",
        "🔗 **相关站点：** [https://norcanvas.com/](https://norcanvas.com/)",
        "",
        f"🕒 **最近更新：** `{meta['generated_at']}` (UTC) · ⏱️ 每日自动更新（北京时间 06:00）",
        "",
        "## 📊 统计",
        "",
        "| 指标 | 数量 |",
        "| --- | ---: |",
        f"| 提示词总数（去重后） | **{meta['total']}** |",
        f"| MAGI-2 | {by_model.get('MAGI-2', 0)} |",
        f"| MAGI-2.5 | {by_model.get('MAGI-2.5', 0)} |",
        f"| 合并重复条目 | {meta['duplicates_merged']} |",
        f"| 聚合源数量 | {len(sources_status)} |",
        "",
        "## 📚 快速浏览",
        "",
        "- [MAGI-2 提示词目录（含全部图片与提示词）](catalog/MAGI-2.md)",
        "- [MAGI-2.5 提示词目录（含全部图片与提示词）](catalog/MAGI-2.5.md)",
        "- [结构化数据 data/prompts.json](data/prompts.json)（便于程序调用）",
        "- [按模型拆分：MAGI-2](data/magi-2.json) · [MAGI-2.5](data/magi-2.5.json)",
        "",
    ]
    if prompts:
        with_image = sum(1 for e in prompts if e.get("image"))
        lines += [
            "## 🖼️ 精选案例：图片 + 提示词",
            "",
            f"> 共 **{with_image}** 条附带预览图；下方直接展示精选图文，完整 {meta['total']} 条请进入上方目录。",
            "",
        ]
        lines += render_showcase(prompts, "MAGI-2", 30)
        lines += ["", "---", ""]
        lines += render_showcase(prompts, "MAGI-2.5", 30)
        lines += ["", "---", ""]
    lines += [
        "## 🏷️ 热门分类",
        "",
        "| 分类 | 数量 |",
        "| --- | ---: |",
    ]
    for cat, count in Counter(by_category).most_common(20):
        lines.append(f"| `{esc(cat)}` | {count} |")

    lines += [
        "",
        "## ⚙️ 更新机制",
        "",
        "`.github/workflows/daily-update.yml` 每天定时执行 `scripts/aggregate.py`：",
        "1. 按 `sources.json` 拉取上游提示词与模板文件，镜像保存到 `collected/`；",
        "2. 解析为统一结构（标题 / 模型 / 分类 / 来源 / 作者 / 提示词正文）；",
        "3. 按提示词内容哈希去重，保留优先级更高的来源，并记录重复来源；",
        "4. 重新生成 `data/*.json`、`catalog/*.md` 与本 `README.md`，有变更则自动提交。",
        "",
        "也可以手动在 Actions 页面点击 **Run workflow** 立即同步。",
        "",
        "## 友链",
        "",
        '- [LINUX DO](https://linux.do/) —— 感谢社区佬友对开源分享的支持与讨论氛围。',
        "- [Nor Canvas 提示词库](https://norcanvas.com/prompts) —— 在线浏览与试用。",
        "",
        "## 📄 版权与署名",
        "",
        "本仓库仅做**索引与整理**，不主张任何提示词的所有权。所有提示词版权归原作者及原仓库所有，",
        "每条记录的源仓库链接与原帖链接完整保留在 `catalog/*.md` 与 `data/*.json` 中；请遵守各上游仓库的 License 与署名要求。",
        "本仓库自身的聚合脚本与文档采用 MIT License。",
        "",
    ]
    return "\n".join(lines)


def render_catalog(model: str, entries: list[dict]) -> str:
    groups = defaultdict(list)
    for e in entries:
        groups[e["category"]].append(e)
    with_image = sum(1 for e in entries if e.get("image"))
    lines = [
        f"# {model} 提示词目录",
        "",
        f"> 共 **{len(entries)}** 条（去重后，其中 **{with_image}** 条含预览图）· 按分类排列 · 点击「展开提示词」复制全文",
        "",
    ]
    for cat in sorted(groups, key=lambda c: (-len(groups[c]), c)):
        lines += [f"## {cat} ({len(groups[cat])})", ""]
        for e in sorted(groups[cat], key=lambda x: x["title"].lower()):
            meta = [f"来源：[{e['source_repo']}]({e['source_url']})"]
            if e.get("original_url"):
                meta.append(f"[原帖]({e['original_url']})")
            if e.get("author"):
                meta.append(f"作者：{esc(e['author'])}")
            if e.get("language"):
                meta.append(f"语言：{e['language']}")
            if e.get("also_in"):
                meta.append("另见于：" + ", ".join(e["also_in"]))
            lines += [f"### {e['title']}", ""]
            if e.get("image"):
                alt = esc(e["title"]).replace('"', "&quot;")
                lines += [f'<img src="{e["image"]}" alt="{alt}" width="360" />', ""]
            lines += [
                " · ".join(meta),
                "",
                "<details>",
                "<summary>展开提示词</summary>",
                "",
                "```text",
                e["prompt"],
                "```",
                "",
                "</details>",
                "",
            ]
    return "\n".join(lines)


def main() -> int:
    global ARGS
    parser = argparse.ArgumentParser(description="Aggregate MAGI-2 / MAGI-2.5 prompts")
    parser.add_argument("--offline-cache", action="store_true",
                        help="Reuse already mirrored files without re-downloading (local debugging only)")
    ARGS = parser.parse_args()

    if SHA_FILE.is_file():
        try:
            SHA_CACHE.update(json.loads(SHA_FILE.read_text(encoding="utf-8")))
        except Exception as exc:  # noqa: BLE001
            log(f"Could not read SHA cache: {exc}")

    config = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    sources = sorted(config["sources"], key=lambda s: (s.get("priority", 99), s["id"]))
    COLLECTED_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CATALOG_DIR.mkdir(parents=True, exist_ok=True)

    all_entries: list[dict] = []
    sources_status: list[dict] = []

    for src in sources:
        log(f"Fetching {src['id']} ({src['owner']}/{src['repo']}:{src['path']}) ...")
        try:
            files = fetch_source_files(src)
        except Exception as exc:  # noqa: BLE001
            log(f" FAILED to fetch {src['id']}: {exc}")
            sources_status.append({**src, "url": source_home(src), "files": 0, "entries": 0, "status": f"error: {exc}"})
            continue

        entries: list[dict] = []
        image_map = None
        if src.get("layout_json"):
            layout_path = COLLECTED_DIR / f"{src['owner']}__{src['repo']}" / src["layout_json"]
            if layout_path.is_file():
                try:
                    layout = json.loads(layout_path.read_text(encoding="utf-8"))
                    cases = layout.get("cases", layout) if isinstance(layout, dict) else layout
                    if cases and isinstance(cases[0], dict) and cases[0].get("prompt_file"):
                        image_map = {c["prompt_file"]: c for c in cases if isinstance(c, dict) and c.get("prompt_file")}
                    else:
                        image_map = {c["slug"]: c for c in cases if isinstance(c, dict) and c.get("slug")}
                except Exception as exc:  # noqa: BLE001
                    log(f" LAYOUT ERROR {src['id']}: {exc}")
        for file_path, content in files:
            try:
                if src["format"] in ("markdown_prompts", "zty5678_prompt_txt"):
                    entries.extend(parse_markdown_entries(src, content, file_path, image_map))
                elif src["format"] == "csv_templates":
                    entries.extend(parse_csv_entries(src, content, file_path))
                else:
                    entries.extend(parse_json_entries(src, content, file_path))
            except Exception as exc:  # noqa: BLE001
                log(f" PARSE ERROR {src['id']}:{file_path}: {exc}")
        log(f" -> {len(files)} files, {len(entries)} entries")
        all_entries.extend(entries)
        sources_status.append({
            "id": src["id"],
            "owner": src["owner"],
            "repo": src["repo"],
            "model": src["model"],
            "label": src["label"],
            "license": src.get("license", ""),
            "url": source_home(src),
            "files": len(files),
            "entries": len(entries),
            "status": "ok",
        })

    # Deduplicate by normalized prompt hash, keeping highest-priority source
    unique: dict[str, dict] = {}
    duplicates_merged = 0
    for entry in all_entries:
        key = entry["prompt_hash"]
        if key not in unique:
            unique[key] = entry
        else:
            duplicates_merged += 1
            also = unique[key]["also_in"]
            label = f"{entry['source_repo']} ({entry['source_id']})"
            if label not in also and label != unique[key]["source_repo"]:
                also.append(label)

    prompts = sorted(unique.values(), key=lambda e: (e["model"], e["category"], e["title"].lower()))
    by_model = Counter(e["model"] for e in prompts)
    by_source = Counter(e["source_id"] for e in prompts)
    by_category = Counter(e["category"] for e in prompts)

    meta = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(prompts),
        "raw_total": len(all_entries),
        "duplicates_merged": duplicates_merged,
        "by_model": dict(by_model),
        "by_source": dict(by_source),
        "by_category": dict(by_category.most_common()),
        "sources": sources_status,
    }

    (DATA_DIR / "prompts.json").write_text(
        json.dumps({**meta, "prompts": prompts}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for model, filename in (("MAGI-2", "magi-2.json"), ("MAGI-2.5", "magi-2.5.json")):
        subset = [e for e in prompts if e["model"] == model]
        (DATA_DIR / filename).write_text(
            json.dumps({"model": model, "generated_at": meta["generated_at"], "total": len(subset), "prompts": subset},
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    (DATA_DIR / "sources-status.json").write_text(
        json.dumps({"generated_at": meta["generated_at"], "sources": sources_status}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if not ARGS.offline_cache:
        SHA_FILE.write_text(json.dumps(SHA_CACHE, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ROOT / "README.md").write_text(render_readme(meta, sources_status, prompts), encoding="utf-8")
    for model in ("MAGI-2", "MAGI-2.5"):
        subset = [e for e in prompts if e["model"] == model]
        (CATALOG_DIR / f"{model}.md").write_text(render_catalog(model, subset), encoding="utf-8")

    log(f"DONE: {len(prompts)} unique prompts ({duplicates_merged} duplicates merged)")
    log(f"  MAGI-2: {by_model.get('MAGI-2', 0)} | MAGI-2.5: {by_model.get('MAGI-2.5', 0)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
