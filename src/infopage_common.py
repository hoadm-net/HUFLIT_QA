"""Shared plumbing for scripts that extract HUFLIT informational web pages (not legal
documents — no Điều/Khoản structure, content can change over time, and important
information is often only in an image, not the page text).

Each "topic" (campus facilities & class schedule, admissions by major, ...) has its own
script (fetch_campus_schedule.py, fetch_admissions.py, ...), defining its own JSON
schema and reading its own prompt from src/prompts/<name>.txt — that script uses the
functions here to fetch the page, extract text/images, call the LLM against its own
schema, and save the JSON plus create the shared :InfoPage node. See each script's own
docstring and its DEFAULT_URL(s) constant for the topic it covers and its current
source URL; re-running it against a new URL (when HUFLIT changes a link) just means
passing that URL on the command line.
"""

import base64
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import os

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
INFOPAGE_DIR = REPO_ROOT / "data" / "processed" / "infopages"

load_dotenv(REPO_ROOT / ".env")
API_KEY = os.environ["OPENROUTER_API_KEY"]
MODEL = os.environ["OPENROUTER_MODEL"]

HEADERS = {"User-Agent": "Mozilla/5.0"}

# Recurring end-of-article widget boilerplate (not actual article content) — truncated
# if encountered.
BOILERPLATE_MARKERS = ["Tin tức & Sự kiện gần đây", "Bài viết liên quan"]


def load_prompt(name: str) -> str:
    """Reads a prompt from src/prompts/<name>.txt — kept separate from code so it's
    easy to read/edit without touching Python logic, and easy to diff/review when
    tuning."""
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8").strip()


def slug_from_url(url: str) -> str:
    path = re.sub(r"^https?://", "", url).rstrip("/")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", path).strip("-")
    return slug[:120]


def fetch_html(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.text


def extract_content(html: str):
    """Returns (title, text, content_image_urls, published_date, modified_date)."""
    soup = BeautifulSoup(html, "lxml")
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True).rsplit(" - HUFLIT", 1)[0] if title_tag else None

    main = soup.find("div", class_="content-single") or soup.find("article") or soup.body
    text = main.get_text("\n", strip=True) if main else ""
    for marker in BOILERPLATE_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx].strip()

    images = []
    if main:
        for img in main.find_all("img"):
            src = img.get("src", "")
            if "/wp-content/uploads/" in src:
                images.append(src)

    # HUFLIT embeds the published/modified date as JSON-LD (schema.org), not a <time> tag
    published = None
    modified = None
    m = re.search(r'"datePublished"\s*:\s*"([^"]+)"', html)
    if m:
        published = m.group(1)[:10]
    m = re.search(r'"dateModified"\s*:\s*"([^"]+)"', html)
    if m:
        modified = m.group(1)[:10]

    return title, text, images, published, modified


def call_llm(prompt: str, text: str, image_urls: list, schema: dict, schema_name: str, max_images: int = 6):
    """Calls OpenRouter with prompt + text + up to `max_images` content images,
    constrained by `schema` (JSON schema, strict mode). Returns (parsed_dict,
    usage_dict)."""
    content = [{"type": "text", "text": f"{prompt}\n\nNỘI DUNG TRANG:\n{text}"}]
    for src in image_urls[:max_images]:
        try:
            img_resp = requests.get(src, headers=HEADERS, timeout=20)
            img_resp.raise_for_status()
            b64 = base64.b64encode(img_resp.content).decode()
            mime = "image/png" if src.lower().endswith("png") else "image/jpeg"
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        except Exception as e:
            print(f"    (bỏ qua ảnh lỗi tải: {src} — {e})")

    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={
            "model": MODEL,
            "reasoning": {"effort": "low"},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
            "messages": [{"role": "user", "content": content}],
        },
        timeout=180,
    )
    data = resp.json()
    if resp.status_code != 200:
        raise RuntimeError(json.dumps(data, ensure_ascii=False)[:500])
    parsed = json.loads(data["choices"][0]["message"]["content"])
    return parsed, data.get("usage", {})


def save_infopage_json(page_id, url, title, published, modified, text, facts):
    INFOPAGE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = INFOPAGE_DIR / f"{page_id}.json"
    out_path.write_text(
        json.dumps(
            {
                "url": url, "title": title, "published_date": published, "modified_date": modified,
                "content": text, "facts": facts,
            },
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    return out_path


def upsert_infopage_node(tx, page_id, url, title, published, modified, text):
    """Creates/updates the shared :InfoPage node — each "topic" script attaches its own
    nodes (Campus, Major/AdmissionInfo...) via an EXTRACTED_FROM relationship to this
    node after calling this function."""
    tx.run(
        """
        MERGE (p:InfoPage {id: $id})
        SET p.url = $url, p.title = $title, p.published_date = $published,
            p.modified_date = $modified, p.content = $content, p.fetched_at = $fetched_at
        """,
        id=page_id,
        url=url,
        title=title,
        published=published,
        modified=modified,
        content=text,
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
