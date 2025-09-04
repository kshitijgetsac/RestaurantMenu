import os
import io
import re
import json
import base64
from typing import List, Dict, Optional, Tuple

from PIL import Image
import pdfplumber
from pdf2image import convert_from_path
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from openai import OpenAI


# ====== Enhanced Prompt for Better Structure ======
DEFAULT_PROMPT = """
You are reading a restaurant menu (image or text).
Output ONLY a JSON array. Each element:

{
  "category": "",
  "item_name": "",
  "description": "",
  "sizes": [ { "size_name": "", "price": 0 } ],
  "modifiers": [ { "modifier_name": "", "price": 0 } ]
}

Rules:
- Use the menu's exact size labels (e.g., "Small", "Medium", "Large", "16 oz", "XL").
- Prices are numbers only (strip $ and commas).
- If a dish has a single price, include a single "sizes" entry with that price and size name "Regular".
- Put add-ons / extras in "modifiers" (price 0 if free).
- Include category/section headings when obvious (e.g., "Pizza", "Appetizers", "Beverages").
- Provide detailed descriptions when available.
- NO commentary, NO markdown — output must be valid JSON array only.
- Be thorough and capture all menu items with their complete information.
"""


# ====== Helpers ======
def parse_gpt_output(raw: str) -> Optional[List[Dict]]:
    """Strip code fences and parse JSON safely."""
    if raw is None:
        return None
    cleaned = re.sub(r"^```[\w]*\n?|```$", "", str(raw), flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except Exception:
        return None
    return None


def chunk_text(text: str, max_chars: int = 2000) -> List[str]:
    """Chunk long text into manageable pieces by character length."""
    text = text.strip()
    if not text:
        return []
    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]


def extract_text_from_pdf(file_path: str) -> str:
    """Try to pull selectable text from a PDF."""
    out = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    out.append(t)
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
        return ""
    return "\n".join(out)


def extract_menu_text_from_url(url: str) -> str:
    """Render a dynamic page with Playwright and pull visible text."""
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/124.0.0.0 Safari/537.36")
            )
            page = context.new_page()
            page.goto(url, timeout=45000, wait_until="load")
            page.wait_for_timeout(4000)
            html = page.content()
            browser.close()

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.extract()
        text = soup.get_text(separator="\n")
        # Light filtering to keep prices/short headers
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        filtered = [ln for ln in lines if any(ch.isdigit() for ch in ln) or len(ln.split()) <= 10]
        return "\n".join(filtered)
    except Exception as e:
        print(f"Error extracting text from URL: {e}")
        return ""


def encode_image_to_data_url(image_bytes: bytes, ext: str) -> str:
    b64 = base64.b64encode(image_bytes).decode()
    return f"data:image/{ext};base64,{b64}"


# ====== Vision tiling ======
def tile_image(image_bytes: bytes, tile_px: int = 1200, overlap: int = 100) -> List[bytes]:
    """
    Slice a large image into overlapping tiles (PNG bytes).
    """
    try:
        im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        w, h = im.size
        tiles = []

        y = 0
        while y < h:
            x = 0
            y2 = min(y + tile_px, h)
            while x < w:
                x2 = min(x + tile_px, w)
                crop = im.crop((x, y, x2, y2))
                buf = io.BytesIO()
                crop.save(buf, format="PNG", optimize=True)
                tiles.append(buf.getvalue())
                x = x + tile_px - overlap
            y = y + tile_px - overlap

        return tiles
    except Exception as e:
        print(f"Error tiling image: {e}")
        return []


# ====== OpenAI calls ======
def _chat_complete(
    client: OpenAI,
    model: str,
    messages: List[Dict],
    completion_tokens: int = 2048
) -> str:
    """
    Wrapper to set the correct token arg per model.
    """
    try:
        kwargs = dict(model=model, messages=messages)
        # heuristic:  models with hyphen "o4-mini" / "gpt-5-mini" use max_completion_tokens
        if any(tag in model for tag in ["o4-mini", "gpt-5-mini"]):
            kwargs["max_completion_tokens"] = completion_tokens
        else:
            kwargs["max_tokens"] = completion_tokens
        if "o4-mini" in model:
            kwargs["reasoning_effort"] = "low" 
        resp = client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""
    except Exception as e:
        print(f"Error in chat completion: {e}")
        return ""


def run_vision_once(
    client: OpenAI,
    image_bytes: bytes,
    ext: str,
    prompt: str,
    model: str
) -> Optional[List[Dict]]:
    try:
        data_url = encode_image_to_data_url(image_bytes, ext)
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}}
            ]
        }]
        raw = _chat_complete(client, model, messages, completion_tokens=16000)
        return parse_gpt_output(raw)
    except Exception as e:
        print(f"Error in vision processing: {e}")
        return None


def run_vision_tiled(
    client: OpenAI,
    image_bytes: bytes,
    prompt: str,
    model: str,
    tile_px: int = 1200,
    overlap: int = 100
) -> List[Dict]:
    """Tile the image and merge unique items from each tile."""
    try:
        tiles = tile_image(image_bytes, tile_px=tile_px, overlap=overlap)
        merged: List[Dict] = []
        seen_keys = set()

        for tb in tiles:
            part = run_vision_once(client, tb, "png", prompt, model)
            if not part:
                continue
            for item in part:
                # Create a unique key based on category, item name, and sizes
                key = (
                    item.get("category", "").strip().lower(),
                    item.get("item_name", "").strip().lower(),
                    json.dumps(item.get("sizes", []), sort_keys=True)
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    merged.append(item)
        return merged
    except Exception as e:
        print(f"Error in tiled vision processing: {e}")
        return []


def run_text_chunks(
    client: OpenAI,
    text: str,
    prompt: str,
    model: str,
    chunk_chars: int = 2000
) -> List[Dict]:
    out: List[Dict] = []
    try:
        for chunk in chunk_text(text, chunk_chars):
            messages = [{"role": "user", "content": f"{prompt}\n\nMenu text:\n{chunk}"}]
            raw = _chat_complete(client, model, messages, completion_tokens=4096)
            part = parse_gpt_output(raw)
            if part:
                out.extend(part)
    except Exception as e:
        print(f"Error in text chunk processing: {e}")
    return out


# ====== PDF helpers ======
def pdf_to_images(file_path: str, dpi: int = 220) -> List[bytes]:
    """Convert PDF pages to list of JPEG bytes."""
    try:
        imgs = []
        pages = convert_from_path(file_path, dpi=dpi)
        for p in pages:
            buf = io.BytesIO()
            p.save(buf, format="JPEG", quality=92)
            imgs.append(buf.getvalue())
        return imgs
    except Exception as e:
        print(f"Error converting PDF to images: {e}")
        return []