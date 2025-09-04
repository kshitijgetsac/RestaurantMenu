import streamlit as st
import pandas as pd
import json
import base64
import os
from openai import OpenAI
from pdf2image import convert_from_path
import pdfplumber
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

# Load API key from .env
load_dotenv()
OPEN_AI_KEY = os.getenv('OPEN_AI_KEY')
client = OpenAI(api_key=OPEN_AI_KEY)

DEFAULT_PROMPT = """
Extract all menu dishes and their prices from this menu image or text.
For each dish, include all sizes and prices (if multiple sizes exist). 
If the menu lists modifiers or optional add-ons (such as "add cheese", "with fries", "extra sauce", "gluten-free option", etc.), 
include them in a "modifiers" array for that dish. Each modifier should have its exact menu label and price if available.
If the menu is organized into categories (like "Appetizers", "Drinks", "Pizza", etc.), extract the category for each dish and include it as a "category" field in the JSON.
Return the data as a JSON array. Each element should look like this:
{
  "category": "Beverages",
  "item_name": "Coke",
  "sizes": [
    {"size_name": "16 oz", "price": 3},
    {"size_name": "20 oz", "price": 4}
  ],
  "modifiers": [
    {"modifier_name": "add lemon", "price": 0.5},
    {"modifier_name": "ice-free", "price": 0}
  ]
}
Notes:
- "category" should be the exact text as used in the menu. If not obvious, use your best guess or leave empty.
- The size_name for each entry should exactly match how the size is described in the menu (such as "16 oz", "XL", "Pitcher", etc.). Do not use generic terms like "small", "medium", "large" unless those are the actual words in the menu.
- For modifiers, use the exact text as written in the menu.
- Always output valid JSON (no extra commentary or explanations).
- Always wrap all field names and string values in double quotes.
- If a dish has only one size or no modifiers, the "sizes" or "modifiers" arrays should each have just one entry, or be an empty array if not applicable.
- The "price" must be a number (not a string or with a $ sign). Use 0 if the modifier is free.
- The first row must be "[" and the last row "]" (a JSON array).
Output ONLY the JSON.
"""

st.title("Menu PDF/Image/URL to JSON/CSV Extractor")
use_o4mini = st.checkbox("Use o4-mini model (for higher accuracy, supports vision & text)", value=False)
uploaded_file = st.file_uploader("Upload a menu PDF or image", type=["pdf", "jpg", "jpeg", "png"])
menu_url = st.text_input("Or paste a menu URL (optional):")
force_vision = st.checkbox("Force Vision-based Extraction (for PDFs)?", value=False)

def parse_gpt_output(raw):
    import re
    cleaned = re.sub(r"^```[\w]*\n?|```$", "", str(raw), flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        return None

def run_vision_api(image_bytes, ext, prompt, model_name):
    data_url = f"data:image/{ext};base64,{base64.b64encode(image_bytes).decode()}"
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}}
        ]
    }]
    kwargs = dict(
        model=model_name,
        messages=messages,
        max_tokens=8192 if model_name == "gpt-4o" else 8192,  # you can adjust as per your quota
    )
    if model_name == "o4-mini":
        kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content

def run_text_api(menu_text, prompt, model_name):
    messages = [
        {"role": "user", "content": f"{prompt}\n\nMenu text:\n{menu_text}"}
    ]
    kwargs = dict(
        model=model_name,
        messages=messages,
        max_tokens=8192 if model_name == "gpt-4o" else 8192,
    )
    if model_name == "o4-mini":
        kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content

def flatten_menu_json(menu_json):
    flat = []
    for item in menu_json:
        category = item.get("category", "")
        item_name = item.get("item_name", "")
        for size in item.get("sizes", []):
            row = {
                "category": category,
                "item_name": item_name,
                "size_name": size.get("size_name", ""),
                "price": size.get("price", ""),
                "modifier_name": "",
                "modifier_price": ""
            }
            flat.append(row)
        for modifier in item.get("modifiers", []):
            row = {
                "category": category,
                "item_name": item_name,
                "size_name": "",
                "price": "",
                "modifier_name": modifier.get("modifier_name", ""),
                "modifier_price": modifier.get("price", "")
            }
            flat.append(row)
        if not item.get("sizes") and not item.get("modifiers"):
            flat.append({
                "category": category,
                "item_name": item_name,
                "size_name": "",
                "price": "",
                "modifier_name": "",
                "modifier_price": ""
            })
    return flat

def extract_menu_text_from_url(url):
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                           "AppleWebKit/537.36 (KHTML, like Gecko) "
                           "Chrome/124.0.0.0 Safari/537.36"
            )
            page = context.new_page()
            page.goto(url, timeout=30000)
            page.wait_for_timeout(4000)  # let page JS load
            html = page.content()
            browser.close()
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.extract()
        text = soup.get_text(separator="\n")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        filtered = [line for line in lines if any(char.isdigit() for char in line) or len(line.split()) <= 10]
        return "\n".join(filtered)
    except Exception as e:
        st.warning(f"Failed to fetch/parse URL: {e}")
        return ""

menu_json = []
model_name = "o4-mini" if use_o4mini else "gpt-4o"

if uploaded_file:
    filename = uploaded_file.name
    ext = filename.split(".")[-1].lower()
    st.write(f"Processing: {filename}")

    if ext == "pdf":
        file_path = f"tmp_{filename}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())
        if not force_vision:
            text = ""
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            if text.strip():
                st.info("Using text extraction (pdfplumber)...")
                text_chunks = [text[i:i+2000] for i in range(0, len(text), 2000)]
                for idx, chunk in enumerate(text_chunks):
                    st.write(f"Processing chunk {idx+1} of {len(text_chunks)}...")
                    gpt_output = run_text_api(chunk, DEFAULT_PROMPT, model_name)
                    parsed = parse_gpt_output(gpt_output)
                    if parsed:
                        menu_json.extend(parsed)
        if force_vision or not menu_json:
            st.info("Using vision (image) mode for PDF pages...")
            pages = convert_from_path(file_path)
            for idx, page in enumerate(pages):
                img_path = f"tmp_page_{idx}.jpg"
                page.save(img_path, "JPEG")
                with open(img_path, "rb") as imgf:
                    gpt_output = run_vision_api(imgf.read(), "jpg", DEFAULT_PROMPT, model_name)
                    parsed = parse_gpt_output(gpt_output)
                    if parsed:
                        menu_json.extend(parsed)
                if os.path.exists(img_path):
                    os.remove(img_path)
        if os.path.exists(file_path):
            os.remove(file_path)
    elif ext in ["jpg", "jpeg", "png"]:
        st.info("Using vision (image) mode...")
        gpt_output = run_vision_api(uploaded_file.read(), ext, DEFAULT_PROMPT, model_name)
        parsed = parse_gpt_output(gpt_output)
        if parsed: menu_json.extend(parsed)

elif menu_url:
    st.write(f"Fetching menu from: {menu_url}")
    menu_text = extract_menu_text_from_url(menu_url)
    if menu_text.strip():
        st.info("Extracted menu text from web page. Running model...")
        text_chunks = [menu_text[i:i+2000] for i in range(0, len(menu_text), 2000)]
        for idx, chunk in enumerate(text_chunks):
            st.write(f"Processing chunk {idx+1} of {len(text_chunks)}...")
            gpt_output = run_text_api(chunk, DEFAULT_PROMPT, model_name)
            parsed = parse_gpt_output(gpt_output)
            if parsed:
                menu_json.extend(parsed)
    else:
        st.warning("No usable menu text found at this URL.")

if menu_json:
    st.success("Extraction complete! Sample JSON below:")
    st.json(menu_json)
    flat_data = flatten_menu_json(menu_json)
    df = pd.DataFrame(flat_data)
    st.write("Menu in Table Format (sizes & modifiers split):")
    st.dataframe(df)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download as CSV", csv, "menu.csv")
    st.download_button("Download JSON", json.dumps(menu_json, indent=2), "menu.json")
else:
    st.info("Please upload a menu file or enter a menu URL above.")
