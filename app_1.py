import os
import json
import pandas as pd
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
from io import BytesIO
import uuid

from parser_utils import (
    DEFAULT_PROMPT,
    run_text_chunks,
    run_vision_once,
    run_vision_tiled,
    extract_text_from_pdf,
    pdf_to_images,
    extract_menu_text_from_url,
)

# ---- Setup ----
load_dotenv()
OPEN_AI_KEY = os.getenv("OPEN_AI_KEY")
client = OpenAI(api_key=OPEN_AI_KEY)

st.set_page_config(page_title="Menu Extractor", layout="wide")
st.title("Menu PDF/Image/URL → Custom CSV Format")

# ---- Controls ----
colA, colB, colC = st.columns(3)
with colA:
    use_o4mini_for_text = st.checkbox("Use o4-mini for PDF text", value=False)
with colB:
    force_pdf_vision = st.checkbox("Force PDF vision (skip text)", value=False)
with colC:
    use_tiling = st.checkbox("Use tiling for vision", value=True)

custom_prompt = st.text_area(
    "Prompt (optional — leave blank to use recommended default)",
    value="",
    height=180,
    help="Tune this if you want extra structure/rules."
)

vision_model = "o4-mini"  
text_model   = "o4-mini" if use_o4mini_for_text else "gpt-4o"

uploaded_file = st.file_uploader("Upload a menu PDF or image", type=["pdf", "jpg", "jpeg", "png"])
menu_url = st.text_input("…or paste a menu URL")

PROMPT = custom_prompt.strip() or DEFAULT_PROMPT

menu_json = []

# ---- URL path (text-only) ----
if menu_url and not uploaded_file:
    st.info("Fetching site with Playwright → text → LLM")
    txt = extract_menu_text_from_url(menu_url)
    if not txt.strip():
        st.error("No extractable text found (site may be blocked).")
    else:
        with st.spinner("Parsing…"):
            menu_json = run_text_chunks(client, txt, PROMPT, text_model)

# ---- File path ----
elif uploaded_file:
    name = uploaded_file.name
    ext = name.split(".")[-1].lower()
    st.write(f"**File:** {name}")
    if ext in ["jpg", "jpeg", "png"]:
        b = uploaded_file.read()
        with st.spinner("Vision parsing image…"):
            if use_tiling:
                menu_json = run_vision_tiled(client, b, PROMPT, vision_model, tile_px=1200, overlap=120)
            else:
                menu_json = run_vision_once(client, b, ext, PROMPT, vision_model) or []

    elif ext == "pdf":
        # Try text
        if not force_pdf_vision:
            with st.spinner("Extracting text from PDF…"):
                txt = extract_text_from_pdf(uploaded_file)
                if not isinstance(txt, str) or not txt.strip():
                    txt = ""

            if txt:
                with st.spinner(f"Parsing PDF text with {text_model}…"):
                    menu_json = run_text_chunks(client, txt, PROMPT, text_model)

        # Fallback to vision if forced or text empty
        if not menu_json:
            with st.spinner("Converting PDF pages to images and running vision…"):
                tmp_path = os.path.join("/tmp", f"uploaded_{name}")
                with open(tmp_path, "wb") as f:
                    f.write(uploaded_file.getvalue())

                pages = pdf_to_images(tmp_path, dpi=220)
                os.remove(tmp_path)

                collected = []
                for i, page_bytes in enumerate(pages, start=1):
                    st.write(f"Page {i} / {len(pages)}")
                    if use_tiling:
                        part = run_vision_tiled(client, page_bytes, PROMPT, vision_model, tile_px=1200, overlap=120)
                    else:
                        part = run_vision_once(client, page_bytes, "jpg", PROMPT, vision_model) or []
                    collected.extend(part)
                menu_json = collected


def create_custom_csv_format(menu_json):
    """
    Transform the menu JSON into the custom CSV format specified in the sample.
    Creates three separate DataFrames: categories, items, and variants.
    """
    if not menu_json:
        return None, None, None
    
    categories = []
    items = []
    variants = []
    
    # Keep track of unique categories and assign IDs
    category_map = {}
    category_counter = 100  # Start from 100 as in sample
    item_counter = 100      # Start from 100 for items
    variant_counter = 0     # Start from 0 for variants
    
    for item_data in menu_json:
        category_name = item_data.get("category", "").strip()
        item_name = item_data.get("item_name", "").strip()
        item_desc = item_data.get("description", "").strip()
        sizes = item_data.get("sizes", []) or []
        
        # Handle category
        if category_name and category_name not in category_map:
            category_id = category_counter
            category_map[category_name] = category_id
            categories.append({
                "Category Nid": category_id,
                "Category Name": category_name,
                "Category Desc": f"Description of {category_name}"  # Default description
            })
            category_counter += 1
        
        # Handle item
        if item_name:
            item_id = item_counter
            
            # Get the base price (first size price or 0)
            base_price = 0.0
            if sizes:
                base_price = float(sizes[0].get("price", 0))
            
            items.append({
                "Item Nid": item_id,
                "Item Name": item_name,
                "Item Price": f"{base_price:.5f}",
                "Item Desc": item_desc,
                "Item Image": "14571842"  # Default image ID as in sample
            })
            
            # Handle variants (sizes)
            for size_data in sizes:
                size_name = size_data.get("size_name", "").strip()
                size_price = float(size_data.get("price", 0))
                
                if size_name:
                    variants.append({
                        "Item Nid": item_id,
                        "Item Name": item_name,
                        "Variant Nid": variant_counter,
                        "Variant Name": size_name,
                        "Variant Price": f"{size_price:.5f}"
                    })
                    variant_counter += 1
            
            # If no sizes, create a default variant
            if not sizes:
                variants.append({
                    "Item Nid": item_id,
                    "Item Name": item_name,
                    "Variant Nid": variant_counter,
                    "Variant Name": "Regular",
                    "Variant Price": f"{base_price:.5f}"
                })
                variant_counter += 1
            
            item_counter += 1
    
    # Create DataFrames
    categories_df = pd.DataFrame(categories) if categories else pd.DataFrame()
    items_df = pd.DataFrame(items) if items else pd.DataFrame()
    variants_df = pd.DataFrame(variants) if variants else pd.DataFrame()
    
    return categories_df, items_df, variants_df


# ---- Output ----
if menu_json:
    st.success(f"Parsed {len(menu_json)} items")
    
    # Show original JSON
    with st.expander("View Original JSON Output", expanded=False):
        st.json(menu_json)
    
    # Create custom CSV format
    categories_df, items_df, variants_df = create_custom_csv_format(menu_json)
    
    # Display the three tables
    st.subheader("Categories Table")
    if not categories_df.empty:
        st.dataframe(categories_df, use_container_width=True)
    else:
        st.info("No categories found")
    
    st.subheader("Items Table")
    if not items_df.empty:
        st.dataframe(items_df, use_container_width=True)
    else:
        st.info("No items found")
    
    st.subheader("Variants Table")
    if not variants_df.empty:
        st.dataframe(variants_df, use_container_width=True)
    else:
        st.info("No variants found")
    
    # Download buttons for each CSV
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if not categories_df.empty:
            csv_categories = categories_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Categories CSV",
                csv_categories,
                file_name="menu_categories.csv",
                mime="text/csv"
            )
    
    with col2:
        if not items_df.empty:
            csv_items = items_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Items CSV",
                csv_items,
                file_name="menu_items.csv",
                mime="text/csv"
            )
    
    with col3:
        if not variants_df.empty:
            csv_variants = variants_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Variants CSV",
                csv_variants,
                file_name="menu_variants.csv",
                mime="text/csv"
            )
    
    with col4:
        # Combined CSV with all tables
        if not categories_df.empty or not items_df.empty or not variants_df.empty:
            # Create a combined format similar to the sample
            combined_data = []
            
            # Add headers as in sample
            combined_data.append(["Category Nid", "Category Name", "Category Desc", "Item Nid", "Item Name", "Item Price"])
            combined_data.append(["Id of Category", "Name of Category", "Description of Category", "Id of Item", "Name of Item", "Price of Item"])
            
            # Add category and item data
            if not categories_df.empty and not items_df.empty:
                for _, cat_row in categories_df.iterrows():
                    # Find items for this category
                    matching_items = items_df.head(1)  # For simplicity, just show first item
                    if not matching_items.empty:
                        item_row = matching_items.iloc[0]
                        combined_data.append([
                            cat_row["Category Nid"],
                            cat_row["Category Name"], 
                            cat_row["Category Desc"],
                            item_row["Item Nid"],
                            item_row["Item Name"],
                            item_row["Item Price"]
                        ])
            
            # Add item description section
            if not items_df.empty:
                combined_data.append([])  # Empty row
                combined_data.append(["Item Desc"])
                combined_data.append(["Description of Item"])
                first_item = items_df.iloc[0]
                combined_data.append([first_item["Item Desc"]])
                
                combined_data.append([])  # Empty row
                combined_data.append(["Item Image"])
                combined_data.append(["File Id of Item Image"])
                combined_data.append([first_item["Item Image"]])
            
            # Add variants section
            if not variants_df.empty:
                combined_data.append([])  # Empty row
                combined_data.append(["Item Nid", "Item Name", "Variant Nid", "Variant Name", "Variant Price"])
                combined_data.append(["Id of Item", "Name of Item", "Id of Variant", "Name of Variant", "Price of Variant"])
                first_variant = variants_df.iloc[0]
                combined_data.append([
                    first_variant["Item Nid"],
                    first_variant["Item Name"],
                    first_variant["Variant Nid"], 
                    first_variant["Variant Name"],
                    first_variant["Variant Price"]
                ])
            
            # Convert to DataFrame and CSV
            max_cols = max(len(row) for row in combined_data)
            for row in combined_data:
                row.extend([''] * (max_cols - len(row)))
            
            combined_df = pd.DataFrame(combined_data)
            csv_combined = combined_df.to_csv(index=False, header=False).encode("utf-8")
            
            st.download_button(
                "Download Combined CSV",
                csv_combined,
                file_name="menu_combined_format.csv",
                mime="text/csv"
            )

else:
    st.info("Upload a file or paste a URL to begin.")