"""Figure descriptions with a vision-language model served by vLLM (vllm-metal) — Phase 5.

Reads the figure images that Docling already extracted (data/paper.docling.json), sends each
one to the VLM through vLLM's OpenAI-compatible API, and saves the descriptions to
data/paper.figures.json. Then `ingest.py --reset` picks that file up and indexes every figure
as a chunk with chunk_type="figure", so questions about charts can be answered.

Run (vLLM must be serving VLLM_MODEL on VLLM_BASE_URL — see README):
    uv run python ingest/describe_figures.py
    uv run python ingest/ingest.py --reset        # re-index text + tables + figures
Then stop vLLM to free memory.

Already-described figures are skipped on re-runs (the JSON acts as a cache);
use --redo to describe everything again.
"""

import argparse
import base64
import io
import json
import os
import re
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from docling_core.types.doc import DoclingDocument, PictureItem, SectionHeaderItem

load_dotenv()

PDF_PATH = Path(os.getenv("PDF_PATH", "data/paper.pdf"))
DOCLING_JSON = PDF_PATH.with_suffix(".docling.json")   # written by ingest.py
FIGURES_JSON = PDF_PATH.with_suffix(".figures.json")   # written by this script
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_MODEL = os.getenv("VLLM_MODEL", "mlx-community/Qwen3-VL-4B-Instruct-4bit")

# Docling also extracts thin decorative banners (~50 px tall section headers); skip them.
MIN_HEIGHT_PX = 200

PROMPT = """This image is a figure from the report "2025 Alzheimer's Disease Facts and Figures".
Caption: {caption}

Describe the figure so that someone who cannot see it can answer questions about it:
- What type of chart or diagram it is and what it shows.
- ALL numbers, percentages, years, categories and labels that are visible, with what each refers to.
- The main trend or takeaway.
Write plain text, no more than 200 words. Do not invent values that are not visible."""


def clean_caption(text: str) -> str:
    # Docling reads the PDF's letter-spaced "F I G U R E 1 0" literally; turn it into "Figure 10".
    # \s* = any spaces; ([\d\s]+?) = the digits (still spaced), captured to rebuild the number.
    return re.sub(r"F\s*I\s*G\s*U\s*R\s*E\s*([\d\s]+?)(?=\s[A-Z])",
                  lambda m: "Figure " + m.group(1).replace(" ", ""), text).strip()


def collect_figures(doc: DoclingDocument) -> list[dict]:
    """Walk the document in reading order, remembering the last section heading seen,
    and return every real figure with its image, caption, page and section."""
    figures, section = [], ""
    # iterate_items() yields (item, depth) pairs in reading order.
    for item, _depth in doc.iterate_items():
        if isinstance(item, SectionHeaderItem):
            section = item.text
        elif isinstance(item, PictureItem):
            image = item.get_image(doc)  # PIL image (stored in the JSON by ingest.py)
            if image is None or image.height < MIN_HEIGHT_PX:
                continue
            figures.append({
                "id": item.self_ref,               # e.g. "#/pictures/12" — stable key for the cache
                "page": item.prov[0].page_no,
                "section": section,
                "caption": clean_caption(item.caption_text(doc)),
                "image": image,
            })
    return figures


def to_data_url(image) -> str:
    # The OpenAI API accepts images inline as "data URLs": data:image/png;base64,<bytes>
    buf = io.BytesIO()  # an in-memory file
    image.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def describe(client: httpx.Client, fig: dict) -> str:
    r = client.post(f"{VLLM_BASE_URL}/chat/completions", json={
        "model": VLLM_MODEL,
        "messages": [{
            "role": "user",
            # A message can mix parts: an image part and a text part.
            "content": [
                {"type": "image_url", "image_url": {"url": to_data_url(fig["image"])}},
                {"type": "text", "text": PROMPT.format(caption=fig["caption"] or "(none)")},
            ],
        }],
        "max_tokens": 400,
        "temperature": 0.1,  # low = stick to what's in the image
    })
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe figures with a VLM on vLLM")
    parser.add_argument("--redo", action="store_true", help="ignore cached descriptions")
    args = parser.parse_args()

    doc = DoclingDocument.load_from_json(DOCLING_JSON)
    figures = collect_figures(doc)
    cache = {} if args.redo or not FIGURES_JSON.exists() else {
        f["id"]: f for f in json.loads(FIGURES_JSON.read_text())
    }
    print(f"{len(figures)} figures ({sum(f['id'] in cache for f in figures)} already described)")

    results = []
    with httpx.Client(timeout=300) as client:
        for i, fig in enumerate(figures, start=1):
            if fig["id"] in cache:
                results.append(cache[fig["id"]])
                continue
            t = time.perf_counter()
            desc = describe(client, fig)
            print(f"[{i}/{len(figures)}] p.{fig['page']} {fig['caption'][:60] or '(no caption)'}"
                  f" — {time.perf_counter() - t:.1f}s")
            results.append({k: v for k, v in fig.items() if k != "image"} | {"description": desc})
            # Save after every figure so a crash halfway doesn't lose the work done so far.
            FIGURES_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    FIGURES_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Saved {len(results)} descriptions to {FIGURES_JSON}")


if __name__ == "__main__":
    main()
