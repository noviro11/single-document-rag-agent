"""Ingestion: PDF -> Docling -> chunks -> embeddings (embed service) -> OpenSearch.

Run from the project root (embed service must be running on EMBED_URL):
    uv run python ingest/ingest.py            # index into existing index (creates it if missing)
    uv run python ingest/ingest.py --reset    # delete + recreate the index first (use this when re-running)
    uv run python ingest/ingest.py --reconvert  # ignore the cached Docling JSON and parse the PDF again

Step 1 (slow, minutes): Docling parses the PDF (layout + table structure models).
        The result is cached in data/paper.docling.json so re-runs skip this step,
        and Phase 5 can read the figure images from it without parsing again.
Step 2: HybridChunker splits the document into ~512-token chunks that respect sections.
Step 3: each chunk is embedded as a "passage" by our embed service (2048-dim vectors).
Step 4: chunks are bulk-indexed into OpenSearch; the hybrid search pipeline is created.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx  # HTTP client (like `requests`); used to call the embed service
from dotenv import load_dotenv
from opensearchpy import OpenSearch, helpers  # helpers.bulk = send many documents in one request

from docling.chunking import HybridChunker
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc import DocItemLabel, DoclingDocument, ImageRefMode
from transformers import AutoTokenizer

load_dotenv()

PDF_PATH = Path(os.getenv("PDF_PATH", "data/paper.pdf"))
CACHE_PATH = PDF_PATH.with_suffix(".docling.json")  # data/paper.pdf -> data/paper.docling.json
OPENSEARCH_URL = os.getenv("OPENSEARCH_URL", "http://localhost:9200")
INDEX = os.getenv("OPENSEARCH_INDEX", "paper_chunks")
EMBED_URL = os.getenv("EMBED_URL", "http://localhost:8001")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nvidia/Nemotron-3-Embed-1B-BF16")
SEARCH_PIPELINE = os.getenv("SEARCH_PIPELINE", "hybrid-pipeline")

MAX_TOKENS = 512    # chunk size limit, counted with the EMBEDDING model's tokenizer
EMBED_BATCH = 32    # chunks per HTTP request to the embed service
EMBED_DIM = 2048

# Sections we don't want in the index (a 119-page report has a huge reference list
# that would pollute search results with citation strings).
SKIP_SECTIONS = {"references", "acknowledgments", "acknowledgements"}


# ---------------------------------------------------------------- Step 1: Docling
def load_document(reconvert: bool) -> DoclingDocument:
    if CACHE_PATH.exists() and not reconvert:
        print(f"[1/4] Loading cached Docling output {CACHE_PATH}")
        return DoclingDocument.load_from_json(CACHE_PATH)

    print(f"[1/4] Converting {PDF_PATH} with Docling (takes a few minutes)...")
    opts = PdfPipelineOptions(
        do_ocr=False,                 # the PDF has real text, so OCR would only cost time
        do_table_structure=True,      # TableFormer model: rebuilds rows/columns of tables
        generate_picture_images=True, # keep figure images (used in Phase 5 for Qwen-VL)
        images_scale=2.0,             # 2x resolution for those images (more legible)
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice.MPS),  # Mac GPU
    )
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )
    t = time.perf_counter()
    doc = converter.convert(PDF_PATH).document
    print(f"      converted in {time.perf_counter() - t:.0f}s")
    # EMBEDDED = images stored inside the JSON as base64, so it is one self-contained file.
    doc.save_as_json(CACHE_PATH, image_mode=ImageRefMode.EMBEDDED)
    return doc


# ---------------------------------------------------------------- Step 2: chunking
def make_chunks(doc: DoclingDocument) -> list[dict]:
    # Use the embedding model's own tokenizer so "512 tokens" means 512 tokens *for that model*.
    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL), max_tokens=MAX_TOKENS
    )
    chunker = HybridChunker(tokenizer=tokenizer)  # merge_peers=True by default: glues tiny
                                                  # neighbouring pieces of the same section
    chunks = []
    for chunk in chunker.chunk(dl_doc=doc):
        headings = chunk.meta.headings or []       # e.g. ["Prevalence", "Estimates by state"]
        section = headings[-1] if headings else ""  # most specific heading = "section"
        if any(h.strip().lower() in SKIP_SECTIONS for h in headings):
            continue

        # Each chunk points back to the document items (paragraphs, tables...) it came from;
        # each item has a "provenance" (prov) with the page number.
        items = chunk.meta.doc_items
        pages = [p.page_no for it in items for p in (it.prov or [])]
        is_table = any(it.label == DocItemLabel.TABLE for it in items)

        chunks.append({
            "text": chunk.text,                          # what we show to the user / the LLM
            # contextualize() = headings + text; embedding THIS gives better vectors
            # because a bare table row doesn't say what it's about.
            "embed_text": chunker.contextualize(chunk=chunk),
            "section": section,
            "headings": " > ".join(headings),
            "page": min(pages) if pages else 0,
            "chunk_type": "table" if is_table else "text",
        })
    print(f"[2/4] {len(chunks)} chunks "
          f"({sum(c['chunk_type'] == 'table' for c in chunks)} with tables)")
    return chunks


def figure_chunks() -> list[dict]:
    """Figure descriptions made by describe_figures.py (Phase 5), if that file exists."""
    path = PDF_PATH.with_suffix(".figures.json")
    if not path.exists():
        return []
    chunks = []
    for f in json.loads(path.read_text()):
        text = f"{f['caption'] or 'Figure'} (page {f['page']})\nDescription: {f['description']}"
        chunks.append({
            "text": text,
            "embed_text": f"{f['section']}\n{text}",  # same idea as contextualize(): add the heading
            "section": f["section"],
            "headings": f["section"],
            "page": f["page"],
            "chunk_type": "figure",
        })
    print(f"      + {len(chunks)} figure descriptions from {path}")
    return chunks


# ---------------------------------------------------------------- Step 3: embeddings
def embed_chunks(chunks: list[dict]) -> None:
    print(f"[3/4] Embedding via {EMBED_URL} ...")
    t = time.perf_counter()
    with httpx.Client(timeout=600) as client:  # generous timeout: a batch can take a while
        for i in range(0, len(chunks), EMBED_BATCH):
            batch = chunks[i:i + EMBED_BATCH]
            r = client.post(f"{EMBED_URL}/embed",
                            json={"texts": [c["embed_text"] for c in batch], "kind": "passage"})
            r.raise_for_status()  # turn HTTP errors (4xx/5xx) into a Python exception
            for c, vec in zip(batch, r.json()["vectors"]):
                c["embedding"] = vec
            # end="\r" returns to the start of the line so the counter updates in place;
            # flush=True pushes it to the screen now (without a newline Python would hold it back).
            print(f"      {min(i + EMBED_BATCH, len(chunks))}/{len(chunks)}", end="\r", flush=True)
    print(f"\n      embedded in {time.perf_counter() - t:.0f}s")


# ---------------------------------------------------------------- Step 4: OpenSearch
INDEX_BODY = {
    "settings": {"index": {"knn": True, "number_of_replicas": 0}},  # replicas=0: single node
    "mappings": {
        "properties": {
            "text": {"type": "text"},                       # analyzed -> BM25 keyword search
            "embedding": {
                "type": "knn_vector",                       # vector field -> k-NN search
                "dimension": EMBED_DIM,
                "method": {"name": "hnsw", "engine": "lucene", "space_type": "cosinesimil"},
            },
            "section": {"type": "keyword"},                 # keyword = exact value, not analyzed
            "headings": {"type": "text"},
            "page": {"type": "integer"},
            "chunk_type": {"type": "keyword"},              # text | table | figure
        }
    },
}

# Search pipeline used by backend/search.py's hybrid query. BM25 scores (0..~20) and
# cosine scores (0..1) live on different scales, so the normalization-processor rescales
# both to 0..1 (min_max) and then averages them with weights [BM25, k-NN].
PIPELINE_BODY = {
    "description": "Hybrid BM25 + k-NN",
    "phase_results_processors": [{
        "normalization-processor": {
            "normalization": {"technique": "min_max"},
            "combination": {"technique": "arithmetic_mean", "parameters": {"weights": [0.3, 0.7]}},
        }
    }],
}


def index_chunks(chunks: list[dict], reset: bool) -> None:
    client = OpenSearch(OPENSEARCH_URL)
    if reset and client.indices.exists(index=INDEX):
        client.indices.delete(index=INDEX)
        print(f"      deleted index {INDEX}")
    if not client.indices.exists(index=INDEX):
        client.indices.create(index=INDEX, body=INDEX_BODY)
        print(f"      created index {INDEX}")

    # The search pipeline lives in the cluster, so PUT it here once (PUT = create or replace).
    client.transport.perform_request("PUT", f"/_search/pipeline/{SEARCH_PIPELINE}", body=PIPELINE_BODY)

    # helpers.bulk takes an iterable of "actions"; this generator yields one per chunk.
    actions = (
        {"_index": INDEX, "_id": f"chunk-{i}",
         **{k: v for k, v in c.items() if k != "embed_text"}}  # copy all fields except embed_text
        for i, c in enumerate(chunks)
    )
    ok, errors = helpers.bulk(client, actions, raise_on_error=False)
    client.indices.refresh(index=INDEX)  # make the new docs searchable right away
    print(f"[4/4] indexed {ok} chunks into '{INDEX}'" + (f", {len(errors)} errors" if errors else ""))
    if errors:
        print(errors[:2])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reset", action="store_true", help="delete and recreate the index")
    parser.add_argument("--reconvert", action="store_true", help="re-run Docling on the PDF")
    args = parser.parse_args()

    if not PDF_PATH.exists():
        sys.exit(f"PDF not found: {PDF_PATH}")
    doc = load_document(args.reconvert)
    chunks = make_chunks(doc) + figure_chunks()
    embed_chunks(chunks)
    index_chunks(chunks, args.reset)


if __name__ == "__main__":
    main()
