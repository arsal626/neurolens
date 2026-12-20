"""
STEP 8b: Improve and MEASURE the retrieval quality of the knowledge base.

Problem seen in Step 8: "What accuracy did Cheng et al. report?" did not retrieve the Cheng section,
because later chunks of a section did not contain the author name, and the References list
polluted some results.

This script compares 4 setups on a small question set (each question has the section that
should be retrieved):
    chunking A: as before (heading only in the first chunk, References included)
    chunking B: section heading added to EVERY chunk, References removed
  x embedding model: all-MiniLM-L6-v2  vs  bge-small-en-v1.5

It prints hit@1 / hit@3 per setup, saves the best index, and suggests a relevance cutoff
(from in-domain vs off-topic questions). Runs on CPU in about 2-3 minutes.
"""
# !pip install -q langchain langchain-community langchain-huggingface langchain-text-splitters faiss-cpu sentence-transformers python-docx

import os, glob, json, hashlib, itertools, numpy as np, docx
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ───────────────────────── CONFIG ─────────────────────────
DRIVE_ROOT = "/drive"                      # use "/content/drive" if that is where you mounted
KB_DIR     = f"{DRIVE_ROOT}/MyDrive/brain_tumor_agent/knowledge"
OUT_ROOT   = f"{DRIVE_ROOT}/MyDrive/brain_tumor_agent"
MODELS     = ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
CHUNK_SIZE, CHUNK_OVERLAP = 800, 100
# ──────────────────────────────────────────────────────────

if not os.path.exists(f"{DRIVE_ROOT}/MyDrive"):
    from google.colab import drive
    drive.mount(DRIVE_ROOT)
files = sorted(glob.glob(f"{KB_DIR}/*.docx"))
assert files, f"No .docx in {KB_DIR}"

# (question, text that must appear in the retrieved section's heading)
EVAL = [
    ("What accuracy did Cheng et al. report?",                      "Cheng"),
    ("What is the best accuracy reported by Aamir et al.?",         "Aamir"),
    ("What did Pashaei et al. find about fine-tuning strategies?",  "Pashaei"),
    ("What did Sultan et al. contribute?",                          "Sultan"),
    ("What did Rasool et al. propose?",                             "Rasool"),
    ("What did Afshar et al. study?",                               "Afshar"),
    ("What method did Kharrat et al. use?",                         "Kharrat"),
    ("What did Deepak and Ameer do?",                               "Deepak"),
    ("What are the four tumor classes?",                            "Brain Tumor Types"),
    ("Which MRI modalities are used for brain tumor imaging?",      "MRI Imaging"),
    ("How do convolutional neural networks work?",                  "Convolutional Neural"),
    ("What is transfer learning?",                                  "Transfer Learning"),
    ("What is data augmentation and why is it used?",               "Data Augmentation"),
    ("What evaluation metrics will the project use?",               "System Architecture"),
]
OFF_TOPIC = ["What is the capital of France?", "How do I bake a chocolate cake?",
             "Who won the last cricket world cup?", "What is the price of Bitcoin?",
             "Explain how to change a car tire.", "What is the weather in Lahore?"]

# ───────────── read docx (paragraphs + tables) grouped by heading ─────────────
def iter_blocks(d):
    for child in d.element.body.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, d)
        elif child.tag.endswith("}tbl"):
            yield Table(child, d)

def style_name(p):
    try:
        return p.style.name or ""
    except Exception:
        return ""

def read_sections(path):
    d = docx.Document(path)
    out, heading, buf = [], "Start", []
    def flush():
        text = "\n".join(buf).strip()
        if text and heading != "Start":
            out.append((os.path.basename(path), heading, text))
    for b in iter_blocks(d):
        if isinstance(b, Paragraph):
            t = b.text.strip()
            if not t:
                continue
            if style_name(b).lower().startswith("heading"):
                flush(); buf.clear(); heading = t
            else:
                buf.append(t)
        else:
            for row in b.rows:
                cells = []
                for c in row.cells:
                    if c.text.strip() and c.text.strip() not in cells:
                        cells.append(c.text.strip())
                if cells:
                    buf.append(" | ".join(cells))
    flush()
    return out

sections = [s for f in files for s in read_sections(f)]
print(f"Sections: {len(sections)}")
print("Section headings:")
for _src, _h, _ in sections:
    print("  -", _h)

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

def build_chunks(variant):
    chunks, seen = [], set()
    for src, heading, text in sections:
        if variant == "B" and heading.lower().startswith("references"):
            continue
        if variant == "A":                                        # old way
            pieces = splitter.split_text(f"{heading}\n{text}")
        else:                                                     # heading on EVERY chunk
            pieces = [f"{heading}\n{p}" for p in splitter.split_text(text)]
        for p in pieces:
            h = hashlib.md5(p.encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            chunks.append(Document(page_content=p, metadata={"source": src, "section": heading}))
    return chunks

# ───────────────────── evaluate every setup ─────────────────────
def hit_rates(store, k=3):
    h1 = h3 = 0
    for q, must in EVAL:
        res = store.similarity_search_with_score(q, k=k)
        secs = [d.metadata["section"] for d, _ in res]
        h1 += must.lower() in secs[0].lower()
        h3 += any(must.lower() in s.lower() for s in secs)
    return h1 / len(EVAL), h3 / len(EVAL)

embedders, results, stores = {}, [], {}
for model, variant in itertools.product(MODELS, ["A", "B"]):
    if model not in embedders:
        embedders[model] = HuggingFaceEmbeddings(model_name=model, encode_kwargs={"normalize_embeddings": True})
    chunks = build_chunks(variant)
    store = FAISS.from_documents(chunks, embedders[model])
    h1, h3 = hit_rates(store)
    results.append({"model": model.split("/")[-1], "chunking": variant, "chunks": len(chunks),
                    "hit@1": round(h1, 2), "hit@3": round(h3, 2)})
    stores[(model, variant)] = (store, len(chunks))

print("\n" + "=" * 70 + "\nRETRIEVAL RESULTS  (14 questions; hit = correct section among the top results)\n" + "=" * 70)
print(f"{'embedding model':<22}{'chunking':<10}{'chunks':<8}{'hit@1':<8}{'hit@3':<8}")
for r in results:
    print(f"{r['model']:<22}{r['chunking']:<10}{r['chunks']:<8}{r['hit@1']:<8}{r['hit@3']:<8}")

best = max(results, key=lambda r: (r["hit@3"], r["hit@1"], r["chunking"] == "B"))
best_model = next(m for m in MODELS if m.split("/")[-1] == best["model"])
store, n_chunks = stores[(best_model, best["chunking"])]
print(f"\n✓ Best setup: {best['model']} + chunking {best['chunking']}  (hit@1={best['hit@1']}, hit@3={best['hit@3']})")

# ───────────────────── questions that still fail ─────────────────────
print("\nQuestions where the right section is NOT in the top 3:")
fails = 0
for q, must in EVAL:
    res = store.similarity_search_with_score(q, k=3)
    if not any(must.lower() in d.metadata["section"].lower() for d, _ in res):
        fails += 1
        print(f"  - {q}  (expected '{must}', got: {[d.metadata['section'][:30] for d, _ in res]})")
if not fails:
    print("  none")

# ───────────────────── relevance cutoff ─────────────────────
def top1(q):
    d, dist = store.similarity_search_with_score(q, k=1)[0]
    return float(1 - dist / 2)                                 # normalized vectors: L2^2 -> cosine

in_dom  = [top1(q) for q, _ in EVAL]
off_top = [top1(q) for q in OFF_TOPIC]
lo, hi = min(in_dom), max(off_top)
print(f"\nTop-1 similarity, in-domain questions : min {lo:.3f} | median {np.median(in_dom):.3f}")
print(f"Top-1 similarity, off-topic questions : max {hi:.3f} | median {np.median(off_top):.3f}")
cutoff = float(round((lo + hi) / 2, 3) if lo > hi else round(hi + 0.05, 3))
print(f"Suggested relevance cutoff: {cutoff}" + ("" if lo > hi else "  (WARNING: the two groups overlap)"))

# ───────────────────── save best index + config ─────────────────────
idx_dir = f"{OUT_ROOT}/faiss_index_v2"
os.makedirs(idx_dir, exist_ok=True)
store.save_local(idx_dir)
json.dump({"embedding_model": best_model, "chunking": best["chunking"], "chunk_size": CHUNK_SIZE,
           "chunk_overlap": CHUNK_OVERLAP, "index_dir": idx_dir, "relevance_cutoff": cutoff,
           "hit_at_1": best["hit@1"], "hit_at_3": best["hit@3"], "n_eval_questions": len(EVAL),
           "note": "cutoff estimated from a small question set; re-check when the knowledge base grows"},
          open(f"{OUT_ROOT}/rag_config.json", "w"), indent=2)
print(f"\n✓ Saved index -> {idx_dir}\n✓ Saved rag_config.json -> {OUT_ROOT}")
