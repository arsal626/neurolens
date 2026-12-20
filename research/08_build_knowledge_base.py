"""
STEP 8: Build the knowledge base (RAG index) for the brain tumor agent.

What it does
  1. Reads every .docx in KB_DIR (your literature review, later also other documents).
  2. Splits each file by its headings, then into ~800-character chunks (LangChain).
  3. Embeds the chunks with a small LOCAL model (no API key, no rate limits).
  4. Saves a FAISS index to Drive.
  5. Tests retrieval with a few questions (including an off-topic one), so you can see
     what a "relevant" similarity score looks like. The agent will use that later.

Before running:
  - Create the folder  MyDrive/brain_tumor_agent/knowledge/
  - Put ONE copy of the literature review .docx there (you have two almost identical copies; use one).
Run on a CPU runtime. Takes about 1-2 minutes.
"""
# !pip install -q langchain langchain-community langchain-huggingface langchain-text-splitters faiss-cpu sentence-transformers python-docx

import os, glob, hashlib, docx
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ───────────────────────── CONFIG ─────────────────────────
DRIVE_ROOT  = "/drive"                       # use "/content/drive" if that is where you mounted
KB_DIR      = f"{DRIVE_ROOT}/MyDrive/brain_tumor_agent/knowledge"
INDEX_DIR   = f"{DRIVE_ROOT}/MyDrive/brain_tumor_agent/faiss_index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE, CHUNK_OVERLAP = 800, 100
# ──────────────────────────────────────────────────────────

if not os.path.exists(f"{DRIVE_ROOT}/MyDrive"):
    from google.colab import drive
    drive.mount(DRIVE_ROOT)
files = sorted(glob.glob(f"{KB_DIR}/*.docx"))
assert files, f"No .docx files found in {KB_DIR}. Create the folder and put the literature review there."
print("Knowledge files:", [os.path.basename(f) for f in files])

# ───────────── read a docx in order (paragraphs AND tables), grouped by heading ─────────────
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
    sections, heading, buf = [], "Start", []
    def flush():
        text = "\n".join(buf).strip()
        if text and heading != "Start":          # "Start" = title page (names, IDs): never index it
            sections.append((heading, text))
    for b in iter_blocks(d):
        if isinstance(b, Paragraph):
            t = b.text.strip()
            if not t:
                continue
            if style_name(b).lower().startswith("heading"):
                flush(); buf.clear(); heading = t
            else:
                buf.append(t)
        else:                                            # table -> "cell | cell | cell" rows
            for row in b.rows:
                cells = []
                for c in row.cells:
                    if c.text.strip() and c.text.strip() not in cells:
                        cells.append(c.text.strip())
                if cells:
                    buf.append(" | ".join(cells))
    flush()
    return sections

docs = []
for f in files:
    for heading, text in read_sections(f):
        docs.append(Document(page_content=f"{heading}\n{text}",
                             metadata={"source": os.path.basename(f), "section": heading}))
print(f"Sections read: {len(docs)}")

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
chunks, seen = [], set()
for c in splitter.split_documents(docs):
    h = hashlib.md5(c.page_content.encode("utf-8")).hexdigest()
    if h in seen:                                        # skip exact duplicate chunks
        continue
    seen.add(h)
    chunks.append(c)
print(f"Chunks: {len(chunks)} (avg {sum(len(c.page_content) for c in chunks)//len(chunks)} characters)")

# ───────────────────── embed + save ─────────────────────
emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL,
                            encode_kwargs={"normalize_embeddings": True})
store = FAISS.from_documents(chunks, emb)
os.makedirs(INDEX_DIR, exist_ok=True)
store.save_local(INDEX_DIR)
print(f"✓ Index saved to {INDEX_DIR}")

# ───────────────────── test retrieval ─────────────────────
def show(q, k=3):
    print("\n" + "=" * 70 + f"\nQ: {q}\n" + "=" * 70)
    for doc, dist in store.similarity_search_with_score(q, k=k):
        sim = 1 - dist / 2                               # vectors are normalized: squared L2 -> cosine
        snippet = doc.page_content.replace("\n", " ")[:220]
        print(f"  sim={sim:.3f} | [{doc.metadata['section']}] {snippet}...")

TEST_QUESTIONS = [
    "What is a glioma?",
    "Why is transfer learning used for brain MRI classification?",
    "What accuracy did Cheng et al. report?",
    "What are the limitations of deep learning for brain tumor detection?",
    "What is the capital of France?",                    # off-topic: should score LOW
]
for q in TEST_QUESTIONS:
    show(q)

print("\nLook at the 'sim' numbers: relevant questions should score clearly higher than the off-topic one.")
print("Send me the output and I will pick a relevance cutoff for the agent.")
