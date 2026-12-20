# NeuroLens

Explainable brain MRI analysis. Upload a slice and get a classification, a Grad-CAM attention heatmap and a
plain-language explanation grounded in published research. Low-confidence cases are **referred to a human instead of guessed**.

> Informational output of a machine-learning model. Not a medical device; it does not provide a diagnosis.

## Demo
<!-- Add a screenshot or GIF (under 10 MB) to assets/ and uncomment: -->
<!-- ![NeuroLens demo](assets/demo.gif) -->
Video walkthrough: _add your LinkedIn post link here_

## What it does
- **Classifier:** ConvNeXt-Base (glioma / meningioma / pituitary tumor / no tumor), fine-tuned in four phases.
- **Safety rule:** answers only above a confidence threshold, and a "no tumor" answer needs extra-high confidence.
  Referred cases show no class and no heatmap.
- **Explainability:** Grad-CAM heatmap for every answered case.
- **Grounded Q&A:** LangGraph workflow with hybrid retrieval (BM25 + vector, reciprocal rank fusion), a relevance gate,
  and an LLM instructed to answer only from retrieved passages and cite them.
- **Web app:** FastAPI backend and a hand-built single-page front end (light/dark theme, responsive, accessible).

## Results (held-out, de-duplicated test set, n = 1,392)
| Protocol | Accuracy |
|---|---|
| Model chosen on the test set, leaked copies kept | 96.4% |
| **Clean data, validation-based model selection** | **94.5%** (macro-F1 0.944) |

- 438 test images were copies of training images, and many duplicates existed inside the training set. All were removed and the model retrained.
- Calibration (ECE) on the test set: 0.034.
- Safety rule: tumors missed as "no tumor" fell from 22 to 1 on the test set, with about 13% of cases referred. Small counts, indicative only.
- Retrieval (14 hand-written questions): hybrid hit@3 = 0.93 vs 0.86 for vector-only.

## Limitations
One public dataset and no patient IDs (same-patient leakage cannot be excluded); no clinical or external validation;
glioma has the lowest recall. Explanations come from a small knowledge base and a language model and can contain errors.

## Project layout
```
server.py            FastAPI app and API routes
agent_core.py        classifier, Grad-CAM, abstain rule, hybrid retrieval, LangGraph workflow
download_weights.py  fetches the model weights from the Hugging Face Hub
static/index.html    front end
models/              results.json, abstain_config.json   (best_val.pth is downloaded, not stored in git)
rag/                 rag_config.json, faiss_index_v2/
research/            the scripts used to train, clean, evaluate and analyse the model (in order)
```

## Run locally
```bash
pip install -r requirements.txt
python download_weights.py          # one-time: downloads models/best_val.pth (about 350 MB)
export GROQ_API_KEY=your_key        # Windows PowerShell:  $env:GROQ_API_KEY="your_key"
uvicorn server:app --port 8000      # open http://localhost:8000
```
A free Groq API key is needed for the explanations and the Q&A. The classifier and heatmap work without it, but the app expects the key at startup.

## Run with Docker
```bash
python download_weights.py
docker build -t neurolens .
docker run -p 8080:8080 -e GROQ_API_KEY=your_key neurolens
```
The image is about 2 GB because of PyTorch. Give the container at least 2 GB of RAM (4 GB is comfortable).

## Deploy
Any host that runs a container works (Google Cloud Run, Fly.io, Railway, Render paid tiers, or a small VPS behind Caddy/Nginx).
Set `GROQ_API_KEY` as a secret. A per-IP rate limit (20 requests / 10 min) protects the LLM quota.

## API
| Route | Description |
|---|---|
| `POST /api/analyze` | multipart `file` -> `{status: answered / referred / invalid, ...}` |
| `POST /api/ask` | `{"question": "..."}` -> `{answer, sources, grounded}` |
| `GET /api/model-info` | evaluation numbers |
| `GET /api/health` | liveness |

## Data and credits
Trained and evaluated on the Brain Tumor MRI Dataset by Masoud Nickparvar (Kaggle). Please check the dataset page for its license and
cite it if you reuse this work. The images are not included in this repository.

## License
Code released under the MIT license (add a LICENSE file). The dataset has its own terms.
