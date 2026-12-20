"""
NeuroLens API server (FastAPI).

  GET  /                  the web app (static/index.html)
  GET  /api/health        liveness probe
  GET  /api/model-info    evaluation numbers shown on the Performance section
  POST /api/analyze       multipart image -> classification (or referral) + heatmap + explanation
  POST /api/ask           {"question": "..."} -> grounded answer + sources

Run:  uvicorn server:app --host 0.0.0.0 --port 8000
"""
import os, io, json, time, base64, threading, tempfile, uuid, collections
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import agent_core as core

BASE = os.path.dirname(os.path.abspath(__file__))
MAX_UPLOAD_MB = 10
MAX_QUESTION_CHARS = 400
RATE_LIMIT = (20, 600)            # at most 20 requests per 10 minutes per client (protects the LLM quota)

TITLES = {"glioma": "Glioma", "meningioma": "Meningioma",
          "notumor": "No tumor pattern detected", "pituitary": "Pituitary tumor"}

# Measured offline on the held-out, de-duplicated test set (see README). Not recomputed at runtime.
EXTRA_METRICS = {
    "ece": 0.034,
    "safety": {"missed_without_rule": 22, "missed_with_rule": 1, "referral_rate_pct": 12.8, "n_test": 1392},
}


class AskBody(BaseModel):
    question: str


def build_model_info(results):
    rep = results["report_no_tta"]
    classes = core.CLASS_NAMES
    return {
        "accuracy": results["test_acc_no_tta"],
        "macro_f1": rep["macro avg"]["f1-score"],
        "n_test": results["sizes"]["test"],
        "classes": classes,
        "titles": TITLES,
        "recall": {c: rep[c]["recall"] for c in classes},
        "precision": {c: rep[c]["precision"] for c in classes},
        "confusion": results["confusion_matrix_no_tta"],
        "cleaning": results.get("cleaning", {}),
        **EXTRA_METRICS,
    }


def create_app(run_image, run_question, model_info):
    app = FastAPI(title="NeuroLens", docs_url=None, redoc_url=None, openapi_url=None)
    lock = threading.Lock()                      # Grad-CAM keeps per-request state: one inference at a time
    hits = collections.defaultdict(collections.deque)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    def client_ip(request: Request):
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def check_rate(request: Request):
        ip, now = client_ip(request), time.time()
        q = hits[ip]
        while q and now - q[0] > RATE_LIMIT[1]:
            q.popleft()
        if len(q) >= RATE_LIMIT[0]:
            raise HTTPException(429, "Too many requests. Please wait a few minutes and try again.")
        q.append(now)

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/model-info")
    def get_model_info():
        return model_info

    @app.post("/api/analyze")
    def analyze(request: Request, file: UploadFile = File(...)):
        check_rate(request)
        data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB} MB.")
        path = os.path.join(tempfile.gettempdir(), f"upload_{uuid.uuid4().hex}.png")
        try:
            from PIL import Image
            Image.open(io.BytesIO(data)).convert("RGB").save(path)       # fails for anything that is not an image
        except Exception:
            raise HTTPException(400, "That file could not be read as an image.")
        try:
            with lock:
                return run_image(path)
        finally:
            if os.path.exists(path):
                os.remove(path)

    @app.post("/api/ask")
    def ask(request: Request, body: AskBody):
        check_rate(request)
        q = body.question.strip()
        if not q:
            raise HTTPException(400, "Please type a question.")
        if len(q) > MAX_QUESTION_CHARS:
            raise HTTPException(400, f"Please keep the question under {MAX_QUESTION_CHARS} characters.")
        with lock:
            return run_question(q)

    @app.get("/")
    def index():
        return FileResponse(os.path.join(BASE, "static", "index.html"))

    app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")
    return app


def load_real_components():
    """Load the classifier, the search index and the LLM client (slow: do this once at startup)."""
    models = core.MODELS_DIR
    abstain_cfg = json.load(open(os.path.join(models, "abstain_config.json")))
    results = json.load(open(os.path.join(models, "results.json")))
    retriever, cutoff = core.load_retriever()
    graph = core.build_graph(core.load_classifier(abstain_cfg), retriever, core.get_llm(),
                             core.model_card_text(results), cutoff, abstain_cfg)

    def run_image(path):
        ok, msg = core.check_image(path)
        if not ok:
            return {"status": "invalid", "message": msg}
        res = graph.invoke({"image_path": path, "question": None})
        c = res["classification"]
        if c["decision"] != "answer":                    # referred: never reveal a class or heatmap
            return {"status": "referred", "reason": c["reason"], "message": res["answer"]}
        with open(c["gradcam_path"], "rb") as f:
            heat = "data:image/png;base64," + base64.b64encode(f.read()).decode()
        os.remove(c["gradcam_path"])
        cited, _ = core.cited_sections(res["answer"], res.get("sources"))
        return {
            "status": "answered",
            "prediction": {"label": c["pred"], "title": TITLES[c["pred"]], "confidence": c["confidence"],
                           "probs": c["probs"]},
            "heatmap": heat,
            "explanation": res["answer"],
            "sources": cited,
            "grounded": bool(res.get("sources")),
        }

    def run_question(q):
        res = graph.invoke({"question": q, "image_path": None})
        cited, _ = core.cited_sections(res["answer"], res.get("sources"))
        return {"answer": res["answer"], "sources": cited, "grounded": bool(res.get("sources"))}

    return run_image, run_question, build_model_info(results)


if os.environ.get("NEUROLENS_SKIP_LOAD") != "1":
    app = create_app(*load_real_components())
