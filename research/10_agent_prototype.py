"""
STEP 9: The brain tumor MRI assistant (LangGraph).

Flow
  input --> route:
     image given  -> classify (ConvNeXt + Grad-CAM + abstain rule)
                       |-- "refer"  -> fixed safe message (the LLM is NOT used)
                       |-- "answer" -> retrieve background (hybrid BM25 + vector) -> LLM explains, with citations
     question only -> retrieve -> relevance gate -> LLM answers from the sources only (or says it can't)
  every reply ends with a fixed disclaimer (added by code, not by the LLM)

This is a controlled workflow with conditional routing (safer than letting an LLM pick tools freely
in a medical setting). Research prototype, NOT a medical device.

Needs in Google Drive (from earlier steps):
  brain_tumor_checkpoints/convnext_clean_seed42/{best_val.pth, results.json, analysis_clean/abstain_config.json}
  brain_tumor_agent/{faiss_index_v2/, rag_config.json}
And a Colab secret named GROQ_API_KEY (key icon in the left sidebar, notebook access ON).
"""
# !pip install -q langgraph langchain-core langchain-groq langchain-huggingface langchain-community faiss-cpu sentence-transformers rank-bm25 requests

import os, re, json, glob, hashlib
from typing import TypedDict, Optional, List
import numpy as np
from langgraph.graph import StateGraph, START, END

# ───────────────────────── CONFIG ─────────────────────────
DRIVE_ROOT = "/drive"                       # use "/content/drive" if that is where you mounted
RUN_NAME   = "convnext_clean_seed42"
OUT_DIR    = "/content/agent_outputs"       # Grad-CAM images are written here
# models we try, in order, among the ones your Groq key can actually use (Groq retires models often)
PREFERRED_LLMS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b",
                  "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
LLM_OVERRIDE = None                         # e.g. "openai/gpt-oss-20b" to force a model
# ──────────────────────────────────────────────────────────

RUN_DIR    = f"{DRIVE_ROOT}/MyDrive/brain_tumor_checkpoints/{RUN_NAME}"
AGENT_DIR  = f"{DRIVE_ROOT}/MyDrive/brain_tumor_agent"
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_QUERIES = {
    "glioma":     "glioma brain tumor type origin MRI",
    "meningioma": "meningioma brain tumor type origin MRI",
    "notumor":    "no tumor normal brain MRI classification limitations of deep learning",
    "pituitary":  "pituitary tumor type origin MRI",
}
DISCLAIMER = ("⚠️ Research prototype for learning purposes. It is NOT a medical device and cannot diagnose "
              "or rule out any disease. Only a qualified doctor can interpret a brain MRI.")

# ═════════════════════ pure helpers (easy to test) ═════════════════════
def decide(pred, conf, cfg):
    """The abstain rule chosen on validation data in Step 7."""
    thr, nt = cfg["global_threshold"], cfg["notumor_min_conf"]
    if conf < thr:
        return "refer", f"confidence {conf:.0%} is below the required {thr:.0%}"
    if pred == "notumor" and conf < nt:
        return "refer", f"a 'no tumor' answer needs at least {nt:.0%} confidence (got {conf:.0%})"
    return "answer", "confidence is high enough"

STOP = set("a an the of and or to in on for with is are was were be by at as it its this that what which "
           "who how why do does did can could should would about from into than then these those their "
           "there not no".split())
def tok(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

def clean_llm_text(t):
    t = re.sub(r"<think>.*?</think>", "", t or "", flags=re.S)
    return t.replace("【", "[").replace("】", "]").strip()          # some models cite with full-width brackets

def model_card_text(results):
    try:
        rep, n = results["report_no_tta"], results["sizes"]["test"]
        rec = ", ".join(f"{c} {rep[c]['recall']*100:.0f}%" for c in CLASS_NAMES)
        return (f"On a held-out, de-duplicated test set of {n} images the model reached "
                f"{results['test_acc_no_tta']*100:.1f}% accuracy (macro-F1 {rep['macro avg']['f1-score']:.3f}). "
                f"Recall per class: {rec}. It was trained on a single public dataset and has not been "
                f"validated clinically or on other scanners or hospitals.")
    except Exception:
        return ("The model was evaluated only on a single public dataset and has not been validated "
                "clinically or on other scanners or hospitals.")

# ═════════════════════ retrieval: BM25 + vector (reciprocal rank fusion) ═════════════════════
class HybridRetriever:
    def __init__(self, store, pool=8, rrf_k=60):
        from rank_bm25 import BM25Okapi
        self.store, self.pool, self.rrf_k = store, pool, rrf_k
        self.docs = list(store.docstore._dict.values())
        self.bm25 = BM25Okapi([tok(d.page_content) for d in self.docs])

    @staticmethod
    def _key(d):
        return hashlib.md5(d.page_content.encode()).hexdigest()

    def _vec(self, q, k):
        return self.store.similarity_search_with_score(q, k=k)      # sorted: best first

    def search_vector(self, q, k=4):
        vec = self._vec(q, k)
        hits = [{"section": d.metadata["section"], "text": d.page_content,
                 "vec_sim": float(1 - dist / 2)} for d, dist in vec]
        return {"hits": hits, "top_vec_sim": hits[0]["vec_sim"] if hits else 0.0}

    def search(self, q, k=4):
        vec = self._vec(q, self.pool)
        scores = self.bm25.get_scores(tok(q))
        fused, info = {}, {}
        for r, (d, dist) in enumerate(vec):
            key = self._key(d)
            fused[key] = fused.get(key, 0) + 1 / (self.rrf_k + r + 1)
            info[key] = (d, float(1 - dist / 2))
        for r, i in enumerate(np.argsort(-scores)[:self.pool]):
            if scores[i] <= 0:
                continue
            d = self.docs[i]
            key = self._key(d)
            fused[key] = fused.get(key, 0) + 1 / (self.rrf_k + r + 1)
            info.setdefault(key, (d, None))
        order = sorted(fused, key=fused.get, reverse=True)[:k]
        hits = [{"section": info[x][0].metadata["section"], "text": info[x][0].page_content,
                 "vec_sim": info[x][1], "score": fused[x]} for x in order]
        top_vec = float(1 - vec[0][1] / 2) if vec else 0.0
        return {"hits": hits, "top_vec_sim": top_vec}

# ═════════════════════ the LangGraph workflow ═════════════════════
class AgentState(TypedDict, total=False):
    image_path: Optional[str]
    question: Optional[str]
    mode: str                 # "image" or "qa"
    query: str
    classification: dict
    sources: List[dict]
    top_sim: float
    answer: str
    final: str
    llm_error: str

SYSTEM = ("You are a careful research assistant for a brain tumor MRI classification student project. "
          "Rules: use ONLY the SOURCES provided; cite them as [Section name] copying the section name exactly; "
          "if the sources do not contain the answer, say you could not find it in the sources; never diagnose, "
          "never give treatment advice, never say that a person does or does not have a tumor; "
          "use plain language and at most 180 words.")

def fmt_sources(sources, max_chars=700):
    return "\n\n".join(f"[{s['section']}] {s['text'][:max_chars]}" for s in sources)

def build_graph(classify_fn, retriever, llm, model_card, rag_cutoff, abstain_cfg):
    from langchain_core.messages import SystemMessage, HumanMessage

    def route(state):
        if state.get("image_path"):
            return "classify"
        if (state.get("question") or "").strip():
            return "qa"
        return "empty"

    def n_classify(state):
        c = classify_fn(state["image_path"])
        decision, reason = decide(c["pred"], c["confidence"], abstain_cfg)
        c["decision"], c["reason"] = decision, reason
        return {"mode": "image", "classification": c, "query": CLASS_QUERIES[c["pred"]]}

    def after_classify(state):
        return "refer" if state["classification"]["decision"] == "refer" else "retrieve"

    def n_refer(state):
        c = state["classification"]
        return {"answer": ("The model is not confident enough to give a reliable answer for this image "
                           f"({c['reason']}), so no result is shown. Please have the scan reviewed by a "
                           "qualified radiologist.")}

    def n_prepare_qa(state):
        return {"mode": "qa", "query": state["question"].strip()}

    def n_retrieve(state):
        r = retriever.search(state["query"], k=4)
        return {"sources": r["hits"], "top_sim": r["top_vec_sim"]}

    def after_retrieve(state):
        return "generate" if state["top_sim"] >= rag_cutoff else "no_sources"

    def n_no_sources(state):
        if state["mode"] == "image":
            c = state["classification"]
            return {"sources": [], "answer":
                    f"The model predicted **{c['pred']}** with {c['confidence']:.0%} confidence, but I could not "
                    "find relevant background in my sources to explain it."}
        return {"sources": [], "answer":
                "I could not find anything about that in my sources (a small literature review on deep "
                "learning for brain tumor MRI classification). Try asking about tumor types, MRI modalities, "
                "CNNs, transfer learning, datasets, or the reviewed papers."}

    def n_generate(state):
        src = fmt_sources(state["sources"])
        if state["mode"] == "image":
            c = state["classification"]
            probs = ", ".join(f"{k} {v:.0%}" for k, v in c["probs"].items())
            human = (f"Classifier output for one MRI image:\n- predicted class: {c['pred']} "
                     f"(confidence {c['confidence']:.0%})\n- probabilities: {probs}\n\n"
                     f"MODEL CARD: {model_card}\n\nSOURCES:\n{src}\n\n"
                     "Task: (1) say what the model predicted and how confident it was; (2) explain what that "
                     "tumor type is, using the sources (if the predicted class is 'notumor', say instead that the "
                     "model found no tumor pattern and that this does not rule out disease); (3) mention one "
                     "limitation of the model from the model card.")
        else:
            human = f"QUESTION: {state['question']}\n\nSOURCES:\n{src}\n\nAnswer the question using only the sources."
        try:
            out = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=human)])
            text = clean_llm_text(getattr(out, "content", str(out)))
            return {"answer": text or "The language model returned an empty answer."}
        except Exception as e:                                   # never crash the app on an API problem
            msg = f"(The explanation service is unavailable: {type(e).__name__}.)"
            if state["mode"] == "image":
                c = state["classification"]
                msg = f"The model predicted **{c['pred']}** with {c['confidence']:.0%} confidence. " + msg
            return {"answer": msg, "llm_error": str(e)[:300]}

    def n_empty(state):
        return {"answer": "Please upload an MRI image or type a question."}

    def n_finalize(state):
        parts = [state["answer"]]
        sections = []
        for s in state.get("sources") or []:
            if s["section"] not in sections:
                sections.append(s["section"])
        cited = [x for x in sections if f"[{x}]" in state["answer"]]       # only what the answer really cites
        if "[Model Card]" in state["answer"]:
            cited.append("Model card (this project's own evaluation)")
        if cited and not state.get("llm_error"):
            parts.append("Sources cited: " + "; ".join(cited))
        elif sections and not state.get("llm_error") and "could not find" not in state["answer"].lower():
            parts.append("Sections retrieved (not explicitly cited): " + "; ".join(sections[:2]))
        parts.append(DISCLAIMER)
        return {"final": "\n\n".join(parts)}

    g = StateGraph(AgentState)
    for name, fn in [("classify", n_classify), ("refer", n_refer), ("prepare_qa", n_prepare_qa),
                     ("retrieve", n_retrieve), ("no_sources", n_no_sources), ("generate", n_generate),
                     ("empty", n_empty), ("finalize", n_finalize)]:
        g.add_node(name, fn)
    g.add_conditional_edges(START, route, {"classify": "classify", "qa": "prepare_qa", "empty": "empty"})
    g.add_conditional_edges("classify", after_classify, {"refer": "refer", "retrieve": "retrieve"})
    g.add_edge("prepare_qa", "retrieve")
    g.add_conditional_edges("retrieve", after_retrieve, {"generate": "generate", "no_sources": "no_sources"})
    for n in ["refer", "generate", "no_sources", "empty"]:
        g.add_edge(n, "finalize")
    g.add_edge("finalize", END)
    return g.compile()

# ═════════════════════ loaders for the real components (Colab) ═════════════════════
def load_classifier(abstain_cfg):
    import torch, torch.nn as nn, torch.nn.functional as F
    import matplotlib
    from PIL import Image
    from torchvision import transforms, models
    device = "cuda" if torch.cuda.is_available() else "cpu"

    class ConvNeXtBrain(nn.Module):
        def __init__(self, num_classes=4, dropout=0.4):
            super().__init__()
            self.backbone = models.convnext_base(weights=None)
            in_f = self.backbone.classifier[2].in_features
            self.backbone.classifier[2] = nn.Sequential(
                nn.Dropout(p=dropout), nn.Linear(in_f, 512), nn.GELU(),
                nn.Dropout(p=dropout / 2), nn.Linear(512, num_classes))
        def forward(self, x):
            return self.backbone(x)

    model = ConvNeXtBrain().to(device)
    model.load_state_dict(torch.load(f"{RUN_DIR}/best_val.pth", map_location=device))
    model.eval()

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(mean, std)])
    cmap = matplotlib.colormaps["jet"]
    store = {"acts": None, "grads": None}

    def fwd_hook(module, inp, out):
        if out.requires_grad:
            store["acts"] = out.detach()
            out.register_hook(lambda g: store.__setitem__("grads", g.detach()))
    model.backbone.features[-1].register_forward_hook(fwd_hook)

    os.makedirs(OUT_DIR, exist_ok=True)

    def classify(image_path):
        img = Image.open(image_path).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        model.zero_grad()
        logits = model(x)
        probs = torch.softmax(logits, 1)[0].detach().cpu().numpy()
        idx = int(probs.argmax())
        logits[0, idx].backward()
        w = store["grads"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * store["acts"]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
        base = np.asarray(img.resize((224, 224)), dtype=np.float32) / 255.0
        over = np.clip(0.55 * base + 0.45 * cmap(cam)[..., :3], 0, 1)
        out = os.path.join(OUT_DIR, f"gradcam_{os.path.splitext(os.path.basename(image_path))[0]}.png")
        Image.fromarray((over * 255).astype(np.uint8)).save(out)
        return {"pred": CLASS_NAMES[idx], "confidence": float(probs[idx]),
                "probs": {c: float(p) for c, p in zip(CLASS_NAMES, probs)}, "gradcam_path": out}
    return classify

def load_retriever():
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    rag = json.load(open(f"{AGENT_DIR}/rag_config.json"))
    emb = HuggingFaceEmbeddings(model_name=rag["embedding_model"], encode_kwargs={"normalize_embeddings": True})
    store = FAISS.load_local(rag["index_dir"], emb, allow_dangerous_deserialization=True)   # our own index file
    return HybridRetriever(store), float(rag["relevance_cutoff"])

class GroqHTTP:
    """Minimal chat client for Groq's OpenAI-compatible API. Same .invoke(messages) -> .content interface."""
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model, key, max_tokens=1500):
        self.model, self.key, self.max_tokens = model, key, max_tokens

    def invoke(self, messages):
        import requests, time, types
        role = {"system": "system", "human": "user", "ai": "assistant"}
        payload = {"model": self.model, "temperature": 0, "max_completion_tokens": self.max_tokens,
                   "messages": [{"role": role.get(m.type, "user"), "content": m.content} for m in messages]}
        if "gpt-oss" in self.model:
            payload["reasoning_effort"] = "low"          # keeps the answer fast; reasoning tokens count toward the limit
        for attempt in range(2):
            r = requests.post(self.URL, headers={"Authorization": f"Bearer {self.key}"}, json=payload, timeout=90)
            if r.status_code == 429 and attempt == 0:    # rate limit: wait once and retry
                time.sleep(5)
                continue
            break
        if r.status_code != 200:
            raise RuntimeError(f"Groq HTTP {r.status_code}: {r.text[:200]}")
        return types.SimpleNamespace(content=r.json()["choices"][0]["message"].get("content") or "")

def get_llm():
    import requests
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        from google.colab import userdata
        key = userdata.get("GROQ_API_KEY")
    os.environ["GROQ_API_KEY"] = key
    r = requests.get("https://api.groq.com/openai/v1/models",
                     headers={"Authorization": f"Bearer {key}"}, timeout=30)
    r.raise_for_status()
    available = [m["id"] for m in r.json()["data"]]
    chosen = LLM_OVERRIDE or next((m for m in PREFERRED_LLMS if m in available), None)
    if not chosen:
        raise RuntimeError(f"None of {PREFERRED_LLMS} is available. Your key can use: {available}. "
                           "Set LLM_OVERRIDE to one of them.")
    print(f"✓ Groq model: {chosen}")
    try:
        from langchain_groq import ChatGroq
        return ChatGroq(model=chosen, temperature=0)
    except Exception as e:                      # e.g. version clash between langchain-groq and langchain-core
        print(f"  (langchain-groq unavailable: {type(e).__name__}; using the built-in Groq client instead)")
        return GroqHTTP(chosen, key)

def ask(graph, question=None, image_path=None):
    return graph.invoke({"question": question, "image_path": image_path})

# ═════════════════════ demo + retrieval evaluation ═════════════════════
EVAL = [
    ("What accuracy did Cheng et al. report?", "Cheng"), ("What is the best accuracy reported by Aamir et al.?", "Aamir"),
    ("What did Pashaei et al. find about fine-tuning strategies?", "Pashaei"), ("What did Sultan et al. contribute?", "Sultan"),
    ("What did Rasool et al. propose?", "Rasool"), ("What did Afshar et al. study?", "Afshar"),
    ("What method did Kharrat et al. use?", "Kharrat"), ("What did Deepak and Ameer do?", "Deepak"),
    ("What are the four tumor classes?", "Brain Tumor Types"), ("Which MRI modalities are used for brain tumor imaging?", "MRI Imaging"),
    ("How do convolutional neural networks work?", "Convolutional Neural"), ("What is transfer learning?", "Transfer Learning"),
    ("What is data augmentation and why is it used?", "Data Augmentation"), ("What evaluation metrics will the project use?", "System Architecture"),
]

def eval_retrieval(retriever):
    for name, fn in [("vector only", retriever.search_vector), ("hybrid BM25+vector", retriever.search)]:
        h1 = h3 = 0
        for q, must in EVAL:
            secs = [h["section"] for h in fn(q, k=3)["hits"]]
            h1 += must.lower() in secs[0].lower()
            h3 += any(must.lower() in s.lower() for s in secs)
        print(f"  {name:<20} hit@1 = {h1/len(EVAL):.2f} | hit@3 = {h3/len(EVAL):.2f}")

def run_demo():
    if not os.path.exists(f"{DRIVE_ROOT}/MyDrive"):
        from google.colab import drive
        drive.mount(DRIVE_ROOT)
    abstain_cfg = json.load(open(f"{RUN_DIR}/analysis_clean/abstain_config.json"))
    results = json.load(open(f"{RUN_DIR}/results.json"))
    retriever, cutoff = load_retriever()
    print("\nRetrieval quality on the 14 test questions:")
    eval_retrieval(retriever)

    graph = build_graph(load_classifier(abstain_cfg), retriever, get_llm(),
                        model_card_text(results), cutoff, abstain_cfg)

    print("\n" + "=" * 70 + "\nQUESTION ANSWERING\n" + "=" * 70)
    for q in ["What did Rasool et al. propose?", "Why is transfer learning used for brain MRI?",
              "What is the capital of France?"]:
        print(f"\nQ: {q}\n{ask(graph, question=q)['final']}")

    print("\n" + "=" * 70 + "\nIMAGE ANALYSIS\n" + "=" * 70)
    imgs = []
    for c in CLASS_NAMES:
        imgs += sorted(glob.glob(f"/content/data/Testing/{c}/*"))[:1]
    if not imgs:
        from google.colab import files
        print("No dataset found in /content/data/Testing. Please upload one MRI image:")
        imgs = list(files.upload().keys())
    import matplotlib.pyplot as plt
    from PIL import Image
    for p in imgs:
        res = ask(graph, image_path=p)
        c = res["classification"]
        print(f"\n--- {os.path.basename(p)} | model: {c['pred']} ({c['confidence']:.0%}) | decision: {c['decision']}")
        print(res["final"])
        fig, ax = plt.subplots(1, 2, figsize=(7, 3.5))
        ax[0].imshow(Image.open(p).convert("RGB")); ax[0].set_title("MRI"); ax[0].axis("off")
        ax[1].imshow(Image.open(c["gradcam_path"])); ax[1].set_title("Grad-CAM"); ax[1].axis("off")
        plt.show()
    return graph

if os.environ.get("AGENT_SKIP_DEMO") != "1":
    graph = run_demo()
