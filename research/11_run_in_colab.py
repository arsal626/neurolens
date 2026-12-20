"""
STEP 11: Run NeuroLens from Colab and get a public link (free, temporary).

Before running
  1. In Google Drive create the folder   MyDrive/brain_tumor_agent/neurolens_code/
     and put these 3 files in it:   server.py   agent_core.py   index.html
  2. Colab Secrets (key icon) must contain  GROQ_API_KEY  (notebook access ON).
  3. Runtime: GPU or CPU.

The app is online while this cell keeps running. Stop the cell to shut it down.
The link comes from a Cloudflare "quick tunnel": free, no account, but temporary and without uptime guarantees.
"""
import os, sys, re, json, time, shutil, subprocess, threading, queue

# ───────────────────────── CONFIG ─────────────────────────
RUN_NAME   = "convnext_clean_seed42"
DRIVE_ROOT = "/drive"                       # use "/content/drive" if that is where you mounted
PORT       = 8000
# ──────────────────────────────────────────────────────────

PACKAGES = ["fastapi", "uvicorn", "python-multipart", "langgraph", "langchain-core", "langchain-huggingface",
            "langchain-community", "faiss-cpu", "sentence-transformers", "rank-bm25", "requests"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
print("✓ packages installed")

if not os.path.exists(f"{DRIVE_ROOT}/MyDrive"):
    from google.colab import drive
    drive.mount(DRIVE_ROOT)
from google.colab import userdata

RUN_DIR   = f"{DRIVE_ROOT}/MyDrive/brain_tumor_checkpoints/{RUN_NAME}"
AGENT_DIR = f"{DRIVE_ROOT}/MyDrive/brain_tumor_agent"
CODE_DIR  = f"{AGENT_DIR}/neurolens_code"
APP_DIR   = "/content/neurolens"

needed = {
    "weights": f"{RUN_DIR}/best_val.pth", "results": f"{RUN_DIR}/results.json",
    "abstain": f"{RUN_DIR}/analysis_clean/abstain_config.json", "rag cfg": f"{AGENT_DIR}/rag_config.json",
    "index": f"{AGENT_DIR}/faiss_index_v2/index.faiss", "index meta": f"{AGENT_DIR}/faiss_index_v2/index.pkl",
    "server.py": f"{CODE_DIR}/server.py", "agent_core.py": f"{CODE_DIR}/agent_core.py",
    "index.html": f"{CODE_DIR}/index.html",
}
missing = [k for k, p in needed.items() if not os.path.exists(p)]
assert not missing, f"Missing: {missing}"

if os.path.exists(APP_DIR):
    shutil.rmtree(APP_DIR)
for sub in ["models", "rag/faiss_index_v2", "static"]:
    os.makedirs(f"{APP_DIR}/{sub}")
shutil.copy(needed["server.py"], f"{APP_DIR}/server.py")
shutil.copy(needed["agent_core.py"], f"{APP_DIR}/agent_core.py")
shutil.copy(needed["index.html"], f"{APP_DIR}/static/index.html")
shutil.copy(needed["weights"], f"{APP_DIR}/models/best_val.pth")
shutil.copy(needed["results"], f"{APP_DIR}/models/results.json")
shutil.copy(needed["abstain"], f"{APP_DIR}/models/abstain_config.json")
shutil.copy(needed["index"], f"{APP_DIR}/rag/faiss_index_v2/index.faiss")
shutil.copy(needed["index meta"], f"{APP_DIR}/rag/faiss_index_v2/index.pkl")
rag = json.load(open(needed["rag cfg"]))
rag.pop("index_dir", None)
json.dump(rag, open(f"{APP_DIR}/rag/rag_config.json", "w"), indent=2)
print("✓ app folder ready")

# ───────────── start the server (loads the model: about a minute) ─────────────
os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
os.chdir(APP_DIR)
sys.path.insert(0, APP_DIR)
import server                                   # loads classifier, search index and LLM client
import uvicorn, requests

srv = uvicorn.Server(uvicorn.Config(server.app, host="0.0.0.0", port=PORT, log_level="warning"))
threading.Thread(target=srv.run, daemon=True).start()
for _ in range(60):
    try:
        if requests.get(f"http://127.0.0.1:{PORT}/api/health", timeout=2).status_code == 200:
            break
    except requests.RequestException:
        time.sleep(1)
else:
    raise RuntimeError("The server did not start. Scroll up for the error.")
print(f"✓ server running on port {PORT}")

# ───────────── public link through a Cloudflare quick tunnel ─────────────
subprocess.run(["wget", "-q", "-O", "/content/cloudflared",
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], check=True)
os.chmod("/content/cloudflared", 0o755)
proc = subprocess.Popen(["/content/cloudflared", "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
lines = queue.Queue()
threading.Thread(target=lambda: [lines.put(l) for l in proc.stdout], daemon=True).start()

url, deadline = None, time.time() + 90
while time.time() < deadline and not url:
    try:
        m = re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", lines.get(timeout=2))
        url = m.group(0) if m else None
    except queue.Empty:
        pass

print("\n" + "=" * 64)
if url:
    print(f"NeuroLens is live:  {url}")
    print("Anyone with this link can use it (and your Groq quota). Share it only with people you trust.")
else:
    from google.colab.output import eval_js
    print("Could not create a public tunnel. Private link (works only for you, in this browser):")
    print(eval_js(f"google.colab.kernel.proxyPort({PORT})"))
print("Keep this cell running. Stop it (square button) to shut the app down.")
print("=" * 64)
try:
    while True:
        time.sleep(30)
except KeyboardInterrupt:
    pass
finally:
    proc.terminate()
    srv.should_exit = True
    print("Stopped.")
