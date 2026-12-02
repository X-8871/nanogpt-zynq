"""
NanoGPT Shakespeare Generator - Local Web GUI
Flask backend: loads model, streams generated text via SSE.
Run: python server.py  then open http://127.0.0.1:5000
"""
import sys
import os
import json
import pickle
from pathlib import Path
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from flask import Flask, request, Response, send_file

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NANOGPT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(NANOGPT_ROOT))

CKPT_PATH = NANOGPT_ROOT / "out-shakespeare-char" / "ckpt.pt"
META_PATH = NANOGPT_ROOT / "data" / "shakespeare_char" / "meta.pkl"
WEBGUI_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Device / dtype
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda" and torch.cuda.is_bf16_supported():
    DTYPE = "bfloat16"
elif DEVICE == "cuda":
    DTYPE = "float16"
else:
    DTYPE = "float32"
ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[DTYPE]
CTX = nullcontext() if DEVICE == "cpu" else torch.amp.autocast(device_type=DEVICE, dtype=ptdtype)

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
print(f"[server] Loading checkpoint from {CKPT_PATH} on {DEVICE} ({DTYPE}) ...")
checkpoint = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
from model import GPTConfig, GPT

gptconf = GPTConfig(**checkpoint["model_args"])
model = GPT(gptconf)
state_dict = checkpoint["model"]
for k in list(state_dict):
    if k.startswith("_orig_mod."):
        state_dict[k[len("_orig_mod."):]] = state_dict.pop(k)
model.load_state_dict(state_dict)
model.eval()
model.to(DEVICE)
NUM_PARAMS = model.get_num_params()
print(f"[server] Model loaded: {NUM_PARAMS/1e6:.2f}M params, device={DEVICE}")

# ---------------------------------------------------------------------------
# Load meta (char-level encode/decode)
# ---------------------------------------------------------------------------
with open(META_PATH, "rb") as f:
    meta = pickle.load(f)
STOI, ITOS = meta["stoi"], meta["itos"]
VOCAB_SIZE = len(STOI)
print(f"[server] Vocab size: {VOCAB_SIZE} chars")

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder=str(WEBGUI_DIR))


@app.route("/")
def index():
    return send_file(WEBGUI_DIR / "index.html")


@app.route("/api/info")
def info():
    return {
        "vocab_size": VOCAB_SIZE,
        "num_params": NUM_PARAMS,
        "device": DEVICE,
        "dtype": DTYPE,
        "block_size": model.config.block_size,
        "n_layer": model.config.n_layer,
        "n_head": model.config.n_head,
        "n_embd": model.config.n_embd,
    }


@app.route("/api/generate", methods=["POST"])
def generate():
    data = request.json
    prompt = data.get("prompt", "\n")
    max_tokens = min(int(data.get("max_tokens", 200)), 1000)
    temperature = max(float(data.get("temperature", 0.8)), 0.01)
    top_k = int(data.get("top_k", 40))
    seed = int(data.get("seed", 1337))

    # Encode prompt (unknown chars -> skip)
    start_ids = [STOI[c] for c in prompt if c in STOI]
    if not start_ids:
        start_ids = [STOI.get("\n", 0)]
    idx = torch.tensor(start_ids, dtype=torch.long, device=DEVICE)[None, ...]

    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed(seed)

    def stream():
        nonlocal idx
        with torch.no_grad():
            for _ in range(max_tokens):
                idx_cond = (
                    idx
                    if idx.size(1) <= model.config.block_size
                    else idx[:, -model.config.block_size:]
                )
                with CTX:
                    logits, _ = model(idx_cond)
                logits = logits[:, -1, :] / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)
                token_id = idx_next.item()
                char = ITOS.get(token_id, "?")
                yield f"data: {json.dumps({'char': char, 'token_id': token_id})}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return Response(stream(), mimetype="text/event-stream")


@app.route("/api/vocab")
def vocab():
    """Return the character vocabulary for the frontend."""
    chars = sorted(STOI.keys())
    return {"chars": chars, "size": len(chars)}


if __name__ == "__main__":
    print("[server] Starting on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
