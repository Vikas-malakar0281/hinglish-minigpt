# hinglish-minigpt
A lightweight Hinglish GPT-style language model built from scratch using PyTorch and Transformer architecture, focused on generating casual Hindi-English conversational responses.
# Hinglish-MiniGPT 🇮🇳

A **2.88M-parameter decoder-only Transformer** and a **custom Byte-Pair-Encoding (BPE) tokenizer**, both written from scratch in PyTorch and trained on ~284K everyday Hinglish (Hindi + English, Roman script) conversations. Ships with a Gradio app that generates replies and shows a live comparison of your tokenizer vs. GPT-2's.

![Training curve](loss_curve.png)

> **Scope:** This is a learning / portfolio project that demonstrates the full LLM pipeline end to end: data cleaning → tokenizer → model → training → serving. It is a small model, so replies are fluent in *style* but often not coherent in *meaning* (see [Limitations](#limitations)).

---

## Table of contents

1. [Objective](#objective)
2. [Key results at a glance](#key-results-at-a-glance)
3. [Architecture](#architecture)
4. [Repository structure](#repository-structure)
5. [Environment](#environment)
6. [Quick start](#quick-start)
7. [How to deploy](#how-to-deploy)
8. [Results](#results)
9. [Limitations](#limitations)
10. [Conclusion](#conclusion)
11. [Production hardening: tools & techniques](#production-hardening-tools--techniques)
12. [Roadmap](#roadmap)
13. [Acknowledgements](#acknowledgements)

---

## Objective

1. Build every core piece of a GPT-style language model **without `nn.Transformer` or Hugging Face `transformers`**, so each component is understood, not imported.
2. Show that a **domain-specific tokenizer** (1,024 tokens, trained on Hinglish) is more efficient on code-mixed text than GPT-2's 50,257-token vocabulary.
3. Train a small conversational model that runs on a **free Colab T4 in about 1.5 minutes**, and serve it through a simple web UI.
4. Document the engineering decisions: data-quality checks, leakage-free splits, initialisation fixes and mixed-precision handling.

---

## Key results at a glance

| Item | Value |
|---|---|
| Model parameters | **2,880,384** (≈ 2.88M) |
| Vocabulary | 1,024 (256 bytes + 767 merges + `<\|endoftext\|>`) |
| Dataset | `Abhishekcr448/Hinglish-Everyday-Conversations-1M` (300K random sample → 284,014 clean rows) |
| Train / val tokens | 16,285,143 / 856,759 |
| Best validation loss | **2.2089** (perplexity ≈ 9.1) |
| Training time | ~1.4 min on a Tesla T4 (FP16) |
| Tokenizer efficiency | 856,759 tokens vs. 935,187 for GPT-2 on the same held-out text (**≈ 8.4% fewer**, 69.7% fewer than raw bytes) |

---

## Architecture

### End-to-end pipeline

```mermaid
flowchart LR
    A[HF dataset<br/>1M Hinglish chats] --> B[Sample 300K rows]
    B --> C[Quality report<br/>+ cleaning funnel]
    C --> D[Split by input text<br/>95% train / 5% val]
    D --> E[train.txt / val.txt<br/>User: ... Bot: ...]
    E --> F[Train custom BPE<br/>vocab = 1024]
    F --> G[Encode to token ids]
    G --> H[Train HinglishGPT<br/>AdamW + cosine LR + AMP]
    H --> I[hinglish_gpt.pt<br/>best checkpoint]
    I --> J[Gradio app<br/>chat + BPE inspector]
```

### Model: `HinglishGPT` (decoder-only Transformer)

```mermaid
flowchart TB
    T[Token ids] --> TE[Token embedding<br/>1024 x 192]
    P[Positions 0..127] --> PE[Position embedding<br/>128 x 192]
    TE --> S((+))
    PE --> S
    S --> D[Dropout 0.1]
    D --> B["6 x Transformer block<br/>LayerNorm -> Causal self-attention (6 heads) -> residual<br/>LayerNorm -> MLP 192-768-192 (GELU) -> residual"]
    B --> LN[Final LayerNorm]
    LN --> H[LM head<br/>weights tied to token embedding]
    H --> L[Logits over 1024 tokens]
```

| Hyperparameter | Value |
|---|---|
| Layers / heads / embedding dim | 6 / 6 / 192 (head dim 32) |
| Context length (`block_size`) | 128 tokens |
| MLP hidden size | 4 × 192 = 768, GELU |
| Dropout | 0.1 (0.0 at inference) |
| Weight tying | Token embedding ↔ LM head |
| Attention | Fused QKV projection with `F.scaled_dot_product_attention(is_causal=True)` |

**Design choices worth noting**

- **Pre-LayerNorm + residual connections** for stable gradient flow.
- **GPT-style initialisation:** all Linear/Embedding weights start at N(0, 0.02), and residual-writing layers (`c_proj`, MLP output) are scaled by `1/√(2·n_layer)`. This fixed an earlier bug where token embeddings (std ≈ 0.04) were drowned out by position embeddings (std ≈ 1.0).
- **Sanity check:** initial loss is ≈ 6.97, close to the theoretical ln(1024) ≈ 6.93, confirming a healthy init.

### Tokenizer: `HinglishBPETokenizer`

- Byte-level BPE trained from scratch (767 merges on top of 256 byte tokens), with `<|endoftext|>` as the last id (1023).
- A **regex pre-tokenizer** stops merges from crossing word boundaries, so tokens such as `" bahut"`, `" yaar"`, `" mein"` stay whole instead of gluing words together.
- Training runs on **unique chunks with frequencies** (fast), and encoding uses a per-chunk cache.
- Round-trip `decode(encode(x)) == x` is asserted in the training script.

Example: `"User: traffic mein bahut late ho gaya yaar\nBot:"` → `['User', ':', ' tr', 'af', 'f', 'ic', ' mein', ' bahut', ' l', 'ate', ' ho', ' gaya', ' yaar', '\n', 'Bot', ':']`

### Training recipe

| Setting | Value |
|---|---|
| Optimizer | AdamW (β = 0.9, 0.95), weight decay 0.1 on matrices only |
| LR schedule | Linear warm-up (100 steps) → cosine decay from 1e-3 to 1e-4 |
| Batch | 16 × 2 grad-accumulation × 128 tokens |
| Steps | 3,000 (≈ 0.8 epoch over the train tokens) |
| Precision | BF16 on Ampere+, **FP16 + GradScaler on T4**, FP32 on CPU |
| Regularisation | Dropout 0.1, grad-clip 1.0, early stopping (patience 6 evals) |
| Checkpointing | Best-val-loss checkpoint, saved with its config |

### Data preparation (in the notebook)

Rules were chosen from an EDA, and each rule reports how many rows it removed:

| Step | Rows removed |
|---|---|
| Non-ASCII (Devanagari, emoji) | 509 |
| Too short / mostly non-letters | 7 / 16 |
| Length outliers (IQR-based fences) | 6,800 |
| Exact duplicate pairs | 24 |
| Rare words (seen < 2×, likely typos) | 8,167 |
| Cap: > 5 replies per identical input | 462 |
| **Kept** | **284,014 of 300,000 (94.7%)** |

All text is lowercased (fewer wasted tokens for a tiny vocab). The **train/val split is by input text**, so no validation prompt ever appears in training, and the notebook asserts there is no leakage.

---

## Repository structure

```
hinglish-minigpt/
├── app.py               # Gradio demo (chat + live tokenizer inspector)
├── model.py             # GPTConfig, CausalSelfAttention, Block, HinglishGPT
├── tokenizer.py         # Custom BPE tokenizer (train / encode / decode / save / load)
├── tokenizer_train.py   # Trains the BPE and benchmarks it vs. byte-level and GPT-2
├── train.py             # Training loop, early stopping, loss curve, sample replies
├── prepare_data.py      # Download → quality report → clean → split → train.txt / val.txt
├── prep_config.json     # {"lowercase": true}, read by app.py (see note below)
├── hinglish_bpe.json    # Trained tokenizer (merges + special tokens)
├── hinglish_gpt.pt      # Best checkpoint (~11.5 MB)
├── loss_curve.png       # Train/val loss
├── requirements.txt
└── Hinglish_MiniGPT.ipynb   # Full Colab walkthrough
```

> ⚠️ `prepare_data.py`, `tokenizer_train.py` and `prep_config.json` currently only exist inside the notebook (as cell code / outputs). Export them into the repo before publishing. See the note in [Quick start](#quick-start).

---

## Environment

| Component | Used / recommended |
|---|---|
| Python | 3.10 – 3.13 (trained on Colab with 3.13) |
| PyTorch | ≥ 2.0 (needs `scaled_dot_product_attention`) |
| Training hardware | Tesla T4 (Colab free tier); CPU also works for inference |
| Inference hardware | CPU is enough (2.88M params, ~11.5 MB) |
| OS | Linux / macOS / Windows |

`requirements.txt`

```
torch>=2.0.0
gradio>=4.0.0
tiktoken>=0.5.0
matplotlib>=3.7.0
datasets>=2.14.0
```

`prepare_data.py` additionally imports `pandas` and `numpy`, so add them to `requirements.txt`. `tiktoken` is optional and only powers the GPT-2 comparison in the app.

---

## Quick start

```bash
git clone https://github.com/<your-username>/hinglish-minigpt.git
cd hinglish-minigpt

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt pandas numpy
```

### Option A: just run the demo (uses the shipped checkpoint)

```bash
python app.py
# → http://127.0.0.1:7860
```

> **Important:** `app.py` lowercases your message **only if `prep_config.json` exists** (the model was trained on lowercase text). Make sure `prep_config.json` containing `{"lowercase": true}` is in the repo root, otherwise capitalised input will tokenize differently from training data.

### Option B: reproduce training

```bash
python prepare_data.py       # downloads data, cleans it, writes train.txt / val.txt
python tokenizer_train.py    # trains BPE → hinglish_bpe.json
python train.py              # trains the model → hinglish_gpt.pt + loss_curve.png
python app.py                # launch the demo
```

### Option C: Google Colab

Open `Hinglish_MiniGPT.ipynb`, set the runtime to **T4 GPU**, and run all cells in order.

### Using the model from Python

```python
import torch
from model import GPTConfig, HinglishGPT
from tokenizer import HinglishBPETokenizer

tok = HinglishBPETokenizer(); tok.load("hinglish_bpe.json")
ckpt = torch.load("hinglish_gpt.pt", map_location="cpu")
cfg = GPTConfig(**ckpt["config"]); cfg.dropout = 0.0
model = HinglishGPT(cfg); model.load_state_dict(ckpt["model"]); model.eval()

prompt = "User: bhai aaj sham ko kya plan hai?\nBot:"
x = torch.tensor([tok.encode(prompt)])
out = model.generate(x, max_new_tokens=40, temperature=0.7, top_k=20,
                     eos_token_id=tok.special_tokens["<|endoftext|>"])[0].tolist()
print(tok.decode(out[x.shape[1]:]).replace("<|endoftext|>", ""))
```

---

## How to deploy

### 1. Hugging Face Spaces (free, recommended)

1. Create a new **Space** → SDK: **Gradio**.
2. Upload `app.py`, `model.py`, `tokenizer.py`, `hinglish_bpe.json`, `hinglish_gpt.pt`, `prep_config.json`, `requirements.txt`.
3. Remove `share=True` from `demo.launch()` (Spaces provides the public URL itself).
4. The Space builds and serves automatically. CPU-basic hardware is sufficient.

Or, from the project folder: `gradio deploy`.

### 2. Docker (any cloud: AWS ECS/App Runner, GCP Cloud Run, Azure, VPS)

`Dockerfile`

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir gradio tiktoken
COPY app.py model.py tokenizer.py hinglish_bpe.json hinglish_gpt.pt prep_config.json ./
ENV GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
```

```bash
docker build -t hinglish-minigpt .
docker run -p 7860:7860 hinglish-minigpt
```

Before deploying publicly, change `demo.launch(share=True)` to `demo.launch()` so you don't open an extra temporary public tunnel.

### 3. Local / temporary demo

`python app.py` with `share=True` gives a temporary `*.gradio.live` link (valid up to ~1 week). Good for demos, not for production.

---

## Results

### Training curve

Train and validation loss fall together with **no overfitting**: val loss is still decreasing at step 3,000, so early stopping never triggered.

| Step | Train loss | Val loss |
|---:|---:|---:|
| 0 | 6.9748 | 6.9756 |
| 600 | 2.9246 | 2.9489 |
| 1,200 | 2.5404 | 2.5426 |
| 1,800 | 2.3643 | 2.3659 |
| 2,400 | 2.2652 | 2.2705 |
| 3,000 | 2.1957 | **2.2089** |

Validation perplexity ≈ e^2.2089 ≈ **9.1** (per token, on a 1,024-token vocabulary).

### Tokenizer benchmark (held-out `val.txt`)

| Tokenizer | Vocab size | Tokens for the same text |
|---|---:|---:|
| Raw bytes | 256 | 2,826,291 |
| **Custom Hinglish BPE** | **1,024** | **856,759** |
| GPT-2 BPE | 50,257 | 935,187 |

With a vocabulary roughly **49× smaller**, the custom tokenizer still produces fewer tokens than GPT-2 on Hinglish. That means a smaller embedding table and a longer effective context for the same `block_size`.

### Sample generations (temperature 0.7, top-k 20)

| User | Bot |
|---|---|
| kya yaar, traffic mein stuck ho gaya | haan, par unka daily routine bhi ek character hai, kya tumhe kuch ideas hain? |
| aaj ka khana kya banaya? | bahut hi tha, main toh bas gym jaane ki baat kar raha hoon. |
| kal party hai na? | haan yaar, ek baar try kiya hai, kuch creative ho, toh maza aayega! |

The replies get the **register, grammar and code-mixing** right, but the content often doesn't answer the question. That is expected for a ~2.9M-parameter model.

---

## Limitations

- **Coherence:** The model learns Hinglish style well but has little world knowledge or reasoning. Replies are often off-topic.
- **Undertrained:** Training covers only ≈ 0.8 epoch and the validation loss was still falling. More steps would help.
- **Single-turn only:** The model sees `User: … Bot:` pairs, with no multi-turn memory and no system prompt.
- **Short context:** 128 tokens (≈ 3–4 short messages).
- **Roman script only:** Devanagari and emoji were removed during cleaning, so they are unsupported. Input is lowercased.
- **Synthetic-looking data:** The dataset is machine-generated "everyday conversations", so style, topics and biases come from that source, and the model inherits them.
- **No safety layer:** No toxicity or PII filtering on inputs or outputs, and no alignment or instruction tuning.
- **Limited evaluation:** Only cross-entropy / perplexity and a few hand-picked samples. No human or automatic quality metrics (e.g. diversity, relevance).
- **Slow generation loop:** `generate()` recomputes the full forward pass for every new token (no KV cache), which is fine at this size but wasteful at scale.
- **Demo-grade serving:** Plain `gr.Interface`, no auth, rate limits, logging or health checks.

---

## Conclusion

Hinglish-MiniGPT shows that the complete LLM stack, from data hygiene to tokenizer, Transformer, training loop and UI, can be built and understood on a free GPU in minutes. A domain-specific tokenizer beat GPT-2 on token efficiency despite a vocabulary ~49× smaller, and careful engineering (init scaling, correct mixed precision for T4, leakage-free splits, best-checkpoint saving) produced a stable training run. The model reaches a validation loss of 2.21 and a recognisably Hinglish voice, but it is a learning artefact rather than a useful assistant. The next gains will come from more compute, more training and better data, not from architectural tricks.

---

## Production hardening: tools & techniques

> Nothing in this section is implemented in the repo yet. It's the checklist of what to add to move from "demo" to "service". Items are grouped by the problem they solve.

### 1. Serve the model behind a real API
Wrap inference in **FastAPI** (or Ray Serve / BentoML / TorchServe) and keep Gradio only as a thin UI client. This gives typed requests, async handling, OpenAPI docs and health endpoints.

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()

class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=300)
    temperature: float = Field(0.7, ge=0.1, le=1.5)
    top_k: int = Field(20, ge=1, le=50)
    max_new_tokens: int = Field(40, ge=1, le=80)

@app.get("/healthz")   # liveness
def healthz(): return {"status": "ok"}

@app.get("/readyz")    # readiness: model loaded?
def readyz(): return {"model_loaded": True}
```

### 2. Observability (logs, metrics, traces)

| Need | Tool / technique |
|---|---|
| **Structured logs** | `structlog` / `python-json-logger`; log request id, latency, token counts, sampling params. Avoid logging raw user text without consent. |
| **Metrics** | `prometheus-client` → Prometheus + **Grafana**: request count, p50/p95/p99 latency, tokens/sec, error rate, queue depth. |
| **Tracing** | **OpenTelemetry** to Jaeger / Tempo / Datadog to see where time goes (tokenize → generate → decode). |
| **Resource monitoring** | CPU/GPU/memory via node-exporter / `nvidia-dcgm-exporter`; CloudWatch on AWS. |
| **Alerting** | Grafana Alerting / CloudWatch Alarms on error-rate, latency SLO and saturation. |
| **LLM-specific monitoring** | Track output-length distribution, empty-reply rate, repeated-reply rate, "run-on" rate (reply containing `\nUser:`), and a rolling sample for review. Tools: **Langfuse**, **Arize Phoenix**, **Weights & Biases**, **MLflow**. |

```python
from prometheus_client import Counter, Histogram
REQS = Counter("chat_requests_total", "Requests", ["status"])
LAT  = Histogram("chat_latency_seconds", "End-to-end latency")
TOK  = Histogram("generated_tokens", "Generated tokens per request")
```

### 3. Retries, timeouts and failure handling
- **Client side:** retry only *idempotent / transient* failures (HTTP 429, 502, 503, 504, connection resets) with **exponential backoff + jitter** (`tenacity`, `backoff`). Cap total attempts and total time.
- **Timeouts everywhere:** per-request and per-generation deadline, so a stuck request can't hold a worker. Also cap `max_new_tokens`.
- **Circuit breaker** (`pybreaker`): stop hammering a failing dependency; fail fast and recover gradually.
- **Graceful degradation:** return a friendly fallback reply or a cached answer when the model is overloaded.
- **Idempotency keys** if you add any stateful endpoints.

```python
from tenacity import retry, stop_after_attempt, wait_exponential_jitter, retry_if_exception_type

@retry(stop=stop_after_attempt(4),
       wait=wait_exponential_jitter(initial=0.5, max=8),
       retry=retry_if_exception_type((TimeoutError, ConnectionError)))
def call_chat_api(payload): ...
```

### 4. Rate limiting and throttling
These two are different: **rate limiting** rejects excess traffic (HTTP 429); **throttling** slows or queues it.

| Technique | Use |
|---|---|
| Per-IP / per-API-key **rate limit** (token bucket / sliding window) | `slowapi`, `fastapi-limiter` (Redis), or at the edge: **NGINX `limit_req`**, API Gateway usage plans, Cloudflare |
| **Concurrency limit / semaphore** | Cap simultaneous generations (e.g. `asyncio.Semaphore(4)`) so CPU/GPU isn't oversubscribed |
| **Request queue + backpressure** | Bounded queue; return 429 / `Retry-After` when full instead of growing latency forever |
| **Quotas** | Daily token or request budget per user |
| **Autoscaling** | Scale replicas on CPU, queue depth or p95 latency (Cloud Run, ECS, Kubernetes HPA/KEDA) |

```python
from slowapi import Limiter
from slowapi.util import get_remote_address
limiter = Limiter(key_func=get_remote_address)

@app.post("/chat")
@limiter.limit("20/minute")
async def chat(request: Request, body: ChatIn): ...
```

Gradio also supports `demo.queue(max_size=..., default_concurrency_limit=...)`, a quick win for the current app.

### 5. Performance and cost
- **KV cache** in `generate()` so each new token costs O(1) attention instead of recomputing the full prefix.
- **Dynamic batching** of concurrent requests; **`torch.compile`**, **`torch.inference_mode()`**.
- **Quantization** (dynamic INT8 or ONNX Runtime / OpenVINO) for faster CPU inference. At 11.5 MB the model is already tiny, so measure before bothering.
- **Response caching** (Redis) for repeated prompts, though not for sampled outputs unless you fix the seed.
- **Warm-up call** at startup so the first user doesn't pay load/compile cost.

### 6. Output quality and safety guardrails
- **Input validation:** max length, character allow-list, strip control characters.
- **Output filtering:** profanity / toxicity classifier, PII regex (phones, emails), repetition and degenerate-text detection with automatic **re-sampling** (retry with a different seed, up to N times).
- **Better decoding:** `top_p` (nucleus) sampling, **repetition penalty**, `no_repeat_ngram_size`, and lower temperature for safer replies.
- **Stop conditions:** already handled for `<|endoftext|>` and fake `\nUser:` turns; keep these.
- **Prompt-injection / abuse protection** if you ever add tools or retrieval.

### 7. Evaluation and model quality loop
- Hold-out perplexity per release plus a **fixed prompt suite** (regression tests for tone, language mix and refusal of nonsense).
- **LLM-as-judge or human ratings** for relevance and fluency; track over time.
- Experiment tracking: **MLflow / Weights & Biases / TensorBoard**; log hyperparameters, git SHA, data hash and metrics for every run.
- Data/versioning: **DVC** or Hugging Face Datasets revisions so results are reproducible.

### 8. Reliability, security and delivery
- **Model registry & versioning** (HF Hub, MLflow, S3 with versioned keys); load checkpoints by version and support rollback.
- **CI/CD** (GitHub Actions): lint (`ruff`), unit tests (`pytest`) for the tokenizer round-trip and model shapes, Docker build, smoke test, deploy.
- **Load testing** (`locust`, `k6`) to find the real throughput and set rate limits from data.
- **Auth & secrets:** API keys / OAuth, secrets in env vars or a secret manager, never in the repo. Add HTTPS and CORS rules.
- **Safe checkpoint loading:** use `torch.load(..., weights_only=True)` or `safetensors` so untrusted pickles can't execute code.
- **Pin dependencies** (`pip-tools` / `uv`) and scan images (`trivy`, Dependabot).
- **Health checks & autoscaling** on your platform (liveness/readiness probes).

### Suggested priority order

1. `demo.queue(...)` + input validation + timeouts + `max_new_tokens` cap
2. Structured logging + Prometheus metrics + health endpoints
3. FastAPI service with per-IP rate limiting and a concurrency semaphore
4. Retries/backoff (client) and a circuit breaker
5. KV cache and better decoding (top-p, repetition penalty)
6. CI/CD, tests, model versioning, experiment tracking
7. Output safety filters and a regression prompt suite

---

## Roadmap

- [ ] Export `prepare_data.py`, `tokenizer_train.py` and `prep_config.json` into the repo
- [ ] Train longer / scale up (e.g. 6–12 layers, `n_embd` 384) now that val loss is still falling
- [ ] Multi-turn chat format and a larger context window
- [ ] Add KV cache, top-p sampling and a repetition penalty
- [ ] FastAPI backend with metrics, rate limiting and Docker CI/CD
- [ ] Devanagari / mixed-script support in the tokenizer
- [ ] Automatic evaluation suite beyond perplexity

---

## Acknowledgements

- Dataset: [`Abhishekcr448/Hinglish-Everyday-Conversations-1M`](https://huggingface.co/datasets/Abhishekcr448/Hinglish-Everyday-Conversations-1M) on Hugging Face
- Inspired by Andrej Karpathy's *nanoGPT* and *minbpe* educational projects
- Built with PyTorch, Gradio, tiktoken and Google Colab

## License

Add a license of your choice (e.g. MIT) as a `LICENSE` file.
