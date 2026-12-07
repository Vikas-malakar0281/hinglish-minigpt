import hashlib
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from model import GPTConfig, HinglishGPT
from tokenizer import HinglishBPETokenizer

# ==========================================
# 1. Hyperparameters
# ==========================================
BATCH_SIZE = 16
BLOCK_SIZE = 128
GRAD_ACCUM_STEPS = 2
MAX_STEPS = 3000
EVAL_INTERVAL = 150
EVAL_ITERS = 40
PATIENCE = 6              # stop if val loss hasn't improved for this many evals (data is small -> overfits)

LEARNING_RATE = 1e-3      # was 3e-4, too slow for a model this small
MIN_LR = 1e-4
WARMUP_STEPS = 100
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
SEED = 42

TOKENIZER_PATH = "hinglish_bpe.json"
CKPT_PATH = "hinglish_gpt.pt"

# ==========================================
# 2. Device + mixed precision
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)

USE_AMP, AMP_DTYPE, AMP_NAME = False, torch.float32, "Disabled"
if DEVICE == "cuda":
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    # FIX: a T4 (compute capability 7.5) has no real bf16; use fp16 + GradScaler there.
    if torch.cuda.get_device_capability(0)[0] >= 8:
        USE_AMP, AMP_DTYPE, AMP_NAME = True, torch.bfloat16, "BF16"
    else:
        USE_AMP, AMP_DTYPE, AMP_NAME = True, torch.float16, "FP16"

print(f"Device: {DEVICE} | Mixed precision: {AMP_NAME}")


def autocast_context():
    return torch.autocast(device_type="cuda", dtype=AMP_DTYPE) if USE_AMP else nullcontext()


scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and AMP_DTYPE == torch.float16))

# ==========================================
# 3. Data (chat-formatted text from prepare_data.py)
# ==========================================
tok = HinglishBPETokenizer()
tok.load(TOKENIZER_PATH)
VOCAB_SIZE = tok.vocab_size
EOT_ID = tok.special_tokens["<|endoftext|>"]


def load_ids(path, tag):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    with open(TOKENIZER_PATH, "rb") as f:
        tok_bytes = f.read()
    # Cache key includes the text AND tokenizer, so a stale cache can never be reused
    key = hashlib.md5(text.encode("utf-8") + tok_bytes).hexdigest()[:10]
    cache = f"cache_{tag}_{key}.pt"
    if os.path.exists(cache):
        return torch.load(cache)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    torch.save(ids, cache)
    return ids


train_data = load_ids("train.txt", "train").to(DEVICE)
val_data = load_ids("val.txt", "val").to(DEVICE)
print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,} | Vocab: {VOCAB_SIZE}")
assert len(train_data) > BLOCK_SIZE and len(val_data) > BLOCK_SIZE, "Dataset too small for BLOCK_SIZE"
assert (train_data == EOT_ID).any(), "No <|endoftext|> in data - did you run prepare_data.py?"


def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - BLOCK_SIZE - 1, (BATCH_SIZE,), device=DEVICE)
    offs = torch.arange(BLOCK_SIZE, device=DEVICE)
    return d[ix[:, None] + offs], d[ix[:, None] + offs + 1]


# ==========================================
# 4. Model + optimizer
# ==========================================
cfg = GPTConfig(vocab_size=VOCAB_SIZE, n_embd=192, n_head=6, n_layer=6, block_size=BLOCK_SIZE, dropout=0.1)
model = HinglishGPT(cfg).to(DEVICE)
print(f"Model parameters: {model.num_params():,}")

decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
    lr=LEARNING_RATE, betas=(0.9, 0.95), fused=(DEVICE == "cuda"),
)


def get_lr(step):
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS)
    return MIN_LR + 0.5 * (1 + math.cos(math.pi * progress)) * (LEARNING_RATE - MIN_LR)


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(EVAL_ITERS, device=DEVICE)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            with autocast_context():
                _, loss = model(X, Y)
            losses[k] = loss.float()
        out[split] = losses.mean().item()
    model.train()
    return out


# ==========================================
# 5. Training loop
# ==========================================
tokens_per_step = BATCH_SIZE * GRAD_ACCUM_STEPS * BLOCK_SIZE
print(f"Max epochs over train data: {MAX_STEPS * tokens_per_step / len(train_data):.1f}")
print(f"Expected loss at init (random guess): ln({VOCAB_SIZE}) = {math.log(VOCAB_SIZE):.2f}\n")

history = {"step": [], "train": [], "val": []}
best_val, bad_evals, t0 = float("inf"), 0, time.time()
model.train()

for step in range(MAX_STEPS + 1):
    if step % EVAL_INTERVAL == 0:
        losses = estimate_loss()
        history["step"].append(step); history["train"].append(losses["train"]); history["val"].append(losses["val"])
        print(f"Step {step:4d}/{MAX_STEPS} | Train {losses['train']:.4f} | Val {losses['val']:.4f} | "
              f"LR {optimizer.param_groups[0]['lr']:.2e} | {(time.time() - t0) / 60:.2f} min")
        if step == 0 and abs(losses["val"] - math.log(VOCAB_SIZE)) > 0.4:
            print("WARNING: initial loss is far from ln(vocab) - check the model init!")
        if losses["val"] < best_val:
            best_val, bad_evals = losses["val"], 0
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": step, "val_loss": best_val}, CKPT_PATH)
            print("  -> best checkpoint saved")
        else:
            bad_evals += 1
            if bad_evals >= PATIENCE:
                print(f"Early stop: no val improvement for {PATIENCE} evals.")
                break
    if step == MAX_STEPS:
        break

    for g in optimizer.param_groups:
        g["lr"] = get_lr(step)
    optimizer.zero_grad(set_to_none=True)
    for _ in range(GRAD_ACCUM_STEPS):
        xb, yb = get_batch("train")
        with autocast_context():
            _, loss = model(xb, yb)
            loss = loss / GRAD_ACCUM_STEPS
        scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    scaler.step(optimizer)
    scaler.update()

print(f"\nBest val loss: {best_val:.4f} | Time: {(time.time() - t0) / 60:.1f} min | Saved: {CKPT_PATH}")

# ==========================================
# 6. Loss curve + sample replies from the BEST checkpoint
# ==========================================
plt.figure(figsize=(9, 5))
plt.plot(history["step"], history["train"], label="Train", linewidth=2)
plt.plot(history["step"], history["val"], label="Val", linewidth=2)
plt.xlabel("Step"); plt.ylabel("Cross-entropy loss"); plt.legend(); plt.grid(alpha=0.3)
plt.title("Hinglish-MiniGPT training"); plt.tight_layout(); plt.savefig("loss_curve.png", dpi=150)

ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
print("\n=== SAMPLE REPLIES (temperature 0.7, top-k 20) ===")
for p in ["kya yaar, traffic mein stuck ho gaya", "aaj ka khana kya banaya?", "kal party hai na?"]:
    x = torch.tensor([tok.encode(f"User: {p}\nBot:")], device=DEVICE)
    with autocast_context():
        out = model.generate(x, 40, temperature=0.7, top_k=20, eos_token_id=EOT_ID)[0].tolist()
    print(f"User: {p}\nBot:{tok.decode(out[x.shape[1]:]).replace('<|endoftext|>', '')}\n")
