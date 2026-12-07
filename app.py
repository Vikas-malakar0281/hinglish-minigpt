import json
import os

import gradio as gr
import torch

from model import GPTConfig, HinglishGPT
from tokenizer import HinglishBPETokenizer

try:
    import tiktoken
    gpt2_enc = tiktoken.get_encoding("gpt2")
except ImportError:
    gpt2_enc = None

LOWERCASE = json.load(open("prep_config.json"))["lowercase"] if os.path.exists("prep_config.json") else False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tok = HinglishBPETokenizer()
tok.load("hinglish_bpe.json")
EOT_ID = tok.special_tokens["<|endoftext|>"]

ckpt = torch.load("hinglish_gpt.pt", map_location=DEVICE)
cfg = GPTConfig(**ckpt["config"])
cfg.dropout = 0.0
model = HinglishGPT(cfg).to(DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()


def chat_and_inspect(user_message, temperature, top_k, max_tokens):
    user_message = user_message.strip()
    if LOWERCASE:  # same normalisation as prepare_data.py
        user_message = user_message.lower()
    if not user_message:
        return "Please enter a Hinglish message!", ""

    # Same format the model was trained on (see prepare_data.py)
    prompt_ids = tok.encode(f"User: {user_message}\nBot:")
    x = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
    out = model.generate(x, int(max_tokens), float(temperature), int(top_k), eos_token_id=EOT_ID)[0].tolist()

    reply = tok.decode(out[len(prompt_ids):]).replace("<|endoftext|>", "")
    reply = reply.split("\nUser:")[0].replace("\ufffd", "").strip()  # never run on into a fake next turn

    user_ids = tok.encode(user_message)
    subwords = [tok.vocab[i].decode("utf-8", errors="replace") for i in user_ids]
    stats = f"Your Custom BPE ({len(user_ids)} tokens): {subwords}"
    if gpt2_enc is not None:
        n_gpt2 = len(gpt2_enc.encode(user_message))
        stats += f"\nOpenAI GPT-2 ({n_gpt2} tokens) vs Yours ({len(user_ids)} tokens)"
    return reply, stats


demo = gr.Interface(
    fn=chat_and_inspect,
    inputs=[
        gr.Textbox(label="Your Hinglish Message", placeholder="e.g., bhai aaj sham ko kya plan hai?"),
        gr.Slider(0.2, 1.2, value=0.7, step=0.05, label="Temperature (Creativity)"),
        gr.Slider(3, 50, value=20, step=1, label="Top-K Sampling"),
        gr.Slider(10, 80, value=40, step=5, label="Max New Tokens"),
    ],
    outputs=[gr.Textbox(label="Hinglish-MiniGPT Reply"), gr.Textbox(label="Live BPE Subword Tokenizer Inspection")],
    title=f"Hinglish-MiniGPT ({sum(p.numel() for p in model.parameters()) / 1e6:.2f}M Params Built From Scratch)",
    description="Decoder-Only Transformer + custom BPE tokenizer trained from scratch on code-mixed Hinglish conversations.",
    examples=[["bhai aaj sham ko kya plan hai?", 0.7, 20, 40], ["traffic mein bahut late ho gaya yaar", 0.7, 20, 40]],
)

if __name__ == "__main__":
    demo.launch(share=True)
