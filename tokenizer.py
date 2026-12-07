import json
import re
from collections import Counter


EOT = "<|endoftext|>"

# Pre-tokenizer: BPE merges can never cross these chunk boundaries, so tokens
# stay inside a word (" bahut", " yaar") instead of gluing words together
# like "e ho" or " gaya ".
SPLIT_PATTERN = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


class HinglishBPETokenizer:
    def __init__(self):
        self.merges = {}  # (int, int) -> int
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_tokens = {EOT: 1023}
        self._cache = {}

    @property
    def vocab_size(self):
        return max(self.special_tokens.values()) + 1

    @staticmethod
    def _merge(ids, pair, idx):
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(idx)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text, vocab_size=1024, verbose=True):
        assert vocab_size >= 258
        self.special_tokens = {EOT: vocab_size - 1}  # last id is <|endoftext|>
        num_merges = vocab_size - 256 - len(self.special_tokens)
        self.merges, self._cache = {}, {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        # Count unique chunks once, then run merges on the unique chunks (fast).
        freqs = Counter(SPLIT_PATTERN.findall(text.replace(EOT, "")))
        words = [(list(w.encode("utf-8")), c) for w, c in freqs.items()]

        for i in range(num_merges):
            stats = Counter()
            for ids, c in words:
                for pair in zip(ids, ids[1:]):
                    stats[pair] += c
            if not stats:
                break
            top = max(stats, key=stats.get)
            new_id = 256 + i
            words = [(self._merge(ids, top, new_id), c) for ids, c in words]
            self.merges[top] = new_id
            self.vocab[new_id] = self.vocab[top[0]] + self.vocab[top[1]]
            if verbose and (i + 1) % 100 == 0:
                s = self.vocab[new_id].decode("utf-8", errors="replace")
                print(f"Merge {i+1}/{num_merges}: {top} -> {new_id} ({s!r}) | freq={stats[top]}")

        for tok, tok_id in self.special_tokens.items():
            self.vocab[tok_id] = tok.encode("utf-8")

    def _encode_chunk(self, chunk):
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        self._cache[chunk] = ids
        return ids

    def encode(self, text):
        eot_id = self.special_tokens[EOT]
        parts = text.split(EOT)
        out = []
        for i, part in enumerate(parts):
            for chunk in SPLIT_PATTERN.findall(part):
                out.extend(self._encode_chunk(chunk))
            if i < len(parts) - 1:
                out.append(eot_id)
        return out

    def decode(self, ids):
        raw = b"".join(self.vocab.get(i, b"") for i in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, filepath="hinglish_bpe.json"):
        data = {
            "merges": {f"{p[0]},{p[1]}": idx for p, idx in self.merges.items()},
            "special_tokens": self.special_tokens,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self, filepath="hinglish_bpe.json"):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.merges, self._cache = {}, {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for pair_str, idx in data["merges"].items():
            p0, p1 = map(int, pair_str.split(","))
            self.merges[(p0, p1)] = idx
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]
        self.special_tokens = data["special_tokens"]
        for tok, tok_id in self.special_tokens.items():
            self.vocab[tok_id] = tok.encode("utf-8")

