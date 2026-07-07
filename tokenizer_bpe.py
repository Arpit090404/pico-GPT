"""
tokenizer_bpe.py -- from-scratch Byte Pair Encoding tokenizer for pico-gpt.

Interface mirrors 05_tokenizer.py (char-level) so this is a drop-in swap:
    tok = BPETokenizer.train(text, num_merges=500)
    ids = tok.encode(some_string)
    text_back = tok.decode(ids)
    tok.vocab_size  -> int

Persistence: training on the full corpus takes ~100s (pure python, see notes
for why), so train once and save/load the merges instead of retraining on
every run of 07_train.py.
"""
import json


def _get_pair_counts(tokens):
    counts = {}
    for pair in zip(tokens, tokens[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def _merge(tokens, pair, new_id):
    new_tokens = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            new_tokens.append(new_id)
            i += 2
        else:
            new_tokens.append(tokens[i])
            i += 1
    return new_tokens


class BPETokenizer:
    def __init__(self, merges, vocab):
        # merges: dict (id1, id2) -> new_id, in LEARNED ORDER (insertion order matters)
        # vocab:  dict id -> bytes
        self.merges = merges
        self.vocab = vocab

    @property
    def vocab_size(self):
        return len(self.vocab)

    @classmethod
    def from_merges(cls, merges):
        """
        Reconstruct a full tokenizer (including vocab) from merges alone.
        Used when merges are embedded directly in a model checkpoint --
        avoids also having to store the vocab (756 byte-string entries),
        since vocab is fully determined by replaying merges in order.
        """
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for pair, new_id in merges.items():
            vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        return cls(merges, vocab)

    @classmethod
    def train(cls, text, num_merges, verbose=False):
        tokens = list(text.encode("utf-8"))
        vocab = {idx: bytes([idx]) for idx in range(256)}
        merges = {}

        next_id = 256
        for i in range(num_merges):
            counts = _get_pair_counts(tokens)
            if not counts:
                break
            best_pair = max(counts, key=counts.get)
            if counts[best_pair] < 2:
                break

            tokens = _merge(tokens, best_pair, next_id)
            merges[best_pair] = next_id
            vocab[next_id] = vocab[best_pair[0]] + vocab[best_pair[1]]

            if verbose and (i + 1) % 50 == 0:
                print(f"  merge {i+1}/{num_merges}: {best_pair} -> {next_id} "
                      f"({vocab[next_id]!r})")

            next_id += 1

        return cls(merges, vocab)

    def encode(self, text):
        tokens = list(text.encode("utf-8"))
        while len(tokens) >= 2:
            counts = _get_pair_counts(tokens)
            candidate_pairs = [p for p in counts if p in self.merges]
            if not candidate_pairs:
                break
            best_pair = min(candidate_pairs, key=lambda p: self.merges[p])
            tokens = _merge(tokens, best_pair, self.merges[best_pair])
        return tokens

    def decode(self, tokens):
        byte_string = b"".join(self.vocab[idx] for idx in tokens)
        return byte_string.decode("utf-8", errors="replace")

    def save(self, path):
        """Save merges as JSON. Keys must be stringified since JSON has no tuple keys."""
        serializable_merges = [
            {"pair": list(pair), "new_id": new_id}
            for pair, new_id in self.merges.items()
        ]
        with open(path, "w") as f:
            json.dump({"merges": serializable_merges}, f)

    @classmethod
    def load(cls, path):
        with open(path, "r") as f:
            data = json.load(f)

        merges = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for entry in data["merges"]:
            pair = tuple(entry["pair"])
            new_id = entry["new_id"]
            merges[pair] = new_id
            vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]

        return cls(merges, vocab)


if __name__ == "__main__":
    # Quick CLI: train on shakespeare.txt and save, mirroring 07_train.py's
    # standalone-script style
    import sys
    import time

    corpus_file = sys.argv[1] if len(sys.argv) > 1 else "shakespeare.txt"
    num_merges = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    out_path = sys.argv[3] if len(sys.argv) > 3 else "bpe_merges.json"

    with open(corpus_file, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"training BPE on {corpus_file} ({len(text):,} chars), {num_merges} merges...")
    t0 = time.time()
    tok = BPETokenizer.train(text, num_merges, verbose=True)
    print(f"done in {time.time()-t0:.1f}s, vocab_size={tok.vocab_size}")

    tok.save(out_path)
    print(f"saved merges to {out_path}")

    # sanity round-trip
    ids = tok.encode(text[:1000])
    back = tok.decode(ids)
    print(f"round-trip check on first 1000 chars: {back == text[:1000]}")