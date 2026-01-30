import os
import json


class SharedBPE:
    def __init__(self, mapping_path="mapping_20440.json"):
        self.TOK_START = 256
        self.TOK_END = 257

        self.vocab_map = {i: bytes([i]) for i in range(256)}
        self.vocab_map[self.TOK_START] = b""
        self.vocab_map[self.TOK_END] = b""

        self.rules = []
        print(f"Loading tokenizer from {mapping_path}...")

        if not os.path.exists(mapping_path):
            print(f"Warning: {mapping_path} not found. Tokenizer will not work correctly without it.")
            self.vocab_size = 800
            return

        with open(mapping_path, "r") as f:
            mapping_data = json.load(f)

        sorted_ids = sorted([int(k) for k in mapping_data.keys()])

        for token_id in sorted_ids:
            pair_list = mapping_data[str(token_id)]
            p0, p1 = pair_list[0], pair_list[1]

            self.rules.append(((p0, p1), token_id))

            byte_seq = self.vocab_map.get(p0, b"") + self.vocab_map.get(p1, b"")
            self.vocab_map[token_id] = byte_seq

        self.vocab_size = max(self.vocab_map.keys())
        print(f"Tokenizer loaded. Vocab size: {self.vocab_size}")

    def encode(self, text):
        tokens = list(text.encode("utf-8"))
        for (p0, p1), new_id in self.rules:
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == p0 and tokens[i + 1] == p1:
                    new_tokens.append(new_id)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return tokens

    def decode(self, tokens):
        decoded_bytes = b"".join(self.vocab_map.get(t, b"") for t in tokens)
        return decoded_bytes.decode("utf-8", errors="replace")