"""Run bge-small with ONNX Runtime, which needs far less memory than PyTorch.

Used by the app to embed what you type. It gives the same numbers as
sentence-transformers, which the scripts still use to embed the films.
"""

import numpy as np

REPO = "BAAI/bge-small-en-v1.5"


class Encoder:
    max_seq_length = 512

    def __init__(self, local_files_only: bool = True) -> None:
        from huggingface_hub import hf_hub_download
        import onnxruntime
        from tokenizers import Tokenizer

        def fetch(name: str) -> str:
            return hf_hub_download(REPO, name, local_files_only=local_files_only)

        self.counter = Tokenizer.from_file(fetch("tokenizer.json"))
        self.counter.no_truncation()
        self.counter.no_padding()
        self.reader = Tokenizer.from_file(fetch("tokenizer.json"))
        self.reader.enable_truncation(self.max_seq_length)
        self.reader.no_padding()
        options = onnxruntime.SessionOptions()
        options.enable_cpu_mem_arena = False  # hand memory back after each search
        options.add_session_config_entry("session.disable_prepacking", "1")
        self.session = onnxruntime.InferenceSession(
            fetch("onnx/model.onnx"), options, providers=["CPUExecutionProvider"])
        self.wanted = {item.name for item in self.session.get_inputs()}

    def count_tokens(self, text: str) -> int:
        """Length of the whole text in tokens, before anything is cut off."""
        return len(self.counter.encode(text).ids)

    def encode(self, texts, normalize_embeddings: bool = True):
        """One vector for a string, or one row per string for a list."""
        single = isinstance(texts, str)
        vectors = []
        for text in [texts] if single else texts:
            tokens = self.reader.encode(text)
            feed = {"input_ids": tokens.ids, "attention_mask": tokens.attention_mask,
                    "token_type_ids": tokens.type_ids}
            output = self.session.run(None, {
                name: np.array([value], dtype=np.int64)
                for name, value in feed.items() if name in self.wanted})[0]
            vector = output[0, 0]  # bge uses the first token's vector
            if normalize_embeddings:
                vector = vector / np.linalg.norm(vector)
            vectors.append(vector)
        return vectors[0] if single else np.stack(vectors)
