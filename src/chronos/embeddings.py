"""Pinned E5 encoder shared by corpus building and query retrieval."""

import numpy as np

MODEL = "intfloat/multilingual-e5-base"
MODEL_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
DIMENSION = 768
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "
COMPUTE_DTYPES = {"cpu": "float32", "cuda": "float16"}


class E5Encoder:
    def __init__(self, batch_size: int = 8, device: str = "cpu"):
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requires a compatible PyTorch build and NVIDIA driver")
        torch.set_num_threads(4)
        self.model = SentenceTransformer(
            MODEL, revision=MODEL_REVISION, device=device,
            model_kwargs={"use_safetensors": True, "dtype": getattr(torch, COMPUTE_DTYPES[device])},
        )
        self.tokenizer = self.model.tokenizer
        self.batch_size = batch_size

    def _encode(self, prefix, texts):
        vectors = self.model.encode(
            [prefix + text for text in texts],
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32, copy=False)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def encode_passages(self, texts):
        return self._encode(PASSAGE_PREFIX, texts)

    def encode_queries(self, texts):
        return self._encode(QUERY_PREFIX, texts)
