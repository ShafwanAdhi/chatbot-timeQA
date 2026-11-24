"""Pinned E5 encoder shared by corpus building and query retrieval."""

MODEL = "intfloat/multilingual-e5-base"
MODEL_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
DIMENSION = 768
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


class E5Encoder:
    def __init__(self, batch_size: int = 8):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(4)
        self.model = SentenceTransformer(
            MODEL, revision=MODEL_REVISION, device="cpu", model_kwargs={"use_safetensors": True}
        )
        self.tokenizer = self.model.tokenizer
        self.batch_size = batch_size

    def _encode(self, prefix, texts):
        return self.model.encode(
            [prefix + text for text in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def encode_passages(self, texts):
        return self._encode(PASSAGE_PREFIX, texts)

    def encode_queries(self, texts):
        return self._encode(QUERY_PREFIX, texts)
