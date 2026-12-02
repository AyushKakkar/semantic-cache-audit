"""Unified scoring for every cache-reuse system. Rejected candidates score -inf."""
import numpy as np

from guard_preview import guard_blocks
from stage4.features import features

FLOOR = 0.70
CONTAMINATED = {"bge_reranker", "quora_ce"}
CE_NAMES = {"bge_reranker": "BAAI/bge-reranker-base", "quora_ce": "cross-encoder/quora-distilroberta-base"}

_EMB_CACHE: dict[str, np.ndarray] = {}
_ENCODER = None
_CE_CACHE: dict[str, object] = {}


def _device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def embed(texts) -> np.ndarray:
    """Normalised MiniLM embeddings (n, d) float32; cached per text."""
    global _ENCODER
    texts = list(texts)
    todo = sorted({t for t in texts if t not in _EMB_CACHE})
    if todo:
        if _ENCODER is None:
            from sentence_transformers import SentenceTransformer
            _ENCODER = SentenceTransformer("all-MiniLM-L6-v2", device=_device())
        embs = _ENCODER.encode(todo, normalize_embeddings=True, batch_size=128, show_progress_bar=False)
        _EMB_CACHE.update(zip(todo, embs))
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    return np.stack([_EMB_CACHE[t] for t in texts]).astype(np.float32)


def cosine(a: list[str], b: list[str]) -> np.ndarray:
    """MiniLM cosine for aligned lists; embeddings cached per text."""
    todo = sorted({t for t in list(a) + list(b) if t not in _EMB_CACHE})
    if todo:
        embed(todo)
    if len(a) == 0:
        return np.zeros(0)
    return np.array([float(np.dot(_EMB_CACHE[x], _EMB_CACHE[y])) for x, y in zip(a, b)])


class WordFilter:
    """Logistic regression on [cos] + slot-mismatch features."""

    def __init__(self):
        from sklearn.linear_model import LogisticRegression
        self.lr = LogisticRegression(max_iter=1000)

    @staticmethod
    def _X(a, b, cos):
        return np.array([np.concatenate([[c], features(x, y)]) for x, y, c in zip(a, b, cos)]).reshape(-1, 6)

    def fit(self, df) -> "WordFilter":
        self.lr.fit(self._X(df["a"], df["b"], df["cos"]), df["label"].astype(int))
        return self

    def score(self, a, b, cos) -> np.ndarray:
        cos = np.asarray(cos, dtype=float)
        out = np.full(len(cos), -np.inf)
        ok = cos >= FLOOR
        if ok.any():
            idx = np.where(ok)[0]
            X = self._X([a[i] for i in idx], [b[i] for i in idx], cos[idx])
            out[idx] = self.lr.predict_proba(X)[:, 1]
        return out


def _ce_scores(path: str, a, b) -> np.ndarray:
    from sentence_transformers import CrossEncoder
    import torch
    if path not in _CE_CACHE:
        _CE_CACHE[path] = CrossEncoder(path, device=_device())
    # Identity activation -> raw logits, then ONE explicit sigmoid (no double-sigmoid).
    logits = _CE_CACHE[path].predict(list(zip(a, b)), activation_fn=torch.nn.Identity(),
                                     batch_size=32, show_progress_bar=False)
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=float).reshape(-1)))


def score_pairs(system: str, a, b, cos: np.ndarray, model_path: str | None = None,
                wordfilter: WordFilter | None = None) -> np.ndarray:
    if system not in {"cosine", "guard", "wordfilter", "verifier", *CE_NAMES}:
        raise ValueError(f"unknown system {system!r}")
    if system == "wordfilter" and wordfilter is None:
        raise ValueError("wordfilter system needs a fitted WordFilter")
    if system == "verifier" and not model_path:
        raise ValueError("verifier system needs model_path")
    cos = np.asarray(cos, dtype=float)
    out = np.full(len(cos), -np.inf)
    idx = np.where(cos >= FLOOR)[0]
    if len(idx) == 0:
        return out
    sa, sb = [a[i] for i in idx], [b[i] for i in idx]
    if system == "cosine":
        out[idx] = cos[idx]
    elif system == "guard":
        out[idx] = [-np.inf if guard_blocks(x, y) else c for x, y, c in zip(sa, sb, cos[idx])]
    elif system == "wordfilter":
        out[idx] = wordfilter.score(sa, sb, cos[idx])
    elif system in CE_NAMES:
        out[idx] = _ce_scores(CE_NAMES[system], sa, sb)
    elif system == "verifier":
        out[idx] = _ce_scores(model_path, sa, sb)
    else:
        raise ValueError(f"unknown system {system!r}")
    return out
