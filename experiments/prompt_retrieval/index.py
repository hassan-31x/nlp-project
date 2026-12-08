"""Embeddings and nearest-neighbour search over the MMCQA train split (text: multilingual-e5, image: SigLIP-2).

Train ids are shared across the four tracks (same image, same row order), so one image embedding per id serves all
tracks, while question/answer text embeddings are per track.
"""

from pathlib import Path

import numpy as np

TEXT_MODEL = "intfloat/multilingual-e5-base"
IMAGE_MODEL = "google/siglip2-base-patch16-224"
IMAGE_FALLBACK = "openai/clip-vit-base-patch16"


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def embed_texts(texts, model_name=TEXT_MODEL, batch=128, prefix="query: ", max_len=192) -> np.ndarray:
    """L2-normalised mean-pooled e5 embeddings, shape (n, d), float32."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = _device()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    texts = [prefix + str(t) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = None
    with torch.inference_mode():
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt").to(dev)
            hid = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(hid.dtype)
            vec = (hid * m).sum(1) / m.sum(1)
            vec = torch.nn.functional.normalize(vec.float(), dim=-1).cpu().numpy()
            if out is None:
                out = np.zeros((len(texts), vec.shape[1]), np.float32)
            out[idx] = vec
    del model
    _free()
    return out


def _free():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _image_features(model, pixel_values):
    out = model.get_image_features(pixel_values=pixel_values)
    if not hasattr(out, "shape"):                         # newer transformers may return a ModelOutput
        out = getattr(out, "pooler_output", None) if getattr(out, "pooler_output", None) is not None else out[0]
    return out


def embed_images(paths, batch=64) -> np.ndarray:
    """L2-normalised image embeddings. SigLIP-2 first, CLIP as a fallback."""
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    dev = _device()
    last_error = None
    for name in (IMAGE_MODEL, IMAGE_FALLBACK):
        try:
            proc = AutoProcessor.from_pretrained(name)
            model = AutoModel.from_pretrained(name, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
            break
        except Exception as exc:                          # noqa: BLE001
            last_error = exc
            print(f"[retrieval] could not load {name}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
    else:
        raise RuntimeError(f"No image embedder could be loaded: {last_error}")
    print(f"[retrieval] image embedder: {name}", flush=True)
    out = None
    with torch.inference_mode():
        for s in range(0, len(paths), batch):
            imgs = []
            for p in paths[s:s + batch]:
                with Image.open(p) as im:
                    imgs.append(im.convert("RGB"))
            pix = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev, dtype=model.dtype)
            vec = torch.nn.functional.normalize(_image_features(model, pix).float(), dim=-1).cpu().numpy()
            if out is None:
                out = np.zeros((len(paths), vec.shape[1]), np.float32)
            out[s:s + len(vec)] = vec
            if (s // batch) % 20 == 0:
                print(f"[retrieval] embedded {s + len(vec)}/{len(paths)} images", flush=True)
    del model
    _free()
    return out


class TrainIndex:
    """Train rows of all tracks with image + per-track text embeddings."""

    def __init__(self, train_rows, media, tracks, text_of=lambda r: r["question"]):
        self.tracks = tracks
        self.rows = train_rows                                          # {track: [row, ...]} same order across tracks
        self.ids = [r["id"] for r in train_rows[tracks[0]]]
        for t in tracks[1:]:
            assert [r["id"] for r in train_rows[t]] == self.ids, f"train ids differ for track {t}"
        self.id_pos = {i: k for k, i in enumerate(self.ids)}
        self.img = embed_images([str(Path(media) / r["image"]) for r in train_rows[tracks[0]]])
        self.txt = {t: embed_texts([text_of(r) for r in train_rows[t]]) for t in tracks}

    def query(self, track, q_img, q_txt, w_img, w_txt, k):
        """Top-k train positions for each query row. ``q_img`` (n, d_img), ``q_txt`` (n, d_txt)."""
        score = np.zeros((len(q_txt), len(self.ids)), np.float32)
        if w_img:
            score += w_img * (q_img @ self.img.T)
        if w_txt:
            score += w_txt * (q_txt @ self.txt[track].T)
        top = np.argsort(-score, axis=1)[:, :k]
        return top, np.take_along_axis(score, top, axis=1)
