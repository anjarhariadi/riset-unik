"""Uji retrieval RisetUnik: recall@k/MRR vs biaya disk & RAM untuk satu model embedding.

Pakai (dari folder server/), satu model per proses supaya angka RSS tidak tercampur:
    python -m eval.retrieval_eval --model minishlab/potion-base-8M          # model2vec
    python -m eval.retrieval_eval --model bm25                              # patokan leksikal, tanpa model
    python -m eval.retrieval_eval --model st:sentence-transformers/static-similarity-mrl-multilingual-v1@256
    python -m eval.retrieval_eval --model onnx:intfloat/multilingual-e5-small:onnx/model_qint8_avx512_vnni.onnx
"onnx:" butuh onnxruntime (hanya untuk uji, tidak ada di requirements.txt).
Mode "rerank" = perilaku aplikasi (urutkan kandidat milik pertanyaan itu sendiri).
Mode "korpus" = cari di gabungan kandidat semua pertanyaan (mendekati index sungguhan).
"""
import argparse
import json
import os
import re
from collections import Counter

import numpy as np
from huggingface_hub import hf_hub_download


def proc_mb(field):
    """VmRSS = RSS saat ini, VmHWM = puncak RSS proses (Linux)."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024


def score(rankings, golds, k):
    """rankings: daftar link terurut per pertanyaan; golds: set link jawaban. Hasil (recall@k, MRR)."""
    recall = sum(len(g & set(r[:k])) / len(g) for r, g in zip(rankings, golds)) / len(golds)
    mrr = sum(next((1 / (i + 1) for i, l in enumerate(r) if l in g), 0.0) for r, g in zip(rankings, golds)) / len(golds)
    return recall, mrr


assert score([["a", "b"], ["x", "y"]], [{"b"}, {"z"}], k=1) == (0.0, 0.25)
assert score([["a", "b"], ["x", "y"]], [{"b"}, {"z"}], k=5) == (0.5, 0.25)


def bm25(queries, docs, k1=1.5, b=0.75):
    """Matriks skor BM25 (pertanyaan x dokumen); IDF dihitung dari seluruh korpus."""
    tok = lambda s: re.findall(r"\w+", s.lower())
    tfs = [Counter(tok(d)) for d in docs]
    lens = np.array([sum(c.values()) for c in tfs])
    df = Counter(t for c in tfs for t in c)
    idf = {t: np.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}
    out = np.zeros((len(queries), len(docs)), dtype=np.float32)
    for j, c in enumerate(tfs):
        norm = k1 * (1 - b + b * lens[j] / lens.mean())
        for i, q in enumerate(queries):
            out[i, j] = sum(idf[t] * c[t] * (k1 + 1) / (c[t] + norm) for t in set(tok(q)) if t in c)
    return out


assert bm25(["rice disease"], ["rice leaf disease", "stock market"]).argmax() == 0


def load(spec):
    """Kembalikan (encode, daftar file model) untuk spesifikasi --model."""
    from tokenizers import Tokenizer

    if spec.startswith("st:"):  # StaticEmbedding sentence-transformers, dimensi Matryoshka dipotong saat dimuat
        from safetensors import safe_open

        repo, dim = spec[3:].split("@")
        files = [hf_hub_download(repo, f"0_StaticEmbedding/{n}") for n in ("model.safetensors", "tokenizer.json")]
        with safe_open(files[0], "numpy") as f:
            w = f.get_slice("embedding.weight")[:, : int(dim)]
        tok = Tokenizer.from_file(files[1])
        return lambda texts: np.stack([w[e.ids].mean(0) for e in tok.encode_batch(texts, add_special_tokens=False)]), files

    if spec.startswith("onnx:"):  # transformer (e5): mean pooling, prefix "query: " untuk tugas simetris
        import onnxruntime as ort

        repo, model_file = spec[5:].split(":")
        files = [hf_hub_download(repo, n) for n in (model_file, "onnx/tokenizer.json")]
        sess = ort.InferenceSession(files[0], providers=["CPUExecutionProvider"])
        inputs = {i.name for i in sess.get_inputs()}
        tok = Tokenizer.from_file(files[1])
        tok.enable_padding()
        tok.enable_truncation(512)

        def encode(texts, batch=64):
            out = []
            for s in range(0, len(texts), batch):
                enc = tok.encode_batch(["query: " + t for t in texts[s : s + batch]])
                ids = np.array([e.ids for e in enc], dtype=np.int64)
                mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
                feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
                h = sess.run(None, {k: v for k, v in feed.items() if k in inputs})[0]
                out.append((h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True))
            return np.concatenate(out)

        return encode, files

    from model2vec import StaticModel

    model = StaticModel.from_pretrained(spec)
    # shortcut: dianggap snapshot hanya berisi file yang diunduh from_pretrained; salah kalau repo pernah di-download penuh
    d = os.path.dirname(hf_hub_download(spec, "config.json"))
    return model.encode, [os.path.join(p, n) for p, _, ns in os.walk(d) for n in ns]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="minishlab/potion-multilingual-128M")
    p.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "data.jsonl"))
    p.add_argument("-k", type=int, default=5)
    a = p.parse_args()

    rows = [json.loads(line) for line in open(a.data) if line.strip()]
    rows = [r for r in rows if r["relevant"]]  # pertanyaan yang belum dilabeli dilewati
    if not rows:
        raise SystemExit("Belum ada pertanyaan berlabel di data.")

    docs = {}  # link -> judul, unik lintas pertanyaan
    for r in rows:
        for c in r["candidates"]:
            docs.setdefault(c["link"], c["title"])
        missing = set(r["relevant"]) - {c["link"] for c in r["candidates"]}
        if missing:
            print(f"PERINGATAN: jawaban tidak ada di kandidat ({len(missing)}): {r['question']}")
    links = list(docs)
    pos = {link: i for i, link in enumerate(links)}
    titles, questions = [docs[link] for link in links], [r["question"] for r in rows]

    rss_base = proc_mb("VmRSS")
    if a.model == "bm25":
        files, emb_mb = [], None
        rss_model = proc_mb("VmRSS")
        sims = bm25(questions, titles)
    else:
        encode, files = load(a.model)
        rss_model = proc_mb("VmRSS")
        unit = lambda e: e / np.linalg.norm(e, axis=1, keepdims=True)  # cosine, setara dot product di aplikasi
        doc_emb = unit(np.asarray(encode(titles), dtype=np.float32))
        sims = unit(np.asarray(encode(questions), dtype=np.float32)) @ doc_emb.T
        emb_mb = doc_emb.nbytes / 1024**2
    rss_enc = proc_mb("VmRSS")

    corpus = [[links[j] for j in np.argsort(-s, kind="stable")] for s in sims]
    rerank = [sorted((c["link"] for c in r["candidates"]), key=lambda link: -s[pos[link]]) for r, s in zip(rows, sims)]
    golds = [set(r["relevant"]) for r in rows]
    rr_recall, rr_mrr = score(rerank, golds, a.k)
    co_recall, co_mrr = score(corpus, golds, a.k)

    disk_mb = sum(os.path.getsize(f) for f in files) / 1024**2  # getsize mengikuti symlink cache HF
    print(f"pertanyaan={len(rows)} dokumen={len(links)}")
    print(f"| model | rerank R@{a.k} | rerank MRR | korpus R@{a.k} | korpus MRR | disk model MB | disk embedding MB "
          f"| RSS model MB | RSS encode MB | RSS puncak MB |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    print(f"| {a.model} | {rr_recall:.3f} | {rr_mrr:.3f} | {co_recall:.3f} | {co_mrr:.3f} | {disk_mb:.1f} "
          f"| {'-' if emb_mb is None else f'{emb_mb:.2f}'} | {rss_model - rss_base:.1f} | {rss_enc - rss_model:.1f} "
          f"| {proc_mb('VmHWM'):.1f} |")


if __name__ == "__main__":
    main()
