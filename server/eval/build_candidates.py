"""Bekukan kandidat dokumen per pertanyaan dari DOAJ/OpenAlex/S2 ke data.jsonl.

Pakai (dari folder server/, butuh .env yang sama dengan server):
    python -m eval.build_candidates eval/questions.txt
questions.txt: satu topik per baris, gaya input mode topik RisetUnik (>= 5 kata).
Setelah itu isi "relevant" tiap baris dengan link dokumen jawaban (harus ada di "candidates").
"""
import asyncio
import json
import os
import sys

from services.analyze import search_all


async def main(questions_path, out_path):
    if os.path.exists(out_path):
        sys.exit(f"{out_path} sudah ada; hapus/rename dulu supaya label tidak tertimpa.")

    questions = [line.strip() for line in open(questions_path) if line.strip()]
    with open(out_path, "w") as f:
        for q in questions:  # berurutan, supaya tidak kena rate limit API
            cands = await search_all(q)  # sumber & jumlah hasil sama dengan /analyze-topic
            f.write(json.dumps({"question": q, "candidates": cands, "relevant": []}, ensure_ascii=False) + "\n")
            print(f"{len(cands):3d} kandidat: {q}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "eval/data.jsonl"))
