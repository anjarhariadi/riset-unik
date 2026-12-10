"""Labeli dokumen jawaban di data.jsonl secara interaktif.

Pakai (dari folder server/): python -m eval.label [eval/data.jsonl]
Per pertanyaan: ketik nomor kandidat yang relevan dipisah spasi (mis. "3 12"),
Enter kosong = lewati, "q" = simpan & keluar. Disimpan setiap selesai satu pertanyaan.
Pertanyaan yang sudah berlabel dilewati, jadi aman dijalankan berkali-kali.
"""
import json
import os
import sys


def save(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    os.replace(tmp, path)  # atomik: file lama utuh kalau proses terhenti


def main(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    todo = [r for r in rows if not r["relevant"]]
    for n, r in enumerate(todo, 1):
        print(f"\n=== [{n}/{len(todo)}] {r['question']}")
        for i, c in enumerate(r["candidates"], 1):
            print(f"{i:3d}. {c['title']}")
        while True:
            ans = input("relevan> ").strip()
            if ans == "q":
                return
            try:
                picks = sorted({int(x) for x in ans.split()})
                if all(1 <= i <= len(r["candidates"]) for i in picks):
                    break
            except ValueError:
                pass
            print(f"Masukkan nomor 1-{len(r['candidates'])}, Enter, atau q.")
        r["relevant"] = [r["candidates"][i - 1]["link"] for i in picks]
        save(path, rows)
    print(f"\nSelesai. Berlabel: {sum(bool(r['relevant']) for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "eval/data.jsonl")
