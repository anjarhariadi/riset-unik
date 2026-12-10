# Evaluasi Model Embedding RisetUnik

## Concern

RisetUnik memakai embedding untuk dua hal: mengurutkan judul paper berdasarkan kemiripannya dengan topik pengguna, dan menghitung skor keunikan (rata-rata cosine similarity). Server berjalan sebagai container kecil, jadi pemilihan model mengutamakan efisiensi disk dan RAM.

Model produksi sebelumnya, `potion-multilingual-128M`, berukuran 506 MB di disk dan memakan RSS puncak sekitar 2,4 GB. Uji ini mencari model yang jauh lebih murah dengan mutu retrieval yang setara.

## Metode

### Data uji

1. [questions.txt](questions.txt) berisi 25 topik dari lima bidang (komputasi, statistika, kesehatan, edukasi, ekonometrika), separuh berbahasa Indonesia dan separuh berbahasa Inggris. Semua topik lolos validator mode topik aplikasi.
2. [build_candidates.py](build_candidates.py) mengambil kandidat per topik dengan parameter yang sama seperti `/analyze-topic`, lalu membekukannya ke `data.jsonl` agar hasil uji bisa diulang. Total 1.102 kandidat: 1.020 dari OpenAlex, 82 dari DOAJ, dan 0 dari Semantic Scholar karena permintaan ke API-nya gagal saat pengambilan.
3. Setiap topik diberi label 1 sampai 4 judul yang metode dan objeknya paling cocok dengan topik. Penilaian hanya berdasarkan judul, tanpa melihat skor model. Satu topik (bootstrap untuk median) dilewati karena tidak ada kandidat yang benar-benar cocok, sehingga tersisa 24 topik. Label dibuat oleh Claude; [label.py](label.py) tersedia untuk melabeli ulang secara manual.

### Metrik

- **Recall@5**: proporsi dokumen jawaban yang masuk lima besar, dirata-ratakan per topik.
- **MRR**: rata-rata 1/peringkat dokumen jawaban pertama.
- **Biaya**: ukuran file model di disk, ukuran matriks embedding korpus, dan RSS proses (sesudah model dimuat, sesudah encode, dan puncaknya dari `VmHWM`).

[retrieval_eval.py](retrieval_eval.py) menghitung semuanya dalam dua mode. Mode *rerank* meniru aplikasi: kandidat tiap topik diurutkan sendiri. Mode *korpus* mencari di gabungan seluruh kandidat. Kedua mode menghasilkan angka yang praktis sama, jadi tabel di bawah hanya memuat satu. Setiap model dijalankan di proses terpisah agar angka RSS tidak tercampur.

### Kandidat

- Model2Vec: `potion-base-2M`, `-4M`, `-8M`, `-32M`, `potion-retrieval-32M`, `potion-multilingual-128M`.
- Static embedding multilingual dari sentence-transformers: `static-similarity-mrl-multilingual-v1`, dipotong ke 256 dan 1024 dimensi.
- Transformer kecil sebagai patokan atas: `intfloat/multilingual-e5-small` lewat ONNX, versi int8 dan fp32.
- BM25 sebagai patokan leksikal tanpa model.

## Hasil

Diurutkan dari RSS puncak terkecil. Python 3.12, CPU, 24 topik, 1.062 dokumen unik.

| Model | R@5 | MRR | Disk model | RSS puncak |
|---|---|---|---|---|
| BM25 (tanpa model) | 0,49 | 0,78 | 0 MB | 46 MB |
| potion-base-2M | 0,48 | 0,55 | 8 MB | 107 MB |
| potion-base-4M | 0,54 | 0,55 | 15 MB | 121 MB |
| **potion-base-8M** | 0,52 | 0,58 | 30 MB | 149 MB |
| potion-retrieval-32M | 0,50 | 0,65 | 125 MB | 371 MB |
| potion-base-32M | 0,50 | 0,64 | 125 MB | 371 MB |
| static-mrl-multilingual @256 | 0,43 | 0,66 | 416 MB | 573 MB |
| multilingual-e5-small int8 | 0,44 | 0,68 | 129 MB | 736 MB |
| static-mrl-multilingual @1024 | 0,45 | 0,67 | 416 MB | 879 MB |
| multilingual-e5-small fp32 | 0,47 | 0,66 | 465 MB | 1.110 MB |
| potion-multilingual-128M (lama) | 0,30 | 0,45 | 506 MB | 2.400 MB |

Matriks embedding korpus hanya 0,3 sampai 4 MB untuk semua model, sehingga biaya praktis seluruhnya berasal dari model.

### Indikasi

- Dengan 24 topik, satu topik bernilai sekitar 0,04 poin R@5. Semua model kecuali `potion-multilingual-128M` berada di rentang 0,43 sampai 0,54, jadi perbedaan di antara mereka masih dalam batas noise.
- `potion-multilingual-128M` tertinggal jelas, termasuk di 11 topik berbahasa Indonesia (R@5 0,32, sementara `potion-base-8M` 0,47). Model ini juga paling boros: RSS naik sekitar 1,7 GB saat dimuat, kemungkinan karena kosakatanya yang sangat besar.
- BM25 mendapat MRR tertinggi. Artinya label condong ke judul yang memakai kata yang sama dengan topiknya, sehingga data uji ini belum mampu menunjukkan keunggulan pemahaman makna. Ini juga menjelaskan mengapa e5-small tidak unggul.
- BM25 tidak bisa menggantikan embedding di RisetUnik karena skor keunikan membutuhkan cosine similarity dengan rentang 0 sampai 1, sedangkan skor BM25 tidak berskala tetap.

## Keputusan

Produksi memakai **`minishlab/potion-base-8M`**. Dibanding model lama, disknya 17 kali lebih kecil dan RSS puncaknya 16 kali lebih kecil, dengan recall yang tidak turun. `potion-base-4M` menjadi cadangan bila RAM perlu ditekan lagi sekitar 30 MB.

### Batasan yang masih terbuka

- Label dibuat satu penilai (Claude) dan bias ke kecocokan kata.
- Semantic Scholar tidak ikut dalam data uji.
- Waktu encode tidak diukur.

Uji lanjutan yang disarankan: 10 sampai 15 topik yang sengaja diparafrasekan atau lintas bahasa (topik Indonesia dengan jawaban berbahasa Inggris). Set seperti itu yang bisa membedakan `potion-base-4M`, `-8M`, dan e5-small.

## Menjalankan ulang

Dari folder `server/`, dengan `.env` yang sama seperti server:

```bash
python -m eval.build_candidates eval/questions.txt   # menolak jalan bila data.jsonl sudah ada
python -m eval.label                                 # melabeli topik yang belum berlabel
python -m eval.retrieval_eval --model minishlab/potion-base-8M
python -m eval.retrieval_eval --model bm25
python -m eval.retrieval_eval --model st:sentence-transformers/static-similarity-mrl-multilingual-v1@256
python -m eval.retrieval_eval --model onnx:intfloat/multilingual-e5-small:onnx/model_qint8_avx512_vnni.onnx
```

Model `onnx:` membutuhkan `onnxruntime`, yang sengaja tidak masuk `requirements.txt`. Pada pengujian ini `onnxruntime` belum tersedia untuk Python 3.15, jadi uji dijalankan dengan Python 3.12.
