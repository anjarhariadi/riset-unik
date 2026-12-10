// Similarity scale, from most unique to most similar. `max` is exclusive, in 0..1.
// Status colors are reserved for this scale; brand green stays on primary actions.
export const BANDS = [
  {
    label: "Sangat unik",
    range: "di bawah 40%",
    max: 0.4,
    bar: "bg-green-700 dark:bg-green-500",
    text: "text-green-800 dark:text-green-300",
    chip: "bg-green-50 text-green-800 dark:bg-green-950 dark:text-green-300",
    message:
      "Bisa jadi kekuatan, bisa juga tantangan. Pastikan literatur pendukungnya cukup sebelum lanjut.",
  },
  {
    label: "Unik",
    range: "40–60%",
    max: 0.6,
    bar: "bg-lime-600 dark:bg-lime-500",
    text: "text-lime-800 dark:text-lime-300",
    chip: "bg-lime-50 text-lime-800 dark:bg-lime-950 dark:text-lime-300",
    message:
      "Masih bisa dikembangkan. Pastikan ada dasar teori dan referensi yang kuat.",
  },
  {
    label: "Perlu pembeda",
    range: "60–75%",
    max: 0.75,
    bar: "bg-amber-600 dark:bg-amber-500",
    text: "text-amber-700 dark:text-amber-300",
    chip: "bg-amber-50 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
    message:
      "Topik ini cukup sering diteliti. Tambahkan pembeda: wilayah, periode, metode, atau variabel baru.",
  },
  {
    label: "Mirip",
    range: "di atas 75%",
    max: Infinity,
    bar: "bg-red-700 dark:bg-red-500",
    text: "text-red-700 dark:text-red-300",
    chip: "bg-red-50 text-red-700 dark:bg-red-950 dark:text-red-300",
    message:
      "Sudah banyak penelitian serupa. Ubah sudut pandang, lokasi, atau metodenya supaya tetap segar.",
  },
] as const;

export type Band = (typeof BANDS)[number];

export const getBand = (similarity: number): Band =>
  BANDS.find((band) => similarity < band.max)!;

export const formatPercent = (similarity: number) =>
  `${(similarity * 100).toFixed(1)}%`;
