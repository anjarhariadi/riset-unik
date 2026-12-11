// Similarity scale, from most unique to most similar. `max` is exclusive, in 0..1.
// Status colors are reserved for this scale; brand green stays on primary actions.
export const BANDS = [
  {
    label: "Sangat unik",
    range: "di bawah 40%",
    max: 0.4,
    bar: "bg-green-700 dark:bg-green-500",
    chip: "bg-green-50 text-green-800 dark:bg-green-950 dark:text-green-300",
    // score card: dark at the bottom-left, brightening towards the top-right
    surface: "bg-radial-[at_0%_100%] from-green-900 via-green-700 to-green-500 border-transparent text-white",
    inverse: "bg-white text-green-800",
    message:
      "Bisa jadi kekuatan, bisa juga tantangan. Pastikan literatur pendukungnya cukup sebelum lanjut.",
  },
  {
    label: "Unik",
    range: "40–60%",
    max: 0.6,
    bar: "bg-lime-600 dark:bg-lime-500",
    chip: "bg-lime-50 text-lime-800 dark:bg-lime-950 dark:text-lime-300",
    // score card: dark at the bottom-left, brightening towards the top-right
    surface: "bg-radial-[at_0%_100%] from-lime-900 via-lime-700 to-lime-500 border-transparent text-white",
    inverse: "bg-white text-lime-800",
    message:
      "Masih bisa dikembangkan. Pastikan ada dasar teori dan referensi yang kuat.",
  },
  {
    label: "Perlu pembeda",
    range: "60–75%",
    max: 0.75,
    bar: "bg-amber-600 dark:bg-amber-500",
    chip: "bg-amber-50 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
    // score card: dark at the bottom-left, brightening towards the top-right
    surface: "bg-radial-[at_0%_100%] from-amber-900 via-amber-700 to-amber-500 border-transparent text-white",
    inverse: "bg-white text-amber-800",
    message:
      "Topik ini cukup sering diteliti. Tambahkan pembeda: wilayah, periode, metode, atau variabel baru.",
  },
  {
    label: "Mirip",
    range: "di atas 75%",
    max: Infinity,
    bar: "bg-red-700 dark:bg-red-500",
    chip: "bg-red-50 text-red-700 dark:bg-red-950 dark:text-red-300",
    // score card: dark at the bottom-left, brightening towards the top-right
    surface: "bg-radial-[at_0%_100%] from-red-900 via-red-700 to-red-500 border-transparent text-white",
    inverse: "bg-white text-red-800",
    message:
      "Sudah banyak penelitian serupa. Ubah sudut pandang, lokasi, atau metodenya supaya tetap segar.",
  },
] as const;

export type Band = (typeof BANDS)[number];

export const getBand = (similarity: number): Band =>
  BANDS.find((band) => similarity < band.max)!;

export const formatPercent = (similarity: number) =>
  `${(similarity * 100).toFixed(1)}%`;
