import { z } from "zod"

const wordCount = (val: string) => val.trim().split(/\s+/).filter(Boolean).length

export const topicSchema = z.object({
  topic: z
    .string()
    .min(1, { message: "Topik tidak boleh kosong." })
    .refine(val => wordCount(val) >= 5, {
      message: "Topik harus terdiri dari minimal 5 kata.",
    })
    .refine(val => /^[a-zA-Z0-9\s.,()\-&]+$/.test(val), {
      message: "Topik mengandung karakter tidak valid. Gunakan huruf, angka, dan tanda baca umum.",
    }),
})

// free text: the server only checks length here, so no character whitelist
export const yappingSchema = z.object({
  topic: z.string().refine(val => wordCount(val) >= 15, {
    message: "Yappingmu harus minimal 15 kata. Kalau masukking pendek, mending pakai mode topik biasa.",
  }),
})

export type TopicSchemaType = z.infer<typeof topicSchema>
