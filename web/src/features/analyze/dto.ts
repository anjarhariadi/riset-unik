export const LANG_LABEL = { id: "Indonesia", en: "Inggris" } as const

export type Lang = keyof typeof LANG_LABEL

export interface PaperResult {
  title: string
  link: string
  similarity: number
  source: string
  year: number | null
  venue: string | null
  lang: Lang | null
}

export interface AnalyzeResponse {
  summarize_similarity: number
  results: PaperResult[]
}

export interface TopicResult {
  topic_id: string
  topic_en: string
}
