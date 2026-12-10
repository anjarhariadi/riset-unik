export interface PaperResult {
  title: string
  link: string
  similarity: number
  source: string
  year: number | null
  venue: string | null
  lang: "id" | "en" | null
}

export interface AnalyzeResponse {
  average_similarity: number
  results: PaperResult[]
}

export interface TopicResult {
  topic_id: string
  topic_en: string
}
