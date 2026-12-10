export interface PaperResult {
  title: string
  link: string
  similarity: number
}

export interface AnalyzeResponse {
  average_similarity: number
  results: PaperResult[]
}

export interface TopicResult {
  topic_id: string
  topic_en: string
}
