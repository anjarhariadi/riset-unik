import handleRequest from "@/axios/request";
import { AnalyzeResponse, TopicResult } from "./dto";

export const analyzeTopic = (topic: string) =>
  handleRequest<AnalyzeResponse>("POST", "/analyze-topic", { topic });

export const generateTopic = (topic: string) =>
  handleRequest<TopicResult>("POST", "/generate-topic", { topic });

export const analyzeYapping = (topics: TopicResult) =>
  handleRequest<AnalyzeResponse>("POST", "/analyze-yapping", topics);
