"use client";

import React from "react";
import { zodResolver } from "@hookform/resolvers/zod";
import { useForm } from "react-hook-form";
import { topicSchema, TopicSchemaType } from "../schema";
import {
  Form,
  FormControl,
  FormField,
  FormItem,
  FormMessage,
} from "@/components/ui/form";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
import { Loader2, Pickaxe, Search } from "lucide-react";
import handleRequest from "@/axios/request";
import { toast } from "sonner";
import { AnalyzeResponse, TopicResult } from "../dto";
import AverageSimilarityCard from "./AverageSimilarityCard";
import PaperCard from "./PaperCard";
import { Textarea } from "@/components/ui/textarea";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

const AnalyzeForm = () => {
  const [mode, setMode] = React.useState<"normal" | "yapping">("normal");
  const [analyzeResult, setAnalyzeResult] = React.useState<AnalyzeResponse>();
  const [generatedTopic, setGeneratedTopic] = React.useState<TopicResult>();
  const [isAnalyzing, setIsAnalyzing] = React.useState(false);

  const form = useForm<TopicSchemaType>({
    resolver: zodResolver(topicSchema),
    defaultValues: {
      topic: "",
    },
  });

  const isLoading = form.formState.isSubmitting || isAnalyzing;

  const analyze = async (endpoint: string, body: object) => {
    setAnalyzeResult(undefined);
    const { error, data: response } = await handleRequest<AnalyzeResponse>(
      "POST",
      endpoint,
      body
    );

    if (error) {
      toast.error(error.message);
      return;
    }

    setAnalyzeResult(response!);
  };

  const onSubmit = async (data: TopicSchemaType) => {
    if (mode === "normal") return analyze("/analyze-topic", data);

    // yapping: generate the topic first, the user reviews it before analyzing
    setAnalyzeResult(undefined);
    setGeneratedTopic(undefined);
    const { error, data: topic } = await handleRequest<TopicResult>(
      "POST",
      "/generate-topic",
      data
    );

    if (error) {
      toast.error(error.message);
      return;
    }

    setGeneratedTopic(topic!);
  };

  const onAnalyzeYapping = async () => {
    setIsAnalyzing(true);
    await analyze("/analyze-yapping", generatedTopic!);
    setIsAnalyzing(false);
  };

  return (
    <div className=" w-full space-y-3">
      <div className=" flex items-center gap-2">
        <span className=" text-sm">Pilih mode yang kamu suka</span>
        <Select
          onValueChange={(value) => {
            setMode(value as "normal" | "yapping");
            setGeneratedTopic(undefined);
            form.reset();
          }}
          defaultValue="normal"
        >
          <SelectTrigger className="w-[180px]">
            <SelectValue placeholder="Mode" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="normal">😇 Masukkin Topik</SelectItem>
            <SelectItem value="yapping">🗣️ Yapping</SelectItem>
          </SelectContent>
        </Select>
      </div>
      <Form {...form}>
        <form
          onSubmit={form.handleSubmit(onSubmit)}
          className="flex flex-col gap-2 w-full"
        >
          {mode === "normal" && (
            <FormField
              control={form.control}
              name="topic"
              render={({ field }) => (
                <FormItem className=" w-full">
                  <FormControl>
                    <Input
                      {...field}
                      placeholder="Masukkin ide topik penelitianmu"
                    />
                  </FormControl>
                  <FormMessage />
                </FormItem>
              )}
            />
          )}

          {mode === "yapping" && (
            <FormField
              control={form.control}
              name="topic"
              render={({ field }) => (
                <FormItem className=" w-full">
                  <FormControl>
                    <Textarea
                      {...field}
                      placeholder="Jelasin ide penelitianmu dengan detail"
                    />
                  </FormControl>
                  <FormMessage />
                </FormItem>
              )}
            />
          )}

          <Button type="submit" disabled={isLoading} className="text-white">

            {mode === "normal" ? <><Search /> Cek Keunikan</> : <><Pickaxe /> Susun Topik</>}
          </Button>
        </form>
      </Form>

      {mode === "yapping" && generatedTopic && !form.formState.isSubmitting && (
        <div className=" mt-4 space-y-3">
          <p className=" text-sm text-muted-foreground">
            Ini topik yang kami susun dari yapping-mu. Ubah kalau kurang pas.
          </p>
          <div className=" space-y-1">
            <Label htmlFor="topic-id">Topik (Indonesia)</Label>
            <Input
              id="topic-id"
              value={generatedTopic.topic_id}
              onChange={(e) =>
                setGeneratedTopic({ ...generatedTopic, topic_id: e.target.value })
              }
            />
          </div>
          <div className=" space-y-1">
            <Label htmlFor="topic-en">Topik (Inggris)</Label>
            <Input
              id="topic-en"
              value={generatedTopic.topic_en}
              onChange={(e) =>
                setGeneratedTopic({ ...generatedTopic, topic_en: e.target.value })
              }
            />
          </div>
          <div className=" flex items-center justify-end gap-3">
            <span className=" text-sm text-muted-foreground">Udah yappingnya?</span>
            <Button
              onClick={onAnalyzeYapping}
              disabled={
                isLoading ||
                !generatedTopic.topic_id.trim() ||
                !generatedTopic.topic_en.trim()
              }
              className="text-white"
            >
              <Search /> Udah
            </Button>
          </div>
        </div>
      )}

      {isLoading && (
        <div className=" mt-4 flex flex-col gap-2 items-center">
          <p>
            {mode === "yapping" && !isAnalyzing
              ? "Menyusun topik..."
              : "Menjalankan analisa..."}
          </p>
          <Loader2 className=" animate-spin" />
        </div>
      )}

      {analyzeResult && !isLoading && (
        <div className="mt-4">
          <AverageSimilarityCard
            avgSimilarity={analyzeResult.average_similarity}
          />

          <h3 className=" mt-4 py-3">
            Ditemukan{" "}
            <span className=" font-bold text-primary border-primary p-1 rounded-full bg-primary-foreground">
              {analyzeResult.results.length}
            </span>{" "}
            judul yang mirip punyamu:
          </h3>
          <div className=" space-y-2">
            {analyzeResult.results.map((paper, index) => (
              <PaperCard key={index} paper={paper} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

export default AnalyzeForm;
