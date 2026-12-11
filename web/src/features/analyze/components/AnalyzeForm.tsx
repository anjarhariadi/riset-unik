"use client";

import React from "react";
import { zodResolver } from "@hookform/resolvers/zod";
import { useForm } from "react-hook-form";
import { toast } from "sonner";
import { Loader2, WandSparkles } from "lucide-react";
import {
  Form,
  FormControl,
  FormField,
  FormItem,
  FormLabel,
  FormMessage,
} from "@/components/ui/form";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { RequestReturn } from "@/axios/request";
import { topicSchema, TopicSchemaType, yappingSchema } from "../schema";
import { AnalyzeResponse, TopicResult } from "../dto";
import { analyzeTopic, analyzeYapping, generateTopic } from "../api";
import SummarizeSimilarityCard from "./SummarizeSimilarityCard";
import CheckButton from "./CheckButton";
import GeneratedTopicEditor from "./GeneratedTopicEditor";
import ResultList from "./ResultList";

type Mode = "normal" | "yapping";

const MODES: { value: Mode; label: string }[] = [
  { value: "normal", label: "Sudah punya topik" },
  { value: "yapping", label: "Yapping 🗣️" },
];

const EXAMPLE_TOPICS = [
  "Kemiskinan dan stunting di Jawa Timur",
  "Random forest untuk prediksi IPM",
];

const AnalyzeForm = () => {
  const [mode, setMode] = React.useState<Mode>("normal");
  const [pending, setPending] = React.useState<"generate" | "analyze" | null>(null);
  const [analyzeResult, setAnalyzeResult] = React.useState<AnalyzeResponse>();
  const [generatedTopic, setGeneratedTopic] = React.useState<TopicResult>();

  const form = useForm<TopicSchemaType>({
    resolver: zodResolver(mode === "normal" ? topicSchema : yappingSchema),
    defaultValues: { topic: "" },
  });

  const changeMode = (value: Mode) => {
    setMode(value);
    setGeneratedTopic(undefined);
    setAnalyzeResult(undefined);
    form.reset();
  };

  const analyze = async (request: Promise<RequestReturn<AnalyzeResponse>>) => {
    setPending("analyze");
    setAnalyzeResult(undefined);
    const { data, error } = await request;
    setPending(null);
    if (error) {
      toast.error(error.message);
      return;
    }
    setAnalyzeResult(data);
  };

  const onSubmit = async ({ topic }: TopicSchemaType) => {
    if (mode === "normal") return analyze(analyzeTopic(topic));

    // yapping: generate the topic first, the user reviews it before analyzing
    setPending("generate");
    setAnalyzeResult(undefined);
    setGeneratedTopic(undefined);
    const { data, error } = await generateTopic(topic);
    setPending(null);
    if (error) {
      toast.error(error.message);
      return;
    }
    setGeneratedTopic(data);
  };

  return (
    <div className="w-full flex flex-col gap-8">
      <Card className="w-full shadow-xl shadow-green-900/5 dark:shadow-black/40">
        <CardContent className="flex flex-col gap-5">
          <Tabs value={mode} onValueChange={(v) => changeMode(v as Mode)}>
            {/* same selector as TabsList's default h-9, otherwise twMerge keeps both and h-12 loses */}
            <TabsList
              aria-label="Mode"
              className="w-full group-data-[orientation=horizontal]/tabs:h-12 p-1"
            >
              {MODES.map((m) => (
                <TabsTrigger
                  key={m.value}
                  value={m.value}
                  disabled={pending !== null}
                  className="whitespace-normal sm:text-base data-[state=active]:bg-card data-[state=active]:font-semibold"
                >
                  {m.label}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>

          <Form {...form}>
            <form
              onSubmit={form.handleSubmit(onSubmit)}
              className="flex flex-col gap-3 w-full"
            >
              <FormField
                control={form.control}
                name="topic"
                render={({ field }) => (
                  <FormItem className="w-full">
                    <FormLabel>
                      {mode === "normal"
                        ? "Topik penelitian"
                        : "Ceritain idemu sebebasnya"}
                    </FormLabel>
                    {mode === "normal" ? (
                      <div className="flex flex-wrap gap-3">
                        <FormControl>
                          <Input
                            {...field}
                            placeholder="Masukkin ide topik penelitianmu"
                            className="h-11 flex-1 basis-80 min-w-0"
                          />
                        </FormControl>
                        <CheckButton
                          type="submit"
                          loading={pending === "analyze"}
                          disabled={pending !== null}
                        />
                      </div>
                    ) : (
                      <FormControl>
                        <Textarea
                          {...field}
                          rows={3}
                          placeholder="Jelasin ide penelitianmu dengan detail"
                        />
                      </FormControl>
                    )}
                    <FormMessage />
                  </FormItem>
                )}
              />

              {mode === "normal" ? (
                <div className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
                  <span>Contoh:</span>
                  {EXAMPLE_TOPICS.map((example) => (
                    <Button
                      key={example}
                      type="button"
                      variant="outline"
                      size="sm"
                      className="font-normal text-foreground"
                      onClick={() =>
                        form.setValue("topic", example, { shouldValidate: true })
                      }
                    >
                      {example}
                    </Button>
                  ))}
                </div>
              ) : (
                <Button
                  type="submit"
                  variant="outline"
                  disabled={pending !== null}
                  className="self-start"
                >
                  {pending === "generate" ? (
                    <Loader2 className="animate-spin" />
                  ) : (
                    <WandSparkles />
                  )}
                  Buat Topik
                </Button>
              )}
            </form>
          </Form>

          {mode === "yapping" && generatedTopic && (
            <GeneratedTopicEditor
              topic={generatedTopic}
              onChange={setGeneratedTopic}
              onAnalyze={() => analyze(analyzeYapping(generatedTopic))}
              disabled={pending !== null}
              analyzing={pending === "analyze"}
            />
          )}
        </CardContent>
      </Card>

      {pending === "analyze" && (
        <div className="flex flex-col gap-2 items-center text-muted-foreground">
          <Loader2 className="animate-spin" />
          <p>Menjalankan analisa...</p>
        </div>
      )}

      {analyzeResult && (
        <>
          <SummarizeSimilarityCard
            similarity={analyzeResult.summarize_similarity}
          />
          <ResultList
            results={analyzeResult.results}
            showLangTabs={mode === "yapping"}
          />
        </>
      )}
    </div>
  );
};

export default AnalyzeForm;
