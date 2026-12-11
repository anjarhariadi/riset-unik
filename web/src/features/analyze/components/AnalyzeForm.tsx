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
  FormLabel,
  FormMessage,
} from "@/components/ui/form";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Loader2, Search, WandSparkles } from "lucide-react";
import handleRequest from "@/axios/request";
import { toast } from "sonner";
import { AnalyzeResponse, TopicResult } from "../dto";
import AverageSimilarityCard from "./AverageSimilarityCard";
import ResultList from "./ResultList";
import { Textarea } from "@/components/ui/textarea";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";

type Mode = "normal" | "yapping";

const MODES: { value: Mode; label: string }[] = [
  { value: "normal", label: "Sudah punya topik" },
  { value: "yapping", label: "Masih berupa ide (Yapping)" },
];

const EXAMPLE_TOPICS = [
  "Kemiskinan dan stunting di Jawa Timur",
  "Random forest untuk prediksi IPM",
];

const AnalyzeForm = () => {
  const [mode, setMode] = React.useState<Mode>("normal");
  const [analyzeResult, setAnalyzeResult] = React.useState<AnalyzeResponse>();
  const [generatedTopic, setGeneratedTopic] = React.useState<TopicResult>();
  const [isAnalyzing, setIsAnalyzing] = React.useState(false);

  const form = useForm<TopicSchemaType>({
    resolver: zodResolver(topicSchema),
    defaultValues: {
      topic: "",
    },
  });

  const isGenerating = form.formState.isSubmitting && mode === "yapping";
  const isLoading = form.formState.isSubmitting || isAnalyzing;

  const changeMode = (value: Mode) => {
    setMode(value);
    setGeneratedTopic(undefined);
    setAnalyzeResult(undefined);
    form.reset();
  };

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

  const checkButton = (props: React.ComponentProps<typeof Button>) => (
    <Button size="lg" className="h-11 px-6" disabled={isLoading} {...props}>
      {isLoading && !isGenerating ? (
        <Loader2 className="animate-spin" />
      ) : (
        <Search />
      )}
      Cek Keunikan
    </Button>
  );

  return (
    <div className="w-full flex flex-col gap-8">
      <Card className="w-full shadow-xl shadow-green-900/5 dark:shadow-black/40">
        <CardContent className="flex flex-col gap-5">
          <Tabs value={mode} onValueChange={(v) => changeMode(v as Mode)}>
            <TabsList
              aria-label="Mode"
              className="w-full group-data-[orientation=horizontal]/tabs:h-12 p-1"
            >
              {MODES.map((m) => (
                <TabsTrigger
                  key={m.value}
                  value={m.value}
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
                        {checkButton({ type: "submit" })}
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
                  disabled={isLoading}
                  className="self-start"
                >
                  {isGenerating ? (
                    <Loader2 className="animate-spin" />
                  ) : (
                    <WandSparkles />
                  )}
                  Buat Topik
                </Button>
              )}
            </form>
          </Form>

          {mode === "yapping" && generatedTopic && !isGenerating && (
            <div className="flex flex-col gap-3 border-t pt-5">
              <p className="text-sm text-muted-foreground">
                Ini topik yang kami susun dari yapping-mu. Ubah kalau kurang
                pas.
              </p>
              <div className="grid gap-4 sm:grid-cols-2">
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="topic-id">Topik Indonesia</Label>
                  <Textarea
                    id="topic-id"
                    rows={3}
                    value={generatedTopic.topic_id}
                    onChange={(e) =>
                      setGeneratedTopic({
                        ...generatedTopic,
                        topic_id: e.target.value,
                      })
                    }
                  />
                </div>
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="topic-en">Topik Inggris</Label>
                  <Textarea
                    id="topic-en"
                    rows={3}
                    value={generatedTopic.topic_en}
                    onChange={(e) =>
                      setGeneratedTopic({
                        ...generatedTopic,
                        topic_en: e.target.value,
                      })
                    }
                  />
                </div>
              </div>
              <div className="flex items-center justify-end gap-4">
                <span className="text-sm text-muted-foreground">
                  Udah yappingnya?
                </span>
                {checkButton({
                  onClick: onAnalyzeYapping,
                  disabled:
                    isLoading ||
                    !generatedTopic.topic_id.trim() ||
                    !generatedTopic.topic_en.trim(),
                })}
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {isLoading && !isGenerating && (
        <div className="flex flex-col gap-2 items-center text-muted-foreground">
          <Loader2 className="animate-spin" />
          <p>Menjalankan analisa...</p>
        </div>
      )}

      {analyzeResult && !isLoading && (
        <>
          <AverageSimilarityCard
            avgSimilarity={analyzeResult.average_similarity}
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
