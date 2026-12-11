"use client";

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";
import { ChevronDown } from "lucide-react";
import React from "react";
import { Band, BANDS, getBand } from "../bands";
import { PaperResult } from "../dto";
import PaperCard from "./PaperCard";

const PREVIEW_COUNT = 4;
const RECENT_YEARS = 5;
const LANG_TABS = [
  { value: "all", label: "Semua" },
  { value: "id", label: "Indonesia" },
  { value: "en", label: "Inggris" },
] as const;

const GroupHeading = ({ band, count }: { band: Band; count: number }) => (
  <span className="flex items-center gap-2 text-sm">
    <span className={cn("flex items-center gap-1.5 rounded-full px-3 py-1 font-semibold", band.chip)}>
      <span aria-hidden="true" className={cn("size-2 rounded-full", band.bar)} />
      {band.label}
    </span>
    <span className="text-muted-foreground">
      · {band.range} · {count} judul
    </span>
  </span>
);

// results arrive sorted by similarity (most similar first) and stay that way
const ResultList = ({
  results,
  showLangTabs,
}: {
  results: PaperResult[];
  showLangTabs: boolean;
}) => {
  const [lang, setLang] = React.useState<"all" | "id" | "en">("all");
  const [recentOnly, setRecentOnly] = React.useState(false);
  const [expanded, setExpanded] = React.useState<string[]>([]);

  const minYear = new Date().getFullYear() - RECENT_YEARS + 1;
  const visible = results.filter(
    (p) =>
      (lang === "all" || p.lang === lang) &&
      (!recentOnly || (p.year ?? 0) >= minYear)
  );

  const groups = [...BANDS]
    .reverse()
    .map((band) => ({
      band,
      papers: visible.filter((p) => getBand(p.similarity) === band),
    }))
    .filter((g) => g.papers.length > 0);

  const expand = (label: string) => setExpanded([...expanded, label]);

  return (
    <section className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-xl font-bold">{visible.length} judul mirip</h2>

        {showLangTabs && (
          <Tabs value={lang} onValueChange={(v) => setLang(v as typeof lang)}>
            <TabsList aria-label="Bahasa">
              {LANG_TABS.map((tab) => (
                <TabsTrigger key={tab.value} value={tab.value} className="px-3">
                  {tab.label}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>
        )}

        <div className="ml-auto">
          <Select
            value={recentOnly ? "recent" : "all"}
            onValueChange={(v) => setRecentOnly(v === "recent")}
          >
            <SelectTrigger aria-label="Filter tahun" className="w-44 bg-card">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">Semua tahun</SelectItem>
              <SelectItem value="recent">
                {RECENT_YEARS} tahun terakhir
              </SelectItem>
            </SelectContent>
          </Select>
        </div>
      </div>

      {groups.map(({ band, papers }) => {
        const isOpen = expanded.includes(band.label);

        // the most unique group starts folded
        if (band === BANDS[0] && !isOpen)
          return (
            <button
              key={band.label}
              type="button"
              onClick={() => expand(band.label)}
              className="flex h-13 items-center justify-between rounded-xl border border-dashed px-5 hover:bg-card"
            >
              <GroupHeading band={band} count={papers.length} />
              <ChevronDown className="size-4 text-muted-foreground" />
            </button>
          );

        const shown = isOpen ? papers : papers.slice(0, PREVIEW_COUNT);
        const hidden = papers.length - shown.length;

        return (
          <div key={band.label} className="flex flex-col gap-2.5">
            <GroupHeading band={band} count={papers.length} />
            <div className="overflow-hidden rounded-xl border bg-card divide-y">
              {shown.map((paper) => (
                <PaperCard key={paper.link + paper.title} paper={paper} />
              ))}
              {hidden > 0 && (
                <button
                  type="button"
                  onClick={() => expand(band.label)}
                  className="h-12 w-full bg-muted/50 text-sm font-semibold text-primary hover:bg-muted"
                >
                  Tampilkan {hidden} lagi
                </button>
              )}
            </div>
          </div>
        );
      })}

      {groups.length === 0 && (
        <p className="text-muted-foreground">
          Tidak ada judul yang cocok dengan filter ini.
        </p>
      )}
    </section>
  );
};

export default ResultList;
