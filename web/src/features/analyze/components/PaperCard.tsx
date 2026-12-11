import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import React from "react";
import { formatPercent, getBand } from "../bands";
import { PaperResult } from "../dto";

const LANG_LABEL = { id: "Indonesia", en: "Inggris" };

// one row of a results list; the parent card draws the dividers
const PaperCard = ({ paper }: { paper: PaperResult }) => {
  const meta = [
    paper.lang && LANG_LABEL[paper.lang],
    paper.year,
    paper.venue,
  ].filter(Boolean);

  return (
    <div className="flex items-start gap-4 px-5 py-4">
      <div className="flex flex-1 min-w-0 flex-col gap-1.5">
        <a
          href={paper.link}
          target="_blank"
          rel="noopener noreferrer"
          className="font-heading font-semibold leading-snug hover:text-primary hover:underline"
        >
          {paper.title}
        </a>
        <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
          {paper.source && (
            <Badge variant="secondary" className="rounded-md text-muted-foreground">
              {paper.source}
            </Badge>
          )}
          {meta.length > 0 && <span>{meta.join(" · ")}</span>}
        </div>
      </div>
      <Badge
        className={cn(
          "rounded-md px-2 py-1 font-mono text-sm font-bold",
          getBand(paper.similarity).chip
        )}
      >
        {formatPercent(paper.similarity)}
      </Badge>
    </div>
  );
};

export default PaperCard;
