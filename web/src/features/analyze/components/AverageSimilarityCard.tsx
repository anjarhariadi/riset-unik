"use client";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { CircleHelp } from "lucide-react";
import React from "react";
import { BANDS, formatPercent, getBand } from "../bands";

const HOW_IT_WORKS =
  "Rata-rata kemiripan makna (cosine similarity embedding) antara topikmu dan judul-judul paper yang ditemukan.";

// width of each band on the 0–100% scale bar
const BAND_WIDTHS = [40, 20, 15, 25];
const COUNT_UP_MS = 1200;

// counts from 0 to `target` with an ease-out; jumps straight there for reduced motion
function useCountUp(target: number) {
  const [value, setValue] = React.useState(0);

  React.useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setValue(target);
      return;
    }
    let frame = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min((now - start) / COUNT_UP_MS, 1);
      setValue(target * (1 - (1 - t) ** 3));
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target]);

  return value;
}

const AverageSimilarityCard = ({
  avgSimilarity,
}: {
  avgSimilarity: number;
}) => {
  const band = getBand(avgSimilarity);
  const shown = useCountUp(avgSimilarity);
  const marker = Math.min(Math.max(shown, 0), 1) * 100;
  const cardRef = React.useRef<HTMLDivElement>(null);

  // the card mounts when a result arrives: bring it into view
  React.useEffect(() => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    cardRef.current?.scrollIntoView({
      behavior: reduce ? "auto" : "smooth",
      block: "start",
    });
  }, []);

  return (
    <Card ref={cardRef} className="w-full scroll-mt-6">
      <CardContent className="flex flex-wrap gap-8">
        <div className="flex flex-col gap-2 basis-52">
          <div className="flex items-center gap-1">
            <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              Kemiripan
            </span>
            <Tooltip>
              <TooltipTrigger asChild>
                <button
                  type="button"
                  aria-label="Bagaimana skor ini dihitung?"
                  className="text-muted-foreground hover:text-foreground p-1 rounded-full"
                >
                  <CircleHelp className="size-4" />
                </button>
              </TooltipTrigger>
              <TooltipContent className="max-w-64">{HOW_IT_WORKS}</TooltipContent>
            </Tooltip>
          </div>
          <p className={cn("font-mono text-5xl font-bold leading-none tabular-nums", band.text)}>
            <span aria-hidden="true">{formatPercent(shown)}</span>
            <span className="sr-only">{formatPercent(avgSimilarity)}</span>
          </p>
          <Badge className={cn("px-2.5 py-1 text-sm font-semibold", band.chip)}>
            {band.label}
          </Badge>
        </div>

        <div className="flex flex-col gap-5 flex-1 basis-96 min-w-0">
          <div className="flex flex-col gap-2">
            <div className="relative flex h-3 gap-0.5" aria-hidden="true">
              {BANDS.map((b, i) => (
                <div
                  key={b.label}
                  className={cn(b.bar, "first:rounded-l-full last:rounded-r-full")}
                  style={{ flex: BAND_WIDTHS[i] }}
                />
              ))}
              <div
                className="absolute -top-1.5 h-6 w-1 -ml-0.5 rounded-sm bg-foreground ring-2 ring-card"
                style={{ left: `${marker}%` }}
              />
            </div>
            <div className="flex text-xs text-muted-foreground">
              <span style={{ flex: 40 }}>0–40% Sangat unik</span>
              <span style={{ flex: 20 }}>40–60% Unik</span>
              <span style={{ flex: 15 }}>60–75% Perlu pembeda</span>
              <span style={{ flex: 25 }} className="text-right">
                &gt;75% Mirip
              </span>
            </div>
          </div>
          <p className="border-t pt-4 leading-relaxed">{band.message}</p>
        </div>
      </CardContent>
    </Card>
  );
};

export default AverageSimilarityCard;
