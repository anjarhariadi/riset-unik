"use client";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { CircleHelp } from "lucide-react";
import { useCountUp } from "@/hooks/use-count-up";
import { cn, prefersReducedMotion } from "@/lib/utils";
import React from "react";
import { BANDS, formatPercent, getBand } from "../bands";

const HOW_IT_WORKS =
  "Berpatokan pada paper yang paling mirip dengan topikmu (cosine similarity embedding), lalu naik kalau banyak paper teratas lain yang juga mirip. Satu penelitian yang hampir sama sudah cukup membuat topik tidak aman.";

// each band's share of the 0–100% scale bar
const SCALE = BANDS.map((band, i) => ({
  band,
  width: Math.min(band.max, 1) - (i ? BANDS[i - 1].max : 0),
}));

const SummarizeSimilarityCard = ({
  similarity,
}: {
  similarity: number;
}) => {
  const band = getBand(similarity);
  const shown = useCountUp(similarity);
  const marker = Math.min(Math.max(shown, 0), 1) * 100;
  const cardRef = React.useRef<HTMLDivElement>(null);

  // the card mounts when a result arrives: bring it into view
  React.useEffect(() => {
    cardRef.current?.scrollIntoView({
      behavior: prefersReducedMotion() ? "auto" : "smooth",
      block: "start",
    });
  }, []);

  return (
    <Card ref={cardRef} className={cn("w-full scroll-mt-22", band.surface)}>
      <CardContent className="flex flex-wrap gap-8">
        <div className="flex flex-col gap-2 grow md:grow-0 basis-52">
          <div className="flex items-center gap-1">
            <span className="text-xs font-semibold uppercase tracking-wider text-white/85">
              Summarize Similarity
            </span>
            <Tooltip>
              <TooltipTrigger asChild>
                <button
                  type="button"
                  aria-label="Bagaimana skor ini dihitung?"
                  className="text-white/85 hover:text-white p-1 rounded-full"
                >
                  <CircleHelp className="size-4" />
                </button>
              </TooltipTrigger>
              <TooltipContent className="max-w-64">{HOW_IT_WORKS}</TooltipContent>
            </Tooltip>
          </div>
          {/* mobile: badge beside the number to save height; md+: stacked as before */}
          <div className="flex items-start justify-between gap-2 md:flex-col">
            <p className="font-mono text-5xl font-bold leading-none tabular-nums">
              <span aria-hidden="true">{formatPercent(shown)}</span>
              <span className="sr-only">{formatPercent(similarity)}</span>
            </p>
            <Badge className={cn("px-2.5 py-1 text-sm font-semibold", band.inverse)}>
              {band.label}
            </Badge>
          </div>
        </div>

        <div className="flex flex-col gap-5 flex-1 basis-96 min-w-0">
          <div className="flex flex-col gap-2">
            {/* the card already carries the band colour, so the scale is white: the current band solid, the rest faint */}
            <div className="relative flex h-3 gap-0.5" aria-hidden="true">
              {SCALE.map(({ band: b, width }, i) => (
                <div
                  key={b.label}
                  className={cn(
                    b === band ? "bg-white" : "bg-white/30",
                    // by index, not last:, since the marker is the bar's last child
                    i === 0 && "rounded-l-full",
                    i === BANDS.length - 1 && "rounded-r-full"
                  )}
                  style={{ flex: width }}
                />
              ))}
              <div
                className="absolute top-1/2 size-5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white shadow-[0_0_0_3px_rgb(0_0_0/0.3)]"
                style={{ left: `${marker}%` }}
              />
            </div>
            <div className="flex text-xs text-white/85">
              {SCALE.map(({ band: b, width }, i) => (
                <span
                  key={b.label}
                  style={{ flex: width }}
                  className={cn(i === BANDS.length - 1 && "text-right")}
                >
                  {b.range} {b.label}
                </span>
              ))}
            </div>
          </div>
          <p className="border-t border-white/30 pt-4 leading-relaxed">{band.message}</p>
        </div>
      </CardContent>
    </Card>
  );
};

export default SummarizeSimilarityCard;
