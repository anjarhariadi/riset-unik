import React from "react";
import { prefersReducedMotion } from "@/lib/utils";

const COUNT_UP_MS = 1200;

// counts from 0 to `target` with an ease-out; jumps straight there for reduced motion
export function useCountUp(target: number) {
  const [value, setValue] = React.useState(0);

  React.useEffect(() => {
    if (prefersReducedMotion()) {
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
