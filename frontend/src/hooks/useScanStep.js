import { useEffect, useState } from 'react';

/** Cycles a 0-based scan-step index every `intervalMs` while `active`; resets to 0 when idle. */
export default function useScanStep(active, stepCount, intervalMs) {
  const [step, setStep] = useState(0);

  useEffect(() => {
    if (!active) {
      setStep(0);
      return undefined;
    }
    const id = setInterval(() => setStep((prev) => (prev + 1) % stepCount), intervalMs);
    return () => clearInterval(id);
  }, [active, stepCount, intervalMs]);

  return step;
}
