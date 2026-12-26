/**
 * The CNN threshold slider is logarithmic, because phantom and quiet notes differ most between
 * 0.0001 and 0.1. Its leftmost position is a threshold of exactly 0, which keeps every note.
 */
export const SLIDER_STEPS = 200;
const MIN = 0.0001;
const MAX = 0.95;

export function sliderToThreshold(position: number): number {
  if (position <= 0) {
    return 0;
  }
  const value = MIN * (MAX / MIN) ** ((position - 1) / (SLIDER_STEPS - 1));
  return Number(value.toPrecision(2));
}

export function thresholdToSlider(threshold: number): number {
  if (threshold <= 0) {
    return 0;
  }
  const clamped = Math.min(MAX, Math.max(MIN, threshold));
  return Math.round(1 + ((SLIDER_STEPS - 1) * Math.log(clamped / MIN)) / Math.log(MAX / MIN));
}
