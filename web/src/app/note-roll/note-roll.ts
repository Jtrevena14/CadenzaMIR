import { Component, DestroyRef, effect, ElementRef, inject, input, signal, viewChild } from '@angular/core';
import { loudness, Note } from '../note';
import { keyFor, KEYS } from '../piano/keys';

/** Seconds a note takes to fall from the top edge to the keys. */
const FALL_SECONDS = 3;
const SPARK_SECONDS = 0.55;
const MIN_NOTE_HEIGHT = 6;

const NATURAL = [94, 230, 176];
const SHARP = [38, 168, 132];
const REMOVED = [255, 122, 110];

const BACKGROUND = [14, 19, 23];

/** Mixes a colour into the background. Quiet notes stay opaque, so overlapping notes remain readable. */
const dim = (color: number[], amount: number) =>
  color.map((c, i) => Math.round(BACKGROUND[i] + (c - BACKGROUND[i]) * amount));
const rgba = (color: number[], alpha: number) => `rgba(${color.join(',')},${alpha})`;

/** Repeatable pseudo-random number in 0-1, so sparks look the same after pausing or seeking. */
const noise = (seed: number) => {
  const x = Math.sin(seed * 127.1) * 43758.5453;
  return x - Math.floor(x);
};

/** Notes falling onto the keyboard. A note's bottom edge touches the keys exactly at its start time. */
@Component({
  selector: 'app-note-roll',
  template: '<canvas #canvas role="img" aria-label="Notes falling towards the piano keys"></canvas>',
  styles: `
    :host { display: block; position: relative; overflow: hidden; }
    canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
  `,
})
export class NoteRollComponent {
  readonly notes = input<readonly Note[]>([]);
  readonly removed = input<readonly Note[]>([]);
  readonly time = input(0);

  private readonly canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');
  private readonly size = signal({ width: 0, height: 0 });
  private readonly calm = globalThis.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;

  constructor() {
    if (typeof ResizeObserver !== 'undefined') {
      const observer = new ResizeObserver(([entry]) => {
        const { width, height } = entry.contentRect;
        this.size.set({ width, height });
      });
      observer.observe(inject<ElementRef<HTMLElement>>(ElementRef).nativeElement);
      inject(DestroyRef).onDestroy(() => observer.disconnect());
    }

    effect(() => {
      const { width, height } = this.size();
      if (width > 0 && height > 0) {
        this.draw(width, height, this.time(), this.notes(), this.removed());
      }
    });
  }

  private draw(width: number, height: number, time: number, notes: readonly Note[], removed: readonly Note[]): void {
    const canvas = this.canvas().nativeElement;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return;
    }
    const ratio = window.devicePixelRatio || 1;
    const pixelWidth = Math.round(width * ratio);
    const pixelHeight = Math.round(height * ratio);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);

    // Guide lines at every C and F, where two white keys meet.
    for (const key of KEYS) {
      const pitchClass = key.midi % 12;
      if (pitchClass === 0 || pitchClass === 5) {
        ctx.fillStyle = `rgba(255,255,255,${pitchClass === 0 ? 0.1 : 0.04})`;
        ctx.fillRect(Math.round((key.left / 100) * width), 0, 1, height);
      }
    }

    const visible = (note: Note) => note.stop > time - SPARK_SECONDS && note.start < time + FALL_SECONDS;
    const shown = notes.filter(visible);
    for (const note of removed.filter(visible)) {
      this.drawNote(ctx, width, height, time, note, true);
    }
    // Black-key notes go last, so they stay on top of overlapping white-key neighbours.
    for (const black of [false, true]) {
      for (const note of shown) {
        if (keyFor(note.midi)?.black === black) {
          this.drawNote(ctx, width, height, time, note, false);
        }
      }
    }
    for (const note of notes) {
      if (note.start <= time && time < Math.max(note.stop, note.start + SPARK_SECONDS)) {
        this.drawHit(ctx, width, height, time, note);
      }
    }
  }

  private drawNote(
    ctx: CanvasRenderingContext2D, width: number, height: number, time: number, note: Note, removed: boolean,
  ): void {
    const key = keyFor(note.midi);
    if (!key) {
      return;
    }
    const scale = height / FALL_SECONDS;
    const x = (key.left / 100) * width + 1;
    const w = (key.width / 100) * width - 2;
    const bottom = height - (note.start - time) * scale;
    const h = Math.max(MIN_NOTE_HEIGHT, (note.stop - note.start) * scale - 2);
    if (bottom - h > height) {
      return;
    }

    ctx.beginPath();
    ctx.roundRect(x, bottom - h, w, h, Math.min(5, w / 2, h / 2));
    if (removed) {
      ctx.fillStyle = rgba(REMOVED, 0.16);
      ctx.fill();
      ctx.strokeStyle = rgba(REMOVED, 0.85);
      ctx.lineWidth = 1;
      ctx.stroke();
      return;
    }
    const color = key.black ? SHARP : NATURAL;
    const sounding = note.start <= time && time < note.stop;
    ctx.shadowColor = rgba(color, 0.9);
    ctx.shadowBlur = sounding ? 8 + 16 * loudness(note) : 0;
    ctx.fillStyle = rgba(dim(color, 0.35 + 0.65 * loudness(note)), 1);
    ctx.fill();
    ctx.shadowBlur = 0;
  }

  /** The glow and sparks where a note meets its key. Louder notes give a bigger burst. */
  private drawHit(ctx: CanvasRenderingContext2D, width: number, height: number, time: number, note: Note): void {
    const key = keyFor(note.midi);
    if (!key) {
      return;
    }
    const level = loudness(note);
    const age = time - note.start;
    const x = ((key.left + key.width / 2) / 100) * width;
    const strike = Math.max(0, 1 - age / SPARK_SECONDS);
    const held = time < note.stop ? 0.35 : 0;

    const radius = 18 + 42 * level;
    const glow = ctx.createRadialGradient(x, height, 0, x, height, radius);
    glow.addColorStop(0, `rgba(225,255,243,${Math.max(held, strike) * (0.35 + 0.65 * level)})`);
    glow.addColorStop(1, rgba(NATURAL, 0));
    ctx.fillStyle = glow;
    ctx.fillRect(x - radius, height - radius, radius * 2, radius);

    if (this.calm || strike === 0) {
      return;
    }
    const count = Math.round(4 + 12 * level);
    ctx.fillStyle = `rgba(215,255,239,${strike})`;
    for (let i = 0; i < count; i++) {
      const seed = note.midi + note.start * 31 + i * 7.3;
      const across = (noise(seed) - 0.5) * (70 + 110 * level) * age;
      const up = (60 + 190 * level * noise(seed + 1)) * age - 130 * age * age;
      ctx.beginPath();
      ctx.arc(x + across, height - up, 0.6 + 1.5 * strike * noise(seed + 2), 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
