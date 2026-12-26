import { Injectable, signal } from '@angular/core';
import { Note, velocity } from './note';

/**
 * Recorded layers of the Salamander Grand Piano (public/piano), from soft to loud playing. A harder
 * strike sounds brighter as well as louder, so each note uses the layer recorded nearest its velocity.
 * `trim` cancels the layers' own level differences: loudness comes only from velocityGain().
 */
const LAYERS = [
  { name: 'soft', upTo: 0.375, trim: 2.1 },
  { name: 'medium', upTo: 0.685, trim: 1 },
  { name: 'loud', upTo: Infinity, trim: 0.6 },
];
const FIRST_SAMPLE = 21; // A0, then one sample every 3 semitones up to C8
const LAST_SAMPLE = 108;
const SAMPLE_STEP = 3;

const MASTER_GAIN = 2.8;
const REVERB_GAIN = 0.14;
/** Notes are scheduled this many seconds ahead, so their timing doesn't depend on the frame rate. */
const LOOKAHEAD = 0.12;
/** A clock jump larger than this (forwards or backwards) is a seek, not normal playback. */
const JUMP_FORWARD = 0.25;
const JUMP_BACK = 0.05;
/** Decoded audio is large, so only the start of each sample is kept, faded out at the end. */
const MAX_SAMPLE_SECONDS = 10;
const RELEASE = 0.09;
/** The top strings of a piano have no dampers, so they ring on after the key is released. */
const FIRST_UNDAMPED_MIDI = 90;
const UNDAMPED_RELEASE = 0.8;

/** Squared velocity: on the test clips this follows the original recordings' loudness closely. */
export function velocityGain(note: Note): number {
  return velocity(note) ** 2;
}

/** Which sample plays a note, and how far it must be re-pitched. */
export function sampleFor(note: Note): { key: string; rate: number; trim: number } {
  const steps = Math.round((note.midi - FIRST_SAMPLE) / SAMPLE_STEP);
  const midi = Math.min(LAST_SAMPLE, Math.max(FIRST_SAMPLE, FIRST_SAMPLE + steps * SAMPLE_STEP));
  const layer = LAYERS.find((l) => velocity(note) < l.upTo) ?? LAYERS[LAYERS.length - 1];
  return { key: `${layer.name}/${midi}`, rate: 2 ** ((note.midi - midi) / 12), trim: layer.trim };
}

/** Sampled grand piano that plays the notes along with the player's clock. */
@Injectable({ providedIn: 'root' })
export class SynthService {
  readonly loading = signal(false);

  private context: AudioContext | null = null;
  private output: AudioNode | null = null;
  private readonly samples = new Map<string, Promise<void>>();
  private readonly buffers = new Map<string, AudioBuffer>();
  private pendingLoads = 0;

  /** Everything sounding or scheduled goes through this gain, so it can be silenced at once. */
  private bus: GainNode | null = null;
  private sources = new Set<AudioBufferSourceNode>();
  private notes: readonly Note[] | null = null;
  private lastTime = 0;
  private scheduledTo = 0;

  /** Fetches and decodes the samples these notes need. Repeat calls only load what is new. */
  async load(notes: readonly Note[]): Promise<void> {
    const context = this.ensureContext();
    const keys = new Set(notes.map((note) => sampleFor(note).key));
    this.pendingLoads++;
    this.loading.set(true);
    try {
      await Promise.all([...keys].map((key) => this.loadSample(context, key)));
    } finally {
      this.loading.set(--this.pendingLoads > 0);
    }
  }

  /** Resumes the audio context. Call from a user gesture such as a click. */
  async unlock(): Promise<void> {
    await this.ensureContext().resume();
  }

  /** Call on every clock tick while playing. Schedules the notes that are about to start. */
  update(notes: readonly Note[], time: number): void {
    const context = this.context;
    if (!context) {
      return;
    }
    const jumped = time < this.lastTime - JUMP_BACK || time > this.lastTime + JUMP_FORWARD;
    this.lastTime = time;
    if (!this.bus || notes !== this.notes || jumped) {
      this.silence();
      this.notes = notes;
      this.scheduledTo = time;
      this.bus = context.createGain();
      this.bus.connect(this.output!);
      // Join notes already being held part-way through, faded in to avoid a click.
      this.bus.gain.setValueAtTime(0, context.currentTime);
      this.bus.gain.linearRampToValueAtTime(1, context.currentTime + 0.01);
      for (const note of notes) {
        if (note.start < time && time < note.stop) {
          this.play(context, this.bus, note, time);
        }
      }
    }

    const until = time + LOOKAHEAD;
    for (const note of notes) {
      if (note.start >= this.scheduledTo && note.start < until) {
        this.play(context, this.bus, note, time);
      }
    }
    this.scheduledTo = Math.max(this.scheduledTo, until);
  }

  /** Quickly fades out everything, including notes scheduled but not yet started. */
  silence(): void {
    if (!this.context || !this.bus) {
      return;
    }
    const now = this.context.currentTime;
    this.bus.gain.cancelScheduledValues(now);
    this.bus.gain.setTargetAtTime(0, now, 0.03);
    for (const source of this.sources) {
      source.stop(now + 0.2);
    }
    this.sources = new Set();
    this.bus = null;
  }

  private play(context: AudioContext, bus: GainNode, note: Note, time: number): void {
    const { key, rate, trim } = sampleFor(note);
    const buffer = this.buffers.get(key);
    if (!buffer) {
      return;
    }
    const startAt = context.currentTime + Math.max(0, note.start - time);
    const releaseAt = Math.max(startAt, context.currentTime + note.stop - time);
    const release = note.midi >= FIRST_UNDAMPED_MIDI ? UNDAMPED_RELEASE : RELEASE;

    const gain = context.createGain();
    gain.gain.setValueAtTime(velocityGain(note) * trim, startAt);
    gain.gain.setTargetAtTime(0, releaseAt, release);

    const source = context.createBufferSource();
    source.buffer = buffer;
    source.playbackRate.value = rate;
    source.connect(gain).connect(bus);
    source.start(startAt, Math.max(0, time - note.start) * rate);
    source.stop(releaseAt + release * 7);
    const sources = this.sources;
    sources.add(source);
    source.onended = () => {
      sources.delete(source);
      gain.disconnect();
    };
  }

  private ensureContext(): AudioContext {
    if (!this.context) {
      const context = new AudioContext();
      const master = context.createGain();
      master.gain.value = MASTER_GAIN;
      // Only catches peaks that would clip. A normal compressor would flatten the dynamics.
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -3;
      limiter.knee.value = 0;
      limiter.ratio.value = 20;
      limiter.attack.value = 0.002;
      limiter.release.value = 0.15;
      master.connect(limiter).connect(context.destination);

      const reverb = context.createConvolver();
      reverb.buffer = roomImpulse(context);
      const wet = context.createGain();
      wet.gain.value = REVERB_GAIN;
      master.connect(reverb).connect(wet).connect(limiter);

      this.context = context;
      this.output = master;
    }
    return this.context;
  }

  private loadSample(context: AudioContext, key: string): Promise<void> {
    let sample = this.samples.get(key);
    if (!sample) {
      sample = this.fetchSample(context, key).catch(() => {
        this.samples.delete(key); // so that a later attempt can retry
        throw new Error('Could not load the piano sounds (web/public/piano)');
      });
      this.samples.set(key, sample);
    }
    return sample;
  }

  private async fetchSample(context: AudioContext, key: string): Promise<void> {
    const response = await fetch(`piano/${key}.mp3`);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    this.buffers.set(key, trimSample(context, await context.decodeAudioData(await response.arrayBuffer())));
  }
}

/** Drops the silence before the hammer strike, so notes sound on time, and limits the length. */
function trimSample(context: AudioContext, full: AudioBuffer): AudioBuffer {
  const rate = full.sampleRate;
  const channels = Array.from({ length: full.numberOfChannels }, (_, c) => full.getChannelData(c));
  const peak = channels[0].reduce((max, x) => Math.max(max, Math.abs(x)), 0);
  const strike = channels[0].findIndex((x) => Math.abs(x) > peak * 0.1);
  const from = Math.max(0, strike - Math.round(rate * 0.004));
  const length = Math.max(1, Math.min(full.length - from, Math.round(rate * MAX_SAMPLE_SECONDS)));

  const trimmed = context.createBuffer(full.numberOfChannels, length, rate);
  const fade = Math.min(length, Math.round(rate * 0.5));
  channels.forEach((channel, c) => {
    const data = channel.slice(from, from + length);
    for (let i = 0; i < fade; i++) {
      data[length - 1 - i] *= i / fade;
    }
    trimmed.copyToChannel(data, c);
  });
  return trimmed;
}

/** A small room: decaying stereo noise. */
function roomImpulse(context: AudioContext): AudioBuffer {
  const length = Math.round(context.sampleRate * 1.4);
  const impulse = context.createBuffer(2, length, context.sampleRate);
  for (let c = 0; c < 2; c++) {
    const data = impulse.getChannelData(c);
    for (let i = 0; i < length; i++) {
      data[i] = (Math.random() * 2 - 1) * (1 - i / length) ** 4;
    }
  }
  return impulse;
}
