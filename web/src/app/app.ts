import { Component, computed, DestroyRef, effect, inject, signal, untracked } from '@angular/core';
import { DecimalPipe } from '@angular/common';
import { ApiService, ChordEvent, FilterOption, Transcription } from './api.service';
import { Note } from './note';
import { ListItem, NoteListComponent } from './note-list/note-list';
import { NoteRollComponent } from './note-roll/note-roll';
import { PianoComponent } from './piano/piano';
import { PlayerService } from './player.service';
import { SynthService } from './synth.service';
import { SLIDER_STEPS, sliderToThreshold, thresholdToSlider } from './threshold';

const DEFAULT_FILTER = 'aria-amt';
/** Selected instead when aria-amt isn't installed. */
const FALLBACK_FILTER = 'cnn';

/** Lets the views skip updates on clock ticks where the same notes are still sounding. */
const sameNotes = (a: Note[], b: Note[]) => a.length === b.length && a.every((note, i) => note === b[i]);

@Component({
  selector: 'app-root',
  imports: [PianoComponent, NoteRollComponent, NoteListComponent, DecimalPipe],
  templateUrl: './app.html',
  styleUrl: './app.css',
  host: {
    '(document:keydown.space)': 'onSpace($event)',
    '(dragover)': 'onDrag($event, true)',
    '(dragleave)': 'onDrag($event, false)',
    '(drop)': 'onDrop($event)',
  },
})
export class App {
  protected readonly player = inject(PlayerService);
  protected readonly synth = inject(SynthService);
  private readonly api = inject(ApiService);

  protected readonly filters = signal<FilterOption[]>([]);
  protected readonly filter = signal(DEFAULT_FILTER);
  /** Whether to remove drums, bass and vocals before transcribing. On by default if the server can. */
  protected readonly separate = signal(false);
  protected readonly separationAvailable = signal(false);
  protected readonly file = signal<File | null>(null);
  protected readonly result = signal<Transcription | null>(null);
  protected readonly busy = signal(false);
  protected readonly elapsed = signal(0);
  protected readonly error = signal<string | null>(null);

  protected readonly synthOn = signal(true);
  protected readonly originalOn = signal(false);
  protected readonly showRemoved = signal(false);
  protected readonly listOpen = signal(false);
  protected readonly dragging = signal(false);

  /** The CNN keep threshold set with the slider, or null to use the one picked in training. */
  protected readonly threshold = signal<number | null>(null);
  protected readonly shownThreshold = computed(() => this.threshold() ?? this.result()?.defaultThreshold ?? 0);
  protected readonly sliderPosition = computed(() => thresholdToSlider(this.shownThreshold()));
  protected readonly sliderSteps = SLIDER_STEPS;
  private thresholdTimer: ReturnType<typeof setTimeout> | undefined;

  private readonly audio = new Audio();
  private audioUrl: string | null = null;
  private readonly audioDuration = signal(0);
  /** Ignores responses from requests that a newer upload or filter change replaced. */
  private requestId = 0;
  /** Settles once the defaults are known, so a file opened right away waits for them. */
  private readonly ready: Promise<void>;

  protected readonly notes = computed(() => this.result()?.notes ?? []);
  protected readonly removed = computed(() => this.result()?.removed ?? []);
  protected readonly chords = computed<ChordEvent[]>(() => this.result()?.chords ?? []);

  protected readonly duration = computed(() =>
    Math.max(this.audioDuration(), ...this.notes().map((n) => n.stop), ...this.removed().map((n) => n.stop), 0),
  );

  private readonly soundingAt = (notes: Note[]) => {
    const t = this.player.time();
    return notes.filter((note) => note.start <= t && t < note.stop);
  };

  protected readonly activeNotes = computed(() => this.soundingAt(this.notes()), { equal: sameNotes });
  protected readonly shownRemoved = computed(() => (this.showRemoved() ? this.removed() : []));
  protected readonly activeRemoved = computed(() => this.soundingAt(this.shownRemoved()), { equal: sameNotes });

  /** The chord whose onset is the latest one at or before the current time. */
  protected readonly currentChord = computed(() => {
    const t = this.player.time();
    let current: ChordEvent | null = null;
    for (const chord of this.chords()) {
      if (chord.start <= t + 0.02) {
        current = chord;
      }
    }
    return current;
  });

  protected readonly listItems = computed<ListItem[]>(() => {
    const kept = this.notes().map((note) => ({ note, removed: false }));
    const dropped = this.shownRemoved().map((note) => ({ note, removed: true }));
    return [...kept, ...dropped].sort((a, b) => a.note.start - b.note.start || a.note.midi - b.note.midi);
  });

  constructor() {
    this.ready = this.loadOptions();

    // The piano follows the clock; pausing or muting silences it.
    effect(() => {
      if (this.player.playing() && this.synthOn()) {
        this.synth.update(this.notes(), this.player.time());
      } else {
        this.synth.silence();
      }
    });

    // The original recording follows play/pause, and while it plays it drives the clock.
    effect(() => {
      const play = this.player.playing() && this.originalOn() && this.audioUrl !== null && this.file() !== null;
      if (play) {
        // untracked: the effect re-runs on play/pause and toggles, not on every clock tick.
        this.audio.currentTime = untracked(() => this.player.time());
        void this.audio.play().catch(() => this.originalOn.set(false));
        this.player.setClock(() => this.audio.currentTime);
      } else {
        this.audio.pause();
        this.player.setClock(null);
      }
    });

    this.audio.addEventListener('loadedmetadata', () => this.audioDuration.set(this.audio.duration || 0));
    // Notes can ring on past the end of the recording, so the frame timer takes over from there.
    this.audio.addEventListener('ended', () => this.player.setClock(null));
    inject(DestroyRef).onDestroy(() => this.setAudio(null));
  }

  private async loadOptions(): Promise<void> {
    try {
      const { filters, separationAvailable } = await this.api.options();
      this.filters.set(filters);
      if (!filters.find((option) => option.id === this.filter())?.available) {
        this.filter.set(FALLBACK_FILTER);
      }
      this.separationAvailable.set(separationAvailable);
      this.separate.set(separationAvailable);
    } catch (err) {
      this.error.set(this.message(err));
    }
  }

  protected onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (file) {
      this.open(file);
    }
    input.value = ''; // so that choosing the same file again still fires a change
  }

  protected onDrag(event: DragEvent, over: boolean): void {
    event.preventDefault();
    this.dragging.set(over);
  }

  protected onDrop(event: DragEvent): void {
    this.onDrag(event, false);
    const file = event.dataTransfer?.files[0];
    if (!file) {
      return;
    }
    if (/\.(wav|mp3|m4a)$/i.test(file.name)) {
      this.open(file);
    } else {
      this.error.set('Drop a .wav, .mp3 or .m4a file');
    }
  }

  private open(file: File): void {
    this.player.reset();
    this.result.set(null);
    this.file.set(file);
    this.setAudio(file);
    void this.run();
  }

  /** The boxes act as a single choice: ticking one selects it, unticking the selected one keeps it. */
  protected onFilterChange(id: string, event: Event): void {
    if (id === this.filter()) {
      (event.target as HTMLInputElement).checked = true;
      return;
    }
    this.filter.set(id);
    if (this.file()) {
      void this.run();
    }
  }

  protected onSeparate(event: Event): void {
    this.separate.set(this.checked(event));
    void this.run();
  }

  protected onThreshold(event: Event): void {
    this.setThreshold(sliderToThreshold(Number((event.target as HTMLInputElement).value)));
  }

  /** Applies shortly after the slider stops moving, so a drag doesn't send a request per step. */
  protected setThreshold(threshold: number | null): void {
    this.threshold.set(threshold);
    clearTimeout(this.thresholdTimer);
    this.thresholdTimer = setTimeout(() => void this.run(), 120);
  }

  /** Transcribes the current file with the current filter. Repeat runs reuse the server's cached notes. */
  private async run(): Promise<void> {
    const file = this.file();
    if (!file) {
      return;
    }
    const id = ++this.requestId;
    this.busy.set(true);
    this.error.set(null);
    this.elapsed.set(0);
    const started = performance.now();
    const timer = setInterval(() => this.elapsed.set((performance.now() - started) / 1000), 250);
    try {
      await this.ready;
      const result = await this.api.transcribe(file, this.filter(), this.separate(), this.threshold());
      if (id === this.requestId) {
        this.result.set(result);
        await this.synth.load(result.notes);
      }
    } catch (err) {
      if (id === this.requestId) {
        this.error.set(this.message(err));
      }
    } finally {
      clearInterval(timer);
      if (id === this.requestId) {
        this.busy.set(false);
      }
    }
  }

  private setAudio(file: File | null): void {
    this.audio.pause();
    if (this.audioUrl) {
      URL.revokeObjectURL(this.audioUrl);
    }
    this.audioUrl = file ? URL.createObjectURL(file) : null;
    this.audioDuration.set(0);
    if (this.audioUrl) {
      this.audio.src = this.audioUrl;
    } else {
      this.audio.removeAttribute('src');
    }
  }

  protected async togglePlay(): Promise<void> {
    if (this.player.playing()) {
      this.player.pause();
      return;
    }
    await this.synth.unlock();
    if (this.result()) {
      this.player.play(this.duration());
    }
  }

  /** Space plays or pauses, except where it already does something, such as on a checkbox. */
  protected onSpace(event: Event): void {
    const target = event.target as HTMLElement;
    if (!this.result() || target.closest('button, summary, input:not([type=range])')) {
      return;
    }
    event.preventDefault();
    void this.togglePlay();
  }

  protected seek(seconds: number): void {
    this.player.seek(seconds);
    if (this.player.playing() && this.originalOn()) {
      this.audio.currentTime = seconds;
    }
  }

  protected onSeek(event: Event): void {
    this.seek(Number((event.target as HTMLInputElement).value));
  }

  protected checked(event: Event): boolean {
    return (event.target as HTMLInputElement).checked;
  }

  private message(err: unknown): string {
    return err instanceof Error ? err.message : 'Something went wrong';
  }
}
