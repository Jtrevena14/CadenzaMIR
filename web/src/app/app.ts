import { Component, computed, DestroyRef, effect, inject, signal, untracked } from '@angular/core';
import { DecimalPipe } from '@angular/common';
import { ApiService, ChordEvent, FilterOption, Transcription } from './api.service';
import { Note } from './note';
import { PianoComponent } from './piano/piano';
import { PlayerService } from './player.service';
import { SynthService } from './synth.service';

/** A row in the note list; `removed` marks notes the filter dropped. */
interface ListItem {
  note: Note;
  removed: boolean;
}

const DEFAULT_FILTER = 'cnn';

@Component({
  selector: 'app-root',
  imports: [PianoComponent, DecimalPipe],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  protected readonly player = inject(PlayerService);
  private readonly synth = inject(SynthService);
  private readonly api = inject(ApiService);

  protected readonly filters = signal<FilterOption[]>([]);
  protected readonly filter = signal(DEFAULT_FILTER);
  protected readonly file = signal<File | null>(null);
  protected readonly result = signal<Transcription | null>(null);
  protected readonly busy = signal(false);
  protected readonly elapsed = signal(0);
  protected readonly error = signal<string | null>(null);

  protected readonly synthOn = signal(true);
  protected readonly originalOn = signal(false);
  protected readonly showRemoved = signal(false);

  private readonly audio = new Audio();
  private audioUrl: string | null = null;
  private readonly audioDuration = signal(0);
  /** Ignores responses from requests that a newer upload or filter change replaced. */
  private requestId = 0;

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

  protected readonly activeNotes = computed(() => this.soundingAt(this.notes()));
  protected readonly activeMidi = computed(() => this.activeNotes().map((n) => n.midi));
  protected readonly removedMidi = computed(() =>
    this.showRemoved() ? this.soundingAt(this.removed()).map((n) => n.midi) : [],
  );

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
    if (!this.showRemoved()) {
      return kept;
    }
    const dropped = this.removed().map((note) => ({ note, removed: true }));
    return [...kept, ...dropped].sort((a, b) => a.note.start - b.note.start || a.note.midi - b.note.midi);
  });

  constructor() {
    void this.loadFilters();

    // Sound exactly the highlighted notes; pausing, muting or a new result silences them.
    effect(() => {
      this.synth.sync(this.player.playing() && this.synthOn() ? this.activeNotes() : []);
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
    inject(DestroyRef).onDestroy(() => this.setAudio(null));
  }

  private async loadFilters(): Promise<void> {
    try {
      this.filters.set(await this.api.filters());
    } catch (err) {
      this.error.set(this.message(err));
    }
  }

  protected onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (file) {
      this.player.reset();
      this.result.set(null);
      this.file.set(file);
      this.setAudio(file);
      void this.run();
    }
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
      const result = await this.api.transcribe(file, this.filter());
      if (id === this.requestId) {
        this.result.set(result);
      }
    } catch (err) {
      if (id === this.requestId) {
        this.result.set(null);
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

  protected togglePlay(): void {
    if (this.player.playing()) {
      this.player.pause();
    } else {
      this.synth.unlock();
      this.player.play(this.duration());
    }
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

  protected isPlaying(note: Note): boolean {
    const t = this.player.time();
    return note.start <= t && t < note.stop;
  }

  private message(err: unknown): string {
    return err instanceof Error ? err.message : 'Something went wrong';
  }
}
