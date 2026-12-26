import { Component, computed, input } from '@angular/core';
import { loudness, Note } from '../note';
import { KEYS } from './keys';

@Component({
  selector: 'app-piano',
  templateUrl: './piano.html',
  styleUrl: './piano.css',
})
export class PianoComponent {
  /** Notes sounding right now. Louder notes light their key more strongly. */
  readonly active = input<readonly Note[]>([]);
  /** Filtered-out notes sounding right now, shown in a different colour. */
  readonly removed = input<readonly Note[]>([]);

  protected readonly keys = KEYS;
  private readonly levels = computed(() => new Map(this.active().map((n) => [n.midi, loudness(n)])));
  private readonly removedSet = computed(() => new Set(this.removed().map((n) => n.midi)));

  protected level(midi: number): number | undefined {
    return this.levels().get(midi);
  }

  protected isRemoved(midi: number): boolean {
    return !this.levels().has(midi) && this.removedSet().has(midi);
  }
}
