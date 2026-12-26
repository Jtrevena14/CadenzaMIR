import { DecimalPipe } from '@angular/common';
import { Component, input, output } from '@angular/core';
import { Note } from '../note';

/** A row in the note list; `removed` marks notes the filter dropped. */
export interface ListItem {
  note: Note;
  removed: boolean;
}

@Component({
  selector: 'app-note-list',
  imports: [DecimalPipe],
  template: `
    <ul>
      @for (item of items(); track item.note) {
        <li>
          <button
            type="button"
            [class.playing]="active().includes(item.note)"
            [class.removed]="item.removed"
            (click)="seek.emit(item.note.start)"
          >
            <span class="pitch">{{ item.note.pitch }}</span>
            <span>{{ item.note.start | number: '1.2-2' }}–{{ item.note.stop | number: '1.2-2' }} s</span>
            <span>loudness {{ item.note.amplitude ?? 0 | number: '1.2-2' }}</span>
            @if (item.note.score !== undefined) {
              <span>CNN score {{ item.note.score | number: '1.2-4' }}</span>
            }
            @if (item.removed) {
              <span class="reason">removed by filter</span>
            }
          </button>
        </li>
      }
    </ul>
  `,
  styles: `
    ul { list-style: none; margin: 0; padding: 0; max-height: 300px; overflow-y: auto; }
    button {
      display: flex; gap: 24px; width: 100%; padding: 6px 12px; border: 0; border-radius: 6px;
      background: none; color: var(--muted); font: inherit; text-align: left; cursor: pointer;
      font-variant-numeric: tabular-nums;
    }
    button:hover { background: var(--raised); }
    .pitch { width: 44px; font-weight: 600; color: var(--text); }
    .playing, .playing .pitch { color: var(--accent); }
    .removed .pitch { color: var(--removed); text-decoration: line-through; }
    .reason { margin-left: auto; color: var(--removed); }
  `,
})
export class NoteListComponent {
  readonly items = input<readonly ListItem[]>([]);
  readonly active = input<readonly Note[]>([]);
  readonly seek = output<number>();
}
