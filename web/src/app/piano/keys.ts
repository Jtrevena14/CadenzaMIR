/** Keyboard geometry shared by the piano and the falling notes, so the two always line up. */
export const FIRST_MIDI = 21; // A0
export const LAST_MIDI = 108; // C8
const BLACK_PITCH_CLASSES = new Set([1, 3, 6, 8, 10]);
const WHITE_WIDTH = 100 / 52;
const BLACK_WIDTH = WHITE_WIDTH * 0.6;

export interface PianoKey {
  midi: number;
  black: boolean;
  /** Left edge and width, in percent of the keyboard width. */
  left: number;
  width: number;
}

function buildKeys(): PianoKey[] {
  const keys: PianoKey[] = [];
  let whitesBefore = 0;
  for (let midi = FIRST_MIDI; midi <= LAST_MIDI; midi++) {
    const black = BLACK_PITCH_CLASSES.has(midi % 12);
    const edge = whitesBefore * WHITE_WIDTH;
    // A black key sits on the boundary after the white keys already placed.
    keys.push({ midi, black, left: black ? edge - BLACK_WIDTH / 2 : edge, width: black ? BLACK_WIDTH : WHITE_WIDTH });
    if (!black) {
      whitesBefore++;
    }
  }
  return keys;
}

export const KEYS = buildKeys();

export function keyFor(midi: number): PianoKey | undefined {
  return KEYS[midi - FIRST_MIDI];
}
