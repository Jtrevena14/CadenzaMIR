import { TestBed } from '@angular/core/testing';
import { App } from './app';
import { ApiService, FilterOption } from './api.service';
import { Note, parseNotes, parseNotesFile } from './note';
import { keyFor, KEYS } from './piano/keys';
import { sampleFor, velocityGain } from './synth.service';
import { SLIDER_STEPS, sliderToThreshold, thresholdToSlider } from './threshold';

describe('App', () => {
  let filters: FilterOption[];
  const options = { separationAvailable: true };
  const transcribe = vi.fn(async () => ({ notes: [], removed: [], chords: [], defaultThreshold: null }));

  const render = async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    fixture.detectChanges();
    return fixture;
  };
  const inputs = (element: HTMLElement, selector: string) =>
    Array.from(element.querySelectorAll<HTMLInputElement>(selector));

  beforeEach(async () => {
    options.separationAvailable = true;
    transcribe.mockClear();
    filters = [
      { id: 'aria-amt', label: 'aria-amt', available: true },
      { id: 'cnn', label: 'CNN weights', available: true },
      { id: 'learned', label: 'Classifier weights', available: true },
      { id: 'tuned', label: 'Tuned rules', available: false },
    ];
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [{ provide: ApiService, useValue: { options: async () => ({ filters, ...options }), transcribe } }],
    }).compileComponents();
  });

  it('should create the app', () => {
    const fixture = TestBed.createComponent(App);
    expect(fixture.componentInstance).toBeTruthy();
  });

  it('should render the heading', () => {
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('h1')?.textContent).toContain('piano checker');
  });

  it('should render all 88 piano keys', () => {
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelectorAll('.key').length).toBe(88);
  });

  it('should offer one checkbox per filter, with aria-amt selected and missing models disabled', async () => {
    const boxes = inputs((await render()).nativeElement, '.model-choice input');
    expect(boxes.map((box) => box.checked)).toEqual([true, false, false, false]);
    expect(boxes.map((box) => box.disabled)).toEqual([false, false, false, true]);
  });

  it('should select CNN when aria-amt is not installed', async () => {
    filters[0].available = false;
    const boxes = inputs((await render()).nativeElement, '.model-choice input');
    expect(boxes.map((box) => box.checked)).toEqual([false, true, false, false]);
  });

  it('should remove other instruments by default, and re-run when switched off', async () => {
    const fixture = await render();
    const [box] = inputs(fixture.nativeElement, '.separate input');
    expect(box.checked).toBe(true);

    const file = new File(['x'], 'song.mp3');
    const drop = Object.assign(new Event('drop', { bubbles: true, cancelable: true }), {
      dataTransfer: { files: [file] },
    });
    fixture.nativeElement.dispatchEvent(drop);
    await fixture.whenStable();
    expect(transcribe).toHaveBeenLastCalledWith(file, 'aria-amt', true, null);

    box.click();
    await fixture.whenStable();
    expect(transcribe).toHaveBeenLastCalledWith(file, 'aria-amt', false, null);
  });

  it('should turn the switch off and disable it without Demucs', async () => {
    options.separationAvailable = false;
    const [box] = inputs((await render()).nativeElement, '.separate input');
    expect(box.checked).toBe(false);
    expect(box.disabled).toBe(true);
  });
});

describe('parseNotes', () => {
  it('accepts the output of transcribe.py --json', () => {
    const notes = parseNotes([{ pitch: 'C4', midi: 60, start: 0.512, stop: 0.934 }]);
    expect(notes).toEqual([{ pitch: 'C4', midi: 60, start: 0.512, stop: 0.934 }]);
  });

  it('rejects data that is not an array', () => {
    expect(() => parseNotes({ midi: 60 })).toThrowError('Expected a JSON array of notes');
  });

  it('rejects a note with missing fields', () => {
    expect(() => parseNotes([{ pitch: 'C4', midi: 60 }])).toThrowError(
      'Note 0 is missing pitch, midi, start or stop',
    );
  });
});

describe('parseNotesFile', () => {
  const note = { pitch: 'C4', midi: 60, start: 0.5, stop: 0.9, amplitude: 0.4 };

  it('reads the model from the current file shape', () => {
    expect(parseNotesFile({ model: 'piano', notes: [note] })).toEqual({ model: 'piano', notes: [note] });
  });

  it('accepts older files that are a bare array, with the model unknown', () => {
    expect(parseNotesFile([note])).toEqual({ model: null, notes: [note] });
  });

  it('rejects anything else', () => {
    expect(() => parseNotesFile({ midi: 60 })).toThrowError('Expected a notes file from transcribe.py --json');
  });
});

describe('piano sound', () => {
  const note = (midi: number, amplitude: number): Note => ({ pitch: '', midi, start: 0, stop: 1, amplitude });

  it('plays quiet notes more softly, using a softer recording', () => {
    expect(velocityGain(note(60, 0.3))).toBeLessThan(velocityGain(note(60, 0.6)) / 3);
    expect(sampleFor(note(60, 0.3)).key).toBe('soft/60');
    expect(sampleFor(note(60, 0.5)).key).toBe('medium/60');
    expect(sampleFor(note(60, 0.9)).key).toBe('loud/60');
  });

  it('re-pitches the nearest sample, by a semitone at most', () => {
    for (const { midi } of KEYS) {
      expect(Math.abs(12 * Math.log2(sampleFor(note(midi, 0.5)).rate))).toBeLessThan(1.001);
    }
    expect(sampleFor(note(61, 0.5)).key).toBe('medium/60');
  });
});

describe('threshold slider', () => {
  it('reaches 0 at the left and always rises to the right', () => {
    expect(sliderToThreshold(0)).toBe(0);
    expect(sliderToThreshold(1)).toBe(0.0001);
    expect(sliderToThreshold(SLIDER_STEPS)).toBe(0.95);
    for (let i = 1; i <= SLIDER_STEPS; i++) {
      expect(sliderToThreshold(i)).toBeGreaterThanOrEqual(sliderToThreshold(i - 1));
    }
  });

  it('places the trained threshold where the slider gives it back', () => {
    expect(sliderToThreshold(thresholdToSlider(0.05))).toBeCloseTo(0.05, 2);
  });
});

describe('keyboard geometry', () => {
  it('spans the full width and centres black keys on the gap between white keys', () => {
    expect(keyFor(21)?.left).toBe(0);
    const last = keyFor(108)!;
    expect(last.left + last.width).toBeCloseTo(100);
    const cSharp = keyFor(61)!;
    expect(cSharp.left + cSharp.width / 2).toBeCloseTo(keyFor(62)!.left);
  });
});
