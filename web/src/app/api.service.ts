import { Injectable } from '@angular/core';
import { Note, parseNotes } from './note';

/** A filter the server can apply, from GET /api/filters. */
export interface FilterOption {
  id: string;
  label: string;
  /** False when its trained file is missing from models/. */
  available: boolean;
}

export interface ChordEvent {
  start: number;
  name: string;
  pitches: string[];
}

/** POST /api/transcribe result. */
export interface Transcription {
  filter: string;
  filterLabel: string;
  rawCount: number;
  notes: Note[];
  /** Notes ByteDance proposed that the filter dropped. */
  removed: Note[];
  chords: ChordEvent[];
}

/** Talks to server.py. In development `npm start` proxies /api to it (proxy.conf.json). */
@Injectable({ providedIn: 'root' })
export class ApiService {
  async filters(): Promise<FilterOption[]> {
    return (await this.request('/api/filters')) as FilterOption[];
  }

  async transcribe(file: File, filter: string): Promise<Transcription> {
    const params = new URLSearchParams({ filter, name: file.name });
    const data = (await this.request(`/api/transcribe?${params}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: file,
    })) as Transcription;
    return { ...data, notes: parseNotes(data.notes), removed: parseNotes(data.removed) };
  }

  private async request(url: string, init?: RequestInit): Promise<unknown> {
    let response: Response;
    try {
      response = await fetch(url, init);
    } catch {
      throw new Error('Cannot reach the server. Is `python server.py` running?');
    }
    const data: unknown = await response.json().catch(() => null);
    if (!response.ok) {
      const message = (data as { error?: string } | null)?.error;
      throw new Error(message ?? `Server error ${response.status}`);
    }
    return data;
  }
}
