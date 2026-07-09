import axios from 'axios';
import type { TranscriptionResult, HealthStatus, Speaker, TTSStreamChunk } from '../types';

const API_BASE = '/api';

const api = axios.create({
  baseURL: API_BASE,
  timeout: 120000,
});

export async function checkHealth(): Promise<HealthStatus> {
  const res = await api.get('/health');
  return res.data;
}

export async function uploadAudioFile(
  file: File,
  format: string = 'json',
  beamSearch: boolean = false
): Promise<TranscriptionResult> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await api.post(`/stt/upload?format=${format}&beam_search=${beamSearch}`, formData);
  return res.data;
}

export async function getSpeakers(): Promise<Record<number, string>> {
  const res = await api.get('/tts/speakers');
  return res.data.speakers;
}

export async function synthesizeSpeech(
  text: string,
  speed: number = 1.0,
  pitch: number = 1.0,
  speakerId: number = 0
): Promise<Blob> {
  const formData = new FormData();
  formData.append('text', text);
  formData.append('speed', speed.toString());
  formData.append('pitch', pitch.toString());
  formData.append('speaker_id', speakerId.toString());
  formData.append('stream', 'false');
  const res = await api.post('/tts/synthesize', formData, {
    responseType: 'blob',
  });
  return res.data;
}

/**
 * Streaming TTS via Server-Sent Events.
 * Calls onChunk for each audio chunk received, onDone when complete.
 */
export function synthesizeSpeechStreaming(
  text: string,
  speed: number = 1.0,
  pitch: number = 1.0,
  speakerId: number = 0,
  onChunk: (chunk: TTSStreamChunk) => void,
  onDone: () => void,
  onError: (err: string) => void
): AbortController {
  const controller = new AbortController();

  const formData = new FormData();
  formData.append('text', text);
  formData.append('speed', speed.toString());
  formData.append('pitch', pitch.toString());
  formData.append('speaker_id', speakerId.toString());
  formData.append('stream', 'true');

  fetch(`${API_BASE}/tts/synthesize`, {
    method: 'POST',
    body: formData,
    signal: controller.signal,
  })
    .then(async (response) => {
      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        onError(errData.error || 'Streaming request failed');
        return;
      }

      const reader = response.body?.getReader();
      if (!reader) {
        onError('No response body');
        return;
      }

      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          const dataLine = line.replace(/^data: /, '').trim();
          if (!dataLine) continue;
          try {
            const chunk: TTSStreamChunk = JSON.parse(dataLine);
            if (chunk.is_last) {
              onDone();
            } else {
              onChunk(chunk);
            }
          } catch {
            // skip malformed chunks
          }
        }
      }
    })
    .catch((err) => {
      if (err.name !== 'AbortError') {
        onError(err.message || 'Stream failed');
      }
    });

  return controller;
}

export async function synthesizeFile(file: File, speakerId: number = 0): Promise<Blob> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await api.post(`/tts/file?speaker_id=${speakerId}`, formData, {
    responseType: 'blob',
  });
  return res.data;
}

export function createSTTWebSocket(): WebSocket {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const host = window.location.host;
  return new WebSocket(`${protocol}//${host}/api/stt/stream`);
}
