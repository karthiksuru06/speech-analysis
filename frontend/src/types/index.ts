export interface WordConfidence {
  word: string;
  confidence: number;
}

export interface TranscriptionSegment {
  text: string;
  start: number;
  end: number;
  confidence?: number;
}

export interface TranscriptionResult {
  text: string;
  segments: TranscriptionSegment[];
  duration: number;
  word_confidences?: WordConfidence[];
  srt?: string;
  vtt?: string;
}

export interface StreamMessage {
  text: string;
  is_final: boolean;
  samples_processed?: number;
  word_confidences?: WordConfidence[];
  error?: string;
}

export interface Speaker {
  id: number;
  name: string;
}

export interface TTSStreamChunk {
  chunk_index: number;
  audio_base64: string;
  is_last: boolean;
  total_chunks?: number;
}

export interface AsyncJob {
  job_id: string;
  status: 'pending' | 'processing' | 'completed' | 'failed';
  progress?: number;
  message?: string;
  download_url?: string;
  error?: string;
}

export interface HealthStatus {
  status: string;
  system: {
    platform: string;
    python: string;
    pytorch: string;
  };
  gpu: {
    available: boolean;
    device: string;
    memory: string;
  };
  models: {
    stt: string;
    tts: string;
  };
}

export type AppMode = 'stt-active' | 'stt-passive' | 'tts-active' | 'tts-file';
