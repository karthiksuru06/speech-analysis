import { useState, useRef, useEffect, useCallback } from 'react';
import { Volume2, Download, Loader2, RotateCcw, Radio, User } from 'lucide-react';
import { synthesizeSpeech, synthesizeSpeechStreaming, getSpeakers } from '../services/api';
import type { TTSStreamChunk } from '../types';

const SAMPLE_TEXTS = [
  "Hello! Welcome to the Speech Analysis System.",
  "The quick brown fox jumps over the lazy dog.",
  "Deep learning has revolutionized speech synthesis and recognition.",
  "This is a demonstration of our custom text to speech model built from scratch.",
];

export default function TTSEditor() {
  const [text, setText] = useState('');
  const [speed, setSpeed] = useState(1.0);
  const [pitch, setPitch] = useState(1.0);
  const [speakerId, setSpeakerId] = useState(0);
  const [speakers, setSpeakers] = useState<Record<number, string>>({});
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamMode, setStreamMode] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const [streamChunks, setStreamChunks] = useState<string[]>([]);
  const [streamProgress, setStreamProgress] = useState(0);
  const [error, setError] = useState('');
  const audioRef = useRef<HTMLAudioElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Load available speakers on mount
  useEffect(() => {
    getSpeakers()
      .then(setSpeakers)
      .catch(() => setSpeakers({ 0: 'Default' }));
  }, []);

  // Play streamed audio chunks sequentially
  const playStreamedAudio = useCallback(async (chunks: string[]) => {
    const audioCtx = new AudioContext();
    for (const b64 of chunks) {
      const binary = atob(b64);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      try {
        const buffer = await audioCtx.decodeAudioData(bytes.buffer);
        const source = audioCtx.createBufferSource();
        source.buffer = buffer;
        source.connect(audioCtx.destination);
        source.start();
        await new Promise<void>((resolve) => {
          source.onended = () => resolve();
        });
      } catch {
        // skip undecodable chunks
      }
    }
    await audioCtx.close();
  }, []);

  const handleSynthesize = async () => {
    if (!text.trim()) return;
    setIsProcessing(true);
    setError('');
    setAudioUrl(null);
    setStreamChunks([]);

    try {
      const blob = await synthesizeSpeech(text, speed, pitch, speakerId);
      const url = URL.createObjectURL(blob);
      setAudioUrl(url);
      setAudioBlob(blob);
      setTimeout(() => audioRef.current?.play(), 100);
    } catch (err: any) {
      setError(err.response?.data?.error || 'Failed to synthesize speech. Is the backend running?');
    } finally {
      setIsProcessing(false);
    }
  };

  const handleStreamSynthesize = () => {
    if (!text.trim()) return;
    setIsStreaming(true);
    setIsProcessing(true);
    setError('');
    setAudioUrl(null);
    setAudioBlob(null);
    setStreamChunks([]);
    setStreamProgress(0);

    const chunks: string[] = [];

    const controller = synthesizeSpeechStreaming(
      text,
      speed,
      pitch,
      speakerId,
      (chunk: TTSStreamChunk) => {
        chunks.push(chunk.audio_base64);
        setStreamChunks([...chunks]);
        setStreamProgress(chunk.chunk_index + 1);
      },
      () => {
        setIsStreaming(false);
        setIsProcessing(false);
        // Combine chunks into a single blob for download
        if (chunks.length > 0) {
          const combined = chunks.map((b64) => {
            const binary = atob(b64);
            const bytes = new Uint8Array(binary.length);
            for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
            return bytes;
          });
          const totalLen = combined.reduce((sum, b) => sum + b.length, 0);
          const merged = new Uint8Array(totalLen);
          let offset = 0;
          for (const b of combined) {
            merged.set(b, offset);
            offset += b.length;
          }
          const blob = new Blob([merged], { type: 'audio/wav' });
          setAudioBlob(blob);
          setAudioUrl(URL.createObjectURL(blob));
        }
        // Auto-play streamed audio
        playStreamedAudio(chunks);
      },
      (err) => {
        setError(err);
        setIsStreaming(false);
        setIsProcessing(false);
      }
    );
    abortRef.current = controller;
  };

  const handleStop = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
    setIsProcessing(false);
  };

  const handleDownload = () => {
    if (!audioBlob) return;
    const url = URL.createObjectURL(audioBlob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'synthesized_speech.wav';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleReset = () => {
    setText('');
    setSpeed(1.0);
    setPitch(1.0);
    setSpeakerId(0);
    setAudioUrl(null);
    setAudioBlob(null);
    setStreamChunks([]);
    setError('');
  };

  const wordCount = text.trim().split(/\s+/).filter(Boolean).length;
  const charCount = text.length;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">Text to Speech</h2>
        <p className="text-gray-400 mt-1">Type or paste text to generate synthesized speech</p>
      </div>

      {/* Text Input */}
      <div className="glass-card p-6">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Type or paste your text here..."
          className="input-field min-h-[200px] resize-y font-normal"
          maxLength={5000}
        />

        <div className="flex items-center justify-between mt-3">
          <div className="text-xs text-gray-500">
            {charCount}/5000 characters | {wordCount} words
          </div>
          <button onClick={handleReset} className="text-xs text-gray-500 hover:text-gray-300 flex items-center gap-1">
            <RotateCcw className="w-3 h-3" /> Reset
          </button>
        </div>

        {/* Sample texts */}
        <div className="mt-4">
          <p className="text-xs text-gray-500 mb-2">Quick samples:</p>
          <div className="flex flex-wrap gap-2">
            {SAMPLE_TEXTS.map((sample, i) => (
              <button
                key={i}
                onClick={() => setText(sample)}
                className="text-xs px-3 py-1.5 bg-gray-800 hover:bg-gray-700 rounded-lg text-gray-400 hover:text-gray-200 transition-colors truncate max-w-[200px]"
              >
                {sample.slice(0, 40)}...
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Voice Controls */}
      <div className="glass-card p-6">
        <h3 className="text-sm font-semibold text-gray-300 mb-4">Voice Parameters</h3>

        {/* Speaker Selection */}
        <div className="mb-6">
          <label className="text-sm text-gray-400 mb-2 flex items-center gap-2">
            <User className="w-4 h-4" /> Speaker Voice
          </label>
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2 mt-2">
            {Object.entries(speakers).map(([id, name]) => (
              <button
                key={id}
                onClick={() => setSpeakerId(Number(id))}
                className={`px-3 py-2 rounded-lg text-xs font-medium transition-all
                  ${speakerId === Number(id)
                    ? 'bg-indigo-500/20 border border-indigo-500 text-indigo-300'
                    : 'bg-gray-800 border border-gray-700 text-gray-400 hover:border-gray-600 hover:text-gray-300'
                  }`}
              >
                {name}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Speed */}
          <div>
            <div className="flex justify-between mb-2">
              <label className="text-sm text-gray-400">Speed</label>
              <span className="text-sm text-indigo-400 font-mono">{speed.toFixed(1)}x</span>
            </div>
            <input
              type="range"
              min="0.5"
              max="2.0"
              step="0.1"
              value={speed}
              onChange={(e) => setSpeed(parseFloat(e.target.value))}
              className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer accent-indigo-500"
            />
            <div className="flex justify-between text-xs text-gray-600 mt-1">
              <span>0.5x</span><span>1.0x</span><span>2.0x</span>
            </div>
          </div>

          {/* Pitch */}
          <div>
            <div className="flex justify-between mb-2">
              <label className="text-sm text-gray-400">Pitch</label>
              <span className="text-sm text-indigo-400 font-mono">{pitch.toFixed(1)}</span>
            </div>
            <input
              type="range"
              min="0.5"
              max="2.0"
              step="0.1"
              value={pitch}
              onChange={(e) => setPitch(parseFloat(e.target.value))}
              className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer accent-indigo-500"
            />
            <div className="flex justify-between text-xs text-gray-600 mt-1">
              <span>Low</span><span>Normal</span><span>High</span>
            </div>
          </div>
        </div>

        {/* Stream Mode Toggle */}
        <div className="mt-4 flex items-center gap-3">
          <label className="relative inline-flex items-center cursor-pointer">
            <input
              type="checkbox"
              checked={streamMode}
              onChange={(e) => setStreamMode(e.target.checked)}
              className="sr-only peer"
            />
            <div className="w-9 h-5 bg-gray-700 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-indigo-600"></div>
          </label>
          <span className="text-sm text-gray-400 flex items-center gap-1">
            <Radio className="w-3.5 h-3.5" /> Streaming mode (play as generated)
          </span>
        </div>

        {/* Synthesize Buttons */}
        <div className="flex gap-3 mt-6">
          {streamMode ? (
            isStreaming ? (
              <button
                onClick={handleStop}
                className="btn-primary w-full flex items-center justify-center gap-2 bg-red-600 hover:bg-red-700"
              >
                Stop Streaming
              </button>
            ) : (
              <button
                onClick={handleStreamSynthesize}
                disabled={isProcessing || !text.trim()}
                className="btn-primary w-full flex items-center justify-center gap-2"
              >
                {isProcessing ? (
                  <>
                    <Loader2 className="w-5 h-5 animate-spin" /> Synthesizing...
                  </>
                ) : (
                  <>
                    <Radio className="w-5 h-5" /> Stream Speech
                  </>
                )}
              </button>
            )
          ) : (
            <button
              onClick={handleSynthesize}
              disabled={isProcessing || !text.trim()}
              className="btn-primary w-full flex items-center justify-center gap-2"
            >
              {isProcessing ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" /> Synthesizing...
                </>
              ) : (
                <>
                  <Volume2 className="w-5 h-5" /> Synthesize Speech
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {/* Streaming Progress */}
      {isStreaming && streamChunks.length > 0 && (
        <div className="glass-card p-4">
          <div className="flex items-center justify-between mb-2">
            <span className="text-sm text-gray-400">Streaming audio chunks...</span>
            <span className="text-sm text-indigo-400 font-mono">{streamProgress} chunks</span>
          </div>
          <div className="w-full bg-gray-700 rounded-full h-2">
            <div
              className="bg-indigo-500 h-2 rounded-full transition-all duration-300"
              style={{ width: `${Math.min(100, streamProgress * 10)}%` }}
            />
          </div>
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="glass-card p-4 border-red-500/30 bg-red-500/10">
          <p className="text-red-400 text-sm">{error}</p>
        </div>
      )}

      {/* Audio Output */}
      {audioUrl && (
        <div className="glass-card p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-lg font-semibold text-white">Generated Audio</h3>
            <button onClick={handleDownload} className="btn-secondary flex items-center gap-2">
              <Download className="w-4 h-4" /> Download WAV
            </button>
          </div>
          <audio ref={audioRef} controls className="w-full" src={audioUrl} />
        </div>
      )}
    </div>
  );
}
