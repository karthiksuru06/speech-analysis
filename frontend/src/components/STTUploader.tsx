import { useState, useRef, useCallback } from 'react';
import { Upload, FileAudio, X, Download, Copy, Loader2 } from 'lucide-react';
import { uploadAudioFile } from '../services/api';
import type { TranscriptionResult, TranscriptionSegment } from '../types';

/**
 * Returns a Tailwind background class based on confidence score.
 */
function confidenceClass(confidence: number): string {
  if (confidence < 0.5) return 'bg-yellow-500/40 text-yellow-200 border-yellow-500/50';
  if (confidence < 0.7) return 'bg-yellow-500/20 text-yellow-100 border-yellow-500/30';
  if (confidence < 0.85) return 'bg-yellow-500/10 border-yellow-500/20';
  return 'bg-gray-800 border-gray-700';
}

export default function STTUploader() {
  const [file, setFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [result, setResult] = useState<TranscriptionResult | null>(null);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);
  const [activeSegmentIdx, setActiveSegmentIdx] = useState<number | null>(null);
  const [useBeamSearch, setUseBeamSearch] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const audioRef = useRef<HTMLAudioElement>(null);

  const SUPPORTED = ['audio/wav', 'audio/mpeg', 'audio/mp3', 'audio/flac', 'audio/ogg'];

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const f = e.dataTransfer.files[0];
    if (f && SUPPORTED.some(t => f.type.includes(t.split('/')[1]) || f.name.endsWith('.wav') || f.name.endsWith('.mp3') || f.name.endsWith('.flac') || f.name.endsWith('.ogg'))) {
      setFile(f);
      setResult(null);
      setError('');
    } else {
      setError('Unsupported file format. Use WAV, MP3, FLAC, or OGG.');
    }
  }, []);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (f) {
      setFile(f);
      setResult(null);
      setError('');
    }
  };

  const handleTranscribe = async () => {
    if (!file) return;
    setIsProcessing(true);
    setError('');
    try {
      const res = await uploadAudioFile(file, 'json', useBeamSearch);
      setResult(res);
    } catch (err: any) {
      setError(err.response?.data?.error || 'Failed to transcribe audio. Is the backend running?');
    } finally {
      setIsProcessing(false);
    }
  };

  /** Click a word segment to jump the audio player to that timestamp */
  const handleSegmentClick = (seg: TranscriptionSegment, idx: number) => {
    setActiveSegmentIdx(idx);
    if (audioRef.current) {
      audioRef.current.currentTime = seg.start;
      audioRef.current.play();
    }
  };

  /** Track audio playback to highlight the active word */
  const handleTimeUpdate = () => {
    if (!audioRef.current || !result?.segments) return;
    const currentTime = audioRef.current.currentTime;
    const idx = result.segments.findIndex(
      (seg) => currentTime >= seg.start && currentTime < seg.end
    );
    if (idx !== -1) {
      setActiveSegmentIdx(idx);
    }
  };

  const handleExport = (format: 'txt' | 'srt' | 'vtt') => {
    if (!result) return;
    let content = '';

    if (format === 'txt') {
      content = result.text;
    } else if (format === 'srt' && result.srt) {
      content = result.srt;
    } else if (format === 'vtt' && result.vtt) {
      content = result.vtt;
    } else {
      content = result.text;
    }

    const blob = new Blob([content], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `transcript.${format}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopy = () => {
    if (result) {
      navigator.clipboard.writeText(result.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const formatSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  const formatTime = (seconds: number) => {
    const m = Math.floor(seconds / 60);
    const s = (seconds % 60).toFixed(1);
    return `${m}:${s.padStart(4, '0')}`;
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">Audio File Transcription</h2>
        <p className="text-gray-400 mt-1">Upload an audio file to get a full transcript</p>
      </div>

      {/* Drop Zone */}
      <div
        onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        className={`glass-card p-12 border-2 border-dashed cursor-pointer transition-all duration-200
          ${isDragging ? 'border-indigo-500 bg-indigo-500/10' : 'border-gray-700 hover:border-gray-600'}`}
      >
        <input
          ref={fileInputRef}
          type="file"
          className="hidden"
          accept=".wav,.mp3,.flac,.ogg"
          onChange={handleFileChange}
        />
        <div className="flex flex-col items-center text-center">
          <Upload className={`w-12 h-12 mb-4 ${isDragging ? 'text-indigo-400' : 'text-gray-500'}`} />
          <p className="text-lg text-gray-300">
            {isDragging ? 'Drop your audio file here' : 'Drag & drop or click to upload'}
          </p>
          <p className="text-sm text-gray-500 mt-2">Supports WAV, MP3, FLAC, OGG (max 50MB)</p>
        </div>
      </div>

      {/* File Info */}
      {file && (
        <div className="glass-card p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <FileAudio className="w-8 h-8 text-indigo-400" />
              <div>
                <p className="text-sm font-medium text-white">{file.name}</p>
                <p className="text-xs text-gray-500">{formatSize(file.size)}</p>
              </div>
            </div>
            <div className="flex items-center gap-3">
              <button onClick={() => { setFile(null); setResult(null); }} className="text-gray-500 hover:text-red-400">
                <X className="w-5 h-5" />
              </button>
            </div>
          </div>

          {/* Audio Player */}
          <audio
            ref={audioRef}
            controls
            className="w-full mt-3"
            src={URL.createObjectURL(file)}
            onTimeUpdate={handleTimeUpdate}
          />

          {/* Options */}
          <div className="mt-3 flex items-center gap-3">
            <label className="relative inline-flex items-center cursor-pointer">
              <input
                type="checkbox"
                checked={useBeamSearch}
                onChange={(e) => setUseBeamSearch(e.target.checked)}
                className="sr-only peer"
              />
              <div className="w-9 h-5 bg-gray-700 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-indigo-600"></div>
            </label>
            <span className="text-sm text-gray-400">Use beam search (slower, more accurate)</span>
          </div>

          {/* Transcribe Button */}
          <button
            onClick={handleTranscribe}
            disabled={isProcessing}
            className="btn-primary w-full mt-4 flex items-center justify-center gap-2"
          >
            {isProcessing ? (
              <>
                <Loader2 className="w-5 h-5 animate-spin" /> Transcribing...
              </>
            ) : (
              'Transcribe Audio'
            )}
          </button>
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="glass-card p-4 border-red-500/30 bg-red-500/10">
          <p className="text-red-400 text-sm">{error}</p>
        </div>
      )}

      {/* Result */}
      {result && (
        <div className="glass-card p-6">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-lg font-semibold text-white">Transcription Result</h3>
              <p className="text-xs text-gray-500">Duration: {result.duration?.toFixed(1)}s</p>
            </div>
            <div className="flex gap-2">
              <button onClick={handleCopy} className="btn-secondary text-sm flex items-center gap-1">
                <Copy className="w-3.5 h-3.5" /> {copied ? 'Copied!' : 'Copy'}
              </button>
              {['txt', 'srt', 'vtt'].map(fmt => (
                <button
                  key={fmt}
                  onClick={() => handleExport(fmt as any)}
                  className="btn-secondary text-sm flex items-center gap-1"
                >
                  <Download className="w-3.5 h-3.5" /> .{fmt.toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          <div className="p-4 bg-gray-800/30 rounded-xl border border-gray-700/50 max-h-[400px] overflow-y-auto">
            <p className="text-gray-200 leading-relaxed whitespace-pre-wrap">{result.text}</p>
          </div>

          {/* Confidence Legend */}
          {result.segments?.some(s => s.confidence !== undefined && s.confidence < 0.85) && (
            <div className="mt-3 flex items-center gap-4 text-xs text-gray-500">
              <span>Confidence:</span>
              <span className="px-2 py-0.5 rounded bg-yellow-500/40 text-yellow-200">Low</span>
              <span className="px-2 py-0.5 rounded bg-yellow-500/20 text-yellow-100">Medium</span>
              <span className="px-2 py-0.5 rounded bg-yellow-500/10 text-gray-300">Fair</span>
              <span className="px-2 py-0.5 rounded bg-gray-800 text-gray-300">High</span>
            </div>
          )}

          {/* Interactive Word Segments - Click to jump, confidence coloring */}
          {result.segments && result.segments.length > 0 && (
            <div className="mt-4">
              <h4 className="text-sm font-medium text-gray-400 mb-2">
                Interactive Timestamps
                <span className="text-xs text-gray-600 ml-2">(click a word to jump to it)</span>
              </h4>
              <div className="flex flex-wrap gap-1">
                {result.segments.map((seg, i) => (
                  <button
                    key={i}
                    onClick={() => handleSegmentClick(seg, i)}
                    className={`px-2 py-1 rounded text-xs border cursor-pointer transition-all duration-150
                      ${confidenceClass(seg.confidence ?? 1.0)}
                      ${activeSegmentIdx === i
                        ? 'ring-2 ring-indigo-500 scale-105'
                        : 'hover:scale-105 hover:ring-1 hover:ring-gray-600'
                      }`}
                    title={`${formatTime(seg.start)} - ${formatTime(seg.end)} | Confidence: ${((seg.confidence ?? 1) * 100).toFixed(0)}%`}
                  >
                    {seg.text}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
