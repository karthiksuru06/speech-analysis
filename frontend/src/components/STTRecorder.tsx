import { useState, useRef, useCallback, useEffect } from 'react';
import { Mic, MicOff, Pause, Play, Copy, Download, Trash2 } from 'lucide-react';
import { useAudioRecorder } from '../hooks/useAudioRecorder';
import { useWebSocket } from '../hooks/useWebSocket';
import AudioVisualizer from './AudioVisualizer';
import type { WordConfidence } from '../types';

/**
 * Returns a Tailwind background class based on confidence score.
 * Low confidence (<0.6) = yellow highlight, medium (0.6-0.8) = subtle, high = none.
 */
function confidenceClass(confidence: number): string {
  if (confidence < 0.5) return 'bg-yellow-500/40 text-yellow-200';
  if (confidence < 0.7) return 'bg-yellow-500/20 text-yellow-100';
  if (confidence < 0.85) return 'bg-yellow-500/10';
  return '';
}

export default function STTRecorder() {
  const [transcript, setTranscript] = useState<string[]>([]);
  const [currentText, setCurrentText] = useState('');
  const [wordConfidences, setWordConfidences] = useState<WordConfidence[][]>([]);
  const [currentConfidences, setCurrentConfidences] = useState<WordConfidence[]>([]);
  const [copied, setCopied] = useState(false);
  const transcriptRef = useRef<HTMLDivElement>(null);

  const recorder = useAudioRecorder();
  const ws = useWebSocket();

  // Handle WebSocket messages
  useEffect(() => {
    if (ws.lastMessage) {
      if (ws.lastMessage.error) {
        console.error('STT Error:', ws.lastMessage.error);
        return;
      }
      if (ws.lastMessage.is_final) {
        if (ws.lastMessage.text) {
          setTranscript(prev => [...prev, ws.lastMessage!.text]);
          setWordConfidences(prev => [...prev, ws.lastMessage!.word_confidences || []]);
          setCurrentText('');
          setCurrentConfidences([]);
        }
      } else {
        setCurrentText(ws.lastMessage.text || '');
        setCurrentConfidences(ws.lastMessage.word_confidences || []);
      }
    }
  }, [ws.lastMessage]);

  // Auto-scroll transcript
  useEffect(() => {
    if (transcriptRef.current) {
      transcriptRef.current.scrollTop = transcriptRef.current.scrollHeight;
    }
  }, [transcript, currentText]);

  // Helper to convert Float32Array to base64
  const float32ToBase64 = (buffer: Float32Array) => {
    const bytes = new Uint8Array(buffer.buffer);
    let binary = '';
    for (let i = 0; i < bytes.byteLength; i++) {
      binary += String.fromCharCode(bytes[i]);
    }
    return window.btoa(binary);
  };

  const handleStart = useCallback(async () => {
    try {
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const host = window.location.host;
      await ws.connect(`${protocol}//${host}/api/stt/stream`);

      await recorder.startRecording((chunk: Float32Array) => {
        const base64 = float32ToBase64(chunk);
        ws.sendJSON({ audio: base64 });
      });
    } catch (err) {
      console.error('Failed to start:', err);
    }
  }, [recorder, ws]);

  const handleStop = useCallback(async () => {
    ws.sendJSON({ action: 'stop' });
    await recorder.stopRecording();
    ws.disconnect();
  }, [recorder, ws]);

  const handlePauseResume = useCallback(() => {
    if (recorder.isPaused) {
      recorder.resumeRecording();
    } else {
      recorder.pauseRecording();
    }
  }, [recorder]);

  const fullTranscript = [...transcript, currentText].filter(Boolean).join(' ');

  const handleCopy = () => {
    navigator.clipboard.writeText(fullTranscript);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownload = () => {
    const blob = new Blob([fullTranscript], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `transcript_${new Date().toISOString().slice(0, 19)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleClear = () => {
    setTranscript([]);
    setCurrentText('');
    setWordConfidences([]);
    setCurrentConfidences([]);
  };

  const formatDuration = (s: number) => {
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return `${m.toString().padStart(2, '0')}:${sec.toString().padStart(2, '0')}`;
  };

  /** Render words with confidence-based highlighting */
  const renderConfidenceWords = (words: WordConfidence[]) => {
    if (!words.length) return null;
    return words.map((wc, i) => (
      <span
        key={i}
        className={`px-0.5 rounded ${confidenceClass(wc.confidence)}`}
        title={`Confidence: ${(wc.confidence * 100).toFixed(0)}%`}
      >
        {wc.word}{' '}
      </span>
    ));
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold text-white">Real-Time Transcription</h2>
        <p className="text-gray-400 mt-1">Record from your microphone and get live text output</p>
      </div>

      {/* Mic Button & Controls */}
      <div className="glass-card p-8 flex flex-col items-center">
        {/* Main mic button */}
        <button
          onClick={recorder.isRecording ? handleStop : handleStart}
          className={`w-28 h-28 rounded-full flex items-center justify-center transition-all duration-300
            ${recorder.isRecording
              ? 'bg-red-500 hover:bg-red-600 recording-pulse'
              : 'bg-gradient-to-br from-indigo-500 to-blue-600 hover:from-indigo-400 hover:to-blue-500 shadow-lg shadow-indigo-500/30'
            }`}
        >
          {recorder.isRecording ? (
            <MicOff className="w-10 h-10 text-white" />
          ) : (
            <Mic className="w-10 h-10 text-white" />
          )}
        </button>

        <p className="mt-4 text-sm text-gray-400">
          {recorder.isRecording ? 'Click to stop recording' : 'Click to start recording'}
        </p>

        {/* Timer & Level */}
        {recorder.isRecording && (
          <div className="mt-4 flex items-center gap-6">
            <div className="text-center">
              <div className="text-2xl font-mono font-bold text-white">
                {formatDuration(recorder.duration)}
              </div>
              <div className="text-xs text-gray-500">Duration</div>
            </div>
            <div className="text-center">
              <div className="w-24 h-2 bg-gray-800 rounded-full overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-emerald-500 to-emerald-300 rounded-full transition-all duration-100"
                  style={{ width: `${recorder.audioLevel * 100}%` }}
                />
              </div>
              <div className="text-xs text-gray-500 mt-1">Audio Level</div>
            </div>
            <button
              onClick={handlePauseResume}
              className="btn-secondary flex items-center gap-2"
            >
              {recorder.isPaused ? <Play className="w-4 h-4" /> : <Pause className="w-4 h-4" />}
              {recorder.isPaused ? 'Resume' : 'Pause'}
            </button>
          </div>
        )}

        {/* Visualizer */}
        {recorder.isRecording && (
          <div className="mt-6 w-full">
            <AudioVisualizer
              analyser={recorder.getAnalyserNode()}
              isActive={recorder.isRecording && !recorder.isPaused}
              height={100}
            />
          </div>
        )}
      </div>

      {/* Confidence Legend */}
      {(wordConfidences.some(wc => wc.length > 0) || currentConfidences.length > 0) && (
        <div className="flex items-center gap-4 text-xs text-gray-500">
          <span>Confidence:</span>
          <span className="px-2 py-0.5 rounded bg-yellow-500/40 text-yellow-200">Low (&lt;50%)</span>
          <span className="px-2 py-0.5 rounded bg-yellow-500/20 text-yellow-100">Medium (50-70%)</span>
          <span className="px-2 py-0.5 rounded bg-yellow-500/10 text-gray-300">Fair (70-85%)</span>
          <span className="px-2 py-0.5 rounded text-gray-300">High (&gt;85%)</span>
        </div>
      )}

      {/* Transcript Output */}
      <div className="glass-card p-6">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold text-white">Transcript</h3>
          <div className="flex gap-2">
            <button onClick={handleClear} className="btn-secondary flex items-center gap-1 text-sm">
              <Trash2 className="w-3.5 h-3.5" /> Clear
            </button>
            <button onClick={handleCopy} className="btn-secondary flex items-center gap-1 text-sm">
              <Copy className="w-3.5 h-3.5" /> {copied ? 'Copied!' : 'Copy'}
            </button>
            <button onClick={handleDownload} className="btn-secondary flex items-center gap-1 text-sm" disabled={!fullTranscript}>
              <Download className="w-3.5 h-3.5" /> Download
            </button>
          </div>
        </div>

        <div
          ref={transcriptRef}
          className="min-h-[200px] max-h-[400px] overflow-y-auto p-4 bg-gray-800/30 rounded-xl border border-gray-700/50"
        >
          {fullTranscript ? (
            <div className="text-gray-200 leading-relaxed">
              {/* Render finalized segments with confidence highlighting */}
              {transcript.map((seg, idx) => (
                <span key={idx}>
                  {wordConfidences[idx] && wordConfidences[idx].length > 0
                    ? renderConfidenceWords(wordConfidences[idx])
                    : <span>{seg} </span>
                  }
                </span>
              ))}
              {/* Current (in-progress) text with confidence */}
              {currentText && (
                <span className="opacity-75">
                  {currentConfidences.length > 0
                    ? renderConfidenceWords(currentConfidences)
                    : <span className="text-indigo-400">{currentText}</span>
                  }
                </span>
              )}
            </div>
          ) : (
            <p className="text-gray-600 italic">
              Transcript will appear here as you speak...
            </p>
          )}
        </div>

        {fullTranscript && (
          <div className="mt-3 text-xs text-gray-500">
            {fullTranscript.split(/\s+/).filter(Boolean).length} words
          </div>
        )}
      </div>
    </div>
  );
}
