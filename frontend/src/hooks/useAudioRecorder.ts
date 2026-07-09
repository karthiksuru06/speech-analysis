import { useState, useRef, useCallback } from 'react';

interface AudioRecorderState {
  isRecording: boolean;
  isPaused: boolean;
  duration: number;
  audioLevel: number;
}

export function useAudioRecorder() {
  const [state, setState] = useState<AudioRecorderState>({
    isRecording: false,
    isPaused: false,
    duration: 0,
    audioLevel: 0,
  });

  const streamRef = useRef<MediaStream | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const timerRef = useRef<number | null>(null);
  const onDataRef = useRef<((chunk: Float32Array) => void) | null>(null);
  const animFrameRef = useRef<number | null>(null);

  const updateAudioLevel = useCallback(() => {
    if (!analyserRef.current) return;
    const data = new Uint8Array(analyserRef.current.frequencyBinCount);
    analyserRef.current.getByteFrequencyData(data);
    const avg = data.reduce((sum, val) => sum + val, 0) / data.length;
    setState(s => ({ ...s, audioLevel: avg / 255 }));
    animFrameRef.current = requestAnimationFrame(updateAudioLevel);
  }, []);

  // Robust downsampling function
  const downsampleBuffer = (buffer: Float32Array, inputRate: number, outputRate: number) => {
    if (outputRate === inputRate) return buffer;

    const ratio = inputRate / outputRate;
    const newLength = Math.ceil(buffer.length / ratio);
    const result = new Float32Array(newLength);

    for (let i = 0; i < newLength; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.floor((i + 1) * ratio);
      let sum = 0;
      let count = 0;

      // Simple averaging (boxcar filter) to prevent aliasing
      for (let j = start; j < end && j < buffer.length; j++) {
        sum += buffer[j];
        count++;
      }

      result[i] = count > 0 ? sum / count : buffer[start];
    }
    return result;
  };

  const startRecording = useCallback(async (onData?: (chunk: Float32Array) => void) => {
    try {
      // Request default stream (browser chooses best sample rate)
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });
      streamRef.current = stream;

      // Create context at system rate
      const ctx = new AudioContext();
      audioContextRef.current = ctx;

      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      analyserRef.current = analyser;

      // Buffer size 4096 covers ~85ms at 48kHz, ~256ms at 16kHz
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      processorRef.current = processor;
      onDataRef.current = onData || null;

      processor.onaudioprocess = (e) => {
        if (!state.isPaused) {
          const inputData = e.inputBuffer.getChannelData(0);
          // Always downsample to 16000Hz for the backend
          const downsampled = downsampleBuffer(inputData, ctx.sampleRate, 16000);
          onDataRef.current?.(downsampled);
        }
      };

      source.connect(processor);
      processor.connect(ctx.destination);

      const startTime = Date.now();
      timerRef.current = window.setInterval(() => {
        setState(s => ({ ...s, duration: (Date.now() - startTime) / 1000 }));
      }, 100);

      updateAudioLevel();
      setState({ isRecording: true, isPaused: false, duration: 0, audioLevel: 0 });
    } catch (err) {
      console.error('Failed to start recording:', err);
      throw err;
    }
  }, [state.isPaused, updateAudioLevel]);

  const stopRecording = useCallback((): Promise<void> => {
    return new Promise((resolve) => {
      if (processorRef.current && audioContextRef.current) {
        processorRef.current.disconnect();
        processorRef.current.onaudioprocess = null;
      }

      streamRef.current?.getTracks().forEach(t => t.stop());
      audioContextRef.current?.close();

      if (timerRef.current) clearInterval(timerRef.current);
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);

      setState(s => ({ ...s, isRecording: false, isPaused: false }));
      resolve();
    });
  }, []);

  const pauseRecording = useCallback(() => {
    setState(s => ({ ...s, isPaused: true }));
    if (audioContextRef.current?.state === 'running') {
      audioContextRef.current.suspend();
    }
  }, []);

  const resumeRecording = useCallback(() => {
    setState(s => ({ ...s, isPaused: false }));
    if (audioContextRef.current?.state === 'suspended') {
      audioContextRef.current.resume();
    }
  }, []);

  const getAnalyserNode = useCallback(() => analyserRef.current, []);

  return {
    ...state,
    startRecording,
    stopRecording,
    pauseRecording,
    resumeRecording,
    getAnalyserNode,
  };
}
