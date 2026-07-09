import { useState, useEffect } from 'react';
import { Routes, Route, useNavigate, useLocation } from 'react-router-dom';
import {
  Mic, FileAudio, MessageSquare, FileText,
  Activity, Wifi, WifiOff, ChevronLeft, ChevronRight,
} from 'lucide-react';
import { checkHealth } from './services/api';
import type { AppMode, HealthStatus } from './types';
import STTRecorder from './components/STTRecorder';
import STTUploader from './components/STTUploader';
import TTSEditor from './components/TTSEditor';
import TTSFileUpload from './components/TTSFileUpload';

const NAV_ITEMS: { mode: AppMode; path: string; icon: typeof Mic; label: string; desc: string }[] = [
  { mode: 'stt-active', path: '/', icon: Mic, label: 'STT Active', desc: 'Real-time mic transcription' },
  { mode: 'stt-passive', path: '/stt-upload', icon: FileAudio, label: 'STT Passive', desc: 'Upload audio files' },
  { mode: 'tts-active', path: '/tts', icon: MessageSquare, label: 'TTS Active', desc: 'Text to speech' },
  { mode: 'tts-file', path: '/tts-file', icon: FileText, label: 'TTS File', desc: 'Document to audio' },
];

export default function App() {
  const [collapsed, setCollapsed] = useState(false);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [connected, setConnected] = useState(false);
  const navigate = useNavigate();
  const location = useLocation();

  useEffect(() => {
    const check = async () => {
      try {
        const h = await checkHealth();
        setHealth(h);
        setConnected(true);
      } catch {
        setConnected(false);
      }
    };
    check();
    const interval = setInterval(check, 30000);
    return () => clearInterval(interval);
  }, []);

  const activeMode = NAV_ITEMS.find(n => n.path === location.pathname)?.mode || 'stt-active';

  return (
    <div className="flex h-screen overflow-hidden">
      {/* Sidebar */}
      <aside className={`${collapsed ? 'w-20' : 'w-72'} flex-shrink-0 bg-gray-900/80 backdrop-blur-xl border-r border-gray-800/50 flex flex-col transition-all duration-300`}>
        {/* Logo */}
        <div className="p-4 border-b border-gray-800/50">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-blue-600 flex items-center justify-center flex-shrink-0">
              <Activity className="w-5 h-5 text-white" />
            </div>
            {!collapsed && (
              <div>
                <h1 className="text-sm font-bold text-white">Speech Analysis</h1>
                <p className="text-xs text-gray-500">STT & TTS System</p>
              </div>
            )}
          </div>
        </div>

        {/* Navigation */}
        <nav className="flex-1 p-3 space-y-1">
          {NAV_ITEMS.map(item => {
            const Icon = item.icon;
            const active = item.mode === activeMode;
            return (
              <button
                key={item.mode}
                onClick={() => navigate(item.path)}
                className={`w-full flex items-center gap-3 px-3 py-3 rounded-xl transition-all duration-200 group
                  ${active
                    ? 'bg-indigo-500/20 text-indigo-400 border border-indigo-500/30'
                    : 'text-gray-400 hover:bg-gray-800/50 hover:text-gray-200 border border-transparent'
                  }`}
              >
                <Icon className={`w-5 h-5 flex-shrink-0 ${active ? 'text-indigo-400' : 'group-hover:text-gray-200'}`} />
                {!collapsed && (
                  <div className="text-left">
                    <div className="text-sm font-medium">{item.label}</div>
                    <div className="text-xs text-gray-500">{item.desc}</div>
                  </div>
                )}
              </button>
            );
          })}
        </nav>

        {/* Status */}
        <div className="p-4 border-t border-gray-800/50">
          <div className="flex items-center gap-2">
            {connected ? (
              <Wifi className="w-4 h-4 text-emerald-400" />
            ) : (
              <WifiOff className="w-4 h-4 text-red-400" />
            )}
            {!collapsed && (
              <span className={`text-xs ${connected ? 'text-emerald-400' : 'text-red-400'}`}>
                {connected ? 'Backend Connected' : 'Backend Offline'}
              </span>
            )}
          </div>
          {!collapsed && health && (
            <div className="mt-2 text-xs text-gray-500">
              <div>PyTorch {health.system.pytorch}</div>
              <div>GPU: {health.gpu.available ? health.gpu.device : 'CPU mode'}</div>
            </div>
          )}
        </div>

        {/* Collapse button */}
        <button
          onClick={() => setCollapsed(!collapsed)}
          className="p-3 border-t border-gray-800/50 text-gray-500 hover:text-gray-300 flex justify-center"
        >
          {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
        </button>
      </aside>

      {/* Main content */}
      <main className="flex-1 overflow-auto bg-gray-950">
        <div className="max-w-6xl mx-auto p-6">
          <Routes>
            <Route path="/" element={<STTRecorder />} />
            <Route path="/stt-upload" element={<STTUploader />} />
            <Route path="/tts" element={<TTSEditor />} />
            <Route path="/tts-file" element={<TTSFileUpload />} />
          </Routes>
        </div>
      </main>
    </div>
  );
}
