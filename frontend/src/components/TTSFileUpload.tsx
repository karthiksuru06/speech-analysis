import { useState, useRef, useEffect } from 'react';
import { Upload, FileText, X, Download, Loader2, Eye, User } from 'lucide-react';
import { synthesizeFile, getSpeakers } from '../services/api';

export default function TTSFileUpload() {
  const [file, setFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [zipBlob, setZipBlob] = useState<Blob | null>(null);
  const [preview, setPreview] = useState('');
  const [showPreview, setShowPreview] = useState(false);
  const [error, setError] = useState('');
  const [speakerId, setSpeakerId] = useState(0);
  const [speakers, setSpeakers] = useState<Record<number, string>>({});
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Load speakers on mount
  useEffect(() => {
    getSpeakers()
      .then(setSpeakers)
      .catch(() => setSpeakers({ 0: 'Default' }));
  }, []);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const f = e.dataTransfer.files[0];
    if (f) selectFile(f);
  };

  const selectFile = async (f: File) => {
    const ext = f.name.split('.').pop()?.toLowerCase();
    if (!['txt', 'pdf', 'docx'].includes(ext || '')) {
      setError('Unsupported format. Use TXT, PDF, or DOCX files.');
      return;
    }
    setFile(f);
    setZipBlob(null);
    setError('');

    if (ext === 'txt') {
      const text = await f.text();
      setPreview(text);
    } else {
      setPreview(`[${ext?.toUpperCase()} file - preview not available. Content will be extracted on the server.]`);
    }
  };

  const handleSynthesize = async () => {
    if (!file) return;
    setIsProcessing(true);
    setError('');

    try {
      const blob = await synthesizeFile(file, speakerId);
      setZipBlob(blob);
    } catch (err: any) {
      setError(err.response?.data?.error || 'Failed to synthesize. Is the backend running?');
    } finally {
      setIsProcessing(false);
    }
  };

  const handleDownload = () => {
    if (!zipBlob || !file) return;
    const url = URL.createObjectURL(zipBlob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${file.name.split('.')[0]}_audio.zip`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const formatSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">Document to Audio</h2>
        <p className="text-gray-400 mt-1">Upload a text document and convert it to spoken audio</p>
      </div>

      {/* Drop Zone */}
      <div
        onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        className={`glass-card p-12 border-2 border-dashed cursor-pointer transition-all
          ${isDragging ? 'border-indigo-500 bg-indigo-500/10' : 'border-gray-700 hover:border-gray-600'}`}
      >
        <input
          ref={fileInputRef}
          type="file"
          className="hidden"
          accept=".txt,.pdf,.docx"
          onChange={(e) => e.target.files?.[0] && selectFile(e.target.files[0])}
        />
        <div className="flex flex-col items-center text-center">
          <Upload className={`w-12 h-12 mb-4 ${isDragging ? 'text-indigo-400' : 'text-gray-500'}`} />
          <p className="text-lg text-gray-300">
            {isDragging ? 'Drop your document here' : 'Drag & drop or click to upload'}
          </p>
          <p className="text-sm text-gray-500 mt-2">Supports TXT, PDF, DOCX (max 50MB)</p>
        </div>
      </div>

      {/* Speaker Selection */}
      {file && Object.keys(speakers).length > 1 && (
        <div className="glass-card p-4">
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
      )}

      {/* File Info */}
      {file && (
        <div className="glass-card p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <FileText className="w-8 h-8 text-indigo-400" />
              <div>
                <p className="text-sm font-medium text-white">{file.name}</p>
                <p className="text-xs text-gray-500">{formatSize(file.size)}</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={() => setShowPreview(!showPreview)}
                className="btn-secondary text-sm flex items-center gap-1"
              >
                <Eye className="w-3.5 h-3.5" /> Preview
              </button>
              <button onClick={() => { setFile(null); setZipBlob(null); setPreview(''); }} className="text-gray-500 hover:text-red-400">
                <X className="w-5 h-5" />
              </button>
            </div>
          </div>

          {/* Preview */}
          {showPreview && preview && (
            <div className="mt-4 p-4 bg-gray-800/30 rounded-xl border border-gray-700/50 max-h-[300px] overflow-y-auto">
              <pre className="text-sm text-gray-300 whitespace-pre-wrap font-sans">{preview}</pre>
            </div>
          )}

          {/* Synthesize Button */}
          <button
            onClick={handleSynthesize}
            disabled={isProcessing}
            className="btn-primary w-full mt-4 flex items-center justify-center gap-2"
          >
            {isProcessing ? (
              <>
                <Loader2 className="w-5 h-5 animate-spin" /> Converting to Audio...
              </>
            ) : (
              'Convert to Audio'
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

      {/* Download Result */}
      {zipBlob && (
        <div className="glass-card p-6">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-lg font-semibold text-white">Audio Generated</h3>
              <p className="text-sm text-gray-400 mt-1">
                ZIP archive with WAV files for each section ({formatSize(zipBlob.size)})
              </p>
            </div>
            <button onClick={handleDownload} className="btn-primary flex items-center gap-2">
              <Download className="w-5 h-5" /> Download ZIP
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
