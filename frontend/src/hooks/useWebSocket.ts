import { useState, useRef, useCallback, useEffect } from 'react';
import type { StreamMessage } from '../types';

type WSStatus = 'disconnected' | 'connecting' | 'connected' | 'error';

export function useWebSocket() {
  const [status, setStatus] = useState<WSStatus>('disconnected');
  const [lastMessage, setLastMessage] = useState<StreamMessage | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const connect = useCallback((url: string): Promise<WebSocket> => {
    return new Promise((resolve, reject) => {
      setStatus('connecting');
      const ws = new WebSocket(url);

      ws.onopen = () => {
        setStatus('connected');
        wsRef.current = ws;
        resolve(ws);
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data) as StreamMessage;
          setLastMessage(data);
        } catch {
          console.error('Failed to parse WS message');
        }
      };

      ws.onerror = () => {
        setStatus('error');
        reject(new Error('WebSocket connection failed'));
      };

      ws.onclose = () => {
        setStatus('disconnected');
        wsRef.current = null;
      };
    });
  }, []);

  const send = useCallback((data: string | ArrayBuffer) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(data);
    }
  }, []);

  const sendJSON = useCallback((data: object) => {
    send(JSON.stringify(data));
  }, [send]);

  const disconnect = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setStatus('disconnected');
  }, []);

  useEffect(() => {
    return () => { wsRef.current?.close(); };
  }, []);

  return { status, lastMessage, connect, send, sendJSON, disconnect };
}
