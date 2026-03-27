import { useEffect, useRef, useCallback } from "react";
import { atom, useAtom, useSetAtom } from "jotai";
import type {
  FrameMessage,
  ClientMessage,
  ConnectionStatus,
  GestureLogEntry,
  RobotState,
} from "../types";
import { WS_URL, RECONNECT_DELAY_MS, MAX_GESTURE_LOG } from "../config/websocket";

export const connectionStatusAtom = atom<ConnectionStatus>("disconnected");
export const frameAtom = atom<string>("");
export const detectionsAtom = atom<FrameMessage["detections"]>([]);
export const robotStateAtom = atom<RobotState>({
  joints: [0, 0, 0, 0, 0, 0],
  gripper: 0,
  joint_names: ["base_rotation", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"],
});
export const activeProcessorAtom = atom<string>("gesture");
export const fpsAtom = atom<number>(0);
export const gestureLogAtom = atom<GestureLogEntry[]>([]);

export function useWebSocket() {
  const wsRef = useRef<WebSocket | null>(null);
  const [status, setStatus] = useAtom(connectionStatusAtom);
  const setFrame = useSetAtom(frameAtom);
  const setDetections = useSetAtom(detectionsAtom);
  const setRobotState = useSetAtom(robotStateAtom);
  const setActiveProcessor = useSetAtom(activeProcessorAtom);
  const setFps = useSetAtom(fpsAtom);
  const setGestureLog = useSetAtom(gestureLogAtom);

  useEffect(() => {
    let reconnectTimeout: ReturnType<typeof setTimeout>;

    function connect() {
      setStatus("connecting");
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen = () => setStatus("connected");

      ws.onmessage = (event) => {
        const msg: FrameMessage = JSON.parse(event.data);
        if (msg.type !== "frame") return;

        setFrame(msg.frame);
        setDetections(msg.detections);
        setRobotState(msg.robot_state);
        setActiveProcessor(msg.processor);
        if (msg.fps != null) setFps(msg.fps);

        if (msg.detections.length > 0 && msg.commands.length > 0) {
          const entry: GestureLogEntry = {
            timestamp: new Date(),
            gesture: msg.detections[0].label,
            confidence: msg.detections[0].confidence,
            command: msg.commands[0]?.type,
          };
          setGestureLog((prev) => [entry, ...prev].slice(0, MAX_GESTURE_LOG));
        }
      };

      ws.onclose = () => {
        setStatus("disconnected");
        reconnectTimeout = setTimeout(connect, RECONNECT_DELAY_MS);
      };

      ws.onerror = () => ws.close();
    }

    connect();

    return () => {
      clearTimeout(reconnectTimeout);
      wsRef.current?.close();
    };
  }, [setStatus, setFrame, setDetections, setRobotState, setActiveProcessor, setFps, setGestureLog]);

  const send = useCallback((msg: ClientMessage) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(msg));
    }
  }, []);

  return { status, send };
}
