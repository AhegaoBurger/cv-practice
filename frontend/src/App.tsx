import { useWebSocket } from "./shared/hooks/use-websocket";
import { connectionStatusAtom } from "./shared/hooks/use-websocket";
import { useAtomValue } from "jotai";
import { VideoFeed } from "./features/video-feed/video-feed";
import { ProcessorSelect } from "./features/processor-select/processor-select";
import { RobotStatePanel } from "./features/robot-state/robot-state";
import { GestureLog } from "./features/gesture-log/gesture-log";

export default function App() {
  const { send } = useWebSocket();
  const status = useAtomValue(connectionStatusAtom);

  const statusColor = {
    connected: "text-emerald-400",
    connecting: "text-amber-400",
    disconnected: "text-red-400",
  }[status];

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <header className="flex items-center justify-between border-b border-zinc-800 px-6 py-3">
        <h1 className="text-lg font-semibold tracking-tight">CV Practice System</h1>
        <span className={`text-sm font-mono ${statusColor}`}>
          {status === "connected" ? "● Connected" : status === "connecting" ? "◌ Connecting..." : "○ Disconnected"}
        </span>
      </header>
      <main className="grid grid-cols-[1fr_320px] grid-rows-[1fr_200px] gap-4 p-4 h-[calc(100vh-57px)]">
        <VideoFeed />
        <div className="flex flex-col gap-4">
          <ProcessorSelect
            onSwitch={(p) => send({ type: "switch_processor", processor: p })}
          />
          <RobotStatePanel />
        </div>
        <GestureLog />
      </main>
    </div>
  );
}
