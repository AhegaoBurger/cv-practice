import { useAtomValue } from "jotai";
import { gestureLogAtom, fpsAtom } from "../../shared/hooks/use-websocket";

export function GestureLog() {
  const log = useAtomValue(gestureLogAtom);
  const fps = useAtomValue(fpsAtom);

  return (
    <div className="col-span-2 rounded-lg border border-zinc-800 bg-zinc-900 p-4 flex flex-col">
      <div className="flex items-center justify-between mb-3">
        <h2 className="text-sm font-medium text-zinc-400">Gesture Log</h2>
        <span className="text-xs font-mono text-zinc-600">FPS: {fps || "—"}</span>
      </div>
      <div className="flex-1 overflow-y-auto space-y-1 font-mono text-xs">
        {log.length === 0 ? (
          <p className="text-zinc-600">No gestures detected yet...</p>
        ) : (
          log.map((entry, i) => (
            <div key={i} className="flex items-center gap-3 text-zinc-400">
              <span className="text-zinc-600">
                {entry.timestamp.toLocaleTimeString()}
              </span>
              <span className="text-emerald-400">{entry.gesture}</span>
              {entry.command && (
                <>
                  <span className="text-zinc-600">→</span>
                  <span className="text-amber-400">{entry.command}</span>
                </>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
