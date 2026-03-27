import { useAtomValue } from "jotai";
import { frameAtom, detectionsAtom } from "../../shared/hooks/use-websocket";

export function VideoFeed() {
  const frame = useAtomValue(frameAtom);
  const detections = useAtomValue(detectionsAtom);

  if (!frame) {
    return (
      <div className="flex h-full items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900">
        <p className="text-zinc-600 text-sm">Waiting for camera feed...</p>
      </div>
    );
  }

  return (
    <div className="relative flex h-full items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900 overflow-hidden">
      <img
        src={`data:image/jpeg;base64,${frame}`}
        alt="Camera feed"
        className="max-h-full max-w-full object-contain"
      />
      {detections.length > 0 && (
        <div className="absolute top-3 left-3 flex flex-col gap-1">
          {detections.map((d, i) => (
            <span
              key={i}
              className="rounded bg-zinc-900/80 px-2 py-0.5 text-xs font-mono text-emerald-400"
            >
              {d.label} ({(d.confidence * 100).toFixed(0)}%)
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
