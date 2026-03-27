import { useAtomValue } from "jotai";
import { robotStateAtom } from "../../shared/hooks/use-websocket";

const JOINT_LABELS = ["Base", "Shoulder", "Elbow", "W.Pitch", "W.Roll", "Grip"];

export function RobotStatePanel() {
  const state = useAtomValue(robotStateAtom);

  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900 p-4 flex-1">
      <h2 className="text-sm font-medium text-zinc-400 mb-3">Robot State</h2>
      <div className="flex flex-col gap-2">
        {state.joints.map((val, i) => (
          <div key={i} className="flex items-center gap-2">
            <span className="w-16 text-xs font-mono text-zinc-500">{JOINT_LABELS[i]}</span>
            <div className="flex-1 h-1.5 bg-zinc-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-emerald-500 rounded-full transition-all duration-100"
                style={{
                  width: `${((val + Math.PI) / (2 * Math.PI)) * 100}%`,
                }}
              />
            </div>
            <span className="w-12 text-right text-xs font-mono text-zinc-500">
              {val.toFixed(2)}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
