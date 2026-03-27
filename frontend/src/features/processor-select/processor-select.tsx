import { useAtomValue } from "jotai";
import { activeProcessorAtom } from "../../shared/hooks/use-websocket";

const PROCESSORS = [
  { id: "gesture", label: "Gesture", description: "Hand gesture recognition" },
  { id: "detection", label: "Detect", description: "Object detection (YOLO)" },
  { id: "segmentation", label: "Segment", description: "Image segmentation" },
  { id: "pose", label: "Pose", description: "Body pose estimation" },
];

type Props = {
  onSwitch: (processor: string) => void;
};

export function ProcessorSelect({ onSwitch }: Props) {
  const active = useAtomValue(activeProcessorAtom);

  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900 p-4">
      <h2 className="text-sm font-medium text-zinc-400 mb-3">Processor</h2>
      <div className="grid grid-cols-2 gap-2">
        {PROCESSORS.map((p) => (
          <button
            key={p.id}
            onClick={() => onSwitch(p.id)}
            className={`rounded-md px-3 py-2 text-sm font-medium transition-colors ${
              active === p.id
                ? "bg-emerald-600 text-white"
                : "bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-zinc-200"
            }`}
            title={p.description}
          >
            {p.label}
          </button>
        ))}
      </div>
    </div>
  );
}
