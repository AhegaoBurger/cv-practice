export type Detection = {
  label: string;
  confidence: number;
  bbox?: [number, number, number, number];
  landmarks?: [number, number, number][];
};

export type RobotState = {
  joints: number[];
  gripper: number;
  joint_names: string[];
};

export type FrameMessage = {
  type: "frame";
  frame: string;
  detections: Detection[];
  commands: { type: string; joint_index?: number; value?: number }[];
  robot_state: RobotState;
  processor: string;
  fps?: number;
  metadata: Record<string, unknown>;
};

export type ClientMessage =
  | { type: "switch_processor"; processor: string }
  | { type: "robot_command"; command: string }
  | { type: "update_config"; config: Record<string, unknown> };

export type GestureLogEntry = {
  timestamp: Date;
  gesture: string;
  confidence: number;
  command?: string;
};

export type ConnectionStatus = "connecting" | "connected" | "disconnected";
