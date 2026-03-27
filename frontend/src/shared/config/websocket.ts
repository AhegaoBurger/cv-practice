export const WS_URL =
  import.meta.env.VITE_WS_URL ?? `ws://${window.location.host}/ws`;

export const RECONNECT_DELAY_MS = 2000;
export const MAX_GESTURE_LOG = 100;
