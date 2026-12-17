export type ThemeId = "obsidian" | "porcelain" | "slate" | "sandstone";
export type RuntimeMode = "edge_fast" | "champion_full";
export type WaveformView = "cmr_mad" | "car" | "raw_det";
export type GestureName = "rest" | "fist" | "open" | "point" | "pinch" | "thumb-up";

export interface UserProfile {
  user_id: string;
  label: string;
  badge: string;
  note: string;
  n_actions: number;
  pop_mad_med?: number;
  pop_mad_p90?: number;
  kurt_med?: number;
}

export interface StreamFrame {
  user_id: string;
  action_index: number;
  action_id: string;
  n_user_actions: number;
  predicted_gesture: GestureName;
  confidence: number;
  probabilities: Record<GestureName, number>;
  exp7_probabilities: Record<GestureName, number>;
  exp8b_probabilities: Record<GestureName, number>;
  champion_ref_gesture?: GestureName | null;
  matches_champion_ref?: boolean | null;
  pop_mad_peak: number;
  ui_telemetry: {
    band_low: number;
    band_mid: number;
    band_high: number;
    spatial_entropy: number;
    acc_rms: number;
    gyro_rms: number;
  };
  latency: {
    dsp_ms: number;
    features_ms: number;
    inference_ms: number;
    total_per_update_ms: number;
    rss_memory_mb: number;
    mode: RuntimeMode;
  };
  debouncer?: {
    raw_gesture: GestureName;
    gated_gesture: GestureName;
    confirmed_gesture: GestureName;
    streak: number;
    k_required: number;
    tau: number;
  };
  emg_waveform: number[][];
  emg_car_ch2: number[];
  emg_cmr_ch2: number[];
  spd_matrix: number[][];
  imu_summary: number[];
}

export const PERSONA_MAP: Record<string, { name: string; tag: string; bumpy?: boolean }> = {
  test_1: { name: "Alex", tag: "Smooth Fit" },
  test_2: { name: "Maya", tag: "Bumpy Armband", bumpy: true },
  test_3: { name: "Liam", tag: "Long Session" },
  test_4: { name: "Noah", tag: "Everyday Fit" },
  test_5: { name: "Zoe", tag: "Loose Fit", bumpy: true },
};

export const GESTURE_META: Record<GestureName, { title: string; action: string; short: string }> = {
  rest: { title: "Relaxed", action: "Safe Idle", short: "IDLE" },
  pinch: { title: "Pinch", action: "Tap / Select", short: "SEL" },
  fist: { title: "Fist", action: "Grab / Hold", short: "HOLD" },
  open: { title: "Open Hand", action: "Release / Back", short: "REL" },
  point: { title: "Point", action: "Aim / Next", short: "AIM" },
  "thumb-up": { title: "Thumbs Up", action: "Approve / Confirm", short: "OK" },
};
