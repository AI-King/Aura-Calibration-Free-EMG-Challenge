import React, { useEffect, useRef, useState } from "react";
import { Cpu, Gauge, MemoryStick, Sparkles } from "lucide-react";
import { RuntimeMode, StreamFrame } from "./types";

interface Props {
  frame: StreamFrame | null;
  mode: RuntimeMode;
  availableModes: string[];
  onModeChange: (m: RuntimeMode) => void;
}

export const EngineerDrawer: React.FC<Props> = ({ frame, mode, availableModes, onModeChange }) => {
  const cmpRef = useRef<HTMLCanvasElement | null>(null);
  const spdRef = useRef<HTMLCanvasElement | null>(null);
  const [benchText, setBenchText] = useState<string>("Click 'Speed Test' to measure live CPU ms & Champion parity.");

  useEffect(() => {
    if (!frame) return;
    // Draw Basic Filter (CAR) vs Smart Shield (CMR+MAD) comparison
    const cv = cmpRef.current;
    if (cv) {
      const ctx = cv.getContext("2d");
      if (ctx) {
        const W = cv.width, H = cv.height;
        ctx.clearRect(0, 0, W, H);
        ctx.strokeStyle = "rgba(148,163,184,0.25)";
        ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();

        const plot = (arr: number[], color: string) => {
          if (!arr?.length) return;
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          for (let i = 0; i < arr.length; i++) {
            const x = 6 + (i / (arr.length - 1)) * (W - 12);
            const y = H / 2 - (arr[i] / 4.5) * (H * 0.42);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
          ctx.stroke();
        };
        plot(frame.emg_car_ch2, "#fb7185");
        plot(frame.emg_cmr_ch2, "#34d399");
      }
    }

    // Draw 8x8 SPD(8) Matrix
    const sv = spdRef.current;
    if (sv && frame.spd_matrix?.length === 8) {
      const ctx = sv.getContext("2d");
      if (ctx) {
        const S = sv.width;
        ctx.clearRect(0, 0, S, S);
        const cell = S / 8;
        for (let r = 0; r < 8; r++) {
          for (let c = 0; c < 8; c++) {
            const v = frame.spd_matrix[r][c];
            const t = Math.max(-1, Math.min(1, v / 1.6));
            ctx.fillStyle =
              t >= 0
                ? `rgba(56, 189, 248, ${0.2 + t * 0.75})`
                : `rgba(251, 113, 133, ${0.2 + Math.abs(t) * 0.7})`;
            ctx.fillRect(c * cell + 1, r * cell + 1, cell - 2, cell - 2);
          }
        }
      }
    }
  }, [frame]);

  const runBench = async () => {
    const uid = frame?.user_id || "test_2";
    setBenchText("Running 12-window live CPU benchmark...");
    const res = await fetch(`/api/benchmark?user_id=${uid}&n_windows=12&mode=${mode}`);
    const b = await res.json();
    setBenchText(
      `${b.mean_total_ms} ms avg (P95 ${b.p95_total_ms} ms) · RAM ${b.rss_memory_mb} MB · ${b.champion_parity_pct}% gesture-label agreement (${b.user_id} windows 0–${b.n_windows - 1})`
    );
  };

  return (
    <section className="eng-drawer">
      <div className="eng-top">
        <div className="eng-metrics">
          <span className="em-chip">
            <Gauge size={14} /> Speed: <strong>{frame ? `${frame.latency.total_per_update_ms.toFixed(1)} ms` : "--"}</strong>
          </span>
          <span className="em-chip">
            <MemoryStick size={14} /> Memory: <strong>{frame ? `${frame.latency.rss_memory_mb.toFixed(0)} MB` : "--"}</strong>
          </span>
          <span className="em-chip">
            <Cpu size={14} /> Window: <strong>{frame?.action_id || "--"}</strong>
          </span>
        </div>

        <div className="eng-actions">
          <div className="mode-switch">
            <button className={mode === "edge_fast" ? "active" : ""} onClick={() => onModeChange("edge_fast")}>
              Edge Fast
            </button>
            <button
              className={mode === "champion_full" ? "active" : ""}
              disabled={!availableModes.includes("champion_full")}
              onClick={() => onModeChange("champion_full")}
            >
              Champion 0.768
            </button>
          </div>
          <button className="bench-btn" onClick={runBench}>
            <Sparkles size={14} /> Speed Test
          </button>
        </div>
      </div>

      <div className="eng-grid">
        <div className="eng-card">
          <div className="ec-head">
            <strong>CAR vs. Robust Preprocessing (Sensor 2)</strong>
            <span>
              <i className="leg red" /> CAR (50Hz) &nbsp; <i className="leg green" /> Robust (50+100Hz + CMR + ±3.5 MAD)
            </span>
          </div>
          <canvas ref={cmpRef} width={440} height={92} className="eng-canvas" />
        </div>

        <div className="eng-card spd-box">
          <div className="spd-col">
            <canvas ref={spdRef} width={96} height={96} className="spd-mini" />
            <div className="spd-scale">
              <span>-1.6</span>
              <div className="spd-grad" />
              <span>+1.6</span>
            </div>
          </div>
          <div>
            <strong>8×8 Full-Band Regularized Covariance</strong>
            <p>{benchText}</p>
          </div>
        </div>
      </div>
    </section>
  );
};
