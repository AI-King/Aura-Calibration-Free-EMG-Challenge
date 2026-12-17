import React, { useEffect, useRef } from "react";
import { Droplets, Zap, RotateCcw } from "lucide-react";

interface Props {
  waveform: number[][];
  imuSummary: number[];
  playing: boolean;
  intervalMs: number;
  gainMult: number;
  popSigma: number;
  onGainChange: (v: number) => void;
  onPopChange: (v: number) => void;
  onReset: () => void;
}

const RIBBON_CHS = [0, 1, 3, 5];
const RIBBON_ALPHAS = [0.92, 0.62, 0.40, 0.24];
const RING_LEN = 160;

function smoothMusclePulse(raw: number[], outPts = 36): number[] {
  if (!raw.length) return Array(outPts).fill(0);
  const step = raw.length / outPts;
  const out: number[] = [];
  let prev = 0;
  for (let i = 0; i < outPts; i++) {
    const a = Math.floor(i * step);
    const b = Math.max(a + 1, Math.floor((i + 1) * step));
    let sum = 0;
    let sumSq = 0;
    for (let j = a; j < b && j < raw.length; j++) {
      sum += raw[j];
      sumSq += raw[j] * raw[j];
    }
    const n = Math.max(1, b - a);
    const mean = sum / n;
    const rms = Math.sqrt(sumSq / n);
    const val = (mean >= 0 ? 1 : -1) * (0.35 * rms + 0.65 * Math.abs(mean));
    prev = prev * 0.55 + val * 0.45;
    out.push(Math.max(-1.6, Math.min(1.6, prev * 1.45)));
  }
  return out;
}

export const WristbandCard: React.FC<Props> = ({
  waveform,
  imuSummary,
  playing,
  intervalMs,
  gainMult,
  popSigma,
  onGainChange,
  onPopChange,
  onReset,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const haloRefs = useRef<(SVGCircleElement | null)[]>([]);
  const podRefs = useRef<(SVGCircleElement | null)[]>([]);
  const forearmRef = useRef<SVGGElement | null>(null);

  const targetEnergiesRef = useRef<number[]>(Array(8).fill(0.22));
  const smoothEnergiesRef = useRef<number[]>(Array(8).fill(0.22));
  const targetTiltRef = useRef<number>(0);
  const smoothTiltRef = useRef<number>(0);
  const ringRef = useRef<number[][]>(RIBBON_CHS.map(() => Array(RING_LEN).fill(0)));
  const queueRef = useRef<number[][]>(RIBBON_CHS.map(() => []));
  const playingRef = useRef<boolean>(playing);
  const intervalMsRef = useRef<number>(intervalMs);
  const needsDrawRef = useRef<boolean>(true);

  useEffect(() => {
    playingRef.current = playing;
    needsDrawRef.current = true;
  }, [playing]);

  useEffect(() => {
    intervalMsRef.current = intervalMs;
  }, [intervalMs]);

  useEffect(() => {
    for (let ch = 0; ch < 8; ch++) {
      const arr = waveform[ch] || [];
      if (arr.length) {
        const meanAbs = arr.reduce((acc, v) => acc + Math.abs(v), 0) / arr.length;
        targetEnergiesRef.current[ch] = Math.min(1, Math.max(0.14, meanAbs * 1.38));
      } else {
        targetEnergiesRef.current[ch] = 0.18;
      }
    }
    targetTiltRef.current = ((imuSummary[3] || 0) - (imuSummary[4] || 0)) * 20;

    if (waveform.length) {
      RIBBON_CHS.forEach((ch, idx) => {
        const incoming = waveform[ch] || [];
        if (incoming.length) {
          const calm = smoothMusclePulse(incoming, 36);
          if (queueRef.current[idx].length > RING_LEN) {
            queueRef.current[idx] = queueRef.current[idx].slice(-60);
          }
          queueRef.current[idx].push(...calm);
          if (!playingRef.current) {
            ringRef.current[idx] = [...ringRef.current[idx].slice(calm.length), ...calm];
          }
        }
      });
      needsDrawRef.current = true;
    }
  }, [waveform, imuSummary]);

  useEffect(() => {
    let rafId = 0;
    let lastTime = performance.now();
    let accum = 0;

    const tick = (now: number) => {
      const dt = Math.min(50, Math.max(4, now - lastTime));
      lastTime = now;

      const alpha = 1 - Math.pow(0.012, dt / 1000);
      for (let ch = 0; ch < 8; ch++) {
        const cur = smoothEnergiesRef.current[ch];
        const nxt = cur + (targetEnergiesRef.current[ch] - cur) * alpha;
        smoothEnergiesRef.current[ch] = nxt;
        const r = 8 + nxt * 6.5;
        const halo = haloRefs.current[ch];
        const pod = podRefs.current[ch];
        if (halo) {
          halo.setAttribute("r", (r + 5).toFixed(2));
          halo.setAttribute("opacity", (0.10 + nxt * 0.20).toFixed(3));
        }
        if (pod) {
          pod.setAttribute("r", r.toFixed(2));
          pod.setAttribute("opacity", (0.48 + nxt * 0.52).toFixed(3));
        }
      }

      smoothTiltRef.current += (targetTiltRef.current - smoothTiltRef.current) * alpha;
      if (forearmRef.current) {
        forearmRef.current.setAttribute("transform", `rotate(${smoothTiltRef.current.toFixed(2)} 120 105)`);
      }

      const stepMs = Math.max(18, intervalMsRef.current / 36);
      if (playingRef.current) {
        accum += dt;
        while (accum >= stepMs) {
          accum -= stepMs;
          for (let idx = 0; idx < RIBBON_CHS.length; idx++) {
            const q = queueRef.current[idx];
            if (q.length > 0) {
              const sample = q.shift() as number;
              const ring = ringRef.current[idx];
              ring.push(sample);
              if (ring.length > RING_LEN) ring.shift();
              needsDrawRef.current = true;
            }
          }
        }
      }

      const cv = canvasRef.current;
      if (cv && (needsDrawRef.current || playingRef.current)) {
        needsDrawRef.current = false;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const cssW = cv.clientWidth || 340;
        const cssH = cv.clientHeight || 74;
        const targetW = Math.round(cssW * dpr);
        const targetH = Math.round(cssH * dpr);
        if (cv.width !== targetW || cv.height !== targetH) {
          cv.width = targetW;
          cv.height = targetH;
        }
        const ctx = cv.getContext("2d");
        if (ctx) {
          // Read current theme monochrome stroke color dynamically
          const waveColor = getComputedStyle(document.documentElement).getPropertyValue("--wave-stroke").trim() || "#e4e4e7";
          ctx.save();
          ctx.scale(dpr, dpr);
          ctx.clearRect(0, 0, cssW, cssH);

          const padRight = 8;
          const plotW = cssW - padRight;
          const dx = plotW / (RING_LEN - 1);
          const subShift = playingRef.current ? (accum / stepMs) * dx : 0;

          RIBBON_CHS.forEach((_, idx) => {
            const sig = ringRef.current[idx];
            if (!sig.length) return;
            const yBase = cssH * (0.21 + idx * 0.19);
            const lineAlpha = RIBBON_ALPHAS[idx];

            ctx.save();
            ctx.strokeStyle = waveColor;
            ctx.lineWidth = idx === 0 ? 1.9 : 1.4;
            ctx.lineCap = "round";
            ctx.lineJoin = "round";
            ctx.globalAlpha = lineAlpha;

            ctx.beginPath();
            let prevX = -subShift;
            let prevY = yBase - sig[0] * 13;
            ctx.moveTo(prevX, prevY);
            for (let i = 1; i < sig.length - 1; i++) {
              const x = i * dx - subShift;
              const y = yBase - sig[i] * 13;
              const mx = (prevX + x) * 0.5;
              const my = (prevY + y) * 0.5;
              ctx.quadraticCurveTo(prevX, prevY, mx, my);
              prevX = x;
              prevY = y;
            }
            const lastX = plotW;
            const lastY = yBase - sig[sig.length - 1] * 13;
            ctx.lineTo(lastX, lastY);
            ctx.stroke();

            // Subtle crisp playhead dot on primary trace
            if (idx === 0) {
              ctx.fillStyle = waveColor;
              ctx.globalAlpha = 1;
              ctx.beginPath();
              ctx.arc(lastX, lastY, 2.8, 0, Math.PI * 2);
              ctx.fill();
            }
            ctx.restore();
          });

          ctx.restore();
        }
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  return (
    <section className="stage-card">
      <div className="card-head">
        <span className="step-pill">1</span>
        <h3>Forearm Armband</h3>
        <span className="subtle-badge">8 Sensors</span>
      </div>

      <div className="band-visual-wrap">
        <svg viewBox="0 0 240 210" className="band-svg" aria-label="8-sensor forearm EMG armband">
          <circle cx="120" cy="105" r="64" fill="none" stroke="var(--border-strong)" strokeWidth="15" opacity="0.45" />
          <circle cx="120" cy="105" r="64" fill="none" stroke="var(--accent)" strokeWidth="1.2" strokeDasharray="4 6" opacity="0.35" />
          <g ref={forearmRef} transform="rotate(0 120 105)">
            <ellipse cx="120" cy="105" rx="40" ry="32" fill="var(--surface-2)" stroke="var(--border-strong)" strokeWidth="1.5" />
            <text x="120" y="109" textAnchor="middle" className="wrist-caption">
              FOREARM
            </text>
          </g>

          {Array.from({ length: 8 }, (_, i) => {
            const angle = (i / 8) * Math.PI * 2 - Math.PI / 2;
            const cx = 120 + Math.cos(angle) * 64;
            const cy = 105 + Math.sin(angle) * 64;
            const isBumped = i === 0 && popSigma > 0;
            const col = isBumped ? "var(--alert)" : "var(--accent)";
            return (
              <g key={i}>
                <circle ref={(el) => { haloRefs.current[i] = el; }} cx={cx} cy={cy} r={14} fill={col} opacity={0.14} />
                <circle ref={(el) => { podRefs.current[i] = el; }} cx={cx} cy={cy} r={10} fill={col} stroke="var(--surface)" strokeWidth="2" />
                <text x={cx} y={cy + 3.5} textAnchor="middle" className="pod-num">
                  {i + 1}
                </text>
              </g>
            );
          })}
        </svg>

        <div className="wave-ribbon-box">
          <div className="wave-label-row">
            <span>Muscle Pulse Envelope</span>
          </div>
          <canvas ref={canvasRef} className="ribbon-canvas" />
        </div>
      </div>

      <div className="real-life-sliders">
        <div className="mini-slider">
          <div className="ms-top">
            <span className="ms-label">
              <Droplets size={14} /> Body Sweat
            </span>
            <span className="ms-val">{gainMult === 1 ? "Normal" : `${gainMult.toFixed(1)}×`}</span>
          </div>
          <input
            type="range"
            min={0.5}
            max={10}
            step={0.5}
            value={gainMult}
            onChange={(e) => onGainChange(Number(e.target.value))}
          />
        </div>

        <div className="mini-slider">
          <div className="ms-top">
            <span className="ms-label">
              <Zap size={14} /> Bump Armband
            </span>
            <span className="ms-val">{popSigma === 0 ? "None" : `Level ${popSigma}`}</span>
          </div>
          <input
            type="range"
            min={0}
            max={25}
            step={1}
            value={popSigma}
            onChange={(e) => onPopChange(Number(e.target.value))}
          />
        </div>

        {(gainMult !== 1 || popSigma !== 0) && (
          <button className="reset-chip" onClick={onReset}>
            <RotateCcw size={13} /> Reset Perturbations
          </button>
        )}
      </div>
    </section>
  );
};
