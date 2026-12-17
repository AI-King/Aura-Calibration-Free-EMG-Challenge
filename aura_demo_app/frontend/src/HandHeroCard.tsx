import React from "react";
import { GESTURE_META, GestureName } from "./types";

interface Props {
  gesture: GestureName;
  confirmedGesture: GestureName;
  debouncerStreak: number;
  debouncerK: number;
  confidence: number;
  probabilities: Record<GestureName, number>;
}

const ALL_GESTURES: GestureName[] = ["pinch", "fist", "open", "point", "thumb-up", "rest"];

const renderHandPose = (gesture: GestureName) => {
  const stroke = "var(--accent)";
  const fillBase = "var(--hand-fill)";
  const lit = "var(--accent)";

  switch (gesture) {
    case "pinch":
      return (
        <g key="pinch" className="hand-pose-enter" strokeLinecap="round" strokeLinejoin="round">
          <path d="M116 112 L126 62 Q132 54 138 62 L130 114 Z" fill={fillBase} stroke={stroke} strokeWidth="2.0" opacity="0.78" />
          <path d="M128 116 L142 74 Q148 67 153 75 L140 119 Z" fill={fillBase} stroke={stroke} strokeWidth="2.0" opacity="0.68" />
          <path d="M138 122 L154 90 Q160 85 163 92 L149 128 Z" fill={fillBase} stroke={stroke} strokeWidth="2.0" opacity="0.58" />
          <path
            d="M84 128 Q82 110 100 108 L142 114 Q154 118 150 144 Q146 168 128 172 L128 188 L88 188 L88 168 Q78 154 84 128 Z"
            fill={fillBase}
            stroke={stroke}
            strokeWidth="2.2"
          />
          <path
            d="M104 110 Q108 72 88 72 Q70 72 68 88 Q78 90 88 86 Q96 86 94 112 Z"
            fill={lit}
            fillOpacity="0.88"
            stroke={stroke}
            strokeWidth="2.2"
          />
          <path
            d="M86 148 Q58 134 56 108 Q55 92 68 92 Q74 96 72 108 Q74 124 92 132 Z"
            fill={lit}
            fillOpacity="0.88"
            stroke={stroke}
            strokeWidth="2.2"
          />
          <circle cx="67" cy="90" r="10" fill={lit} opacity="0.18" />
          <circle cx="67" cy="90" r="4" fill={lit} />
        </g>
      );

    case "fist":
      return (
        <g key="fist" className="hand-pose-enter" strokeLinecap="round" strokeLinejoin="round">
          <rect x="86" y="156" width="48" height="28" rx="9" fill="var(--surface-2)" stroke="var(--border-strong)" strokeWidth="1.6" />
          <rect x="66" y="96" width="88" height="68" rx="26" fill={lit} fillOpacity="0.14" stroke={stroke} strokeWidth="2.2" />
          <rect x="68" y="76" width="21" height="40" rx="10" fill={lit} fillOpacity="0.85" stroke={stroke} strokeWidth="2.1" />
          <rect x="89" y="72" width="21" height="44" rx="10" fill={lit} fillOpacity="0.85" stroke={stroke} strokeWidth="2.1" />
          <rect x="110" y="74" width="21" height="42" rx="10" fill={lit} fillOpacity="0.85" stroke={stroke} strokeWidth="2.1" />
          <rect x="131" y="80" width="20" height="36" rx="10" fill={lit} fillOpacity="0.85" stroke={stroke} strokeWidth="2.1" />
          <path d="M73 102 L146 102" stroke={fillBase} strokeWidth="1.8" opacity="0.55" />
          <path
            d="M64 128 Q58 110 76 110 L114 112 Q126 114 124 125 Q122 134 110 134 L76 134 Z"
            fill={fillBase}
            stroke={stroke}
            strokeWidth="2.2"
          />
        </g>
      );

    case "point":
      return (
        <g key="point" className="hand-pose-enter" strokeLinecap="round" strokeLinejoin="round">
          <rect x="88" y="160" width="44" height="26" rx="9" fill="var(--surface-2)" stroke="var(--border-strong)" strokeWidth="1.6" />
          <rect x="70" y="102" width="80" height="64" rx="24" fill={fillBase} stroke={stroke} strokeWidth="2.2" />
          <circle cx="84" cy="44" r="10" fill={lit} opacity="0.18" />
          <rect x="74" y="42" width="20" height="70" rx="10" fill={lit} fillOpacity="0.9" stroke={stroke} strokeWidth="2.2" />
          <path d="M79 58 L89 58" stroke={fillBase} strokeWidth="1.5" opacity="0.55" />
          <rect x="96" y="100" width="19" height="34" rx="9" fill={fillBase} stroke={stroke} strokeWidth="2.0" />
          <rect x="115" y="103" width="18" height="32" rx="9" fill={fillBase} stroke={stroke} strokeWidth="2.0" />
          <rect x="133" y="108" width="17" height="28" rx="8.5" fill={fillBase} stroke={stroke} strokeWidth="2.0" />
          <path
            d="M68 130 Q62 114 78 114 L110 116 Q120 118 118 128 Q116 136 105 136 L78 136 Z"
            fill={fillBase}
            stroke={stroke}
            strokeWidth="2.2"
          />
        </g>
      );

    case "thumb-up":
      return (
        <g key="thumb-up" className="hand-pose-enter" strokeLinecap="round" strokeLinejoin="round">
          <rect x="46" y="114" width="22" height="50" rx="8" fill="var(--surface-2)" stroke="var(--border-strong)" strokeWidth="1.6" />
          <rect x="64" y="102" width="66" height="68" rx="22" fill={fillBase} stroke={stroke} strokeWidth="2.2" />
          <circle cx="98" cy="48" r="10" fill={lit} opacity="0.18" />
          <path
            d="M84 106 L86 58 Q88 42 100 42 Q112 42 112 58 L110 106 Z"
            fill={lit}
            fillOpacity="0.9"
            stroke={stroke}
            strokeWidth="2.2"
          />
          <path d="M93 58 L103 58" stroke={fillBase} strokeWidth="1.5" opacity="0.55" />
          <rect x="112" y="96" width="44" height="17" rx="8.5" fill={fillBase} stroke={stroke} strokeWidth="2.0" />
          <rect x="114" y="113" width="46" height="17" rx="8.5" fill={fillBase} stroke={stroke} strokeWidth="2.0" />
          <rect x="112" y="130" width="44" height="17" rx="8.5" fill={fillBase} stroke={stroke} strokeWidth="2.0" />
          <rect x="108" y="147" width="40" height="16" rx="8" fill={fillBase} stroke={stroke} strokeWidth="2.0" />
        </g>
      );

    case "open":
      return (
        <g key="open" className="hand-pose-enter" strokeLinecap="round" strokeLinejoin="round">
          <rect x="88" y="160" width="44" height="24" rx="9" fill="var(--surface-2)" stroke="var(--border-strong)" strokeWidth="1.6" />
          <path
            d="M78 148 L48 118 Q41 110 49 102 Q57 96 65 104 L88 128 Z"
            fill={lit}
            fillOpacity="0.86"
            stroke={stroke}
            strokeWidth="2.1"
          />
          <g transform="rotate(-12 82 110)">
            <rect x="74" y="48" width="16" height="68" rx="8" fill={lit} fillOpacity="0.86" stroke={stroke} strokeWidth="2.0" />
          </g>
          <g transform="rotate(-2 103 108)">
            <rect x="95" y="40" width="16" height="74" rx="8" fill={lit} fillOpacity="0.86" stroke={stroke} strokeWidth="2.0" />
          </g>
          <g transform="rotate(8 124 110)">
            <rect x="116" y="48" width="16" height="68" rx="8" fill={lit} fillOpacity="0.86" stroke={stroke} strokeWidth="2.0" />
          </g>
          <g transform="rotate(19 142 118)">
            <rect x="135" y="64" width="14" height="58" rx="7" fill={lit} fillOpacity="0.86" stroke={stroke} strokeWidth="2.0" />
          </g>
          <path
            d="M72 114 Q110 104 148 116 L144 152 Q140 166 110 166 Q80 166 76 150 Z"
            fill={lit}
            fillOpacity="0.18"
            stroke={stroke}
            strokeWidth="2.2"
          />
          <path d="M88 134 Q110 124 134 138" fill="none" stroke={stroke} strokeWidth="1.5" opacity="0.5" />
        </g>
      );

    case "rest":
    default:
      return (
        <g key="rest" className="hand-pose-enter" strokeLinecap="round" strokeLinejoin="round">
          <rect x="88" y="160" width="44" height="24" rx="9" fill="var(--surface-2)" stroke="var(--border-strong)" strokeWidth="1.5" />
          <path d="M74 146 L54 124 Q48 116 56 110 Q63 105 70 113 L84 129 Z" fill={fillBase} stroke="var(--muted)" strokeWidth="1.9" />
          <rect x="75" y="62" width="16" height="56" rx="8" fill={fillBase} stroke="var(--muted)" strokeWidth="1.9" />
          <rect x="95" y="56" width="16" height="62" rx="8" fill={fillBase} stroke="var(--muted)" strokeWidth="1.9" />
          <rect x="115" y="62" width="16" height="56" rx="8" fill={fillBase} stroke="var(--muted)" strokeWidth="1.9" />
          <rect x="135" y="74" width="14" height="46" rx="7" fill={fillBase} stroke="var(--muted)" strokeWidth="1.9" />
          <path
            d="M74 114 Q110 108 146 116 L142 152 Q138 165 110 165 Q82 165 78 150 Z"
            fill={fillBase}
            stroke="var(--muted)"
            strokeWidth="2.0"
          />
        </g>
      );
  }
};

export const HandHeroCard: React.FC<Props> = ({
  gesture,
  confirmedGesture,
  debouncerStreak,
  debouncerK,
  confidence,
  probabilities,
}) => {
  const meta = GESTURE_META[gesture] || GESTURE_META.rest;
  const confMeta = GESTURE_META[confirmedGesture] || GESTURE_META.rest;
  const pct = Math.round(confidence * 100);
  const ringCircumference = 2 * Math.PI * 92;
  const ringOffset = ringCircumference * (1 - Math.min(1, Math.max(0.08, confidence)));

  return (
    <section className="stage-card hero-center">
      <div className="card-head">
        <span className="step-pill">2</span>
        <h3>Detected Gesture</h3>
        <span className="subtle-badge">{pct}% Confidence</span>
      </div>

      <div className="hand-showcase">
        <svg viewBox="0 0 220 220" className="hero-hand-svg" aria-label={meta.title}>
          <circle cx="110" cy="110" r="92" fill="none" stroke="var(--border)" strokeWidth="4.5" opacity="0.55" />
          <circle
            cx="110"
            cy="110"
            r="92"
            fill="none"
            stroke={gesture === "rest" ? "var(--muted)" : "var(--accent)"}
            strokeWidth="4.5"
            strokeLinecap="round"
            strokeDasharray={ringCircumference}
            strokeDashoffset={ringOffset}
            transform="rotate(-90 110 110)"
            style={{ transition: "stroke-dashoffset 0.25s ease" }}
          />
          {renderHandPose(gesture)}
        </svg>

        <div className="hero-title-block">
          <div className="hero-emoji-badge">
            <span className="hero-code">{meta.short}</span>
            <strong>{meta.title}</strong>
          </div>
          <div className="hero-sub">
            Raw prediction: <strong>{meta.action}</strong> &nbsp;·&nbsp; Confirmed (K={debouncerK}, {debouncerStreak}/{debouncerK}):{" "}
            <strong>{confMeta.title}</strong>
          </div>
        </div>
      </div>

      <div className="gesture-dock">
        {ALL_GESTURES.map((g) => {
          const gm = GESTURE_META[g];
          const p = Math.round((probabilities[g] || 0) * 100);
          const active = g === gesture;
          return (
            <div key={g} className={`dock-tile ${active ? "active" : ""}`}>
              <div className="dt-top">
                <span className="dt-code">{gm.short}</span>
                <span className="dt-pct">{p}%</span>
              </div>
              <div className="dt-name">{gm.title}</div>
              <div className="dt-bar">
                <div style={{ width: `${p}%` }} />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
};
