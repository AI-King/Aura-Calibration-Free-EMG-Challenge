import React, { useEffect, useRef, useState } from "react";
import { Play, Pause, SkipBack, SkipForward, SlidersHorizontal } from "lucide-react";
import { PERSONA_MAP, RuntimeMode, StreamFrame, ThemeId, UserProfile } from "./types";
import { WristbandCard } from "./WristbandCard";
import { HandHeroCard } from "./HandHeroCard";
import { EngineerDrawer } from "./EngineerDrawer";

const THEMES: { id: ThemeId; label: string }[] = [
  { id: "obsidian", label: "Obsidian" },
  { id: "porcelain", label: "Porcelain" },
  { id: "slate", label: "Slate" },
  { id: "sandstone", label: "Sandstone" },
];

const VALID_THEMES = new Set<ThemeId>(["obsidian", "porcelain", "slate", "sandstone"]);

export const App: React.FC = () => {
  const [theme, setTheme] = useState<ThemeId>(() => {
    const saved = localStorage.getItem("aura_theme") as ThemeId | null;
    return saved && VALID_THEMES.has(saved) ? saved : "obsidian";
  });
  const [users, setUsers] = useState<UserProfile[]>([]);
  const [availableModes, setAvailableModes] = useState<string[]>(["edge_fast"]);
  const [userId, setUserId] = useState<string>("test_1");
  const [mode, setMode] = useState<RuntimeMode>("edge_fast");
  const [playing, setPlaying] = useState<boolean>(true);
  const [intervalMs, setIntervalMs] = useState<number>(1400);
  const [gainMult, setGainMult] = useState<number>(1.0);
  const [popSigma, setPopSigma] = useState<number>(0);
  const [showPro, setShowPro] = useState<boolean>(false);
  const [connected, setConnected] = useState<boolean>(false);
  const [frame, setFrame] = useState<StreamFrame | null>(null);

  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("aura_theme", theme);
  }, [theme]);

  const sendCtrl = (patch: Record<string, unknown>) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(patch));
    }
  };

  useEffect(() => {
    fetch("/api/users")
      .then((r) => r.json())
      .then((d) => {
        setUsers(d.users || []);
        setAvailableModes(d.available_modes || ["edge_fast"]);
      });

    let alive = true;
    const connect = () => {
      if (!alive) return;
      const proto = location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${location.host}/ws/stream`);
      wsRef.current = ws;
      ws.onopen = () => {
        setConnected(true);
        ws.send(
          JSON.stringify({
            user_id: userId,
            mode,
            playing,
            interval_ms: intervalMs,
            gain_mult: gainMult,
            pop_sigma: popSigma,
          })
        );
      };
      ws.onmessage = (ev) => setFrame(JSON.parse(ev.data));
      ws.onclose = () => {
        setConnected(false);
        if (alive) setTimeout(connect, 1500);
      };
    };
    connect();
    return () => {
      alive = false;
      wsRef.current?.close();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSelectUser = (uid: string) => {
    setUserId(uid);
    sendCtrl({ user_id: uid });
  };

  const togglePlay = () => {
    const next = !playing;
    setPlaying(next);
    sendCtrl({ playing: next });
  };

  const stepAction = (delta: number) => {
    if (!frame) return;
    const total = frame.n_user_actions || 60;
    const nextIdx = (frame.action_index + delta + total) % total;
    setPlaying(false);
    sendCtrl({ playing: false, step_action: nextIdx });
  };

  const activeGesture = frame?.predicted_gesture || "rest";
  const confirmedGesture = frame?.debouncer?.confirmed_gesture || "rest";
  const debStreak = frame?.debouncer?.streak ?? 0;
  const debK = frame?.debouncer?.k_required ?? 3;

  return (
    <div className="app-shell">
      <header className="nav-header">
        <div className="brand-block">
          <div className={`live-orb ${connected ? "on" : ""}`} />
          <div>
            <h1>Aura Forearm Armband</h1>
            <p>Prerecorded test-user replay · Calibration-free forearm gesture control for VR / AR</p>
          </div>
        </div>

        <div className="nav-right">
          <div className="theme-switcher" role="group" aria-label="Theme selector">
            {THEMES.map((t) => (
              <button
                key={t.id}
                className={`theme-btn ${theme === t.id ? "active" : ""}`}
                onClick={() => setTheme(t.id)}
              >
                {t.label}
              </button>
            ))}
          </div>

          <button className={`pro-toggle ${showPro ? "active" : ""}`} onClick={() => setShowPro(!showPro)}>
            <SlidersHorizontal size={14} /> {showPro ? "Hide Pro" : "Pro View"}
          </button>
        </div>
      </header>

      <section className="wearer-strip">
        <div className="ws-head">
          <div className="ws-title">
            <strong>Switch Wearer</strong>
            <span className="zero-cal-pill">Zero Calibration</span>
          </div>

          <div className="player-controls">
            <button className="icon-btn" onClick={() => stepAction(-1)} title="Previous gesture">
              <SkipBack size={15} />
            </button>
            <button className="play-btn" onClick={togglePlay}>
              {playing ? <Pause size={14} /> : <Play size={14} />}
              {playing ? "Replay" : "Paused"}
            </button>
            <button className="icon-btn" onClick={() => stepAction(1)} title="Next gesture">
              <SkipForward size={15} />
            </button>
            <div className="pace-group" role="group" aria-label="Stream speed">
              {[
                { label: "0.5×", ms: 2400 },
                { label: "1×", ms: 1400 },
                { label: "2×", ms: 700 },
              ].map((sp) => (
                <button
                  key={sp.ms}
                  className={intervalMs === sp.ms ? "active" : ""}
                  onClick={() => {
                    setIntervalMs(sp.ms);
                    sendCtrl({ interval_ms: sp.ms });
                  }}
                >
                  {sp.label}
                </button>
              ))}
            </div>
            <span className="step-counter">
              {frame ? `${frame.action_index + 1} / ${frame.n_user_actions}` : "--"}
            </span>
          </div>
        </div>

        <div className="persona-row">
          {(users.length ? users : Object.keys(PERSONA_MAP).map((id) => ({ user_id: id, n_actions: 60 } as UserProfile))).map(
            (u) => {
              const p = PERSONA_MAP[u.user_id] || { name: u.user_id, tag: "Wearer" };
              const isActive = u.user_id === userId;
              return (
                <button
                  key={u.user_id}
                  className={`persona-pill ${isActive ? "active" : ""}`}
                  onClick={() => handleSelectUser(u.user_id)}
                >
                  <div className="avatar-circle">{p.name[0]}</div>
                  <div className="persona-text">
                    <strong>{p.name}</strong>
                    <span className="persona-tag">{p.tag}</span>
                  </div>
                </button>
              );
            }
          )}
        </div>
      </section>

      <main className="three-stage-grid">
        <WristbandCard
          waveform={frame?.emg_waveform || []}
          imuSummary={frame?.imu_summary || []}
          playing={playing}
          intervalMs={intervalMs}
          gainMult={gainMult}
          popSigma={popSigma}
          onGainChange={(v) => {
            setGainMult(v);
            sendCtrl({ gain_mult: v });
          }}
          onPopChange={(v) => {
            setPopSigma(v);
            sendCtrl({ pop_sigma: v });
          }}
          onReset={() => {
            setGainMult(1.0);
            setPopSigma(0);
            sendCtrl({ gain_mult: 1.0, pop_sigma: 0 });
          }}
        />

        <HandHeroCard
          gesture={activeGesture}
          confirmedGesture={confirmedGesture}
          debouncerStreak={debStreak}
          debouncerK={debK}
          confidence={frame?.confidence || 0}
          probabilities={
            frame?.probabilities || { rest: 1, fist: 0, open: 0, point: 0, pinch: 0, "thumb-up": 0 }
          }
        />
      </main>

      {showPro && (
        <EngineerDrawer
          frame={frame}
          mode={mode}
          availableModes={availableModes}
          onModeChange={(m) => {
            setMode(m);
            sendCtrl({ mode: m });
          }}
        />
      )}
    </div>
  );
};
