import React, { useState } from "react";
import { Glasses, Watch, PhoneCall, Music, Volume2, Film, Map, Check, Hand } from "lucide-react";
import { GESTURE_META, GestureName } from "./types";

interface Props {
  gesture: GestureName;
}

type WorldTab = "vr" | "watch";

export const DeviceWorldCard: React.FC<Props> = ({ gesture }) => {
  const [world, setWorld] = useState<WorldTab>("vr");
  const meta = GESTURE_META[gesture];

  return (
    <section className="stage-card">
      <div className="card-head">
        <span className="step-pill">3</span>
        <h3>What It Controls</h3>
        <div className="world-tabs">
          <button className={world === "vr" ? "active" : ""} onClick={() => setWorld("vr")} title="VR Headset">
            <Glasses size={14} /> VR
          </button>
          <button className={world === "watch" ? "active" : ""} onClick={() => setWorld("watch")} title="Smart Watch">
            <Watch size={14} /> Watch
          </button>
        </div>
      </div>

      <div className="device-stage">
        {world === "vr" && (
          <div className={`vr-scene g-${gesture}`}>
            <div className="vr-hud-top">
              <span>VR Spatial View</span>
              <span className="vr-hint">Hands at side · no camera</span>
            </div>

            <div className="vr-space">
              <div className={`vr-card ${gesture === "pinch" ? "clicked" : ""}`}>
                <Film size={18} className="vr-ic" />
                <span>Cinema</span>
                <small>{gesture === "pinch" ? "Selected" : "Pinch"}</small>
              </div>

              <div className={`vr-orb ${gesture === "fist" ? "grabbed" : ""} ${gesture === "open" ? "expanded" : ""}`}>
                <div className="orb-core" />
                <span>{gesture === "fist" ? "Holding" : gesture === "open" ? "Released" : "3D Object"}</span>
              </div>

              <div className={`vr-card ${gesture === "point" ? "aimed" : ""}`}>
                <Map size={18} className="vr-ic" />
                <span>Map</span>
                <small>{gesture === "point" ? "Aiming" : "Point"}</small>
              </div>

              {gesture === "thumb-up" && (
                <div className="vr-emote">
                  <Check size={13} /> Confirmed
                </div>
              )}
            </div>
          </div>
        )}

        {world === "watch" && (
          <div className="watch-scene">
            <div className="watch-bezel">
              <div className="watch-time">10:09</div>
              <div className="watch-widget">
                {gesture === "pinch" && (
                  <div className="w-state active">
                    <PhoneCall size={20} />
                    <strong>Call Answered</strong>
                    <small>Pinch</small>
                  </div>
                )}
                {gesture === "fist" && (
                  <div className="w-state active">
                    <Volume2 size={20} />
                    <strong>Alarm Muted</strong>
                    <small>Fist</small>
                  </div>
                )}
                {gesture === "point" && (
                  <div className="w-state active">
                    <Music size={20} />
                    <strong>Next Track</strong>
                    <small>Point</small>
                  </div>
                )}
                {gesture === "thumb-up" && (
                  <div className="w-state active">
                    <Check size={20} />
                    <strong>Reply Sent</strong>
                    <small>Thumbs Up</small>
                  </div>
                )}
                {gesture === "open" && (
                  <div className="w-state active">
                    <Hand size={20} />
                    <strong>Cleared</strong>
                    <small>Open Hand</small>
                  </div>
                )}
                {gesture === "rest" && (
                  <div className="w-state muted">
                    <Music size={18} />
                    <strong>Standby</strong>
                    <small>Pinch to select</small>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="live-reaction-banner">
        <span className="lrb-code">{meta.short}</span>
        <div>
          <strong>
            {meta.title} → {meta.action}
          </strong>
          <p>Works with hands at your side or in complete darkness.</p>
        </div>
      </div>
    </section>
  );
};
