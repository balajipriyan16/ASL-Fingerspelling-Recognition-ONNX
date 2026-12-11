"""Reusable Streamlit camera preview components (zero-rerun MJPEG + HTML HUD + fallback)."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from app.camera.frame_buffer import RecognitionSnapshot


def render_mjpeg_stream(stream_url: str, height: int = 440) -> None:
    """Render a native 25-30 FPS loopback MJPEG stream without triggering Streamlit DOM reruns."""
    safe_url = stream_url.replace('"', "")
    html = f"""
    <div style="position:relative;width:100%;height:{int(height) - 8}px;background:#101319;
                border-radius:10px;overflow:hidden;display:flex;align-items:center;
                justify-content:center;border:1px solid #262b36;">
      <span style="position:absolute;color:#9aa6b8;font-family:sans-serif;font-size:14px;z-index:0;">
        Connecting to live webcam stream...
      </span>
      <img id="asl-mjpeg" src="{safe_url}" alt="Live ASL Camera Stream"
           style="position:relative;z-index:1;max-width:100%;max-height:100%;width:100%;height:100%;
                  object-fit:contain;display:block;" />
    </div>
    <script>
      (function() {{
        const img = document.getElementById("asl-mjpeg");
        if (!img) return;
        let retries = 0;
        img.onerror = function() {{
          if (retries < 25) {{
            retries += 1;
            setTimeout(function() {{
              img.src = "{safe_url}?retry=" + Date.now();
            }}, 350);
          }}
        }};
      }})();
    </script>
    """
    components.html(html, height=int(height), scrolling=False)


def render_live_dashboard(stream_url: str, model_version: str = "1.0.0", height: int = 640) -> None:
    """Zero-rerun live dashboard: 30 FPS MJPEG video + 10 Hz JSON HUD & instant action controls."""
    safe_stream = stream_url.replace('"', "")
    base_url = safe_stream.rsplit("/", 1)[0]
    html = f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:#e6edf3;
                background:#0e1117;border-radius:12px;padding:12px;border:1px solid #262c3a;box-sizing:border-box;">
      <div style="display:grid;grid-template-columns:1.35fr 1fr;gap:14px;align-items:stretch;">
        <!-- Live Video -->
        <div style="position:relative;background:#101319;border-radius:10px;border:1px solid #262c3a;
                    overflow:hidden;min-height:380px;display:flex;align-items:center;justify-content:center;">
          <span id="cam-wait" style="position:absolute;color:#9aa6b8;font-size:14px;z-index:0;">
            Opening webcam and MediaPipe Hand Landmarker...
          </span>
          <img id="asl-mjpeg" src="{safe_stream}" alt="Live ASL Camera Stream"
               style="position:relative;z-index:1;width:100%;height:390px;object-fit:contain;display:block;" />
        </div>

        <!-- Telemetry & Recognition State -->
        <div style="display:flex;flex-direction:column;gap:10px;background:#161b24;border-radius:10px;
                    padding:14px;border:1px solid #262c3a;">
          <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;">
            <div style="background:#0e1117;padding:8px 10px;border-radius:8px;border:1px solid #232938;">
              <div style="font-size:11px;color:#8b949e;">Candidate</div>
              <div id="m-cand" style="font-size:24px;font-weight:700;color:#2ecc71;">—</div>
            </div>
            <div style="background:#0e1117;padding:8px 10px;border-radius:8px;border:1px solid #232938;">
              <div style="font-size:11px;color:#8b949e;">Confidence</div>
              <div id="m-conf" style="font-size:20px;font-weight:700;color:#f0f6fc;">—</div>
            </div>
            <div style="background:#0e1117;padding:8px 10px;border-radius:8px;border:1px solid #232938;">
              <div style="font-size:11px;color:#8b949e;">Hands</div>
              <div id="m-hands" style="font-size:20px;font-weight:700;color:#f0f6fc;">0</div>
            </div>
            <div style="background:#0e1117;padding:8px 10px;border-radius:8px;border:1px solid #232938;">
              <div style="font-size:11px;color:#8b949e;">FPS</div>
              <div id="m-fps" style="font-size:20px;font-weight:700;color:#58a6ff;">0.0</div>
            </div>
          </div>

          <div>
            <div style="display:flex;justify-content:space-between;font-size:12px;color:#c9d1d9;margin-bottom:4px;">
              <span id="m-state">State: STARTING</span>
              <span id="m-dwell-pct">0%</span>
            </div>
            <div style="width:100%;height:10px;background:#262c3a;border-radius:999px;overflow:hidden;">
              <div id="m-bar" style="width:0%;height:100%;background:#2ecc71;transition:width 60ms linear;"></div>
            </div>
          </div>

          <div id="m-meta" style="font-size:12px;color:#8b949e;">
            Signing Hand: — | Tracking: — | Camera: STARTING | Model: v{model_version}
          </div>

          <div id="m-status" style="padding:10px 12px;border-radius:8px;background:#1c2536;border-left:4px solid #58a6ff;
                                    font-size:13px;color:#dbe7ff;min-height:20px;">
            Starting camera worker...
          </div>

          <div id="m-timing" style="font-size:11px;color:#8b949e;margin-top:auto;">
            Timing (ms): landmark=0.0 | feature=0.00 | ONNX=0.00 | e2e=0.0
          </div>
        </div>
      </div>

      <!-- Recognized Text + Instant Action Controls -->
      <div style="margin-top:12px;background:#161b24;border-radius:10px;padding:12px 14px;border:1px solid #262c3a;">
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
          <span style="font-size:15px;font-weight:700;">Recognized Text</span>
          <div style="display:flex;flex-wrap:wrap;gap:6px;">
            <button onclick="sendAct('space')" style="background:#262c3a;color:#fff;border:1px solid #3b4459;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:12px;">Space</button>
            <button onclick="sendAct('backspace')" style="background:#262c3a;color:#fff;border:1px solid #3b4459;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:12px;">Backspace</button>
            <button onclick="sendAct('finish_word')" style="background:#262c3a;color:#fff;border:1px solid #3b4459;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:12px;">Finish Word</button>
            <button onclick="sendAct('undo')" style="background:#262c3a;color:#fff;border:1px solid #3b4459;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:12px;">Undo</button>
            <button onclick="sendAct('clear')" style="background:#262c3a;color:#fff;border:1px solid #3b4459;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:12px;">Clear</button>
            <button onclick="sendAct('speak')" style="background:#1f6feb;color:#fff;border:1px solid #388bfd;border-radius:6px;padding:6px 14px;cursor:pointer;font-size:12px;font-weight:600;">&#128266; Speak</button>
          </div>
        </div>

        <pre id="t-display" style="margin:0;padding:10px 12px;background:#0e1117;border:1px solid #232938;
                                   border-radius:8px;font-size:17px;color:#ffffff;white-space:pre-wrap;min-height:26px;">(Waiting for fingerspelled letters...)</pre>

        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-top:8px;">
          <span id="t-raw" style="font-size:12px;color:#8b949e;">Raw Letters: —</span>
          <span id="t-nlp" style="font-size:12px;color:#c9d1d9;">NLP Alignment: Waiting for word...</span>
        </div>
        <div id="t-sugs" style="display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;"></div>
      </div>
    </div>

    <script>
      (function() {{
        const base = "{base_url}";
        const img = document.getElementById("asl-mjpeg");
        let retries = 0;
        if (img) {{
          img.onerror = function() {{
            if (retries < 40) {{
              retries += 1;
              setTimeout(function() {{
                img.src = "{safe_stream}?r=" + Date.now();
              }}, 350);
            }}
          }};
        }}

        function renderState(s) {{
          if (!s) return;
          document.getElementById("m-cand").textContent = s.candidate_label || "—";
          document.getElementById("m-conf").textContent = s.worker_status === "RUNNING" ? Math.round((s.confidence || 0) * 100) + "%" : "—";
          document.getElementById("m-hands").textContent = s.worker_status === "RUNNING" ? String(s.num_hands_detected || 0) : "0";
          document.getElementById("m-fps").textContent = s.worker_status === "RUNNING" ? Number(s.fps || 0).toFixed(1) : "0.0";

          const pct = Math.max(0, Math.min(100, Math.round((s.dwell_progress || 0) * 100)));
          document.getElementById("m-state").textContent = "State: " + (s.commitment_state || "PAUSED");
          document.getElementById("m-dwell-pct").textContent = pct + "%";
          document.getElementById("m-bar").style.width = pct + "%";

          document.getElementById("m-meta").textContent =
            "Signing Hand: " + (s.signing_hand || "—") +
            " | Tracking: " + (s.tracking_status || "—") +
            " | Camera: " + (s.worker_status || "—") +
            " | Model: v{model_version}";

          const stEl = document.getElementById("m-status");
          if (s.worker_status === "ERROR") {{
            stEl.textContent = s.worker_error || "Camera error occurred.";
            stEl.style.borderLeftColor = "#f85149";
          }} else if (s.tracking_status === "NO_HAND" && s.worker_status === "RUNNING") {{
            stEl.textContent = "No hand detected. Show your configured signing hand to the camera.";
            stEl.style.borderLeftColor = "#d29922";
          }} else {{
            stEl.textContent = s.status_message || "Running...";
            stEl.style.borderLeftColor = s.candidate_label ? "#2ecc71" : "#58a6ff";
          }}

          document.getElementById("m-timing").textContent =
            "Timing (ms): landmark=" + Number(s.landmark_ms || 0).toFixed(1) +
            " | feature=" + Number(s.feature_ms || 0).toFixed(2) +
            " | ONNX=" + Number(s.inference_ms || 0).toFixed(2) +
            " | e2e=" + Number(s.e2e_ms || 0).toFixed(1) +
            (s.is_speaking ? " | Speaking..." : "");

          document.getElementById("t-display").textContent = s.display_text || "(Waiting for fingerspelled letters...)";
          document.getElementById("t-raw").textContent = "Raw Letters: " + (s.raw_text || "—") + " | Mode: " + (s.nlp_mode || "auto_align");

          const nlpEl = document.getElementById("t-nlp");
          const sugsEl = document.getElementById("t-sugs");
          if (s.nlp_status === "aligned") {{
            nlpEl.textContent = "NLP Aligned: " + s.nlp_word;
            nlpEl.style.color = "#56d364";
          }} else if (s.nlp_status === "suggestion") {{
            nlpEl.textContent = "Possible ASL typo in " + s.nlp_word;
            nlpEl.style.color = "#e3b341";
          }} else if (s.nlp_status === "unknown") {{
            nlpEl.textContent = "Custom / Name kept: " + s.nlp_word;
            nlpEl.style.color = "#79c0ff";
          }} else {{
            nlpEl.textContent = "NLP Alignment: Waiting for word...";
            nlpEl.style.color = "#8b949e";
          }}

          sugsEl.innerHTML = "";
          if (s.nlp_status === "suggestion" && Array.isArray(s.nlp_suggestions) && s.nlp_suggestions.length) {{
            s.nlp_suggestions.forEach(function(w) {{
              const b = document.createElement("button");
              b.textContent = "Use: " + w;
              b.style.cssText = "background:#238636;color:#fff;border:none;border-radius:6px;padding:4px 10px;cursor:pointer;font-size:12px;";
              b.onclick = function() {{ sendAct("use_suggestion", {{word: w}}); }};
              sugsEl.appendChild(b);
            }});
            const kb = document.createElement("button");
            kb.textContent = "Keep '" + s.nlp_word + "'";
            kb.style.cssText = "background:#30363d;color:#fff;border:1px solid #484f58;border-radius:6px;padding:4px 10px;cursor:pointer;font-size:12px;";
            kb.onclick = function() {{ sendAct("keep_name", {{word: s.nlp_word}}); }};
            sugsEl.appendChild(kb);
          }}
        }}

        window.sendAct = function(act, extra) {{
          const body = Object.assign({{action: act}}, extra || {{}});
          fetch(base + "/action", {{
            method: "POST",
            headers: {{"Content-Type": "application/json"}},
            body: JSON.stringify(body),
          }})
          .then(function(r) {{ return r.json(); }})
          .then(renderState)
          .catch(function() {{}});
        }};

        let busy = false;
        function pollState() {{
          if (busy) return;
          busy = true;
          fetch(base + "/state.json", {{cache: "no-store"}})
            .then(function(r) {{ return r.json(); }})
            .then(renderState)
            .catch(function() {{}})
            .finally(function() {{ busy = false; }});
        }}
        pollState();
        setInterval(pollState, 110);
      }})();
    </script>
    """
    components.html(html, height=int(height), scrolling=False)


def render_camera_view(
    snap: RecognitionSnapshot,
    model_error: str | None = None,
    stream_url: str | None = None,
) -> None:
    """Render live camera stream (MJPEG when available) or clear inactive/error state."""
    if model_error:
        st.error(f"Model configuration error: {model_error}")
        return

    if snap.worker_status == "ERROR":
        st.error(snap.worker_error or "Camera error occurred.")
        return

    if snap.worker_status == "RECONNECTING":
        st.warning(snap.worker_error or "Reconnecting to webcam...")
        return

    if stream_url and snap.worker_status in {"STARTING", "RUNNING"}:
        render_mjpeg_stream(stream_url)
        return

    if snap.worker_status == "STARTING":
        st.info("Starting webcam and MediaPipe Hand Landmarker...")
        return

    if snap.worker_status == "STOPPED" or (snap.preview_jpeg is None and snap.frame_rgb is None):
        st.info("Camera is inactive. Click **Start Camera** to begin live fingerspelling.")
        return

    if snap.preview_jpeg is not None:
        st.image(snap.preview_jpeg, width="stretch")
    else:
        st.image(snap.frame_rgb, channels="RGB", width="stretch")
