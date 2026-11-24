/*
AgentTrainerEnv for web games: the same data bar and API as the Roblox module, drawn on a
fixed canvas along the bottom of the page. Plain JavaScript, no dependencies.

    <script src="agenttrainer-env.js"></script>
    <script>
      const Env = AgentTrainerEnv.create();          // or AgentTrainerEnv.create({ autoStart: true }) to test by hand
      Env.defineInputs([{ name: "player.dx", min: -400, max: 400 }]);
      Env.onReset((episode) => { resetGame(); return 30; });   // time limit (s) or null; may be async
      // each frame:  Env.setInput("player.dx", dx);  Env.addReward(points);  Env.endEpisode("failure");
    </script>

AgentTrainer presses F8 to start each episode. Never start episodes another way while training.
Protocol: see the agenttrainer-rl skill, references/protocol.md.
*/
(function (root) {
  "use strict";
  const VERSION = 1, HEADER = 46, CHUNK = 24, NONE16 = 0xffff;
  const STATE = { waiting: 0, playing: 1, ended: 2 };
  const REASON = { none: 0, success: 1, failure: 2, timeout: 3 };

  function crc16(bytes, length) {
    let crc = 0xffff;
    for (let i = 0; i < length; i++) {
      crc ^= bytes[i] << 8;
      for (let k = 0; k < 8; k++) crc = crc & 0x8000 ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
    }
    return crc;
  }

  function tenths(s) {
    return s == null ? NONE16 : Math.max(0, Math.min(65534, Math.round(s * 10)));
  }

  // Lua's math.round: half away from zero (JS Math.round rounds -0.5 up).
  function roundAway(x) {
    return x < 0 ? -Math.round(-x) : Math.round(x);
  }

  function schemaBytes(inputs) {
    const enc = new TextEncoder();
    const parts = [];
    let size = 6;
    for (const i of inputs) {
      const name = enc.encode(i.name).slice(0, 255);
      parts.push(name);
      size += 1 + name.length + 8;
    }
    const b = new Uint8Array(size), v = new DataView(b.buffer);
    b.set([0x41, 0x54, 0x53, 0x31], 0); // "ATS1"
    v.setUint16(4, inputs.length, true);
    let p = 6;
    inputs.forEach((i, k) => {
      b[p] = parts[k].length; b.set(parts[k], p + 1); p += 1 + parts[k].length;
      v.setFloat32(p, i.min, true); v.setFloat32(p + 4, i.max, true); p += 8;
    });
    return b;
  }

  /** Frame bytes. state/reason as strings; values in the inputs' own units. */
  function encodeFrame(f, inputs, values, schema) {
    const n = inputs.length, total = HEADER + 2 * n + 2;
    const b = new Uint8Array(total), v = new DataView(b.buffer);
    const chunkCount = Math.max(1, Math.ceil(schema.length / CHUNK));
    const idx = f.counter % chunkCount;
    b[0] = 0xa0 | VERSION;
    b[1] = (STATE[f.state] << 6) | (REASON[f.reason] << 4);
    v.setUint16(2, f.counter & 0xffff, true);
    v.setUint16(4, f.episode & 0xffff, true);
    v.setUint16(6, tenths(f.timeLeft), true);
    v.setUint16(8, tenths(f.timeLimit), true);
    v.setFloat32(10, f.reward, true);
    v.setUint16(14, n, true);
    v.setUint16(16, crc16(schema, schema.length), true);
    v.setUint16(18, idx, true);
    v.setUint16(20, chunkCount, true);
    b.set(schema.subarray(idx * CHUNK, Math.min(schema.length, (idx + 1) * CHUNK)), 22);
    inputs.forEach((spec, k) => {
      let x = values[k];
      if (typeof x !== "number" || !isFinite(x)) x = (spec.min + spec.max) / 2;
      const s = Math.max(-1, Math.min(1, ((x - spec.min) / (spec.max - spec.min)) * 2 - 1));
      v.setInt16(HEADER + 2 * k, roundAway(s * 32767), true);
    });
    v.setUint16(total - 2, crc16(b, total - 2), true);
    return b;
  }

  function create(options) {
    const config = Object.assign({ cell: 8, goKey: "F8", autoStart: false, endHold: 0.35, showStatus: true }, options || {});
    let inputs = [], index = new Map(), values = [], schema = schemaBytes([]);
    let state = "waiting", reason = "none", episode = 0, reward = 0, limit = null;
    let started = 0, endedAt = 0, counter = 0, resetFn = null, canvas = null, statusEl = null;
    let resetting = false; // an async onReset is running: further go presses are ignored
    const now = () => performance.now() / 1000;

    const Env = {
      defineInputs(list) {
        inputs = list.map((s) => {
          const lo = s.min ?? -1; let hi = s.max ?? 1;
          if (hi <= lo) hi = lo + 1;
          return { name: String(s.name), min: lo, max: hi };
        });
        index = new Map(inputs.map((s, k) => [s.name, k]));
        values = list.map((s, k) => s.value ?? (inputs[k].min + inputs[k].max) / 2);
        schema = schemaBytes(inputs);
      },
      setInput(name, value) { const k = index.get(name); if (k !== undefined) values[k] = value; },
      setInputs(obj) { for (const [k, v] of Object.entries(obj)) Env.setInput(k, v); },
      addReward(amount) { if (state === "playing" && typeof amount === "number" && amount === amount) reward += amount; },
      endEpisode(why) {
        if (state !== "playing") return;
        state = "ended"; reason = REASON[why] !== undefined && why !== "none" ? why : "failure"; endedAt = now();
      },
      setTimeLimit(s) { limit = s; if (state === "playing") started = now(); },
      onReset(fn) { resetFn = fn; },
      configure(o) { Object.assign(config, o); },
      state() { return { state, episode, reward }; },
      /** Starts an episode (what F8 does). onReset may return the limit or a Promise of it. */
      go() {
        if (state !== "waiting" || resetting) return;
        episode = (episode + 1) % 65536; reward = 0; reason = "none";
        const begin = (l) => { resetting = false; limit = l ?? limit; started = now(); state = "playing"; };
        let l = null;
        try { l = resetFn ? resetFn(episode) : null; } catch (e) { console.warn("AgentTrainerEnv: onReset failed", e); }
        if (l && typeof l.then === "function") {
          resetting = true;
          l.then(begin, (e) => { console.warn("AgentTrainerEnv: onReset failed", e); begin(null); });
        } else begin(l);
      },
      _encodeForTest: encodeFrame, _schemaBytes: schemaBytes, _crc16: crc16,
    };

    if (typeof window === "undefined") return Env; // Node: encoder only (tests)

    window.addEventListener("keydown", (e) => {
      if (e.key === config.goKey) { e.preventDefault(); Env.go(); }
    }, true);

    function frame() {
      const t = now();
      let timeLeft = null;
      if (state === "playing" && limit != null) {
        timeLeft = Math.max(0, limit - (t - started));
        if (timeLeft <= 0) { Env.endEpisode("timeout"); reason = "timeout"; }
      }
      if (state === "ended" && t - endedAt >= config.endHold) { state = "waiting"; if (config.autoStart) Env.go(); }
      counter = (counter + 1) % 65536;
      const bytes = encodeFrame({ state, reason, counter, episode, reward,
        timeLeft: state === "playing" ? timeLeft : (limit != null ? 0 : null), timeLimit: limit }, inputs, values, schema);
      draw(bytes);
      requestAnimationFrame(frame);
    }

    function draw(bytes) {
      const dpr = window.devicePixelRatio || 1;
      const cssW = document.documentElement.clientWidth;
      const c = Math.max(6, Math.round(config.cell * dpr)); // cell in device pixels
      const widthPx = Math.floor(cssW * dpr);
      let columns = Math.floor(widthPx / c) - 2;
      if (columns % 2 === 0) columns -= 1;
      columns = Math.max(31, columns);
      const rows = Math.ceil((bytes.length * 8) / columns);
      const heightPx = (rows + 4) * c;
      if (!canvas) {
        canvas = document.createElement("canvas");
        canvas.id = "agenttrainer-bar";
        Object.assign(canvas.style, { position: "fixed", left: "0", bottom: "0", zIndex: "2147483647",
          pointerEvents: "none", imageRendering: "pixelated", filter: "none", opacity: "1" });
        document.body.appendChild(canvas);
        statusEl = document.createElement("div");
        Object.assign(statusEl.style, { position: "fixed", left: "0", right: "0", textAlign: "center", zIndex: "2147483647",
          pointerEvents: "none", color: "#ccc", font: "500 14px system-ui", textShadow: "0 1px 2px #000" });
        document.body.appendChild(statusEl);
      }
      if (canvas.width !== widthPx || canvas.height !== heightPx) {
        canvas.width = widthPx; canvas.height = heightPx;
        canvas.style.width = widthPx / dpr + "px"; canvas.style.height = heightPx / dpr + "px";
      }
      const g = canvas.getContext("2d");
      g.imageSmoothingEnabled = false;
      g.fillStyle = "#000"; g.fillRect(0, 0, widthPx, heightPx);
      const x0 = Math.floor((widthPx - columns * c) / 2);
      g.fillStyle = "#fff";
      for (let col = 0; col < columns; col += 2) g.fillRect(x0 + col * c, c, c, c);
      for (let i = 0; i < rows * columns; i++) {
        const byte = i >> 3;
        if (byte < bytes.length && (bytes[byte] >> (7 - (i & 7))) & 1) g.fillRect(x0 + (i % columns) * c, (2 + Math.floor(i / columns)) * c, c, c);
      }
      statusEl.style.bottom = heightPx / dpr + 6 + "px";
      statusEl.style.display = config.showStatus && state === "waiting" ? "block" : "none";
      statusEl.textContent = resetting ? "Resetting…" : "Waiting for AgentTrainer · " + config.goKey + " starts an episode";
    }

    requestAnimationFrame(frame);
    return Env;
  }

  const api = { create, crc16, schemaBytes, encodeFrame };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.AgentTrainerEnv = api;
})(typeof window !== "undefined" ? window : globalThis);
