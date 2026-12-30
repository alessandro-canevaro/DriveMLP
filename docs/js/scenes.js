// Closed-loop rollout viewers: bird's-eye replays of nuPlan simulations drawn on a canvas from the JSON exports in
// assets/rollouts/. Every .scenes[data-src] element gets its own viewer (data-mode: rollouts, failures or noise); its
// .scenes-fallback child stays in place when JS, the data or the stylesheet are unavailable.
(() => {
  'use strict';

  const hosts = Array.from(document.querySelectorAll('.scenes[data-src]'));
  if (!hosts.length || !window.fetch || !window.Path2D || !document.createElement('canvas').getContext) return;

  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const C = {
    off: '#e8eef3', walk: '#dde5ec', park: '#e1e8ee', road: '#fbfcfd', inter: '#f0f4f7', stripe: '#d2dce5',
    route: '#deedf7', stop: '#c9d3dc', lane: '#c2cdd7', expert: '#0f9e94', veh: '#8592a0', vehGlass: '#c4ccd4',
    ped: '#7559c2', bike: '#e0962a', stat: '#c6d0d8', alert: '#e5484d', tl: ['#1f9d63', '#e5a50a', '#e5484d'],
  };
  const PLANNERS = {
    drivemlp: { label: 'DriveMLP', body: '#12344d', glass: '#7fb0d3', trail: '#2b86b5' },
    diffusion_planner: { label: 'Diffusion Planner', body: '#d4711c', glass: '#ffe1c4', trail: '#f0963c' },
  };
  const DRAW_ORDER = ['diffusion_planner', 'drivemlp'];
  const HOLD_S = 1.4;
  const SLOW = 0.4;
  const LEGEND = {
    base: '<span><i class="lg-veh"></i>Vehicles</span><span><i class="lg-ped"></i>Pedestrians</span>'
      + '<span><i class="lg-route"></i>Route</span><span><i class="lg-tl"></i>Traffic lights</span>',
    ego: '<span><i class="lg-ego"></i>DriveMLP (ego)</span><span><i class="lg-exp"></i>Logged expert</span>',
    noise: '<span><i class="lg-exp"></i>Logged expert</span><span><i class="lg-ego"></i>DriveMLP</span>'
      + '<span><i class="lg-dp"></i>Diffusion Planner</span>',
    event: '<span><i class="lg-event"></i>Failure event</span>',
  };

  // ---------------------------------------------------------------- geometry helpers (world coordinates, metres)
  const signedArea = (a) => {
    let s = 0;
    for (let k = 0, n = a.length; k < n; k += 2) {
      const j = (k + 2) % n;
      s += a[k] * a[j + 1] - a[j] * a[k + 1];
    }
    return s;
  };
  // Closed polygons are wound the same way so that overlapping ones fill as a union under the nonzero rule
  const addLine = (p, a, close) => {
    const n = a.length;
    if (n < 4) return;
    const rev = close && signedArea(a) < 0;
    for (let k = 0; k < n; k += 2) {
      const x = rev ? a[n - 2 - k] : a[k];
      const y = rev ? a[n - 1 - k] : a[k + 1];
      if (k) p.lineTo(x, y); else p.moveTo(x, y);
    }
    if (close) p.closePath();
  };
  const pathOf = (list, close) => {
    const p = new Path2D();
    (list || []).forEach((a) => addLine(p, a, close));
    return p;
  };
  // Adds a rotated rectangle spanning [f0, f1] x length and +-g x width around (x, y, h)
  const addBox = (p, x, y, h, l, w, f0 = -0.5, f1 = 0.5, g = 0.5) => {
    const c = Math.cos(h);
    const s = Math.sin(h);
    const corners = [[f0 * l, -g * w], [f1 * l, -g * w], [f1 * l, g * w], [f0 * l, g * w]];
    corners.forEach(([u, v], k) => {
      const x1 = x + u * c - v * s;
      const y1 = y + u * s + v * c;
      if (k) p.lineTo(x1, y1); else p.moveTo(x1, y1);
    });
    p.closePath();
  };
  const lerpAng = (a, b, u) => {
    let d = b - a;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    return a + d * u;
  };
  const track = (arr, stride) => ({ arr, stride, n: Math.floor(arr.length / stride) });
  // Pose [x, y, heading, speed] at fractional frame f, clamped to the track
  const poseAt = (tr, f) => {
    const s = tr.stride;
    const a = tr.arr;
    const i = Math.max(0, Math.min(tr.n - 1, Math.floor(f)));
    const i1 = Math.min(tr.n - 1, i + 1);
    const u = Math.max(0, Math.min(1, f - i));
    const o = i * s;
    const o1 = i1 * s;
    return [a[o] + (a[o1] - a[o]) * u, a[o + 1] + (a[o1 + 1] - a[o + 1]) * u, lerpAng(a[o + 2], a[o1 + 2], u),
      s > 3 ? a[o + 3] + (a[o1 + 3] - a[o + 3]) * u : NaN];
  };
  const chordAngle = (tr) => {
    const k = (tr.n - 1) * tr.stride;
    const dx = tr.arr[k] - tr.arr[0];
    const dy = tr.arr[k + 1] - tr.arr[1];
    return Math.hypot(dx, dy) > 8 ? Math.atan2(dy, dx) : null;
  };
  // Per frame: Gaussian-weighted centroid of the tracks about one second ahead, and how far the tracks spread around it
  const camera = (tracks, N) => {
    const raw = new Float32Array(N * 3);
    for (let i = 0; i < N; i += 1) {
      let sx = 0;
      let sy = 0;
      tracks.forEach((tr) => {
        const o = Math.min(i, tr.n - 1) * tr.stride;
        sx += tr.arr[o];
        sy += tr.arr[o + 1];
      });
      sx /= tracks.length;
      sy /= tracks.length;
      let sp = 0;
      tracks.forEach((tr) => {
        const o = Math.min(i, tr.n - 1) * tr.stride;
        sp = Math.max(sp, Math.hypot(tr.arr[o] - sx, tr.arr[o + 1] - sy));
      });
      raw[i * 3] = sx;
      raw[i * 3 + 1] = sy;
      raw[i * 3 + 2] = sp;
    }
    const cam = new Float32Array(N * 3);
    for (let i = 0; i < N; i += 1) {
      let sx = 0;
      let sy = 0;
      let sw = 0;
      let sp = 0;
      for (let j = -10; j <= 30; j += 1) {
        const k = Math.min(N - 1, Math.max(0, i + j));
        const w = Math.exp(-(((j - 10) / 12) ** 2));
        sx += w * raw[k * 3];
        sy += w * raw[k * 3 + 1];
        sw += w;
        if (j >= -20 && j <= 20) sp = Math.max(sp, raw[k * 3 + 2]);
      }
      cam[i * 3] = sx / sw;
      cam[i * 3 + 1] = sy / sw;
      cam[i * 3 + 2] = sp;
    }
    // Soften the windowed maximum so zooming eases in and out
    const out = cam.slice();
    for (let i = 0; i < N; i += 1) {
      let s = 0;
      let c = 0;
      for (let j = Math.max(0, i - 12); j <= Math.min(N - 1, i + 12); j += 1) { s += cam[j * 3 + 2]; c += 1; }
      out[i * 3 + 2] = s / c;
    }
    return out;
  };
  const fetchJSON = (url) => fetch(url).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${r.status} ${url}`))));
  const fmt = (v, n) => Number(v).toFixed(n);
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

  const prep = (d, ctx) => {
    const expert = track(d.expert, 3);
    const multi = Array.isArray(d.runs) && d.runs.length > 0;
    if (multi && (!d.levels || d.levels.length !== 1 || d.runs.some((r) => r.level !== 0))) {
      throw new Error('Expected a single shared noise setting for the planner comparison');
    }
    const cars = (multi ? d.runs : [d]).map((r) => ({
      planner: multi ? r.planner : 'drivemlp', tr: track(r.ego, 4), events: r.events || [], score: r.score,
    })).sort((p, q) => DRAW_ORDER.indexOf(p.planner) - DRAW_ORDER.indexOf(q.planner));
    const N = Math.min(d.frames.length, Math.floor(d.ego.length / 4), ...cars.map((c) => c.tr.n));
    // Fixed view rotation per scenario: the chord of the reference path points to the right
    const ref = multi ? expert : cars[0].tr;
    let phi = chordAngle(ref);
    if (phi === null) phi = chordAngle(expert);
    if (phi === null) phi = d.ego[2];
    const cam = camera(multi ? [expert, ...cars.map((c) => c.tr)] : [ref], N);
    const nA = d.agent_meta.length;
    const A = new Float32Array(nA * N * 3).fill(NaN);
    for (let i = 0; i < N; i += 1) {
      d.frames[i].forEach(([k, x, y, h]) => {
        const o = (k * N + i) * 3;
        A[o] = x;
        A[o + 1] = y;
        A[o + 2] = h;
      });
    }
    const m = d.map;
    const statics = new Path2D();
    (d.statics || []).forEach(([, x, y, h, l, w]) => addBox(statics, x, y, h, Math.max(l, 0.5), Math.max(w, 0.5)));
    // Collisions with static objects carry no agent id: pre-collect the objects that were hit
    cars.forEach((c) => c.events.forEach((ev) => {
      if (ev.kind !== 'collision' || ev.agent != null || ev.x == null) return;
      const hit = (d.statics || []).filter(([, x, y]) => Math.hypot(x - ev.x, y - ev.y) < 1.2);
      if (!hit.length) return;
      ev.hit = new Path2D();
      hit.forEach(([, x, y, h, l, w]) => addBox(ev.hit, x, y, h, Math.max(l, 0.5), Math.max(w, 0.5)));
    }));
    const expPath = new Path2D();
    for (let i = 0; i < expert.n; i += 1) {
      if (i) expPath.lineTo(d.expert[i * 3], d.expert[i * 3 + 1]); else expPath.moveTo(d.expert[0], d.expert[1]);
    }
    // Everything outside the exported map crop is painted over, with a soft fade along its edges
    const [bx0, by0, bx1, by1] = d.bounds;
    const F = 14;
    const outside = new Path2D();
    outside.rect(bx0 - 1e4, by0 - 1e4, bx1 - bx0 + 2e4, by1 - by0 + 2e4);
    outside.rect(bx0, by0, bx1 - bx0, by1 - by0);
    const fade = (g) => { g.addColorStop(0, C.off); g.addColorStop(1, 'rgba(232, 238, 243, 0)'); return g; };
    const fades = [
      [fade(ctx.createLinearGradient(bx0, 0, bx0 + F, 0)), bx0, by0, F, by1 - by0],
      [fade(ctx.createLinearGradient(bx1, 0, bx1 - F, 0)), bx1 - F, by0, F, by1 - by0],
      [fade(ctx.createLinearGradient(0, by0, 0, by0 + F)), bx0, by0, bx1 - bx0, F],
      [fade(ctx.createLinearGradient(0, by1, 0, by1 - F)), bx0, by1 - F, bx1 - bx0, F],
    ];
    const conns = m.connectors || [];
    // Traffic lights are drawn as a short bar at the start of each controlled lane connector
    const stubs = conns.map((a) => {
      const p = new Path2D();
      p.moveTo(a[0], a[1]);
      let left = 5;
      for (let k = 2; k < a.length && left > 0; k += 2) {
        const seg = Math.hypot(a[k] - a[k - 2], a[k + 1] - a[k - 1]);
        const u = Math.min(1, left / (seg || 1));
        p.lineTo(a[k - 2] + (a[k] - a[k - 2]) * u, a[k - 1] + (a[k + 1] - a[k - 1]) * u);
        left -= seg;
      }
      return p;
    });
    return {
      d, N, A, nA, phi, multi, cars, cam, expert, statics, expPath, outside, fades, stubs,
      dur: (N - 1) * d.dt,
      walk: pathOf(m.walkways, true),
      park: pathOf(m.carparks, true),
      road: pathOf(m.drivable, true),
      inter: pathOf(m.intersections, true),
      cross: pathOf(m.crosswalks, true),
      stop: pathOf(m.stop_lines, true),
      lanes: pathOf(m.lane_bounds, false),
      route: pathOf(d.route, false),
      conns: conns.map((a) => pathOf([a], false)),
    };
  };

  // ---------------------------------------------------------------- one viewer per host element
  const mount = (host) => {
    const mode = host.dataset.mode || 'rollouts';
    const BASE = host.dataset.src;
    const fallbackVideo = host.querySelector('video');
    host.classList.add('is-live');
    const ui = document.createElement('div');
    ui.className = 'sc-ui';
    ui.innerHTML = '<div class="sc-tabs" role="group" aria-label="Scenario"></div>'
      + '<p class="sc-error" hidden>Interactive replay unavailable. <button class="sc-retry" type="button">Retry</button></p>'
      + '<div class="sc-player">'
      + '<div class="sc-stage"><canvas role="img"></canvas>'
      + '<div class="sc-hud"><span class="sc-t" aria-hidden="true">0.0 s</span><span class="sc-v" hidden></span>'
      + '<span class="sc-alert" role="status"></span></div>'
      + '<div class="sc-scale" aria-hidden="true"><i></i><span></span></div><p class="sc-msg">Loading scenario&hellip;</p></div>'
      + '<div class="nr-controls sc-controls"><button type="button" class="nr-play" aria-label="Play"></button>'
      + '<div class="sc-track"><input type="range" min="0" max="148" value="0" step="1" aria-label="Time in scenario">'
      + '<div class="sc-marks" aria-hidden="true"></div></div>'
      + '<button type="button" class="sc-rate" aria-label="Playback speed: 1x">1&times;</button></div>'
      + '<div class="sc-meta" aria-live="polite"></div>'
      + `<div class="vlegend sc-legend" aria-hidden="true">${mode === 'noise' ? LEGEND.noise : LEGEND.ego}`
      + `${mode === 'failures' ? LEGEND.event : ''}${LEGEND.base}</div></div>`;
    host.prepend(ui);

    const q = (s) => ui.querySelector(s);
    const canvas = q('canvas');
    const ctx = canvas.getContext('2d');
    // A stale cached stylesheet without the viewer rules would let the canvas size its own container and grow without
    // bound on every resize; keep the fallback instead
    if (!ctx || getComputedStyle(canvas).position !== 'absolute') {
      ui.remove();
      host.classList.remove('is-live');
      return;
    }
    const player = q('.sc-player');
    const error = q('.sc-error');
    const tabsEl = q('.sc-tabs');
    const stage = q('.sc-stage');
    const hudT = q('.sc-t');
    const hudV = q('.sc-v');
    const hudAlert = q('.sc-alert');
    const scaleBar = q('.sc-scale i');
    const scaleText = q('.sc-scale span');
    const msg = q('.sc-msg');
    const playBtn = q('.nr-play');
    const scrub = q('input');
    const marksEl = q('.sc-marks');
    const rateBtn = q('.sc-rate');
    const metaEl = q('.sc-meta');
    hudV.hidden = mode === 'noise';

    let cssW = 0;
    let cssH = 0;
    let dpr = 1;
    let scale = 8;
    let shownScale = 0;
    let stripes = null;
    let cur = null;
    let t = 0;

    const makeStripes = () => {
      const c = document.createElement('canvas');
      c.width = 8;
      c.height = 8;
      const g = c.getContext('2d');
      g.strokeStyle = C.stripe;
      g.lineWidth = 2.4;
      g.beginPath();
      g.moveTo(-2, 2); g.lineTo(2, -2);
      g.moveTo(0, 8); g.lineTo(8, 0);
      g.moveTo(6, 10); g.lineTo(10, 6);
      g.stroke();
      const p = ctx.createPattern(c, 'repeat');
      if (!p || !p.setTransform || !window.DOMMatrix) return null;
      p.setTransform(new DOMMatrix().scale(0.13));
      return p;
    };
    const roundBox = (l, w, r) => {
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(-l / 2, -w / 2, l, w, r); else ctx.rect(-l / 2, -w / 2, l, w);
    };
    const drawCar = ([x, y, h], L, W, look, px) => {
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(h);
      ctx.shadowColor = 'rgba(18, 52, 77, .35)';
      ctx.shadowBlur = 8 * dpr;
      roundBox(L, W, 0.55);
      ctx.fillStyle = look.body;
      ctx.fill();
      ctx.shadowColor = 'transparent';
      ctx.strokeStyle = 'rgba(255, 255, 255, .9)';
      ctx.lineWidth = 1.2 * px;
      ctx.stroke();
      ctx.fillStyle = look.glass;
      ctx.fillRect(L * 0.1, -W * 0.36, L * 0.17, W * 0.72);
      ctx.restore();
    };
    const visibleEvents = () => {
      const out = [];
      cur.cars.forEach((c) => c.events.forEach((ev) => { if (t >= ev.t) out.push([c, ev]); }));
      return out;
    };

    const draw = () => {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = C.off;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      const S = cur;
      if (!S) return 0;
      const { d, N, A, cars, cam } = S;
      const f = Math.min(N - 1, t / d.dt);
      const i = Math.floor(f);
      const u = f - i;
      const i1 = Math.min(N - 1, i + 1);
      const cx = cam[i * 3] + (cam[i1 * 3] - cam[i * 3]) * u;
      const cy = cam[i * 3 + 1] + (cam[i1 * 3 + 1] - cam[i * 3 + 1]) * u;
      const spread = cam[i * 3 + 2] + (cam[i1 * 3 + 2] - cam[i * 3 + 2]) * u;
      // Zoom out when compared vehicles drift apart so all of them stay in view
      const view = S.multi ? Math.min(scale, (0.5 * Math.min(cssW, cssH) - 22) / (spread + 4)) : scale;
      const k = Math.max(2.5, view);

      // World (x east, y north) to screen: rotate by -phi, flip y, scale, centre on the camera
      const s = k * dpr;
      const a = s * Math.cos(S.phi);
      const b = s * Math.sin(S.phi);
      ctx.setTransform(a, b, b, -a, canvas.width / 2 - (a * cx + b * cy), canvas.height / 2 - (b * cx - a * cy));
      const px = 1 / k;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      ctx.fillStyle = C.walk; ctx.fill(S.walk);
      ctx.fillStyle = C.park; ctx.fill(S.park);
      ctx.fillStyle = C.road; ctx.fill(S.road);
      ctx.fillStyle = C.inter; ctx.fill(S.inter);
      ctx.strokeStyle = C.route; ctx.lineWidth = 3.4; ctx.stroke(S.route);
      ctx.fillStyle = stripes || C.stripe; ctx.fill(S.cross);
      ctx.fillStyle = C.stop; ctx.fill(S.stop);
      ctx.strokeStyle = C.lane;
      ctx.lineWidth = 1.1 * px;
      ctx.setLineDash([2, 2.6]);
      ctx.stroke(S.lanes);
      ctx.setLineDash([]);

      const tl = d.tl[i] || [];
      ctx.globalAlpha = 0.2;
      ctx.lineWidth = 1.5 * px;
      tl.forEach(([c, st]) => { if (S.conns[c]) { ctx.strokeStyle = C.tl[st]; ctx.stroke(S.conns[c]); } });
      ctx.globalAlpha = 0.95;
      ctx.lineWidth = 0.75;
      tl.forEach(([c, st]) => { if (S.stubs[c]) { ctx.strokeStyle = C.tl[st]; ctx.stroke(S.stubs[c]); } });
      ctx.globalAlpha = 1;

      ctx.strokeStyle = C.expert;
      ctx.lineWidth = 2 * px;
      ctx.globalAlpha = 0.8;
      ctx.setLineDash([5 * px, 5 * px]);
      ctx.stroke(S.expPath);
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;

      const poses = cars.map((c) => poseAt(c.tr, f));
      cars.forEach((c, j) => {
        const tr = c.tr;
        ctx.beginPath();
        ctx.moveTo(tr.arr[0], tr.arr[1]);
        for (let n = 1; n <= Math.min(i, tr.n - 1); n += 1) ctx.lineTo(tr.arr[n * tr.stride], tr.arr[n * tr.stride + 1]);
        ctx.lineTo(poses[j][0], poses[j][1]);
        ctx.strokeStyle = (PLANNERS[c.planner] || PLANNERS.drivemlp).trail;
        ctx.lineWidth = 3 * px;
        ctx.stroke();
      });

      ctx.fillStyle = C.stat;
      ctx.fill(S.statics);

      const events = visibleEvents();
      const hot = new Set();
      cars.forEach((c) => c.events.forEach((ev) => {
        if (ev.agent != null && t >= ev.t - 0.2) hot.add(ev.agent);
      }));
      const body = new Path2D();
      const glass = new Path2D();
      const hotBody = new Path2D();
      const bikes = new Path2D();
      const peds = new Path2D();
      const R = Math.max(0.42, 2.6 * px);
      for (let n = 0; n < S.nA; n += 1) {
        const o = (n * N + i) * 3;
        let x = A[o];
        if (Number.isNaN(x)) continue;
        let y = A[o + 1];
        let h = A[o + 2];
        const o1 = (n * N + i1) * 3;
        if (o1 !== o && !Number.isNaN(A[o1])) {
          x += (A[o1] - x) * u;
          y += (A[o1 + 1] - y) * u;
          h = lerpAng(h, A[o1 + 2], u);
        }
        const [type, l, w] = d.agent_meta[n];
        if (type === 'pedestrian') {
          const p = hot.has(n) ? hotBody : peds;
          p.moveTo(x + R, y);
          p.arc(x, y, R, 0, 2 * Math.PI);
        } else if (type === 'bicycle') {
          addBox(hot.has(n) ? hotBody : bikes, x, y, h, l, w);
        } else {
          addBox(hot.has(n) ? hotBody : body, x, y, h, l, w);
          addBox(glass, x, y, h, l, w, 0.1, 0.27, 0.36);
        }
      }
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = px;
      ctx.fillStyle = C.veh; ctx.fill(body); ctx.stroke(body);
      ctx.fillStyle = C.alert; ctx.fill(hotBody); ctx.stroke(hotBody);
      ctx.fillStyle = C.vehGlass; ctx.fill(glass);
      ctx.fillStyle = C.bike; ctx.fill(bikes);
      ctx.fillStyle = C.ped; ctx.fill(peds); ctx.stroke(peds);

      const [L, W] = d.ego_size;
      const xp = poseAt(S.expert, f);
      ctx.save();
      ctx.translate(xp[0], xp[1]);
      ctx.rotate(xp[2]);
      roundBox(L, W, 0.5);
      ctx.fillStyle = 'rgba(15, 158, 148, .14)';
      ctx.fill();
      ctx.strokeStyle = C.expert;
      ctx.lineWidth = 1.6 * px;
      ctx.stroke();
      ctx.restore();

      cars.forEach((c, j) => drawCar(poses[j], L, W, PLANNERS[c.planner] || PLANNERS.drivemlp, px));

      // Failure events: a steady ring at the location plus a slow pulse while playing
      events.forEach(([, ev]) => {
        if (ev.x == null) return;
        const age = t - ev.t;
        if (ev.hit) {
          ctx.fillStyle = C.alert;
          ctx.strokeStyle = '#fff';
          ctx.lineWidth = 1.2 * px;
          ctx.fill(ev.hit);
          ctx.stroke(ev.hit);
        }
        ctx.strokeStyle = C.alert;
        ctx.lineWidth = 2.2 * px;
        ctx.beginPath();
        ctx.arc(ev.x, ev.y, 3.2, 0, 2 * Math.PI);
        ctx.stroke();
        if (!reduceMotion) {
          const ph = (age % 1.6) / 1.6;
          ctx.globalAlpha = 0.6 * (1 - ph);
          ctx.beginPath();
          ctx.arc(ev.x, ev.y, 3.2 + ph * 6, 0, 2 * Math.PI);
          ctx.stroke();
          ctx.globalAlpha = 1;
        }
      });

      ctx.fillStyle = C.off;
      ctx.fill(S.outside, 'evenodd');
      S.fades.forEach(([g, x, y, w, h]) => { ctx.fillStyle = g; ctx.fillRect(x, y, w, h); });
      return k;
    };

    // ---------------------------------------------------------------- playback
    let list = [];
    let tabs = [];
    let curIdx = -1;
    let loading = false;
    let token = 0;
    let visible = !('IntersectionObserver' in window);
    let userPaused = reduceMotion;
    let interacted = reduceMotion; // auto-advance through the scenarios until the user picks one or scrubs
    let rate = 1;
    let running = false;
    let raf = 0;
    let last = 0;
    let hold = 0;
    let alertText = '';
    const cache = new Map();

    const render = () => {
      const k = draw();
      if (!cur) return;
      const f = Math.min(cur.N - 1, t / cur.d.dt);
      hudT.textContent = `${t.toFixed(1)} s`;
      if (!hudV.hidden) hudV.textContent = `${Math.round(Math.max(0, poseAt(cur.cars[0].tr, f)[3]) * 3.6)} km/h`;
      const evs = visibleEvents();
      const text = evs.length ? evs.map(([c, ev]) => (cur.multi ? `${(PLANNERS[c.planner] || {}).label}: ${ev.label}` : ev.label)).pop() : '';
      if (text !== alertText) {
        alertText = text;
        hudAlert.textContent = text;
      }
      if (k && Math.abs(k - shownScale) > 0.05) {
        shownScale = k;
        const m = [5, 10, 20, 50, 100].find((v) => v * k >= 48) || 100;
        scaleBar.style.width = `${Math.round(m * k)}px`;
        scaleText.textContent = `${m} m`;
      }
      scrub.value = String(Math.round(f));
      scrub.setAttribute('aria-valuetext', `${t.toFixed(1)} of ${cur.dur.toFixed(1)} seconds`);
      if (tabs[curIdx]) tabs[curIdx].style.setProperty('--p', (t / cur.dur).toFixed(4));
    };

    const setBtn = () => {
      playBtn.classList.toggle('is-playing', !userPaused);
      playBtn.setAttribute('aria-label', userPaused ? 'Play' : 'Pause');
    };
    const slowdown = () => (cur.cars.some((c) => c.events.some((ev) => t >= ev.t - 1.2 && t <= ev.t + 0.6)) ? SLOW : 1);
    const tick = (now) => {
      if (!running) return;
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
      last = now;
      if (t >= cur.dur) {
        hold += dt;
        if (hold > HOLD_S) {
          hold = 0;
          if (!interacted && list.length > 1) {
            running = false;
            select((curIdx + 1) % list.length);
            return;
          }
          t = 0;
        }
      } else {
        t = Math.min(cur.dur, t + dt * rate * slowdown());
      }
      render();
      raf = requestAnimationFrame(tick);
    };
    const sync = () => {
      const want = !!cur && !loading && visible && !userPaused;
      if (want && !running) {
        running = true;
        last = 0;
        raf = requestAnimationFrame(tick);
      } else if (!want && running) {
        running = false;
        cancelAnimationFrame(raf);
      }
      setBtn();
    };

    const load = (i) => {
      const e = list[i];
      if (!cache.has(e.file)) {
        const p = fetchJSON(BASE + e.file).then((d) => prep(d, ctx));
        p.catch(() => cache.delete(e.file));
        cache.set(e.file, p);
      }
      return cache.get(e.file);
    };
    const showMsg = (text) => {
      msg.textContent = text;
      msg.hidden = !text;
    };
    const showFallback = (err) => {
      console.warn(`Interactive replay unavailable (${mode}):`, err);
      loading = false;
      cur = null;
      sync();
      player.hidden = true;
      error.hidden = false;
      host.classList.remove('is-live');
    };
    const restorePlayer = () => {
      if (!player.hidden) return;
      if (fallbackVideo) fallbackVideo.pause();
      host.classList.add('is-live');
      error.hidden = true;
      player.hidden = false;
      showMsg('Loading scenario\u2026');
      resize();
    };
    const setMeta = () => {
      const e = list[curIdx];
      if (!e) return;
      let html = `<strong>${esc(e.title)}</strong>`;
      if (mode === 'noise') {
        const lv = cur.d.levels[0];
        html += `<span>${esc(e.city)} &middot; \u03c3<sub>acc</sub> ${lv.sigma_acc} &middot; \u03bc<sub>steer</sub> ${lv.mu_steer} &middot; \u03c3<sub>steer</sub> ${lv.sigma_steer}</span>`;
        html += '<span class="sc-scores">';
        cur.cars.slice().reverse().forEach((c) => {
          if (c.score != null) html += `<span class="sc-score is-${c.planner}">${esc((PLANNERS[c.planner] || {}).label)} ${fmt(c.score, 2)}</span>`;
        });
        html += '</span>';
      } else if (mode === 'failures') {
        html += `<span>${esc(e.city)}${e.note ? ` &middot; ${esc(e.note)}` : ''}</span>`;
        if (e.score != null) html += `<span class="sc-score is-bad">nuPlan score ${fmt(e.score, 2)}</span>`;
      } else {
        html += `<span>${esc(e.city)}${e.ego_path_m != null ? ` &middot; ${fmt(e.ego_path_m, 0)} m in ${fmt(e.duration_s, 1)} s` : ''}`
          + `${e.n_agents != null ? ` &middot; ${e.n_agents} road users nearby` : ''}</span>`;
        if (e.score != null) html += `<span class="sc-score">nuPlan score ${fmt(e.score, 2)}</span>`;
      }
      metaEl.innerHTML = html;
      marksEl.innerHTML = cur.cars.map((c) => c.events.map((ev) => `<i class="is-${esc(c.planner)}" style="left: calc(9px + (100% - 18px) * ${fmt(Math.min(1, ev.t / cur.dur), 4)})"></i>`).join('')).join('');
    };
    const select = (i) => {
      restorePlayer();
      const e = list[i];
      const my = ++token;
      curIdx = i;
      loading = true;
      sync();
      tabs.forEach((btn, k) => {
        btn.setAttribute('aria-pressed', String(k === i));
        btn.style.setProperty('--p', '0');
      });
      const btn = tabs[i];
      if (tabsEl.scrollWidth > tabsEl.clientWidth) {
        tabsEl.scrollTo({ left: btn.offsetLeft - (tabsEl.clientWidth - btn.offsetWidth) / 2, behavior: reduceMotion ? 'auto' : 'smooth' });
      }
      const timer = setTimeout(() => { if (my === token) showMsg('Loading scenario\u2026'); }, 150);
      load(i).then((S) => {
        if (my !== token) return;
        clearTimeout(timer);
        showMsg('');
        cur = S;
        t = 0;
        hold = 0;
        loading = false;
        scrub.max = String(S.N - 1);
        setMeta();
        const what = mode === 'noise' ? 'DriveMLP and Diffusion Planner under action noise'
          : mode === 'failures' ? 'a DriveMLP failure case in closed loop' : 'DriveMLP driving in closed loop';
        canvas.setAttribute('aria-label', `Bird's-eye view of ${what}: ${e.title}, ${e.city}`);
        render();
        sync();
        if (list.length > 1) load((i + 1) % list.length);
      }).catch((err) => {
        if (my !== token) return;
        clearTimeout(timer);
        showFallback(err);
      });
    };

    const resize = () => {
      const r = stage.getBoundingClientRect();
      if (!r.width) return;
      cssW = r.width;
      cssH = r.height;
      dpr = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.round(r.width * dpr);
      canvas.height = Math.round(r.height * dpr);
      scale = Math.max(5, Math.min(10, cssW / 105, cssH / 50));
      stripes = makeStripes();
      shownScale = 0;
      render();
    };

    const init = () => {
      restorePlayer();
      fetchJSON(`${BASE}index.json`)
        .then((items) => {
          list = items.filter((e) => e && e.file);
          if (!list.length) throw new Error('empty index');
          tabsEl.innerHTML = list.map((e, k) => `<button type="button" class="sc-tab" aria-pressed="false" data-i="${k}">`
            + `${esc(e.label || e.title)}<small>${esc(e.city)}</small></button>`).join('');
          tabs = Array.from(tabsEl.children);
          tabsEl.hidden = list.length < 2;
          tabs.forEach((btn, k) => btn.addEventListener('click', () => {
            interacted = true;
            userPaused = reduceMotion;
            if (k !== curIdx || player.hidden) select(k); else sync();
          }));
          select(0);
        })
        .catch(showFallback);
    };

    q('.sc-retry').addEventListener('click', () => {
      if (curIdx < 0) init(); else select(curIdx);
    });

    const toggle = () => {
      userPaused = !userPaused;
      if (!userPaused && cur && t >= cur.dur) { t = 0; hold = 0; }
      sync();
    };
    playBtn.addEventListener('click', toggle);
    stage.addEventListener('click', toggle);
    scrub.addEventListener('input', () => {
      if (!cur) return;
      interacted = true;
      userPaused = true;
      sync();
      hold = 0;
      t = Number(scrub.value) * cur.d.dt;
      render();
    });
    rateBtn.addEventListener('click', () => {
      rate = rate === 1 ? 2 : 1;
      rateBtn.textContent = `${rate}\u00d7`;
      rateBtn.setAttribute('aria-label', `Playback speed: ${rate}x`);
    });

    setBtn();
    resize();
    if (window.ResizeObserver) new ResizeObserver(resize).observe(stage);
    else window.addEventListener('resize', resize);
    if ('IntersectionObserver' in window) {
      const lazy = new IntersectionObserver(([entry]) => {
        if (entry.isIntersecting) { lazy.disconnect(); init(); }
      }, { rootMargin: '600px 0px' });
      lazy.observe(host);
      new IntersectionObserver(([entry]) => {
        visible = entry.isIntersecting;
        sync();
      }, { threshold: 0.35 }).observe(stage);
    } else {
      init();
    }
  };

  hosts.forEach(mount);
})();
