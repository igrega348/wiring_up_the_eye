// Core model: retina grid -> scrambled wires -> cortex grid.
// Spontaneous retinal waves + Hebbian correlation learning + local wire swaps.
(function (root) {
  'use strict';

  function mulberry32(seed) {
    return function () {
      seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  class Sim {
    constructor(opts = {}) {
      this.N = opts.N || 32;
      this.rand = mulberry32(opts.seed || 12345);
      this.params = Object.assign({
        mode: 'waves',        // 'waves' | 'noise' | 'off'
        waveSpeed: 0.9,       // cells per tick
        waveWidth: 1.6,       // ring thickness (cells)
        waveRate: 0.06,       // prob. of a new wave per tick
        traceDecay: 0.95,     // Hebbian eligibility trace (how long a cell 'remembers' it fired)
        learnRate: 0.002,     // correlation EMA rate (per tick)
        swapsPerTick: 1500,
        temperature: 2,       // swap noise, relative to typical correlation
        autoSchedule: true,   // 'critical period': shrink neighbourhood + cool down over time
        warmup: 300,          // ticks of pure correlation learning before any rewiring
        annealTicks: 2500,
        globalSwapFrac: 0.3,
        localRadius: 4,
        gradientCue: 0.3,     // molecular (ephrin-like) bias toward correct position
        plasticity: true,
      }, opts.params || {});
      this.reset();
    }

    reset() {
      const N = this.N, M = N * N;
      this.M = M;
      this.act = new Float32Array(M);      // retina activity
      this.trace = new Float32Array(M);
      this.C = new Float32Array(M * M);    // learned input-input correlation (lazy-scaled)
      this.cScale = 1;                     // true C = C * cScale
      this.src = new Int32Array(M);        // cortex cell -> retinal source
      for (let i = 0; i < M; i++) this.src[i] = i;
      this.scramble();
      this.waves = [];
      this.ticks = 0; this.devTicks = 0; this.wavesSent = 0;
      this.swapsTried = 0; this.swapsAccepted = 0;
      this.setRadius(this.params.radius || this.N / 3);
    }

    // Cortical neighbourhood over which a cell compares its input with others' inputs.
    // Large early (coarse order), shrinks later (fine order) — like a critical period.
    setRadius(R) {
      R = Math.max(1, R);
      this.radius = R;
      const kern = [];
      const seen = new Set();
      const add = (dx, dy, w) => {
        const key = dx + ',' + dy;
        if ((!dx && !dy) || seen.has(key)) return;
        seen.add(key); kern.push([dx, dy, w]);
      };
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) add(dx, dy, 1);
      const rings = [R / 3, (2 * R) / 3, R];
      for (const r of rings) {
        if (r < 1.6) continue;
        for (let k = 0; k < 12; k++) {
          const th = (k / 12) * 2 * Math.PI + r;
          add(Math.round(r * Math.cos(th)), Math.round(r * Math.sin(th)), 1);
        }
      }
      this.kern = kern;
    }

    scramble() {
      const s = this.src, r = this.rand;
      for (let i = s.length - 1; i > 0; i--) {
        const j = Math.floor(r() * (i + 1));
        const t = s[i]; s[i] = s[j]; s[j] = t;
      }
    }

    spawnWave() {
      const N = this.N, r = this.rand;
      this.waves.push({
        x: r() * N, y: r() * N, rad: 0,
        maxRad: N * (0.25 + 0.5 * r()),
      });
      this.wavesSent++;
    }

    stepRetina() {
      const N = this.N, M = this.M, a = this.act, p = this.params, r = this.rand;
      a.fill(0);
      if (p.mode === 'waves') {
        if (r() < p.waveRate || this.waves.length === 0) this.spawnWave();
        const w2 = 2 * p.waveWidth * p.waveWidth;
        for (const wv of this.waves) {
          wv.rad += p.waveSpeed;
          const fade = 1 - wv.rad / wv.maxRad;
          const lo = wv.rad - 3 * p.waveWidth, hi = wv.rad + 3 * p.waveWidth;
          const y0 = Math.max(0, Math.floor(wv.y - hi)), y1 = Math.min(N - 1, Math.ceil(wv.y + hi));
          const x0 = Math.max(0, Math.floor(wv.x - hi)), x1 = Math.min(N - 1, Math.ceil(wv.x + hi));
          for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
            const d = Math.hypot(x + 0.5 - wv.x, y + 0.5 - wv.y);
            if (d < lo || d > hi) continue;
            const v = Math.exp(-((d - wv.rad) ** 2) / w2) * Math.max(0.25, fade);
            const k = y * N + x;
            if (v > a[k]) a[k] = v;
          }
        }
        this.waves = this.waves.filter(w => w.rad < w.maxRad);
      } else if (p.mode === 'noise') {
        // same average activity, but no spatial correlation
        const n = Math.round(M * 0.03);
        for (let i = 0; i < n; i++) a[Math.floor(r() * M)] = 1;
      }
    }

    learn() {
      const p = this.params, M = this.M, a = this.act, e = this.trace, C = this.C;
      // trace update
      for (let i = 0; i < M; i++) e[i] = e[i] * p.traceDecay + a[i];
      // lazy exponential forgetting: C_true <- (1-lr) C_true + lr * a e^T (symmetrised)
      this.cScale *= (1 - p.learnRate);
      const inc = p.learnRate / this.cScale;
      const act = [], tr = [];
      for (let i = 0; i < M; i++) { if (a[i] > 0.02) act.push(i); if (e[i] > 0.02) tr.push(i); }
      for (const i of act) {
        const ai = a[i] * inc, rowI = i * M;
        for (const j of tr) {
          const v = ai * e[j];
          C[rowI + j] += v; C[j * M + i] += v;
        }
      }
      if (this.cScale < 1e-20) { // renormalise
        for (let k = 0; k < C.length; k++) C[k] *= this.cScale;
        this.cScale = 1;
      }
    }

    // How well retinal input x fits at cortex position u, given current neighbours (excluding cell `skip`)
    fit(u, x, skip) {
      const N = this.N, M = this.M, C = this.C, src = this.src;
      const ux = u % N, uy = (u / N) | 0;
      const row = x * M;
      let s = 0;
      for (const [dx, dy, w] of this.kern) {
        const vx = ux + dx, vy = uy + dy;
        if (vx < 0 || vy < 0 || vx >= N || vy >= N) continue;
        const v = vy * N + vx;
        if (v === skip) continue;
        s += w * C[row + src[v]];
      }
      s *= this.cScale;
      const g = this.params.gradientCue;
      if (g > 0) {
        const xx = x % N, xy = (x / N) | 0;
        const d2 = ((xx - ux) ** 2 + (xy - uy) ** 2) / (N * N);
        s -= g * (this.cNorm || 0) * d2 * 10;
      }
      return s;
    }

    stepSwaps() {
      const p = this.params, N = this.N, M = this.M, r = this.rand, src = this.src;
      // temperature is relative to the typical self-correlation, so it is unit-free
      let diag = 0;
      for (let k = 0; k < 64; k++) { const i = Math.floor(r() * M); diag += this.C[i * M + i]; }
      diag = (diag / 64) * this.cScale;
      if (diag <= 0) diag = 1e-9;
      this.cNorm = diag;
      const T = Math.max(1e-9, p.temperature) * diag;
      const R = p.localRadius;
      for (let k = 0; k < p.swapsPerTick; k++) {
        const u = Math.floor(r() * M);
        let w;
        if (r() < p.globalSwapFrac) w = Math.floor(r() * M);
        else {
          const ux = u % N, uy = (u / N) | 0;
          const wx = ux + Math.round((r() * 2 - 1) * R), wy = uy + Math.round((r() * 2 - 1) * R);
          if (wx < 0 || wy < 0 || wx >= N || wy >= N) continue;
          w = wy * N + wx;
        }
        if (w === u) continue;
        const xu = src[u], xw = src[w];
        const before = this.fit(u, xu, w) + this.fit(w, xw, u);
        const after = this.fit(u, xw, w) + this.fit(w, xu, u);
        const d = after - before;
        this.swapsTried++;
        if (d > 0 || r() < Math.exp(d / T)) {
          src[u] = xw; src[w] = xu; this.swapsAccepted++;
        }
      }
    }

    // 0 = start of development, 1 = end of the critical period
    stage() {
      const p = this.params;
      return Math.max(0, Math.min(1, (this.devTicks - p.warmup) / p.annealTicks));
    }

    tick() {
      const p = this.params;
      this.stepRetina();
      if (p.plasticity) {
        this.learn();
        if (p.autoSchedule) {
          const f = this.stage(), R0 = this.N / 2.5;
          this.setRadius(R0 * Math.pow(1.5 / R0, f));
          p.temperature = 2 * Math.pow(0.01, f);
        }
        if (!p.autoSchedule || this.devTicks >= p.warmup) this.stepSwaps();
        this.devTicks++;
      }
      this.ticks++;
    }

    // ---- metrics ----
    // mean retinal distance between sources of adjacent cortex cells (1.0 = perfect, ~N/2 = random)
    smoothness() {
      const N = this.N, src = this.src;
      let s = 0, n = 0;
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const a = src[y * N + x];
        const ax = a % N, ay = (a / N) | 0;
        if (x + 1 < N) { const b = src[y * N + x + 1]; s += Math.hypot(ax - b % N, ay - ((b / N) | 0)); n++; }
        if (y + 1 < N) { const b = src[(y + 1) * N + x]; s += Math.hypot(ax - b % N, ay - ((b / N) | 0)); n++; }
      }
      return s / n;
    }
    // fraction of adjacent cortex pairs whose sources are retinal neighbours (dist <= 1.5)
    neighbourFrac() {
      const N = this.N, src = this.src;
      let ok = 0, n = 0;
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const a = src[y * N + x], ax = a % N, ay = (a / N) | 0;
        for (const [dx, dy] of [[1, 0], [0, 1]]) {
          if (x + dx >= N || y + dy >= N) continue;
          const b = src[(y + dy) * N + x + dx];
          if (Math.hypot(ax - b % N, ay - ((b / N) | 0)) < 1.5) ok++;
          n++;
        }
      }
      return ok / n;
    }
    // mean position error under the best of the 8 square symmetries (map is only defined up to these)
    positionError() {
      const N = this.N, src = this.src, L = N - 1;
      const T = [
        (x, y) => [x, y], (x, y) => [L - x, y], (x, y) => [x, L - y], (x, y) => [L - x, L - y],
        (x, y) => [y, x], (x, y) => [L - y, x], (x, y) => [y, L - x], (x, y) => [L - y, L - x],
      ];
      let best = Infinity, bestK = 0;
      T.forEach((f, k) => {
        let s = 0;
        for (let u = 0; u < src.length; u++) {
          const [tx, ty] = f(src[u] % N, (src[u] / N) | 0);
          s += Math.hypot(tx - u % N, ty - ((u / N) | 0));
        }
        s /= src.length;
        if (s < best) { best = s; bestK = k; }
      });
      return { error: best, symmetry: bestK };
    }
  }

  root.WiringSim = { Sim, mulberry32 };
  if (typeof module !== 'undefined') module.exports = root.WiringSim;
})(typeof window !== 'undefined' ? window : globalThis);
