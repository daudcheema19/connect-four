/* Connect Four rules, network inference and tree search. No dependencies.
   Used by worker.js (and by the tests). Mirrors c4/engine.py, c4/net.py and c4/mcts.py. */
(function (root) {
  "use strict";
  const W = 7, H = 6, CELLS = 42, HEAD = 8, HIDDEN = 32;

  // ---- rules: cell = row * 7 + col, row 0 at the bottom; 0 empty, 1 first player, 2 second
  class Board {
    constructor() { this.g = new Uint8Array(CELLS); this.h = new Uint8Array(W); this.n = 0; this.won = false; }
    static from(moves) { const b = new Board(); for (const c of moves) b.play(c); return b; }
    copy() {
      const b = new Board();
      b.g.set(this.g); b.h.set(this.h); b.n = this.n; b.won = this.won;
      return b;
    }
    canPlay(c) { return this.h[c] < H; }
    get over() { return this.won || this.n === CELLS; }
    get turn() { return this.n % 2 + 1; }
    /** Plays column c; sets .won if that completes four in a row. Returns the cell. */
    play(c) {
      if (c < 0 || c >= W || !this.canPlay(c) || this.over) throw new Error("illegal move " + c);
      const cell = this.h[c]++ * W + c;
      this.g[cell] = this.turn;
      this.won = this.lineAt(cell).length > 0;
      this.n++;
      return cell;
    }
    /** Cells of a line of four or more through this cell, or []. */
    lineAt(cell) {
      const p = this.g[cell], r0 = (cell / W) | 0, c0 = cell % W;
      for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
        const line = [cell];
        for (const s of [1, -1])
          for (let r = r0 + s * dr, c = c0 + s * dc;
               r >= 0 && r < H && c >= 0 && c < W && this.g[r * W + c] === p; r += s * dr, c += s * dc)
            line.push(r * W + c);
        if (line.length >= 4) return line;
      }
      return [];
    }
  }

  // ---- network
  function halfToFloat(u16) {
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) {
      const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      out[i] = e === 0 ? s * f * 2 ** -24 : s * (1 + f / 1024) * 2 ** (e - 15);
    }
    return out;
  }

  // Activations are stored cell by cell on a board with a one-cell zero border.
  const PW = W + 2, PCELLS = PW * (H + 2);

  function conv3(x, cin, w, b, cout, out) {
    const row = 3 * cin, k = 9 * cin;
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
      const base = (r * PW + c) * cin, o0 = ((r + 1) * PW + c + 1) * cout;
      for (let o = 0; o < cout; o++) {
        let s = b[o], p = o * k;
        for (let y = 0; y < 3; y++) {
          let q = base + y * PW * cin;
          let s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
          for (; i + 3 < row; i += 4, p += 4, q += 4) {
            s0 += w[p] * x[q]; s1 += w[p + 1] * x[q + 1];
            s2 += w[p + 2] * x[q + 2]; s3 += w[p + 3] * x[q + 3];
          }
          for (; i < row; i++) s0 += w[p++] * x[q++];
          s += s0 + s1 + s2 + s3;
        }
        out[o0 + o] = s;
      }
    }
  }

  // The same convolution in WebAssembly SIMD, compiled from scripts/conv.wat. Several times
  // faster; browsers without SIMD use conv3 above.
  const CONV_WASM = "AGFzbQEAAAABCQFgBX9/f39/AAIIAQFlAW0CAAEDAgEABwgBBGNvbnYAAAqcAwGZAwIKfwR7IANBDGwhDgNAQQAhBgNAIAAgA0ECdCAFQQlsIAZqbGohDCAEIANBAnQgBUEJbCAGQQpqamxqIQ0gASEKQQAhBwNA/QwAAAAAAAAAAAAAAAAAAAAAIQ/9DAAAAAAAAAAAAAAAAAAAAAAhEP0MAAAAAAAAAAAAAAAAAAAAACER/QwAAAAAAAAAAAAAAAAAAAAAIRJBACEIA0AgDCAIIANBJGxsaiELIA4hCQNAIA8gCv0ABAAgC/0ABAD95gH95AEhDyAQIAr9AAQQIAv9AAQQ/eYB/eQBIRAgESAK/QAEICAL/QAEIP3mAf3kASERIBIgCv0ABDAgC/0ABDD95gH95AEhEiAKQcAAaiEKIAtBwABqIQsgCUHAAGsiCQ0ACyAIQQFqIghBA0kNAAsgDyAQ/eQBIBEgEv3kAf3kASEPIA0gB0ECdGogAiAHQQJ0aioCACAP/R8AIA/9HwGSIA/9HwIgD/0fA5KSkjgCACAHQQFqIgcgA0kNAAsgBkEBaiIGQQdJDQALIAVBAWoiBUEGSQ0ACwsAZQRuYW1lAkoBABMAAXgBAXcCAWIDAmNoBANvdXQFAXIGAWMHAW8IAXkJAWkKAXALAXEMBGJhc2UNA2RzdA4Dcm93DwJzMBACczERAnMyEgJzMwMSAQAFAAFSAQFDAgFPAwFZBAFJ";
  function loadConv(memory) {
    try {
      const code = Uint8Array.from(atob(CONV_WASM), c => c.charCodeAt(0));
      return new WebAssembly.Instance(new WebAssembly.Module(code), { e: { m: memory } }).exports.conv;
    } catch (e) { return null; }
  }

  function dense(x, n, w, b, m) {
    const out = new Float32Array(m);
    for (let o = 0, p = 0; o < m; o++) {
      let s = b[o];
      for (let i = 0; i < n; i++) s += w[p++] * x[i];
      out[o] = s;
    }
    return out;
  }

  const relu = a => { for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; };

  class Net {
    /** buffer: float16 weights in the order written by scripts/export_demo.py */
    constructor(buffer, ch, blocks, simd = true) {
      const weights = halfToFloat(new Uint16Array(buffer)), acts = PCELLS * ch;
      let conv = null, memory = null, store = null;
      if (simd && ch % 16 === 0 && typeof WebAssembly === "object") {
        const floats = weights.length + 3 * acts;
        memory = new WebAssembly.Memory({ initial: Math.ceil(floats * 4 / 65536) });
        conv = loadConv(memory);
        store = new Float32Array(memory.buffer, 0, floats);
      }
      if (!conv) store = new Float32Array(weights.length + 3 * acts);
      store.set(weights);
      const all = store.subarray(0, weights.length);
      this.simd = !!conv;
      this.conv = conv
        ? (x, w, b, out) => conv(x.byteOffset, w.byteOffset, b.byteOffset, ch, out.byteOffset)
        : (x, w, b, out) => conv3(x, ch, w, b, ch, out);
      let at = 0;
      const take = n => all.subarray(at, at += n);
      this.ch = ch;
      this.stem = [take(ch * 18), take(ch)];
      this.blocks = [];
      for (let i = 0; i < blocks; i++)
        this.blocks.push([take(ch * ch * 9), take(ch), take(ch * ch * 9), take(ch)]);
      this.head = [take(2 * HEAD * ch), take(2 * HEAD)];
      this.policy = [take(HEAD * CELLS * W), take(W)];
      this.v1 = [take(HEAD * CELLS * HIDDEN), take(HIDDEN)];
      this.v2 = [take(HIDDEN), take(1)];
      if (at !== all.length) throw new Error("weight file has the wrong size");
      this.in = new Float32Array(PCELLS * 2);
      [this.a, this.b, this.c] = [0, 1, 2].map(i =>
        store.subarray(weights.length + i * acts, weights.length + (i + 1) * acts));
    }
    /** Returns {p: move probabilities before masking, v: expected result for the player to move}. */
    run(board) {
      const { ch, in: x } = this, me = board.turn;
      x.fill(0);
      for (let i = 0; i < CELLS; i++) if (board.g[i])
        x[(((i / W | 0) + 1) * PW + i % W + 1) * 2 + (board.g[i] === me ? 0 : 1)] = 1;
      const { a, b, c } = this;
      conv3(x, 2, this.stem[0], this.stem[1], ch, a);
      relu(a);
      for (const [w1, b1, w2, b2] of this.blocks) {
        this.conv(a, w1, b1, b); relu(b);
        this.conv(b, w2, b2, c);
        for (let i = 0; i < a.length; i++) { const s = a[i] + c[i]; a[i] = s > 0 ? s : 0; }
      }
      const hp = new Float32Array(HEAD * CELLS), hv = new Float32Array(HEAD * CELLS);
      for (let i = 0; i < CELLS; i++) {
        const q = (((i / W | 0) + 1) * PW + i % W + 1) * ch;
        for (let o = 0; o < 2 * HEAD; o++) {
          let s = this.head[1][o];
          for (let j = 0; j < ch; j++) s += this.head[0][o * ch + j] * a[q + j];
          if (s > 0) { if (o < HEAD) hp[o * CELLS + i] = s; else hv[(o - HEAD) * CELLS + i] = s; }
        }
      }
      const p = dense(hp, hp.length, this.policy[0], this.policy[1], W);
      const top = Math.max(...p);
      let sum = 0;
      for (let i = 0; i < W; i++) sum += p[i] = Math.exp(p[i] - top);
      for (let i = 0; i < W; i++) p[i] /= sum;
      const h = dense(hv, hv.length, this.v1[0], this.v1[1], HIDDEN);
      relu(h);
      return { p, v: Math.tanh(dense(h, HIDDEN, this.v2[0], this.v2[1], 1)[0]) };
    }
  }

  // ---- search (PUCT), same rules and constants as c4/mcts.py
  const C_PUCT = 2.0, FPU_DROP = 0.2;

  class Search {
    constructor(net) { this.net = net; this.cache = new Map(); this.evals = 0; }
    evaluate(board) {
      const key = String.fromCharCode(...board.g);
      let r = this.cache.get(key);
      if (!r) {
        if (this.cache.size > 50000) this.cache.clear();
        r = this.net.run(board);
        this.evals++;
        this.cache.set(key, r);
      }
      return r;
    }
    node(board) {
      const nd = { v: 0, term: board.over, N: new Int32Array(W), Q: new Float64Array(W), P: null,
                   kids: new Array(W).fill(null) };
      if (nd.term) { nd.v = board.won ? -1 : 0; return nd; }
      const r = this.evaluate(board);
      nd.v = r.v;
      nd.P = new Float64Array(W);
      let sum = 0;
      for (let c = 0; c < W; c++) {
        nd.P[c] = board.canPlay(c) ? r.p[c] + 1e-6 : -1;
        if (nd.P[c] > 0) sum += nd.P[c];
      }
      for (let c = 0; c < W; c++) if (nd.P[c] > 0) nd.P[c] /= sum;
      return nd;
    }
    pick(nd) {
      let total = 0, w = 0;
      for (let c = 0; c < W; c++) { total += nd.N[c]; w += nd.Q[c]; }
      const parent = (nd.v + w) / (1 + total), scale = C_PUCT * Math.sqrt(total + 1);
      let best = -Infinity, bc = -1;
      for (let c = 0; c < W; c++) {
        if (nd.P[c] < 0) continue;
        const q = nd.N[c] ? nd.Q[c] / nd.N[c] : parent - FPU_DROP;
        const u = q + scale * nd.P[c] / (1 + nd.N[c]);
        if (u > best) { best = u; bc = c; }
      }
      return bc;
    }
    start(board) { this.board = board.copy(); this.root = this.node(board); this.done = 0; }
    step() {
      const b = this.board.copy(), path = [];
      let nd = this.root;
      for (;;) {
        const c = this.pick(nd);
        path.push([nd, c]);
        b.play(c);
        if (!nd.kids[c]) { nd = nd.kids[c] = this.node(b); break; }
        nd = nd.kids[c];
        if (nd.term) break;
      }
      let v = nd.v;
      for (let i = path.length - 1; i >= 0; i--) {
        v = -v;
        path[i][0].N[path[i][1]]++;
        path[i][0].Q[path[i][1]] += v;
      }
      this.done++;
    }
    /** visits, share of visits, value of each move (null if untried), root value; mover's view */
    result() {
      const { N, Q, P, v } = this.root;
      let total = 0, w = 0;
      for (let c = 0; c < W; c++) { total += N[c]; w += Q[c]; }
      return {
        sims: total, visits: Array.from(N),
        share: Array.from(N, (n, c) => total ? n / total : Math.max(0, P[c])),
        values: Array.from(N, (n, c) => n ? Q[c] / n : null),
        prior: Array.from(P, p => Math.max(0, p)), value: (v + w) / (1 + total),
      };
    }
    /** Most visited move; with no search, the network's favourite. */
    best() {
      const s = this.result().share;
      return s.indexOf(Math.max(...s));
    }
  }

  root.C4 = { W, H, CELLS, Board, Net, Search };
})(typeof self !== "undefined" ? self : globalThis);
