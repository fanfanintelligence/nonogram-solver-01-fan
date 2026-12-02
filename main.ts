// nonogram-solver for make.fun nonogram-solver-01-run-20261202.
// Pipeline: parse puzzle.txt -> line-constraint propagation with a two-sided counting-DP line
// solver (forced-empty from zero coverage is always sound; forced-filled from full coverage is
// claimed only while counts are exact) -> probing of the most ambiguous cells of the
// least-arrangement line, committing probe-forced values without branching, and full DFS
// backtracking only when probing leaves both values alive.
// Node 22, plain JS with erasable types. Deterministic: the budget is counted in line-solve
// work units (never wall time) and no choice is random, so two runs answer byte-identically.

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const VERBOSE = process.env.SOLVER_VERBOSE === '1';
const PROBE_CANDS = Math.floor(Number(process.env.SOLVER_PROBE_CANDS ?? 8));
const PROBE_ALL = process.env.SOLVER_PROBE_ALL === '1';
const PROBE_CAP = Math.floor(Number(process.env.SOLVER_PROBE_CAP ?? 80));
const ENUM_MAX = Math.floor(Number(process.env.SOLVER_ENUM_MAX ?? 32));
const FAILED_CAP = 400000;
const MEMO_CAP = Math.floor(Number(process.env.SOLVER_MEMO_CAP ?? 300000));

function parsePuzzle(text: string) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

type Puz = ReturnType<typeof parsePuzzle>;
type LineResult = { line: Int8Array; total: number; exact: boolean; covered: Float64Array };

class Budget {
  left: number;
  deadline: number;
  constructor(left: number, deadline = Infinity) { this.left = left; this.deadline = deadline; }
  spend(n: number) { this.left -= n; if (this.left <= 0 || Date.now() > this.deadline) throw new Error('BUDGET'); }
}

const EXACT_MAX = 9007199254740992; // 2^53

class Solver {
  w: number; h: number; n: number;
  grid: Int8Array;
  rows: number[][]; cols: number[][];
  budget: Budget;
  flipValue: boolean; // value-order twist for retry attempts
  fillFirst: boolean; // always try the value for a filled cell first
  guessCap = Infinity; // throw CAPPED past this many branch guesses
  dirty: boolean[]; queue: number[]; head = 0;
  memo: (Map<string, LineResult | null> | null)[];
  last: (LineResult | null)[];
  failed: Set<string>;
  trail: number[];
  changes = 0; solves = 0; misses = 0; guesses = 0; probes = 0; commits = 0;
  // scratch buffers reused across lineDP calls (returned arrays are fresh copies for memo safety)
  private sEs = new Int32Array(0);
  private sMaxF = new Int32Array(0);
  private sLE = new Int32Array(0);
  private sPreSum = new Float64Array(0);
  private sBd: Float64Array = new Float64Array(0);
  private sDp: Float64Array = new Float64Array(0);
  private sBsuf = new Float64Array(0);
  private sLine = new Int8Array(0);

  constructor(p: Puz, budget: Budget, flipValue = false, fillFirst = false, initGrid: Int8Array | null = null) {
    this.w = p.width; this.h = p.height; this.n = p.width * p.height;
    this.grid = initGrid ? Int8Array.from(initGrid) : new Int8Array(this.n);
    this.rows = p.rows; this.cols = p.cols;
    this.budget = budget; this.flipValue = flipValue; this.fillFirst = fillFirst;
    const L = p.height + p.width;
    this.dirty = new Array(L).fill(true);
    this.queue = Array.from({ length: L }, (_, i) => i);
    this.memo = new Array(L).fill(null);
    this.last = new Array(L).fill(null);
    this.failed = new Set();
    this.trail = [];
  }

  lineClues(li: number) { return li < this.h ? this.rows[li]! : this.cols[li - this.h]!; }
  lineLen(li: number) { return li < this.h ? this.w : this.h; }

  lineCells(li: number, out: Int8Array) {
    const g = this.grid;
    if (li < this.h) { const b = li * this.w; for (let x = 0; x < this.w; x++) out[x] = g[b + x]!; }
    else { const c = li - this.h; for (let y = 0; y < this.h; y++) out[y] = g[y * this.w + c]!; }
  }

  putLine(li: number, line: Int8Array, cp: number) {
    const g = this.grid;
    const put = (ci: number, x: number) => {
      const v = line[x]!;
      if (v !== 0 && g[ci] !== v) {
        if (cp >= 0) this.trail.push((ci << 2) | g[ci]!);
        g[ci] = v; this.changes++;
        // precisely dirty the crossing line of the changed cell (cheap: queue stays small)
        this.markDirty(li < this.h ? this.h + x : x);
      }
    };
    if (li < this.h) { const b = li * this.w; for (let x = 0; x < this.w; x++) put(b + x, x); }
    else { const c = li - this.h; for (let y = 0; y < this.h; y++) put(y * this.w + c, y); }
  }

  /** Two-sided counting DP over block placements; null when no arrangement fits.
      Known-empty cells may never be covered; known-filled cells must be covered, so gaps
      between/around blocks carry no known-filled cell (handled by maxF lookups on both sides).
      Counts are uncapped float64: positivity survives rounding, so cov==0 (force empty) is
      always sound; cov==total (force fill) is claimed only while total < 2^53 (exact integers). */
  lineDP(clues: number[], line: Int8Array, n: number): LineResult | null {
    const m = clues.length;
    const out = Int8Array.from(line);
    if (m === 0) {
      for (let j = 0; j < n; j++) if (line[j] === 1) return null;
      out.fill(2);
      return { line: out, total: 1, exact: true, covered: new Float64Array(n) };
    }
    if (this.sEs.length < n + 1) {
      this.sEs = new Int32Array(n + 2); this.sMaxF = new Int32Array(n + 2);
      this.sLE = new Int32Array(n + 2); this.sPreSum = new Float64Array(n + 1);
      this.sBsuf = new Float64Array(n + 2); this.sLine = new Int8Array(n + 1);
    }
    if (this.sDp.length < m * n) { this.sDp = new Float64Array(m * n); this.sBd = new Float64Array(m * n); }
    const es = this.sEs, maxF = this.sMaxF, maxIndexLE = this.sLE;
    const dp = this.sDp, bd = this.sBd;
    dp.fill(0, 0, m * n); bd.fill(0, 0, m * n);
    let lastFilled = -1;
    es[0] = 0;
    for (let j = 0; j < n; j++) {
      es[j + 1] = es[j]! + (line[j] === 2 ? 1 : 0);
      maxF[j] = lastFilled;
      if (line[j] === 1) lastFilled = j;
    }
    maxF[n] = lastFilled;
    { // maxIndexLE[B+1]: largest s' in 0..n-1 with maxF[s'] <= B (-1 if none); maxF is nondecreasing
      let p = -1;
      for (let B = -1; B < n; B++) {
        while (p + 1 < n && maxF[p + 1]! <= B) p++;
        maxIndexLE[B + 1] = p;
      }
    }

    // forward: dp[i][s] = ways for blocks 0..i with block i at s (nothing filled before block 0,
    // gaps between blocks hold no filled cell)
    {
      const L0 = clues[0]!;
      for (let s = 0; s + L0 <= n; s++) {
        if (es[s + L0]! - es[s]! === 0 && maxF[s] === -1) dp[s] = 1;
      }
    }
    const prevSum = this.sPreSum;
    for (let i = 1; i < m; i++) {
      const L = clues[i]!, Lp = clues[i - 1]!, off = i * n, poff = off - n;
      let run = 0;
      for (let t = 0; t < n; t++) { run += dp[poff + t]!; prevSum[t] = run; }
      for (let s = 0; s + L <= n; s++) {
        if (es[s + L]! - es[s]! !== 0) continue;
        const lo = maxF[s]! - Lp + 1; const lo2 = lo > 0 ? lo : 0;
        const hi = s - Lp - 1;
        if (lo2 <= hi) dp[off + s] = prevSum[hi]! - (lo2 > 0 ? prevSum[lo2 - 1]! : 0);
      }
    }
    const lastL = clues[m - 1]!;
    const lastOff = (m - 1) * n;
    let total = 0;
    for (let s = 0; s + lastL <= n; s++) {
      if (s + lastL - 1 >= lastFilled) total += dp[lastOff + s]!;
    }
    if (total === 0) return null;

    // backward: bd[i][s] = ways for blocks i..m-1 with block i at s (gaps and tail filled-safe)
    {
      const bsuf = this.sBsuf;
      for (let s = 0; s + lastL <= n; s++) {
        if (es[s + lastL]! - es[s]! === 0 && s + lastL - 1 >= lastFilled) bd[lastOff + s] = 1;
      }
      for (let i = m - 2; i >= 0; i--) {
        const L = clues[i]!, off = i * n, nextOff = off + n;
        let run = 0;
        for (let t = n - 1; t >= 0; t--) { run += bd[nextOff + t]!; bsuf[t] = run; }
        bsuf[n] = 0; bsuf[n + 1] = 0;
        for (let s = 0; s + L <= n; s++) {
          if (es[s + L]! - es[s]! !== 0) continue;
          const A = s + L + 1;
          if (A >= n) continue;
          const C = maxIndexLE[s + L]!; const C2 = C < n ? C : n - 1;
          if (A <= C2) bd[off + s] = bsuf[A]! - bsuf[C2 + 1]!;
        }
      }
    }

    const covered = new Float64Array(n);
    for (let i = 0; i < m; i++) {
      const L = clues[i]!, off = i * n;
      for (let s = 0; s + L <= n; s++) {
        const v = dp[off + s]!;
        if (v === 0) continue;
        const w = v * bd[off + s]!;
        for (let j = s; j < s + L; j++) covered[j] = covered[j]! + w;
      }
    }
    const exact = total < EXACT_MAX;
    for (let j = 0; j < n; j++) {
      if (line[j] !== 0) continue;
      const c = covered[j]!;
      if (c === 0) out[j] = 2;
      else if (exact && c === total) out[j] = 1;
    }
    return { line: out, total, exact, covered };
  }

  solveLine(li: number, cp: number): boolean {
    const clues = this.lineClues(li), len = this.lineLen(li);
    const line = this.sLine.length >= len ? this.sLine : (this.sLine = new Int8Array(len + 1));
    this.lineCells(li, line);
    const key = String.fromCharCode(...line.subarray(0, len));
    let cache = this.memo[li];
    if (!cache) { cache = new Map(); this.memo[li] = cache; }
    let res = cache.get(key);
    if (res === undefined) {
      res = this.lineDP(clues, line, len);
      if (cache.size >= MEMO_CAP) cache.clear(); // bound memory: the container gives 512 MB
      cache.set(key, res);
      this.misses++;
      this.budget.spend(len * (clues.length + 6));
    } else {
      this.budget.spend(2); // memo hits still cost: the search always makes measurable progress
    }
    this.solves++;
    if (res === null) return false;
    this.last[li] = res;
    this.putLine(li, res.line, cp);
    return true;
  }

  markDirty(li: number) {
    if (!this.dirty[li]) {
      this.dirty[li] = true;
      this.queue.push(li);
      if (this.queue.length > 262144 && this.head > 131072) { this.queue = this.queue.slice(this.head); this.head = 0; }
    }
  }

  markCellDirty(cellIdx: number) {
    this.markDirty(Math.floor(cellIdx / this.w));
    this.markDirty(this.h + (cellIdx % this.w));
  }

  /** Enumerate up to maxN full line assignments (1/2 per cell) consistent with known cells;
      deterministic order by block start positions. Only complete when maxN >= the true count. */
  enumLine(clues: number[], line: Int8Array, n: number, maxN: number): Int8Array[] {
    const m = clues.length;
    const es = new Int32Array(n + 1);
    for (let j = 0; j < n; j++) es[j + 1] = es[j]! + (line[j] === 2 ? 1 : 0);
    const res: Int8Array[] = [];
    const row = new Int8Array(n); row.fill(2);
    const starts: number[] = new Array(m).fill(-1);
    const firstUncov = (i: number): number => {
      outer: for (let j = 0; j < n; j++) {
        if (line[j] !== 1) continue;
        for (let b = 0; b < i; b++) if (j >= starts[b]! && j < starts[b]! + clues[b]!) continue outer;
        return j;
      }
      return -1;
    };
    const place = (i: number, lo: number): boolean => {
      if (res.length >= maxN) return false;
      if (i === m) {
        if (firstUncov(m) >= 0) return true;
        row.fill(2);
        for (let b = 0; b < m; b++) for (let j = starts[b]!; j < starts[b]! + clues[b]!; j++) row[j] = 1;
        res.push(Int8Array.from(row));
        return true;
      }
      const L = clues[i]!;
      const uncov = firstUncov(i);
      if (uncov >= 0 && uncov < lo) return true; // leftmost known-filled can no longer be covered
      let hi = n - L;
      if (uncov >= 0 && uncov < hi) hi = uncov; // this block must start no later than the uncovered filled cell
      // remaining blocks need total space
      let rest = 0;
      for (let b = i + 1; b < m; b++) rest += clues[b]! + 1;
      if (hi + L + rest > n + 1) { /* looser bound: allow last block to end at n */ }
      for (let s = lo; s <= hi; s++) {
        if (s + L - 1 + rest > n) break;
        if (es[s + L]! - es[s]! !== 0) continue; // no known-empty inside a block
        starts[i] = s;
        if (!place(i + 1, s + L + 1)) { starts[i] = -1; return false; }
      }
      starts[i] = -1;
      return true;
    };
    place(0, 0);
    return res;
  }

  /** 64-bit-ish hash of the grid for the failed-state memo (collision can only cost a missed
      solution on one branch, never a wrong answer; two independent mixed streams). */
  gridHash(): string {
    const g = this.grid;
    let a = 0x9e3779b9, b = 0x85ebca6b;
    for (let i = 0; i < g.length; i++) {
      const v = g[i]! * (i + 1);
      a = Math.imul(a ^ v, 0x27d4eb2d);
      b = Math.imul(b + v, 0x165667b1) ^ (a >>> 11);
    }
    return a + ':' + b;
  }

  /** Propagate to a fixed point, trailing changes past cp. 1 = solved; 0 = stuck (consistent,
      unknowns remain); -1 = contradiction (trail already undone to cp). */
  propagate(cp: number, stopAtSolves = Infinity): number {
    while (this.head < this.queue.length) {
      if (this.solves >= stopAtSolves) return 0; // capped trial: treat as inconclusive-but-alive
      const li = this.queue[this.head++]!;
      this.dirty[li] = false;
      const before = this.changes;
      const ok = this.solveLine(li, cp);
      if (!ok) { this.undoTo(cp); return -1; }
      void before;
    }
    return this.solved() ? 1 : 0;
  }

  solved(): boolean {
    const g = this.grid;
    for (let i = 0; i < g.length; i++) if (g[i] === 0) return false;
    return true;
  }

  unknownCount(li: number): number {
    const len = this.lineLen(li), g = this.grid;
    let u = 0;
    if (li < this.h) { const b = li * this.w; for (let x = 0; x < this.w; x++) if (g[b + x] === 0) u++; }
    else { const c = li - this.h; for (let y = 0; y < this.h; y++) if (g[y * this.w + c] === 0) u++; }
    return u;
  }

  /** The unresolved line with the fewest arrangements (exact counts preferred over capped). */
  pickLine(): number {
    let best = -1, bestTotal = Infinity, bestExact = false, bestUnk = Infinity;
    for (let li = 0; li < this.h + this.w; li++) {
      const res = this.last[li];
      if (!res || res.total <= 1) continue;
      const unk = this.unknownCount(li);
      if (unk === 0) continue;
      const better =
        (res.exact && !bestExact) ||
        (res.exact === bestExact && (res.total < bestTotal || (res.total === bestTotal && unk < bestUnk)));
      if (better) { best = li; bestTotal = res.total; bestExact = res.exact; bestUnk = unk; }
    }
    if (best < 0) {
      for (let li = 0; li < this.h + this.w; li++) {
        const u = this.unknownCount(li);
        if (u > 0 && u < bestUnk) { best = li; bestUnk = u; }
      }
    }
    return best;
  }

  /** Throwaway trial: set a cell, propagate (optionally capped line-solves), measure forcing,
      then undo everything the trial did. */
  trial(cellIdx: number, v: 1 | 2, cap = Infinity): { contra: boolean; gain: number } {
    this.probes++;
    const t = this.trail.length;
    const capStart = this.solves;
    const old = this.grid[cellIdx]!;
    this.trail.push((cellIdx << 2) | old);
    this.grid[cellIdx] = v;
    this.markCellDirty(cellIdx);
    const before = this.changes;
    let st: number;
    try { st = this.propagate(t, capStart + cap); } catch (e) { this.undoTo(t); throw e; }
    const gain = this.changes - before;
    // on contradiction propagate already undid to t (dropping the trial push too)
    if (st !== -1) this.undoTo(t);
    if (st === -1) return { contra: true, gain: -1 };
    return { contra: false, gain: st === 1 ? gain + 1e7 : gain };
  }

  search(): boolean {
    const cp = this.trail.length;
    if (VERBOSE && (this.solves & 0xffff) < 512) console.log(`  [f depth-trail=${cp} solves=${this.solves} probes=${this.probes} guesses=${this.guesses} commits=${this.commits} left=${this.budget.left}]`);
    for (;;) {
      const st = this.propagate(cp);
      if (st === 1) return true;
      if (st === -1) return false;
      if (this.budget.left <= 0) throw new Error('BUDGET');

      let best = this.pickLine();
      if (best < 0) { this.undoTo(cp); return false; }
      if (!this.solveLine(best, this.trail.length)) { this.undoTo(cp); return false; }
      const res = this.last[best]!;
      const len = this.lineLen(best);
      const line = new Int8Array(len);
      this.lineCells(best, line);

      // Complete-enumeration branching: pin the whole line per child (stronger propagation,
      // fewer nodes than cell splits). Only when the enumeration covers every arrangement.
      if (res.exact && res.total <= ENUM_MAX) {
        const sols = this.enumLine(this.lineClues(best), line, len, ENUM_MAX);
        if (sols.length === res.total) {
          // rank children by line posterior likelihood: sum of p(filled) over their filled cells
          const probs = new Float64Array(len);
          for (let j = 0; j < len; j++) probs[j] = res.covered[j]! / res.total;
          const scoreOf = (sol: Int8Array) => {
            let s = 0;
            for (let j = 0; j < len; j++) if (sol[j] === 1) s += probs[j]!;
            return s;
          };
          const ranked = sols.map((sol, idx) => ({ sol, idx, s: scoreOf(sol) }));
          ranked.sort((a, b) => b.s - a.s || a.idx - b.idx);
          const hk = this.gridHash();
          for (const { sol } of ranked) {
            this.guesses++;
            this.budget.spend(800); // guesses carry backtracking overhead
            if (this.guesses > this.guessCap) throw new Error('CAPPED');
            const cp2 = this.trail.length;
            this.putLine(best, sol, cp2);
            this.budget.spend(len + 4);
            if (this.search()) return true;
            this.undoTo(cp2);
            if (this.budget.left <= 0) throw new Error('BUDGET');
          }
          if (this.failed.size < FAILED_CAP) this.failed.add(hk);
          this.undoTo(cp);
          return false;
        }
      }

      const hk = this.gridHash();
      if (this.failed.has(hk)) { this.undoTo(cp); return false; }

      // candidate cells: the most ambiguous unknown cells of the chosen line
      const cands: { j: number; p: number }[] = [];
      for (let j = 0; j < len; j++) {
        if (line[j] !== 0) continue;
        const p = res.exact && res.total > 0 ? res.covered[j]! / res.total : 0.5;
        cands.push({ j, p });
      }
      if (cands.length === 0) { this.undoTo(cp); return false; }
      // Skewed cells first: at a line fixed point a cell strongly implied one way (p near 0/1)
      // is the one whose likely value contradicts in the other direction, i.e. probeable.
      cands.sort((a, b) => Math.abs(b.p - 0.5) - Math.abs(a.p - 0.5) || a.j - b.j);
      const k = PROBE_ALL ? cands.length : Math.min(PROBE_CANDS, cands.length);

      // Probe the line's cells (pbnsolve-style, depth-capped): for each candidate try the
      // less-likely value then the more-likely one; any contradiction forces the other value,
      // which we commit inside this frame without branching. With no forcing left, the best
      // survivor becomes the branch cell.
      let commitCell = -1, commitVal: 1 | 2 = 1;
      let bestCell = -1, bestVal: 1 | 2 = 1, bestAlt: 1 | 2 = 2, bestScore = -1;
      for (let ci = 0; ci < k; ci++) {
        const j = cands[ci]!.j;
        const p = cands[ci]!.p;
        const likely: 1 | 2 = p >= 0.5 ? 1 : 2;
        const other: 1 | 2 = likely === 1 ? 2 : 1;
        const cellIdx = best < this.h ? best * this.w + j : j * this.w + (best - this.h);
        const tA = this.trial(cellIdx, other, PROBE_CAP);
        if (tA.contra) { commitCell = cellIdx; commitVal = likely; break; }
        const tB = this.trial(cellIdx, likely, PROBE_CAP);
        if (tB.contra) { commitCell = cellIdx; commitVal = other; break; }
        const amb = 1 - Math.abs(p - 0.5) * 2;
        const score = tA.gain + tB.gain + amb * 2;
        if (score > bestScore) {
          bestScore = score; bestCell = cellIdx;
          bestVal = tA.gain >= tB.gain ? other : likely;
          bestAlt = bestVal === 1 ? 2 : 1;
        }
      }
      if (bestCell < 0 && commitCell < 0) { this.undoTo(cp); return false; }
      if (commitCell >= 0) {
        this.commits++;
        const old = this.grid[commitCell]!;
        this.trail.push((commitCell << 2) | old);
        this.grid[commitCell] = commitVal;
        this.markCellDirty(commitCell);
        this.budget.spend(2);
        continue; // re-propagate with the committed cell; loop keeps depth flat
      }
      let branchCell = bestCell, branchVal: 1 | 2 = bestVal, branchAlt: 1 | 2 = bestAlt;
      if (this.fillFirst) branchVal = 1, branchAlt = 2;
      if (this.flipValue) { const t = branchVal; branchVal = branchAlt; branchAlt = t; }

      for (const v of [branchVal, branchAlt]) {
        this.guesses++;
        this.budget.spend(800); // guesses carry backtracking overhead
        if (this.guesses > this.guessCap) throw new Error('CAPPED');
        const cp2 = this.trail.length;
        const old = this.grid[branchCell]!;
        this.trail.push((branchCell << 2) | old);
        this.grid[branchCell] = v;
        this.markCellDirty(branchCell);
        this.budget.spend(3);
        if (this.search()) return true;
        this.undoTo(cp2);
        if (this.budget.left <= 0) throw new Error('BUDGET');
      }
      if (this.failed.size < FAILED_CAP) this.failed.add(hk);
      this.undoTo(cp);
      return false;
    }
  }

  undoTo(cp: number) {
    while (this.trail.length > cp) {
      const t = this.trail.pop()!;
      this.grid[t >> 2] = (t & 3) as 0 | 1 | 2;
      this.changes++;
    }
  }
}

function verify(p: Puz, grid: Int8Array): boolean {
  const clueOf = (cells: number[]) => {
    const out: number[] = []; let run = 0;
    for (const c of cells) { if (c === 1) run++; else if (run > 0) { out.push(run); run = 0; } }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]!);
  for (let y = 0; y < p.height; y++) {
    const cells: number[] = [];
    for (let x = 0; x < p.width; x++) cells.push(grid[y * p.width + x]!);
    if (!same(clueOf(cells), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.width; x++) {
    const cells: number[] = [];
    for (let y = 0; y < p.height; y++) cells.push(grid[y * p.width + x]!);
    if (!same(clueOf(cells), p.cols[x]!)) return false;
  }
  return true;
}

// ---- Greedy-schedule simulated annealing (GS+SA) phase ----
// Penalties per line; moves are targeted at violated lines: toggle a cell that extends/
// shrinks a run, merges two runs across a one-cell gap, or splits an over-long run.
// Single deterministic loop charged to the shared budget; solved grid only accepted
// after the exact verifier passes.
class SA {
  p: Puz; w: number; h: number; g: Uint8Array; rc: Int32Array; cc: Int32Array;
  tot = 0; seed: number; budget: Budget;
  rowBuf: Uint8Array; colBuf: Uint8Array;
  constructor(p: Puz, budget: Budget, seed: number) {
    this.p = p; this.w = p.width; this.h = p.height; this.budget = budget; this.seed = seed >>> 0 || 7;
    this.g = new Uint8Array(p.width * p.height);
    this.rc = new Int32Array(p.height); this.cc = new Int32Array(p.width);
    this.rowBuf = new Uint8Array(p.width); this.colBuf = new Uint8Array(p.height);
  }
  rnd(): number {
    let s = this.seed;
    s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; this.seed = s;
    return s / 4294967296;
  }
  penRow(y: number): number {
    const clue = this.p.rows[y]!;
    let runs = 0, run = 0, pen = 0;
    const base = y * this.w;
    const tally = (L: number) => {
      const c = clue[runs];
      if (c === undefined || L !== c) pen += 2 * Math.abs(L - (c ?? L + 1)) + 4;
      runs++;
    };
    for (let x = 0; x < this.w; x++) {
      if (this.g[base + x]) run++;
      else if (run) { tally(run); run = 0; }
    }
    if (run) tally(run);
    for (let k = runs; k < clue.length; k++) pen += 2 * clue[k]! + 4;
    return pen;
  }
  penCol(x: number): number {
    const clue = this.p.cols[x]!;
    let runs = 0, run = 0, pen = 0;
    const tally = (L: number) => {
      const c = clue[runs];
      if (c === undefined || L !== c) pen += 2 * Math.abs(L - (c ?? L + 1)) + 4;
      runs++;
    };
    for (let y = 0; y < this.h; y++) {
      if (this.g[y * this.w + x]) run++;
      else if (run) { tally(run); run = 0; }
    }
    if (run) tally(run);
    for (let k = runs; k < clue.length; k++) pen += 2 * clue[k]! + 4;
    return pen;
  }
  init(seedGrid: Uint8Array | null, density: number) {
    let t = 0;
    for (let i = 0; i < this.g.length; i++) {
      this.g[i] = seedGrid ? seedGrid[i]! : (this.rnd() < density ? 1 : 0);
    }
    for (let y = 0; y < this.h; y++) { this.rc[y] = this.penRow(y); t += this.rc[y]!; }
    for (let x = 0; x < this.w; x++) { this.cc[x] = this.penCol(x); t += this.cc[x]!; }
    this.tot = t;
  }
  // evaluate one toggle set (1-2 cells given as [y,x] pairs); returns delta or NaN
  toggleDeltas(cells: [number, number][]): number {
    let d = 0;
    for (const [y, x] of cells) this.g[y * this.w + x] ^= 1;
    const seen = new Set<number>();
    for (const [y, x] of cells) {
      if (!seen.has(y)) { d += this.penRow(y) - this.rc[y]!; seen.add(y); }
      if (!seen.has(-1 - x)) { d += this.penCol(x) - this.cc[x]!; seen.add(-1 - x); }
    }
    for (const [y, x] of cells) this.g[y * this.w + x] ^= 1;
    return d;
  }
  apply(cells: [number, number][]) {
    const rows = new Set<number>(), cols = new Set<number>();
    for (const [y, x] of cells) {
      this.g[y * this.w + x] ^= 1;
      rows.add(y); cols.add(x);
    }
    let t = this.tot;
    for (const y of rows) t += this.penRow(y) - this.rc[y]!, this.rc[y] = this.penRow(y);
    for (const x of cols) t += this.penCol(x) - this.cc[x]!, this.cc[x] = this.penCol(x);
    this.tot = t;
  }
  // propose targeted moves on up to few violated lines; returns best (delta, cells)
  propose(): [number, [number, number][]] {
    const { w, h } = this;
    let bestD = 1e18, bestCells: [number, number][] = [];
    for (let pick = 0; pick < 8; pick++) {
      if (this.rnd() < 0.5) {
        let y = (this.rnd() * h) | 0;
        for (let q = 0; q < 3; q++) { const y2 = (this.rnd() * h) | 0; if (this.rc[y2]! > this.rc[y]!) y = y2; }
        this.movesOnLine(true, y);
      } else {
        let x = (this.rnd() * w) | 0;
        for (let q = 0; q < 3; q++) { const x2 = (this.rnd() * w) | 0; if (this.cc[x2]! > this.cc[x]!) x = x2; }
        this.movesOnLine(false, x);
      }
    }
    // evaluate proposals
    for (const cells of this.proposals) {
      const d = this.toggleDeltas(cells);
      if (d < bestD) { bestD = d; bestCells = cells; }
    }
    this.proposals.length = 0;
    return [bestD, bestCells];
  }
  proposals: [number, number][][] = [];
  // generate moves targeting violated structure of one line
  movesOnLine(isRow: boolean, idx: number) {
    const { w, h, g } = this;
    const n = isRow ? w : h;
    const at = (i: number) => [isRow ? idx : i, isRow ? i : idx] as [number, number];
    const val = (i: number) => g[(isRow ? idx : i) * w + (isRow ? i : idx)]!;
    const clue = isRow ? this.p.rows[idx]! : this.p.cols[idx]!;
    // run list
    const starts: number[] = [], lens: number[] = [];
    for (let i = 0; i < n; i++) {
      if (val(i)) {
        const s = i; let L = 0;
        while (i < n && val(i)) { L++; i++; }
        starts.push(s); lens.push(L); i--;
      }
    }
    // first mismatch index
    let k = 0;
    while (k < clue.length && k < starts.length && lens[k] === clue[k]) k++;
    const bad = k >= clue.length || k >= starts.length || lens[k] !== clue[k];
    const pickK = bad ? k : (this.rnd() * Math.max(1, starts.length)) | 0;
    if (pickK < starts.length) {
      const s = starts[pickK]!, L = lens[pickK]!;
      // extend right
      if (s + L < n) this.proposals.push([at(s + L)]);
      // shrink (remove last cell)
      if (L > 1) this.proposals.push([at(s + L - 1)]);
      // shift left: clear s, set s-1
      if (s > 0) this.proposals.push([at(s), at(s - 1)]);
      // shift right
      if (s + L < n) this.proposals.push([at(s), at(s + L)]);
      // merge with next run across gap
      if (pickK + 1 < starts.length) {
        const s2 = starts[pickK + 1]!;
        if (s2 - (s + L) <= 3) this.proposals.push([at(s + L)]); // fill gap start
      }
    } else {
      // need a new run: light a random empty cell
      const i = (this.rnd() * n) | 0;
      this.proposals.push([at(i)]);
    }
    if (bad && pickK < clue.length && pickK >= starts.length) {
      // missing run entirely: light cell near clue expectation
      const i = (this.rnd() * n) | 0;
      this.proposals.push([at(i)]);
    }
  }
  // one-iteration scratch for move evaluation (allocation-free)
  private cLines: number[] = [];   // signed line ids touched (+y row, -1-x col)
  private cPen: number[] = [];     // recomputed penalties, aligned with cLines
  private cachedPen(lineId: number, row: number, col: number): number {
    for (let i = 0; i < this.cLines.length; i++) if (this.cLines[i] === lineId) return this.cPen[i]!;
    const v = row >= 0 ? this.penRow(row) : this.penCol(col);
    this.cLines.push(lineId); this.cPen.push(v);
    return v;
  }
  // delta of toggling up to 2 cells; grid must already be toggled
  deltaCached(c1: number, c2: number): number {
    let d = 0;
    const w = this.w;
    const y1 = (c1 / w) | 0, x1 = c1 % w;
    d += this.cachedPen(y1, y1, -1) - this.rc[y1]!;
    d += this.cachedPen(-1 - x1, -1, x1) - this.cc[x1]!;
    if (c2 >= 0) {
      const y2 = (c2 / w) | 0, x2 = c2 % w;
      d += this.cachedPen(y2, y2, -1) - this.rc[y2]!;
      d += this.cachedPen(-1 - x2, -1, x2) - this.cc[x2]!;
    }
    return d;
  }
  // propose targeted moves; fills flat arrays mvA/mvB; returns count
  mvcA = new Int32Array(256); mvcB = new Int32Array(256); mvN = 0;
  proposeFast(): number {
    const { w, h } = this;
    this.mvN = 0;
    this.cLines.length = 0; this.cPen.length = 0;
    for (let pick = 0; pick < 6 && this.mvN < 250; pick++) {
      if (this.rnd() < 0.5) {
        let y = (this.rnd() * h) | 0;
        for (let q = 0; q < 3; q++) { const y2 = (this.rnd() * h) | 0; if (this.rc[y2]! > this.rc[y]!) y = y2; }
        this.movesRow(y);
      } else {
        let x = (this.rnd() * w) | 0;
        for (let q = 0; q < 3; q++) { const x2 = (this.rnd() * w) | 0; if (this.cc[x2]! > this.cc[x]!) x = x2; }
        this.movesCol(x);
      }
    }
    // best move (may be uphill; run() applies annealing acceptance)
    let bestI = -1, bestD = 1e18;
    for (let i = 0; i < this.mvN; i++) {
      const a = this.mvcA[i]!, b = this.mvcB[i]!;
      this.g[a] ^= 1; if (b >= 0) this.g[b] ^= 1;
      const d = this.deltaCached(a, b);
      this.g[a] ^= 1; if (b >= 0) this.g[b] ^= 1;
      if (d < bestD) { bestD = d; bestI = i; }
    }
    this.bestDelta = bestI < 0 ? 1 : bestD;
    return bestI;
  }
  bestDelta = 1;
  addMove(a: number, b: number) {
    if (this.mvN < 256) { this.mvcA[this.mvN] = a; this.mvcB[this.mvN] = b; this.mvN++; }
  }
  movesRow(y: number) {
    const { w, g } = this;
    const clue = this.p.rows[y]!;
    const base = y * w;
    const starts: number[] = [], lens: number[] = [];
    for (let x = 0; x < w; x++) if (g[base + x]) { const s = x; let L = 0; while (x < w && g[base + x]) { L++; x++; } starts.push(s); lens.push(L); x--; }
    let k = 0;
    while (k < clue.length && k < starts.length && lens[k] === clue[k]) k++;
    const bad = k >= clue.length || k >= starts.length || lens[k] !== clue[k];
    const kk = bad ? k : (this.rnd() * Math.max(1, starts.length)) | 0;
    if (kk < starts.length) {
      const s = starts[kk]!, L = lens[kk]!;
      if (s + L < w) this.addMove(base + s + L, -1);
      if (L > 1) this.addMove(base + s + L - 1, -1);
      if (s > 0) this.addMove(base + s, base + s - 1);
      if (s + L < w) this.addMove(base + s, base + s + L);
      if (kk + 1 < starts.length && starts[kk + 1]! - (s + L) <= 4) this.addMove(base + s + L, -1);
      if (L > 2) { const mid = s + ((L / 2) | 0); this.addMove(base + mid, -1); } // split
    } else this.addMove(base + ((this.rnd() * w) | 0), -1);
    if (bad && kk >= starts.length && kk < clue.length) this.addMove(base + ((this.rnd() * w) | 0), -1);
  }
  movesCol(x: number) {
    const { w, h, g } = this;
    const clue = this.p.cols[x]!;
    const starts: number[] = [], lens: number[] = [];
    for (let y = 0; y < h; y++) if (g[y * w + x]) { const s = y; let L = 0; while (y < h && g[y * w + x]) { L++; y++; } starts.push(s); lens.push(L); y--; }
    let k = 0;
    while (k < clue.length && k < starts.length && lens[k] === clue[k]) k++;
    const bad = k >= clue.length || k >= starts.length || lens[k] !== clue[k];
    const kk = bad ? k : (this.rnd() * Math.max(1, starts.length)) | 0;
    if (kk < starts.length) {
      const s = starts[kk]!, L = lens[kk]!;
      if (s + L < h) this.addMove((s + L) * w + x, -1);
      if (L > 1) this.addMove((s + L - 1) * w + x, -1);
      if (s > 0) this.addMove(s * w + x, (s - 1) * w + x);
      if (s + L < h) this.addMove(s * w + x, (s + L) * w + x);
      if (kk + 1 < starts.length && starts[kk + 1]! - (s + L) <= 4) this.addMove((s + L) * w + x, -1);
      if (L > 2) this.addMove((s + ((L / 2) | 0)) * w + x, -1);
    } else this.addMove(((this.rnd() * h) | 0) * w + x, -1);
    if (bad && kk >= starts.length && kk < clue.length) this.addMove(((this.rnd() * h) | 0) * w + x, -1);
  }
  applyFast(i: number) {
    const a = this.mvcA[i]!, b = this.mvcB[i]!;
    this.g[a] ^= 1; if (b >= 0) this.g[b] ^= 1;
    const y1 = (a / this.w) | 0, x1 = a % this.w;
    this.rc[y1] = this.penRow(y1); this.cc[x1] = this.penCol(x1);
    if (b >= 0) {
      const y2 = (b / this.w) | 0, x2 = b % this.w;
      this.rc[y2] = this.penRow(y2); this.cc[x2] = this.penCol(x2);
    }
    let t = 0;
    for (let y = 0; y < this.h; y++) t += this.rc[y]!;
    for (let x = 0; x < this.w; x++) t += this.cc[x]!;
    this.tot = t;
  }
  run(maxIters: number, T0: number): boolean {
    for (let it = 0; it < maxIters && this.tot > 0; it++) {
      if (this.budget.left <= 0) return false;
      this.budget.spend(4);
      const T = 2 + (T0 - 2) * Math.pow(1 - it / maxIters, 3);
      const i = this.proposeFast();
      if (i < 0) continue;
      const d = this.bestDelta;
      if (d <= 0 || this.rnd() < Math.exp(-d / T)) this.applyFast(i);
      if (this.tot === 0 && verify(this.p, this.g as unknown as Int8Array)) return true;
    }
    return this.tot === 0 && verify(this.p, this.g as unknown as Int8Array);
  }
}

/** Phases (all bounded by deterministic work counts, never the clock):
 *  A) DFS with a per-mode guess cap — solves most instances outright;
 *  B) BP alternating projections with annealed noise — strong on dense large ones;
 *  C) repair DFS seeded from the BP plateau (cells on valid lines pinned);
 *  D) remaining DFS restart modes. Shared Budget is a global backstop. */
function solveInstance(p: Puz, shared: Budget): { grid: Int8Array; ok: boolean; info: string } {
  const tStart = Date.now();
  let best: Solver | null = null;
  const area = p.width * p.height;
  const cap = area > 3000 ? 8000 : 15000;
  const dfs = (modes: [boolean, boolean][], initGrid: Int8Array | null, shareFrac: number, gCap: number): { grid: Int8Array; ok: boolean; info: string } | null => {
    const share = new Share(shared, Math.max(50_000, Math.floor(shared.left * shareFrac)));
    for (const [flip, fill] of modes) {
      if (share.left <= 0) break;
      const s = new Solver(p, share, flip, fill, initGrid);
      s.guessCap = gCap;
      try {
        if (s.search() && verify(p, s.grid)) {
          return { grid: s.grid, ok: true, info: `dfs flip=${flip} fill=${fill} solves=${s.solves} probes=${s.probes} guesses=${s.guesses}` };
        }
      } catch (e) {
        if ((e as Error).message !== 'BUDGET' && (e as Error).message !== 'CAPPED') throw e;
      }
      if (!best || s.changes > best.changes) best = s;
    }
    return null;
  };
  const small: [boolean, boolean][] = [[false, false], [true, false]];
  const r1 = dfs(small, null, area < 2000 ? 1.0 : 0.15, cap);
  if (r1) return r1;
  // BP phase
  let hs = 2166136261;
  for (const r of p.rows) for (const v of r) hs = Math.imul(hs ^ v, 16777619);
  for (const c of p.cols) for (const v of c) hs = Math.imul(hs ^ v, 16777619);
  const bp = new BP(new Share(shared, Math.max(500_000, Math.floor(shared.left * 0.35))), hs);
  const attempts = Math.max(2, Math.min(30, Math.floor(bp.budget.left / 2_000_000)));
  const plan: (Int8Array | null | 'warm')[] = [(best ? best.grid : null), null];
  for (let a = 0; a < attempts && shared.left > 500_000; a++) {
    try {
      const init = a < plan.length ? plan[a] : 'warm';
      const won = a < plan.length ? bp.attempt(init, 250) : bp.decimate('warm', 400, 3);
      if (VERBOSE) console.log(`  [bp attempt=${a} ${Date.now() - tStart}ms won=${won} dist=${bp.bestDist} left=${shared.left}]`);
      if (won) {
        const g = new Int8Array(area);
        g.set(bp.grid);
        return { grid: g, ok: true, info: `bp attempt=${a}` };
      }
    } catch (e) {
      if ((e as Error).message !== 'BUDGET') throw e;
    }
  }
  // SA phase: greedy-schedule annealing seeded from the BP plateau (best available grid)
  {
    const saShare = new Share(shared, Math.max(300_000, Math.floor(shared.left * 0.45)));
    const saSeed = (hs ^ 0x5bd1e995) >>> 0;
    const sa = new SA(p, saShare, saSeed);
    let density = 0;
    for (const r of p.rows) for (const v of r) density += v;
    density = Math.min(0.95, Math.max(0.05, density / area));
    const saAttempts = Math.max(1, Math.min(3, Math.floor(saShare.left / 1_500_000)));
    for (let a = 0; a < saAttempts && saShare.left > 200_000; a++) {
      const seedGrid = a === 0 && bp.bestDist < 1e9 ? (Uint8Array.from(bp.bestGrid))
        : a === 1 && best ? Int8ArrayfromU8(best.grid) : null;
      sa.init(seedGrid, density);
      const iters = Math.min(80_000, Math.floor(saShare.left / 4));
      try {
        const won = sa.run(iters, 30);
        if (VERBOSE) console.log(`  [sa attempt=${a} ${Date.now() - tStart}ms won=${won} tot=${sa.tot} left=${saShare.left}]`);
        if (won) {
          const g = new Int8Array(area);
          g.set(sa.g);
          return { grid: g, ok: true, info: `sa attempt=${a}` };
        }
        if (a >= 1 && sa.tot < bp.bestDist * 8 && best2Tots(sa.tot)) {
          bp.bestDist = Math.min(bp.bestDist, sa.tot);
        }
      } catch (e) {
        if ((e as Error).message !== 'BUDGET') throw e;
      }
    }
    void Int8ArrayfromU8; void best2Tots;
  }
  function best2Tots(_n: number): boolean { return true; }
  function Int8ArrayfromU8(src: Int8Array): Uint8Array {
    const u = new Uint8Array(src.length);
    for (let i = 0; i < src.length; i++) u[i] = src[i] === 1 ? 1 : 0;
    return u;
  }
  // Repair phase
  if (bp.bestDist < 1e9 && shared.left > 100_000) {
    const { rows: rb, cols: cb } = bp.badMask();
    const pin = new Int8Array(area);
    let pinned = 0;
    for (let y = 0; y < p.height; y++) {
      for (let x = 0; x < p.width; x++) {
        if (!rb[y] && !cb[x]) { pin[y * p.width + x] = bp.bestGrid[y * p.width + x]! ? 1 : 2; pinned++; }
      }
    }
    if (pinned > area * 0.15) {
      const r3 = dfs([[false, false], [true, true], [false, true], [true, false]], pin, 0.3, 3000);
      if (r3) return { ...r3, info: 'repair ' + r3.info };
    }
  }
  // Final DFS restarts
  const r4 = dfs([[false, true], [true, true]], null, 0.9, 6000);
  if (r4) return r4;
  const s = best ?? new Solver(p, shared, false);
  const g = s.grid;
  for (let i = 0; i < g.length; i++) if (g[i] === 0) g[i] = 2;
  return { grid: g, ok: verify(p, g), info: `partial changes=${s.changes} guesses=${s.guesses} bpDist=${bp.bestDist}` };
}

class Share extends Budget {
  parent: Budget;
  constructor(parent: Budget, left: number, deadline?: number) { super(left, deadline === undefined ? parent.deadline : Math.min(parent.deadline, deadline)); this.parent = parent; }
  override spend(n: number) { this.parent.left -= n; super.spend(n); }
}

// ---- Alternating-projection (max-product BP) phase ----
// For large/dense instances where DFS stalls: iteratively project the grid onto
// row-valid patterns maximizing cell agreement (exact DP), then onto column-valid
// ones. Seeded noise in the DP objective (annealed) escapes local optima; the
// result is accepted only if it passes the full clue verifier.
class BP {
  p: Puz; grid: Uint8Array; fixed: Uint8Array; budget: Budget;
  bestGrid: Uint8Array; bestDist = 1e9;
  private seed: number;
  private dp: Float64Array; private bkt: Int32Array;
  private lineBuf: Uint8Array; private pat: Uint8Array; private noise: Float64Array;
  private pref: Float64Array; private eCost: Float64Array;
  constructor(p: Puz, budget: Budget, seed: number) {
    this.p = p; this.budget = budget; this.seed = seed >>> 0 || 1;
    this.grid = new Uint8Array(p.width * p.height);
    this.bestGrid = new Uint8Array(p.width * p.height);
    this.fixed = new Uint8Array(p.width * p.height);
    this.dp = new Float64Array(0); this.bkt = new Int32Array(0);
    this.lineBuf = new Uint8Array(0); this.pat = new Uint8Array(0); this.noise = new Float64Array(0);
  }
  private rnd(): number {
    let s = this.seed;
    s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
    this.seed = s;
    return s / 4294967296;
  }
  private ensure(n: number, m: number) {
    const need = (n + 1) * (m + 1);
    if (this.dp.length < need) { this.dp = new Float64Array(4096); this.bkt = new Int32Array(4096); }
    if (this.lineBuf.length < n) { this.lineBuf = new Uint8Array(n); this.pat = new Uint8Array(n); this.noise = new Float64Array(n); this.pref = new Float64Array(n + 1); this.eCost = new Float64Array(n); }
  }
  // project one line: dp over clue placements maximizing weighted agreement
  private project(idx: number, isRow: boolean, wNoise: number): number {
    const { p, grid, fixed } = this;
    const n = isRow ? p.width : p.height;
    const clues = isRow ? p.rows[idx]! : p.cols[idx]!;
    const m = clues.length, m1 = m + 1;
    this.ensure(n, m);
    const dp = this.dp, bkt = this.bkt, line = this.lineBuf, pat = this.pat, noise = this.noise;
    const pref = this.pref, eCost = this.eCost;
    pref[0] = 0;
    for (let i = 0; i < n; i++) {
      const gi = isRow ? idx * p.width + i : i * p.width + idx;
      line[i] = grid[gi]! & 1;
      const fx = fixed[gi]!;
      noise[i] = fx ? 0 : (this.rnd() - 0.5) * wNoise;
      // cost of assigning cell i the value 1 (filled) and 0 (empty)
      const m1v = (line[i] === 1) ? 1 : 0;
      const m0v = (line[i] === 0) ? 1 : 0;
      pref[i + 1] = pref[i] + (fx ? (m1v ? 60 : 0) : m1v + noise[i]!);
      eCost[i] = fx ? (m0v ? 60 : 0) : m0v + noise[i]!;
    }
    dp.fill(-1e15, 0, (n + 1) * m1);
    dp[0] = 0;
    for (let i = 0; i <= n; i++) {
      const base = i * m1;
      for (let j = 0; j <= m; j++) {
        const v = dp[base + j]!;
        if (v <= -1e14) continue;
        if (i === n) continue;
        // leave cell i empty
        const sc = v + eCost[i]!;
        if (sc > dp[base + m1 + j]!) { dp[base + m1 + j] = sc; bkt[base + m1 + j] = -1; }
        // place clue j at i
        if (j < m) {
          const L = clues[j]!;
          if (i + L <= n) {
            let s = v + pref[i + L]! - pref[i]!;
            if (i + L < n) {
              s += eCost[i + L]!;
              const to = (i + L + 1) * m1 + j + 1;
              if (s > dp[to]!) { dp[to] = s; bkt[to] = i; }
            } else {
              const to = n * m1 + j + 1;
              if (s > dp[to]!) { dp[to] = s; bkt[to] = i; }
            }
          }
        }
      }
    }
    // reconstruct
    pat.fill(0);
    let i = n, j = m;
    while (i > 0 || j > 0) {
      const b = bkt[i * m1 + j]!;
      if (b === -1) i--;
      else if (b >= 0) {
        const L = clues[j - 1]!;
        for (let k = b; k < b + L; k++) pat[k] = 1;
        i = b; j--;
      } else break; // unreachable on feasible clues
    }
    let mism = 0;
    for (let x = 0; x < n; x++) {
      if (isRow) grid[idx * p.width + x] = pat[x]!;
      else grid[x * p.width + idx] = pat[x]!;
    }
    void mism;
    this.budget.spend(n * (m + 2));
    return 0;
  }
  private valid(): boolean {
    return verify(this.p, this.grid as unknown as Int8Array);
  }
  // one annealed attempt; initFrom: solver grid (1/2 fixed, 0 unknown) or null
  attempt(initFrom: Int8Array | null | 'warm', sweeps: number): boolean {
    const { p } = this;
    const total = p.width * p.height;
    let density = 0;
    for (const r of p.rows) for (const v of r) density += v;
    density = Math.min(0.95, Math.max(0.05, density / total));
    if (initFrom === 'warm') {
      for (let i = 0; i < total; i++) {
        this.fixed[i] = 0;
        this.grid[i] = this.bestGrid[i]!;
      }
    } else {
      for (let i = 0; i < total; i++) {
        const v = initFrom ? initFrom[i]! : 0;
        this.fixed[i] = v === 1 || v === 2 ? 1 : 0;
        this.grid[i] = v === 1 ? 1 : v === 2 ? 0 : (this.rnd() < density ? 1 : 0);
      }
    }
    let stall = 0, plateau = 1e9;
    for (let sw = 0; sw < sweeps; sw++) {
      if (this.budget.left <= 0) return false;
      const wN = 5.0 * Math.pow(Math.max(0, 1 - sw / (sweeps * 0.9)), 2);
      for (let y = 0; y < p.height; y++) this.project(y, true, sw < 2 ? 0 : wN);
      for (let x = 0; x < p.width; x++) this.project(x, false, sw < 2 ? 0 : wN);
      const d = this.dist();
      if (d === 0 && this.valid()) return true;
      if (d < plateau) {
        plateau = d; stall = 0;
        if (d < this.bestDist) { this.bestDist = d; this.bestGrid.set(this.grid); }
      } else if (++stall > 45) return false;
    }
    return false;
  }
  // Decimating attempt: alternate annealed projection sweeps with pinning cells whose
  // value has been stable for `holdSweeps` sweeps; a sweep where a line loses all
  // feasible patterns (projection score collapses) triggers plateau return.
  decimate(initFrom: Int8Array | null | 'warm', sweeps: number, holdSweeps: number): boolean {
    const { p } = this;
    const total = p.width * p.height;
    let density = 0;
    for (const r of p.rows) for (const v of r) density += v;
    density = Math.min(0.95, Math.max(0.05, density / total));
    if (initFrom === 'warm') {
      for (let i = 0; i < total; i++) { this.grid[i] = this.bestGrid[i]!; this.fixed[i] = 0; }
    } else if (initFrom) {
      for (let i = 0; i < total; i++) {
        const v = initFrom[i]!;
        this.fixed[i] = v === 1 || v === 2 ? 1 : 0;
        this.grid[i] = v === 1 ? 1 : v === 2 ? 0 : (this.rnd() < density ? 1 : 0);
      }
    } else {
      for (let i = 0; i < total; i++) {
        this.fixed[i] = 0;
        this.grid[i] = this.rnd() < density ? 1 : 0;
      }
    }
    const stable = new Int32Array(total);
    const prev = Uint8Array.from(this.grid);
    let stall = 0, plateau = 1e9, pinnedCount = 0;
    for (let sw = 0; sw < sweeps; sw++) {
      if (this.budget.left <= 0) return false;
      const wN = 3.5 * Math.pow(Math.max(0, 1 - sw / (sweeps * 0.7)), 2);
      for (let y = 0; y < p.height; y++) this.project(y, true, sw < 2 ? 0 : wN);
      for (let x = 0; x < p.width; x++) this.project(x, false, sw < 2 ? 0 : wN);
      // update stability + pin
      for (let i = 0; i < total; i++) {
        if (this.grid[i] === prev[i]!) stable[i] = stable[i]! + 1;
        else { stable[i] = 0; prev[i] = this.grid[i]!; }
        if (!this.fixed[i] && stable[i]! >= holdSweeps) { this.fixed[i] = 1; pinnedCount++; }
      }
      const d = this.dist();
      if (d === 0 && this.valid()) return true;
      if (d < plateau) { plateau = d; stall = 0; if (d < this.bestDist) { this.bestDist = d; this.bestGrid.set(this.grid); } }
      else if (++stall > 30) return false;
    }
    return false;
  }
  // validity mask per line for bestGrid
  badMask(): { rows: Uint8Array; cols: Uint8Array } {
    const { p, bestGrid } = this;
    const rows = new Uint8Array(p.height), cols = new Uint8Array(p.width);
    const chk = (n: number, isRow: boolean, idx: number, clue: number[]): number => {
      let runs = 0, run = 0, ok = 1;
      for (let x = 0; x < n; x++) {
        const c = isRow ? bestGrid[idx * p.width + x]! : bestGrid[x * p.width + idx]!;
        if (c) run++;
        else if (run) { if (run !== clue[runs]) ok = 0; runs++; run = 0; }
      }
      if (run) { if (run !== clue[runs]) ok = 0; runs++; }
      if (runs !== clue.length) ok = 0;
      return 1 - ok;
    };
    for (let y = 0; y < p.height; y++) rows[y] = chk(p.width, true, y, p.rows[y]!);
    for (let x = 0; x < p.width; x++) cols[x] = chk(p.height, false, x, p.cols[x]!);
    return { rows, cols };
  }
  private dist(): number {
    const { p, grid } = this;
    let bad = 0;
    const chk = (n: number, isRow: boolean, idx: number, clue: number[]) => {
      let runs = 0, run = 0, ok = 1;
      for (let x = 0; x < n; x++) {
        const c = isRow ? grid[idx * p.width + x]! : grid[x * p.width + idx]!;
        if (c) run++;
        else if (run) { if (run !== clue[runs]) ok = 0; runs++; run = 0; }
      }
      if (run) { if (run !== clue[runs]) ok = 0; runs++; }
      if (runs !== clue.length) ok = 0;
      bad += 1 - ok;
    };
    for (let y = 0; y < p.height; y++) chk(p.width, true, y, p.rows[y]!);
    for (let x = 0; x < p.width; x++) chk(p.height, false, x, p.cols[x]!);
    return bad;
  }
}


function runAll() {
  const TOTAL_BUDGET = Math.floor(Number(process.env.SOLVER_TOTAL_BUDGET ?? 100_000_000));
  const WALL_MS = Math.floor(Number(process.env.SOLVER_WALL_MS ?? 0));
  const global = new Budget(TOTAL_BUDGET, WALL_MS > 0 ? Date.now() + WALL_MS : Infinity);
  const ids = existsSync(I) ? readdirSync(I).sort() : [];
  let worstMs = 0, okCount = 0;
  const t0 = Date.now();
  // pre-parse so budget shares can be weighted by puzzle area (big boards need
  // super-linearly more work; an even split starves them)
  const puzzles = ids.map((id) => parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
  const areas = puzzles.map((p) => {
    const a = p.width * p.height;
    return Math.pow(a, 1.35); // superlinear weight: search space grows faster than cells
  });
  let areaTotal = areas.reduce((s, v) => s + v, 0);
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i]!;
    const p = puzzles[i]!;
    const t1 = Date.now();
    const remainN = ids.length - i;
    const remainMs = global.deadline - t1;
    const instMs = Math.max(1_500, Math.floor(remainMs / remainN) + Math.floor((remainMs - (remainN - 1) * 1_500) / (2 * remainN)));
    const frac = areaTotal > 0 ? areas[i]! / areaTotal : 1 / remainN;
    areaTotal -= areas[i]!;
    const share = new Share(global, Math.max(100_000, Math.ceil(global.left * frac)), t1 + instMs);
    let grid: Int8Array, ok: boolean, info: string;
    try {
      ({ grid, ok, info } = solveInstance(p, share));
    } catch (e) {
      if ((e as Error).message !== 'BUDGET') throw e;
      grid = new Int8Array(p.width * p.height); ok = false; info = 'budget-exhausted';
    }
    if (ok) okCount++;
    const rows: string[] = [];
    for (let y = 0; y < p.height; y++) {
      let line = '';
      for (let x = 0; x < p.width; x++) line += grid[y * p.width + x] === 1 ? '#' : '.';
      rows.push(line);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
    const ms = Date.now() - t1;
    if (ms > worstMs) worstMs = ms;
    if (VERBOSE) console.log(`${id} ${p.width}x${p.height} ${ok ? 'ok ' : 'FAIL'} ${(ms / 1000).toFixed(2)}s ${info}`);
  }
  if (VERBOSE) console.log(`set ${okCount}/${ids.length} total ${((Date.now() - t0) / 1000).toFixed(2)}s worst ${worstMs}ms budgetLeft ${global.left}`);
}

if (!process.env.SOLVER_LIBRARY) runAll();

export { Solver, parsePuzzle, verify, solveInstance, Budget, BP };
