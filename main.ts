// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
// Node 22, erasable TypeScript only, stdlib only, single file, fully deterministic:
// every budget is counted in work (line solves, DFS nodes, BP sweeps), never in
// wall time, so two runs on the same set write byte-identical outputs.
//
// Method (per puzzle, attempts in order until one verifies):
//  1. Belief propagation over the factor graph (cells are variables, row and
//     column clues are factors; factor->variable messages by forward/backward
//     DP over placements, log domain, clamped and damped), then a repair:
//     take the sign of the marginals as a candidate grid, free every cell of
//     the rows/columns that violate their clue, and finish the residual with
//     exact search (exact line solving + deterministic DFS).
//  2. Same repair with a longer BP run.
//  3. Batched decimation: fix cells in confidence order with exact-propagation
//     checks (a contradicting batch is halved), then DFS the residual.
//  4. BP-guided exact search: branch on the most confident unknown cell
//     (marginals order branching only — nothing is trusted), trying the
//     marginal's sign first, with exact propagation at every node.
//  5. If nothing verifies, write a valid-format all-empty grid (answered, 0 pts).
// The exact line solver is the classic placement DP: a cell is forced when
// only one of filled/empty is feasible in any placement consistent with the
// clue and the known cells.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 2;
const EMPTY = 0;
const FILLED = 1;

// ---- deterministic work budgets (shared by the exact search) ----
let workLeft = 600_000;
const MAX_NODES_PER_ATTEMPT = 3_000;
const BP_MAX_NODES = 50_000;
let nodesThisAttempt = 0;

// ================= exact line solver =================
const pref = new Uint8Array(71 * 36);
const suff = new Uint8Array(72 * 36);
const badFill = new Uint8Array(72);
const badEmpty = new Uint8Array(72);

// Forces every cell whose value is the same in all placements consistent
// with the clue and the known cells. Returns 1 changed, 0 unchanged,
// -1 contradiction, -2 work budget exhausted.
function solveLine(clue: number[], cells: Uint8Array, n: number): number {
  if (--workLeft < 0) return -2;
  const k = clue.length;
  const stride = k + 1;
  badFill[0] = 0;
  badEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    badFill[i + 1] = badFill[i] + (cells[i] === EMPTY ? 1 : 0);
    badEmpty[i + 1] = badEmpty[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const fillable = (s: number, b: number): boolean =>
    badFill[s + b] - badFill[s] === 0;

  // pref[i][j]: first j blocks placed entirely inside cells [0, i).
  pref.fill(0, 0, (n + 1) * stride);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (cells[i - 1] !== FILLED && pref[(i - 1) * stride + j]) v = 1;
      if (j > 0) {
        const b = clue[j - 1]!;
        if (i >= b && fillable(i - b, b)) {
          if (i - b === 0) {
            if (pref[j - 1]) v = 1;
          } else if (cells[i - b - 1] !== FILLED && pref[(i - b - 1) * stride + j - 1]) {
            v = 1;
          }
        }
      }
      pref[i * stride + j] = v;
    }
  }
  if (!pref[n * stride + k]) return -1;

  // suff[i][j]: blocks j..k-1 placed inside cells [i, n), cell i-1 empty (or i==0).
  suff.fill(0, 0, (n + 1) * stride);
  suff[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let v = 0;
      if (cells[i] !== FILLED && suff[(i + 1) * stride + j]) v = 1;
      if (j < k) {
        const b = clue[j]!;
        if (i + b <= n && fillable(i, b)) {
          if (i + b === n) {
            if (suff[n * stride + j + 1]) v = 1;
          } else if (cells[i + b] !== FILLED && suff[(i + b + 1) * stride + j + 1]) {
            v = 1;
          }
        }
      }
      suff[i * stride + j] = v;
    }
  }

  let changed = 0;
  for (let p = 0; p < n; p++) {
    if (cells[p] !== UNKNOWN) continue;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (pref[p * stride + j] && suff[(p + 1) * stride + j]) { canEmpty = true; break; }
    }
    let canFill = false;
    for (let j = 0; j < k && !canFill; j++) {
      const b = clue[j]!;
      const sMin = Math.max(0, p - b + 1);
      const sMax = Math.min(p, n - b);
      for (let s = sMin; s <= sMax; s++) {
        if (s === 0) {
          if (!pref[j]) continue;
        } else if (cells[s - 1] === FILLED || !pref[(s - 1) * stride + j]) {
          continue;
        }
        if (!fillable(s, b)) continue;
        if (s + b === n) {
          if (suff[n * stride + j + 1]) { canFill = true; break; }
        } else if (cells[s + b] !== FILLED && suff[(s + b + 1) * stride + j + 1]) {
          canFill = true; break;
        }
      }
    }
    if (!canEmpty && !canFill) return -1;
    if (!canEmpty) { cells[p] = FILLED; changed = 1; }
    else if (!canFill) { cells[p] = EMPTY; changed = 1; }
  }
  return changed;
}

// Propagate rows/columns to a fixed point. dirtyR/dirtyC are consumed.
// Returns 1 solved, 0 stuck, -1 contradiction, -2 budget exhausted.
function propagate(
  grid: Uint8Array, W: number, H: number,
  rowClues: number[][], colClues: number[][],
  dirtyR: Uint8Array, dirtyC: Uint8Array,
): number {
  const rowLine = new Uint8Array(Math.max(W, H));
  for (;;) {
    let anyChange = 0;
    for (let r = 0; r < H; r++) {
      if (!dirtyR[r]) continue;
      dirtyR[r] = 0;
      const base = r * W;
      for (let c = 0; c < W; c++) rowLine[c] = grid[base + c]!;
      const res = solveLine(rowClues[r]!, rowLine, W);
      if (res < 0) return res;
      if (res === 1) {
        anyChange = 1;
        for (let c = 0; c < W; c++) {
          if (grid[base + c] !== rowLine[c]) {
            grid[base + c] = rowLine[c]!;
            dirtyC[c] = 1;
          }
        }
      }
    }
    for (let c = 0; c < W; c++) {
      if (!dirtyC[c]) continue;
      dirtyC[c] = 0;
      for (let r = 0; r < H; r++) rowLine[r] = grid[r * W + c]!;
      const res = solveLine(colClues[c]!, rowLine, H);
      if (res < 0) return res;
      if (res === 1) {
        anyChange = 1;
        for (let r = 0; r < H; r++) {
          if (grid[r * W + c] !== rowLine[r]) {
            grid[r * W + c] = rowLine[r]!;
            dirtyR[r] = 1;
          }
        }
      }
    }
    if (!anyChange) break;
  }
  for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) return 0;
  return 1;
}

// Deterministic DFS: branch on the first unknown cell of the sparsest line,
// filled first, then empty.
function search(
  grid: Uint8Array, W: number, H: number,
  rowClues: number[][], colClues: number[][],
  dirtyR: Uint8Array, dirtyC: Uint8Array,
): boolean {
  const prop = propagate(grid, W, H, rowClues, colClues, dirtyR, dirtyC);
  if (prop === 1) return true;
  if (prop !== 0) return false;
  if (++nodesThisAttempt > MAX_NODES_PER_ATTEMPT) return false;
  let bestCount = W * H + 1;
  let br = -1;
  let bc = -1;
  for (let r = 0; r < H; r++) {
    let cnt = 0;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) cnt++;
    if (cnt > 0 && cnt < bestCount) { bestCount = cnt; br = r; bc = -1; }
  }
  for (let c = 0; c < W; c++) {
    let cnt = 0;
    for (let r = 0; r < H; r++) if (grid[r * W + c] === UNKNOWN) cnt++;
    if (cnt > 0 && cnt < bestCount) { bestCount = cnt; br = -1; bc = c; }
  }
  if (br >= 0) {
    for (let c = 0; c < W; c++) if (grid[br * W + c] === UNKNOWN) { bc = c; break; }
  } else {
    for (let r = 0; r < H; r++) if (grid[r * W + bc] === UNKNOWN) { br = r; break; }
  }
  for (const v of [FILLED, EMPTY]) {
    const copy = grid.slice();
    copy[br * W + bc] = v;
    const dR = new Uint8Array(H);
    const dC = new Uint8Array(W);
    dR[br] = 1;
    dC[bc] = 1;
    if (search(copy, W, H, rowClues, colClues, dR, dC)) {
      grid.set(copy);
      return true;
    }
    if (workLeft < 0) return false;
  }
  return false;
}

function verify(grid: Uint8Array, W: number, H: number, rowClues: number[][], colClues: number[][]): boolean {
  const line = new Uint8Array(Math.max(W, H));
  const match = (clue: number[], cells: Uint8Array, n: number): boolean => {
    const blocks: number[] = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) { blocks.push(run); run = 0; }
    }
    if (run > 0) blocks.push(run);
    if (blocks.length !== clue.length) return false;
    for (let i = 0; i < blocks.length; i++) if (blocks[i] !== clue[i]) return false;
    return true;
  };
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) line[c] = grid[r * W + c]!;
    if (!match(rowClues[r]!, line, W)) return false;
  }
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) line[r] = grid[r * W + c]!;
    if (!match(colClues[c]!, line, H)) return false;
  }
  return true;
}

// ================= belief propagation =================
const NEG = -1e100;
function logAdd(a: number, b: number): number {
  if (a <= NEG) return b;
  if (b <= NEG) return a;
  if (a < b) { const t = a; a = b; b = t; }
  return a + Math.log1p(Math.exp(b - a));
}

// Factor->variable messages for one line (log odds of filled vs empty,
// cavity: excludes the target cell's own incoming message).
function factorMessages(clue: number[], logA: Float64Array, logB: Float64Array, n: number): Float64Array {
  const k = clue.length;
  const stride = k + 1;
  const F = new Float64Array((n + 1) * stride).fill(NEG);
  const B = new Float64Array((n + 2) * stride).fill(NEG);
  const prefA = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefA[i + 1] = prefA[i] + logA[i];
  F[0] = 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let v = NEG;
      const prev = F[(i - 1) * stride + j];
      if (prev > NEG) v = logAdd(v, prev + logB[i - 1]!);
      if (j > 0) {
        const b = clue[j - 1]!;
        if (i >= b) {
          let base: number;
          if (i - b === 0) base = F[j - 1];
          else {
            const pb = F[(i - b - 1) * stride + j - 1];
            base = pb > NEG ? pb + logB[i - b - 1]! : NEG;
          }
          if (base > NEG) v = logAdd(v, base + (prefA[i] - prefA[i - b]));
        }
      }
      F[i * stride + j] = v;
    }
  }
  B[n * stride + k] = 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let v = NEG;
      const nxt = B[(i + 1) * stride + j];
      if (nxt > NEG) v = logAdd(v, nxt + logB[i]!);
      if (j < k) {
        const b = clue[j]!;
        if (i + b <= n) {
          let base: number;
          if (i + b === n) base = B[n * stride + j + 1];
          else {
            const nb = B[(i + b + 1) * stride + j + 1];
            base = nb > NEG ? nb + logB[i + b]! : NEG;
          }
          if (base > NEG) v = logAdd(v, base + (prefA[i + b] - prefA[i]));
        }
      }
      B[i * stride + j] = v;
    }
  }
  const msg = new Float64Array(n);
  for (let v = 0; v < n; v++) {
    let logW0 = NEG;
    for (let j = 0; j <= k; j++) {
      const a = F[v * stride + j];
      const b = B[(v + 1) * stride + j];
      if (a > NEG && b > NEG) logW0 = logAdd(logW0, a + b);
    }
    let logW1 = NEG;
    for (let j = 0; j < k; j++) {
      const b = clue[j]!;
      const sMin = Math.max(0, v - b + 1);
      const sMax = Math.min(v, n - b);
      for (let s = sMin; s <= sMax; s++) {
        let pre: number;
        if (s === 0) pre = F[j];
        else {
          const pf = F[(s - 1) * stride + j];
          pre = pf > NEG ? pf + logB[s - 1]! : NEG;
        }
        if (pre <= NEG) continue;
        const blockW = prefA[s + b] - prefA[s] - logA[v]!;
        let post: number;
        if (s + b === n) post = B[n * stride + j + 1];
        else {
          const nb = B[(s + b + 1) * stride + j + 1];
          post = nb > NEG ? nb + logB[s + b]! : NEG;
        }
        if (post > NEG) logW1 = logAdd(logW1, pre + blockW + post);
      }
    }
    msg[v] = logW1 - logW0;
  }
  return msg;
}

// Run BP with fixed cells as evidence. Returns marginal log-odds per cell.
function runBP(
  W: number, H: number,
  rowClues: number[][], colClues: number[][],
  fixed: Int8Array, sweeps: number, damping: number,
): Float64Array {
  const rowMsg: Float64Array[] = [];
  const colMsg: Float64Array[] = [];
  for (let r = 0; r < H; r++) rowMsg.push(new Float64Array(W));
  for (let c = 0; c < W; c++) colMsg.push(new Float64Array(H));
  const logA = new Float64Array(Math.max(W, H));
  const logB = new Float64Array(Math.max(W, H));
  for (let sweep = 0; sweep < sweeps; sweep++) {
    let maxDelta = 0;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const f = fixed[r * W + c]!;
        if (f === 1) { logA[c] = 0; logB[c] = NEG; }
        else if (f === 0) { logA[c] = NEG; logB[c] = 0; }
        else {
          const l = colMsg[c]![r]!;
          logA[c] = -Math.log1p(Math.exp(-l));
          logB[c] = -Math.log1p(Math.exp(l));
        }
      }
      const m = factorMessages(rowClues[r]!, logA, logB, W);
      for (let c = 0; c < W; c++) {
        const old = rowMsg[r]![c]!;
        const mc = Math.max(-25, Math.min(25, m[c]!));
        const nw = old + damping * (mc - old);
        rowMsg[r]![c] = nw;
        const d = Math.abs(nw - old);
        if (d > maxDelta) maxDelta = d;
      }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        const f = fixed[r * W + c]!;
        if (f === 1) { logA[r] = 0; logB[r] = NEG; }
        else if (f === 0) { logA[r] = NEG; logB[r] = 0; }
        else {
          const l = rowMsg[r]![c]!;
          logA[r] = -Math.log1p(Math.exp(-l));
          logB[r] = -Math.log1p(Math.exp(l));
        }
      }
      const m = factorMessages(colClues[c]!, logA, logB, H);
      for (let r = 0; r < H; r++) {
        const old = colMsg[c]![r]!;
        const mc = Math.max(-25, Math.min(25, m[r]!));
        const nw = old + damping * (mc - old);
        colMsg[c]![r] = nw;
        const d = Math.abs(nw - old);
        if (d > maxDelta) maxDelta = d;
      }
    }
    if (maxDelta < 1e-6) break;
  }
  const marg = new Float64Array(W * H);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const f = fixed[r * W + c]!;
      if (f === 1) marg[r * W + c] = 1e9;
      else if (f === 0) marg[r * W + c] = -1e9;
      else marg[r * W + c] = rowMsg[r]![c]! + colMsg[c]![r]!;
    }
  }
  return marg;
}

// ================= attempt 1/2: BP + repair =================
function repairAttempt(
  W: number, H: number,
  rowClues: number[][], colClues: number[][],
  sweeps: number, damping: number,
): Uint8Array | null {
  const fixed = new Int8Array(W * H).fill(-1);
  const marg = runBP(W, H, rowClues, colClues, fixed, sweeps, damping);
  const signGrid = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) signGrid[i] = marg[i]! > 0 ? FILLED : EMPTY;
  // rows/columns the candidate violates
  const badRows = new Set<number>();
  const badCols = new Set<number>();
  const line = new Uint8Array(Math.max(W, H));
  const match = (clue: number[], cells: Uint8Array, n: number): boolean => {
    const blocks: number[] = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) { blocks.push(run); run = 0; }
    }
    if (run > 0) blocks.push(run);
    if (blocks.length !== clue.length) return false;
    for (let i = 0; i < blocks.length; i++) if (blocks[i] !== clue[i]) return false;
    return true;
  };
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) line[c] = signGrid[r * W + c]!;
    if (!match(rowClues[r]!, line, W)) badRows.add(r);
  }
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) line[r] = signGrid[r * W + c]!;
    if (!match(colClues[c]!, line, H)) badCols.add(c);
  }
  const grid = new Uint8Array(W * H).fill(UNKNOWN);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (!badRows.has(r) && !badCols.has(c)) grid[r * W + c] = signGrid[r * W + c]!;
    }
  }
  workLeft = 600_000;
  nodesThisAttempt = 0;
  const dR = new Uint8Array(H).fill(1);
  const dC = new Uint8Array(W).fill(1);
  if (search(grid, W, H, rowClues, colClues, dR, dC) && verify(grid, W, H, rowClues, colClues)) {
    return grid;
  }
  return null;
}

// ================= attempt 3: batched decimation =================
function decimateAttempt(
  W: number, H: number,
  rowClues: number[][], colClues: number[][],
): Uint8Array | null {
  const fixed = new Int8Array(W * H).fill(-1);
  const buildGrid = (): Uint8Array => {
    const g = new Uint8Array(W * H).fill(UNKNOWN);
    for (let i = 0; i < W * H; i++) if (fixed[i]! >= 0) g[i] = fixed[i]!;
    return g;
  };
  for (let bpRound = 0; bpRound < 3; bpRound++) {
    const marg = runBP(W, H, rowClues, colClues, fixed, 60, 0.6);
    const order: number[] = [];
    for (let i = 0; i < W * H; i++) if (fixed[i] === -1) order.push(i);
    order.sort((a, b) => Math.abs(marg[b]!) - Math.abs(marg[a]!) || a - b);
    const deferred = new Set<number>();
    let pos = 0;
    let progress = false;
    while (pos < order.length) {
      const batch: number[] = [];
      while (pos < order.length && batch.length < 100) {
        const idx = order[pos++]!;
        if (deferred.has(idx)) continue;
        if (Math.abs(marg[idx]!) < 1.0) continue;
        batch.push(idx);
      }
      if (batch.length === 0) break;
      let cur = batch;
      for (;;) {
        for (const idx of cur) fixed[idx] = marg[idx]! > 0 ? 1 : 0;
        const grid = buildGrid();
        const dR = new Uint8Array(H).fill(1);
        const dC = new Uint8Array(W).fill(1);
        workLeft = 600_000;
        nodesThisAttempt = 0;
        const pr = propagate(grid, W, H, rowClues, colClues, dR, dC);
        if (pr === 1) {
          if (verify(grid, W, H, rowClues, colClues)) return grid;
        } else if (pr === 0) {
          progress = true;
          break;
        } else if (pr === -2) {
          return null;
        }
        // contradiction: unfix the least-confident half of the batch
        cur.sort((a, b) => Math.abs(marg[a]!) - Math.abs(marg[b]!));
        const half = cur.slice(0, Math.max(1, Math.floor(cur.length / 2)));
        for (const idx of half) { fixed[idx] = -1; deferred.add(idx); }
        cur = cur.slice(half.length);
        if (cur.length === 0) break;
      }
    }
    const grid = buildGrid();
    workLeft = 600_000;
    nodesThisAttempt = 0;
    const dR = new Uint8Array(H).fill(1);
    const dC = new Uint8Array(W).fill(1);
    if (search(grid, W, H, rowClues, colClues, dR, dC) && verify(grid, W, H, rowClues, colClues)) {
      return grid;
    }
    if (!progress) break;
  }
  return null;
}

// ================= attempt 4: BP-guided DFS (marginals order branching only) =================
function bpGuidedSearch(
  grid: Uint8Array, W: number, H: number,
  rowClues: number[][], colClues: number[][],
  marg: Float64Array, dirtyR: Uint8Array, dirtyC: Uint8Array,
): boolean {
  const prop = propagate(grid, W, H, rowClues, colClues, dirtyR, dirtyC);
  if (prop === 1) return true;
  if (prop !== 0) return false;
  if (++nodesThisAttempt > BP_MAX_NODES) return false;
  let best = -1;
  let bestAbs = -1;
  for (let i = 0; i < W * H; i++) {
    if (grid[i] === UNKNOWN) {
      const a = Math.abs(marg[i]!);
      if (a > bestAbs) { bestAbs = a; best = i; }
    }
  }
  if (best < 0) return false;
  const br = Math.floor(best / W);
  const bc = best % W;
  const first = marg[best]! > 0 ? FILLED : EMPTY;
  for (const v of [first, 1 - first]) {
    const copy = grid.slice();
    copy[best] = v;
    const dR = new Uint8Array(H);
    const dC = new Uint8Array(W);
    dR[br] = 1;
    dC[bc] = 1;
    if (bpGuidedSearch(copy, W, H, rowClues, colClues, marg, dR, dC)) {
      grid.set(copy);
      return true;
    }
    if (workLeft < 0) return false;
  }
  return false;
}

function bpGuidedAttempt(
  W: number, H: number,
  rowClues: number[][], colClues: number[][],
): Uint8Array | null {
  const fixed = new Int8Array(W * H).fill(-1);
  const marg = runBP(W, H, rowClues, colClues, fixed, 60, 0.6);
  const grid = new Uint8Array(W * H).fill(UNKNOWN);
  workLeft = 600_000;
  nodesThisAttempt = 0;
  const dR = new Uint8Array(H).fill(1);
  const dC = new Uint8Array(W).fill(1);
  if (bpGuidedSearch(grid, W, H, rowClues, colClues, marg, dR, dC) && verify(grid, W, H, rowClues, colClues)) {
    return grid;
  }
  return null;
}

// ================= main =================
function parsePuzzle(text: string): { W: number; H: number; rowClues: number[][]; colClues: number[][] } {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [W, H] = lines[0]!.split(/\s+/).map(Number);
  const parseClue = (s: string): number[] => {
    if (s === '0') return [];
    return s.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]!));
  const colClues: number[][] = [];
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]!));
  return { W: W!, H: H!, rowClues, colClues };
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(inputDir).sort()) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const { W, H, rowClues, colClues } = parsePuzzle(text);
    const solved =
      repairAttempt(W, H, rowClues, colClues, 60, 0.6) ??
      repairAttempt(W, H, rowClues, colClues, 100, 0.6) ??
      decimateAttempt(W, H, rowClues, colClues) ??
      bpGuidedAttempt(W, H, rowClues, colClues);
    const rows: string[] = [];
    for (let r = 0; r < H; r++) {
      let line = '';
      for (let c = 0; c < W; c++) {
        const v = solved ? solved[r * W + c]! : EMPTY;
        line += v === FILLED ? '#' : '.';
      }
      rows.push(line);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
