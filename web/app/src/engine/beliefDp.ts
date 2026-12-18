import { ALPHABET_SIZE, LETTER_CHARS, type PredictedRackTile } from "./types";

const MAX_RACK_K = 7;
const MAX_TILE_MULT = 12;
const NEG_INF = -1e18;

// Precomputed log(n!) for n = 0..127
const LOG_FACT = new Float64Array(128);
for (let n = 1; n < 128; n++) {
  LOG_FACT[n] = LOG_FACT[n - 1] + Math.log(n);
}

function logComb(n: number, k: number): number {
  if (k < 0 || n < 0 || k > n || n >= LOG_FACT.length) return NEG_INF;
  return LOG_FACT[n] - LOG_FACT[k] - LOG_FACT[n - k];
}

/** Exact hypergeometric PMF: P(X = k) when drawing `drawCount` from `totalPool` with `copies` successes. */
export function hypergeomExact(
  totalPool: number,
  copies: number,
  drawCount: number,
  k: number
): number {
  if (k < 0 || k > copies || k > drawCount) return 0;
  if (drawCount - k > totalPool - copies) return 0;
  if (totalPool < drawCount || totalPool < 0 || drawCount < 0) return 0;
  if (drawCount === 0) return k === 0 ? 1 : 0;
  const lp =
    logComb(copies, k) +
    logComb(totalPool - copies, drawCount - k) -
    logComb(totalPool, drawCount);
  if (lp <= -1e15) return 0;
  return Math.max(0, Math.min(1, Math.exp(lp)));
}

/** Exact P(X >= c) under uniform hypergeometric draw of `drawCount` from `totalPool` with `copies` copies. */
export function hypergeomAtLeastC(
  totalPool: number,
  copies: number,
  drawCount: number,
  c: number
): number {
  if (c <= 0) return 1;
  if (c > copies || c > drawCount || totalPool <= 0) return 0;
  const maxK = Math.min(copies, drawCount);
  let sum = 0;
  for (let k = c; k <= maxK; k++) {
    sum += hypergeomExact(totalPool, copies, drawCount, k);
  }
  return Math.max(0, Math.min(1, sum));
}

/** Build the top `oppRackSize` estimated tiles from uniform unseen baseline (also exact when bag == 0). */
export function buildUniformPredictedRack(
  unseen: ArrayLike<number>,
  oppRackSize: number
): PredictedRackTile[] {
  const n = Math.max(0, Math.min(MAX_RACK_K, Math.round(oppRackSize)));
  if (n === 0) return [];
  let uTot = 0;
  const uArr = new Int32Array(ALPHABET_SIZE);
  for (let t = 0; t < ALPHABET_SIZE; t++) {
    const c = Math.max(0, Math.min(MAX_TILE_MULT, Math.round(unseen[t] ?? 0)));
    uArr[t] = c;
    uTot += c;
  }
  if (uTot === 0) return [];
  const targetN = Math.min(n, uTot);
  const candidates: PredictedRackTile[] = [];
  for (let t = 0; t < ALPHABET_SIZE; t++) {
    const maxC = Math.min(uArr[t], targetN);
    for (let c = 1; c <= maxC; c++) {
      const p = hypergeomAtLeastC(uTot, uArr[t], targetN, c);
      candidates.push({
        tile: t,
        ch: LETTER_CHARS[t],
        prob: p,
        uniformProb: p,
        copyIndex: c,
      });
    }
  }
  candidates.sort((a, b) => {
    if (Math.abs(b.prob - a.prob) > 1e-9) return b.prob - a.prob;
    return a.tile - b.tile;
  });
  return candidates.slice(0, targetN);
}

// Precomputed log C(u, c) for u in 0..12, c in 0..7 (-1e18 if c > u)
const LOG_COMB: Float64Array[] = [];
for (let u = 0; u <= MAX_TILE_MULT; u++) {
  const row = new Float64Array(MAX_RACK_K + 1);
  row.fill(NEG_INF);
  for (let c = 0; c <= Math.min(u, MAX_RACK_K); c++) {
    row[c] = LOG_FACT[u] - LOG_FACT[c] - LOG_FACT[u - c];
  }
  LOG_COMB.push(row);
}

export interface LikelyLeaf {
  rackStr: string;
  prob: number;
}

export interface BeliefDpResult {
  /** Exact P(opp holds >= 1 copy of tile t right now), length 27 */
  holdProbs: number[];
  /** Exact P(opp kept >= 1 copy of tile t from last turn), length 27 */
  keepProbs: number[];
  /** Uniform hypergeometric baseline P_unif(opp holds >= 1 copy of tile t), length 27 */
  uniformHoldProbs: number[];
  /** Top oppRackSize predicted tiles sorted descending by exact copy confidence */
  predictedRack: PredictedRackTile[];
  /** Top likely kept leaves (sorted descending by probability) */
  topLeaves: LikelyLeaf[];
  /** Learned uniform-hedge mixture gate pi_0 (0..1) */
  unifGateProb: number;
  /** Number of tiles opponent kept from their last move */
  kKeep: number;
  /** Number of tiles opponent exchanged on their last move */
  kExch: number;
  /** Opponent's current rack size */
  oppRackSize: number;
}

/** Exact hypergeometric probability of drawing >= 1 copy of a letter. */
export function hypergeomAtLeastOne(
  totalPool: number,
  copiesOfLetter: number,
  drawCount: number
): number {
  if (copiesOfLetter <= 0 || drawCount <= 0 || totalPool <= 0) return 0;
  if (drawCount >= totalPool) return 1;
  if (totalPool - copiesOfLetter < drawCount) return 1;
  let pZero = 1.0;
  for (let i = 0; i < drawCount; i++) {
    pZero *= (totalPool - copiesOfLetter - i) / (totalPool - i);
  }
  return Math.max(0, Math.min(1, 1 - pZero));
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function logSumExpPair(a: number, b: number): number {
  if (a <= -1e15) return b;
  if (b <= -1e15) return a;
  const mx = a > b ? a : b;
  return mx + Math.log(Math.exp(a - mx) + Math.exp(b - mx));
}

function buildWPot(
  fFlat: ArrayLike<number>,
  nComp: number,
  unseenClamped: Int32Array,
  kTarget: number,
  logitScale: number
): Float64Array {
  const k1 = kTarget + 1;
  const wPot = new Float64Array(nComp * ALPHABET_SIZE * k1);
  wPot.fill(NEG_INF);
  for (let m = 0; m < nComp; m++) {
    for (let t = 0; t < ALPHABET_SIZE; t++) {
      const u = unseenClamped[t];
      const maxC = Math.min(u, kTarget);
      const lcRow = LOG_COMB[u];
      const fBase = (m * ALPHABET_SIZE + t) * (MAX_RACK_K + 1);
      const wBase = (m * ALPHABET_SIZE + t) * k1;
      for (let c = 0; c <= maxC; c++) {
        wPot[wBase + c] = lcRow[c] + logitScale * fFlat[fBase + c];
      }
    }
  }
  return wPot;
}

function forwardDp(
  wPot: Float64Array,
  nComp: number,
  unseenClamped: Int32Array,
  kTarget: number
): Float64Array {
  const k1 = kTarget + 1;
  const pref = new Float64Array(nComp * (ALPHABET_SIZE + 1) * k1);
  pref.fill(NEG_INF);
  for (let m = 0; m < nComp; m++) {
    pref[m * (ALPHABET_SIZE + 1) * k1 + 0] = 0.0;
    for (let t = 0; t < ALPHABET_SIZE; t++) {
      const maxU = unseenClamped[t];
      const prevOff = (m * (ALPHABET_SIZE + 1) + t) * k1;
      const nextOff = (m * (ALPHABET_SIZE + 1) + t + 1) * k1;
      const wBase = (m * ALPHABET_SIZE + t) * k1;
      for (let j = 0; j <= kTarget; j++) {
        const cMax = Math.min(j, maxU);
        let acc = NEG_INF;
        for (let c = 0; c <= cMax; c++) {
          const val = pref[prevOff + (j - c)] + wPot[wBase + c];
          if (val > -1e15) acc = logSumExpPair(acc, val);
        }
        pref[nextOff + j] = acc;
      }
    }
  }
  return pref;
}

function backwardDp(
  wPot: Float64Array,
  nComp: number,
  unseenClamped: Int32Array,
  kTarget: number
): Float64Array {
  const k1 = kTarget + 1;
  const suff = new Float64Array(nComp * (ALPHABET_SIZE + 1) * k1);
  suff.fill(NEG_INF);
  for (let m = 0; m < nComp; m++) {
    suff[(m * (ALPHABET_SIZE + 1) + ALPHABET_SIZE) * k1 + 0] = 0.0;
    for (let t = ALPHABET_SIZE - 1; t >= 0; t--) {
      const maxU = unseenClamped[t];
      const nextOff = (m * (ALPHABET_SIZE + 1) + t + 1) * k1;
      const curOff = (m * (ALPHABET_SIZE + 1) + t) * k1;
      const wBase = (m * ALPHABET_SIZE + t) * k1;
      for (let j = 0; j <= kTarget; j++) {
        const cMax = Math.min(j, maxU);
        let acc = NEG_INF;
        for (let c = 0; c <= cMax; c++) {
          const val = suff[nextOff + (j - c)] + wPot[wBase + c];
          if (val > -1e15) acc = logSumExpPair(acc, val);
        }
        suff[curOff + j] = acc;
      }
    }
  }
  return suff;
}

function sampleOneFromDp(
  m: number,
  pref: Float64Array,
  wPot: Float64Array,
  unseenClamped: Int32Array,
  kTarget: number,
  rng: () => number,
  outCounts: Uint8Array
): void {
  outCounts.fill(0);
  const k1 = kTarget + 1;
  let rem = kTarget;
  const lp = new Float64Array(MAX_RACK_K + 1);
  for (let t = ALPHABET_SIZE - 1; t >= 0 && rem > 0; t--) {
    const cMax = Math.min(rem, unseenClamped[t]);
    if (cMax <= 0) continue;
    const prevOff = (m * (ALPHABET_SIZE + 1) + t) * k1;
    const wBase = (m * ALPHABET_SIZE + t) * k1;
    let mx = NEG_INF;
    for (let c = 0; c <= cMax; c++) {
      const v = pref[prevOff + (rem - c)] + wPot[wBase + c];
      lp[c] = v;
      if (v > mx) mx = v;
    }
    let pick = 0;
    if (mx <= -1e15) {
      pick = cMax;
    } else {
      let sum = 0;
      for (let c = 0; c <= cMax; c++) {
        lp[c] = lp[c] > -1e15 ? Math.exp(lp[c] - mx) : 0;
        sum += lp[c];
      }
      const r = rng() * sum;
      let acc = 0;
      pick = cMax;
      for (let c = 0; c <= cMax; c++) {
        acc += lp[c];
        if (r <= acc) {
          pick = c;
          break;
        }
      }
    }
    if (pick > 0) {
      outCounts[t] = pick;
      rem -= pick;
    }
  }
}

function sampleOneUniform(
  pool: Uint8Array,
  kTarget: number,
  rng: () => number,
  outCounts: Uint8Array
): void {
  outCounts.fill(0);
  const n = pool.length;
  if (kTarget <= 0 || n < kTarget) return;
  // Partial Fisher-Yates on a small copy
  const idx = new Uint8Array(pool);
  for (let i = 0; i < kTarget; i++) {
    const j = i + Math.floor(rng() * (n - i));
    const tmp = idx[i];
    idx[i] = idx[j];
    idx[j] = tmp;
    outCounts[idx[i]]++;
  }
}

function countsToLeafKey(counts: Uint8Array): string {
  let s = "";
  for (let k = 0; k < counts[0]; k++) s += "?";
  for (let t = 1; t < ALPHABET_SIZE; t++) {
    for (let k = 0; k < counts[t]; k++) s += LETTER_CHARS[t];
  }
  return s;
}

export function computeBeliefMarginalsAndLeaves(params: {
  piLogits: ArrayLike<number>;
  fKeep: ArrayLike<number>;
  fExch: ArrayLike<number> | null;
  unseen: ArrayLike<number>;
  kKeep: number;
  kExch: number;
  oppRackSize: number;
  defensiveEps?: number;
  logitScale?: number;
  useUnifComponent?: boolean;
  seed?: number;
  numSamples?: number;
}): BeliefDpResult {
  const {
    piLogits,
    fKeep,
    fExch,
    unseen,
    kKeep,
    kExch,
    oppRackSize,
    defensiveEps = 0.15,
    logitScale = 1.0,
    useUnifComponent = true,
    seed = 1337,
    numSamples = 512,
  } = params;

  const uClamped = new Int32Array(ALPHABET_SIZE);
  let uTot = 0;
  for (let t = 0; t < ALPHABET_SIZE; t++) {
    const c = Math.max(0, Math.min(MAX_TILE_MULT, Math.round(unseen[t] ?? 0)));
    uClamped[t] = c;
    uTot += c;
  }

  const uniformHoldProbs = new Array<number>(ALPHABET_SIZE);
  for (let t = 0; t < ALPHABET_SIZE; t++) {
    uniformHoldProbs[t] = hypergeomAtLeastOne(uTot, uClamped[t], oppRackSize);
  }

  const nComp = piLogits.length;
  let maxPi = -Infinity;
  for (let m = 0; m < nComp; m++) {
    if (piLogits[m] > maxPi) maxPi = piLogits[m];
  }
  const piProbs = new Float64Array(nComp);
  let piSum = 0;
  for (let m = 0; m < nComp; m++) {
    const e = Math.exp(piLogits[m] - maxPi);
    piProbs[m] = e;
    piSum += e;
  }
  for (let m = 0; m < nComp; m++) {
    piProbs[m] = piSum > 0 ? piProbs[m] / piSum : 1 / Math.max(1, nComp);
  }
  const unifGateProb = useUnifComponent && nComp > 0 ? piProbs[0] : 0;

  // Edge case: nothing kept and nothing exchanged -> pure uniform baseline
  if ((kKeep <= 0 && kExch <= 0) || uTot < kKeep + kExch) {
    return {
      holdProbs: [...uniformHoldProbs],
      keepProbs: new Array<number>(ALPHABET_SIZE).fill(0),
      uniformHoldProbs,
      predictedRack: buildUniformPredictedRack(uClamped, oppRackSize),
      topLeaves: [],
      unifGateProb,
      kKeep,
      kExch,
      oppRackSize,
    };
  }

  const eps = Math.max(0, Math.min(1, defensiveEps));
  const rng = mulberry32(seed);
  const pool = new Uint8Array(uTot);
  let pOff = 0;
  for (let t = 0; t < ALPHABET_SIZE; t++) {
    for (let k = 0; k < uClamped[t]; k++) pool[pOff++] = t;
  }

  const keepProbs = new Array<number>(ALPHABET_SIZE).fill(0);
  const pKeepZero = new Float64Array(ALPHABET_SIZE).fill(1.0);
  // Full exact marginal PMF P(L_t = c) for c = 0..MAX_RACK_K
  const pKeepDist: Float64Array[] = Array.from({ length: ALPHABET_SIZE }, () => {
    const a = new Float64Array(MAX_RACK_K + 1);
    a[0] = 1.0;
    return a;
  });
  const topLeaves: LikelyLeaf[] = [];

  let prefKeep: Float64Array | null = null;
  let wKeep: Float64Array | null = null;

  if (kKeep > 0) {
    wKeep = buildWPot(fKeep, nComp, uClamped, kKeep, logitScale);
    prefKeep = forwardDp(wKeep, nComp, uClamped, kKeep);
    const suffKeep = backwardDp(wKeep, nComp, uClamped, kKeep);
    const k1 = kKeep + 1;

    for (let t = 0; t < ALPHABET_SIZE; t++) {
      const maxL = Math.min(uClamped[t], kKeep);
      const dist = pKeepDist[t];
      dist.fill(0);
      let normSum = 0;
      for (let l = 0; l <= maxL; l++) {
        let pModelL = 0;
        const pUnifL = hypergeomExact(uTot, uClamped[t], kKeep, l);
        for (let m = 0; m < nComp; m++) {
          const logZ = prefKeep[(m * (ALPHABET_SIZE + 1) + ALPHABET_SIZE) * k1 + kKeep];
          if (logZ <= -1e15) {
            pModelL += piProbs[m] * pUnifL;
            continue;
          }
          const wL = wKeep[(m * ALPHABET_SIZE + t) * k1 + l];
          const remJ = kKeep - l;
          const pOffM = (m * (ALPHABET_SIZE + 1) + t) * k1;
          const sOffM = (m * (ALPHABET_SIZE + 1) + t + 1) * k1;
          let conv = NEG_INF;
          for (let j = 0; j <= remJ; j++) {
            const v = prefKeep[pOffM + j] + suffKeep[sOffM + (remJ - j)];
            if (v > -1e15) conv = logSumExpPair(conv, v);
          }
          const logPL = wL + conv - logZ;
          const pL = logPL > -1e15 ? Math.max(0, Math.min(1, Math.exp(logPL))) : 0;
          pModelL += piProbs[m] * pL;
        }
        const blended = Math.max(0, Math.min(1, eps * pUnifL + (1 - eps) * pModelL));
        dist[l] = blended;
        normSum += blended;
      }
      if (normSum > 0) {
        for (let l = 0; l <= maxL; l++) dist[l] /= normSum;
      } else {
        dist[0] = 1.0;
      }
      pKeepZero[t] = dist[0];
      keepProbs[t] = Math.max(0, Math.min(1, 1 - dist[0]));
    }

    // Draw deterministic exact backward-DP samples for Top Likely Kept Leaves
    const nUnif = Math.round(eps * numSamples);
    const nModel = numSamples - nUnif;
    const freq = new Map<string, number>();
    const tmpCounts = new Uint8Array(ALPHABET_SIZE);

    for (let i = 0; i < nUnif; i++) {
      sampleOneUniform(pool, kKeep, rng, tmpCounts);
      const key = countsToLeafKey(tmpCounts);
      freq.set(key, (freq.get(key) ?? 0) + 1);
    }
    const piCdf = new Float64Array(nComp);
    for (let m = 0; m < nComp; m++) {
      piCdf[m] = (m > 0 ? piCdf[m - 1] : 0) + piProbs[m];
    }
    for (let i = 0; i < nModel; i++) {
      const r = rng();
      let mPick = nComp - 1;
      for (let m = 0; m < nComp; m++) {
        if (r <= piCdf[m]) {
          mPick = m;
          break;
        }
      }
      sampleOneFromDp(mPick, prefKeep, wKeep, uClamped, kKeep, rng, tmpCounts);
      const key = countsToLeafKey(tmpCounts);
      freq.set(key, (freq.get(key) ?? 0) + 1);
    }

    const sortedLeaves = Array.from(freq.entries())
      .map(([rackStr, cnt]) => ({ rackStr, prob: cnt / numSamples }))
      .sort((a, b) => b.prob - a.prob)
      .slice(0, 5);
    topLeaves.push(...sortedLeaves);
  }

  // Compute P(opp holds >= c copies of t right now) for all c = 1..min(oppRackSize, u_t)
  const holdProbs = new Array<number>(ALPHABET_SIZE);
  const targetRackN = Math.max(0, Math.min(MAX_RACK_K, Math.min(Math.round(oppRackSize), uTot)));
  const drawK = Math.max(0, targetRackN - kKeep);
  // pHoldGe[t][c] = P(R_t >= c) for c = 1..targetRackN
  const pHoldGe: Float64Array[] = Array.from({ length: ALPHABET_SIZE }, () => new Float64Array(MAX_RACK_K + 1));

  if (kExch <= 0 || !fExch) {
    // Exact closed-form marginalization over fresh draws from remaining bag U - L
    const remPool = Math.max(0, uTot - kKeep);
    for (let t = 0; t < ALPHABET_SIZE; t++) {
      const maxC = Math.min(uClamped[t], targetRackN);
      const distL = pKeepDist[t];
      const maxL = Math.min(uClamped[t], kKeep);
      for (let c = 1; c <= maxC; c++) {
        let pGe = 0;
        for (let l = 0; l <= maxL; l++) {
          if (distL[l] <= 0) continue;
          const needDraw = Math.max(0, c - l);
          const remT = Math.max(0, uClamped[t] - l);
          const pCond = needDraw === 0 ? 1.0 : hypergeomAtLeastC(remPool, remT, drawK, needDraw);
          pGe += distL[l] * pCond;
        }
        pHoldGe[t][c] = Math.max(0, Math.min(1, pGe));
      }
      holdProbs[t] = pHoldGe[t][1];
    }
  } else {
    // Exchange move: opponent drew `drawK` new tiles BEFORE returning `kExch` tiles to bag,
    // so refill pool is `U - L - E`. Condition on exact pKeepDist[t][l] per stratum l so
    // holdProbs[t] >= keepProbs[t] and copy probabilities are monotonically consistent.
    const nSamp = 256;
    const nUnif = Math.round(eps * nSamp);
    const accPZeroDraw = new Float64Array(ALPHABET_SIZE);
    const cntLZero = new Int32Array(ALPHABET_SIZE);
    const accCopyGe: Float64Array[] = Array.from({ length: ALPHABET_SIZE }, () => new Float64Array(MAX_RACK_K + 1));
    const leafC = new Uint8Array(ALPHABET_SIZE);
    const exchC = new Uint8Array(ALPHABET_SIZE);
    const remU = new Int32Array(ALPHABET_SIZE);
    const piCdf = new Float64Array(nComp);
    for (let m = 0; m < nComp; m++) {
      piCdf[m] = (m > 0 ? piCdf[m - 1] : 0) + piProbs[m];
    }
    const remPoolTotal = Math.max(0, uTot - kKeep - kExch);

    for (let s = 0; s < nSamp; s++) {
      if (kKeep > 0) {
        if (s < nUnif || !prefKeep || !wKeep) {
          sampleOneUniform(pool, kKeep, rng, leafC);
        } else {
          const r = rng();
          let mPick = nComp - 1;
          for (let m = 0; m < nComp; m++) {
            if (r <= piCdf[m]) {
              mPick = m;
              break;
            }
          }
          sampleOneFromDp(mPick, prefKeep, wKeep, uClamped, kKeep, rng, leafC);
        }
      } else {
        leafC.fill(0);
      }

      let remTot = 0;
      for (let t = 0; t < ALPHABET_SIZE; t++) {
        const rem = Math.max(0, uClamped[t] - leafC[t]);
        remU[t] = rem;
        remTot += rem;
      }

      if (s < nUnif || remTot < kExch) {
        const remArr = new Uint8Array(remTot);
        let ro = 0;
        for (let t = 0; t < ALPHABET_SIZE; t++) {
          for (let k = 0; k < remU[t]; k++) remArr[ro++] = t;
        }
        sampleOneUniform(remArr, kExch, rng, exchC);
      } else {
        const wEx = buildWPot(fExch, nComp, remU, kExch, logitScale);
        const prefEx = forwardDp(wEx, nComp, remU, kExch);
        const r = rng();
        let mPick = nComp - 1;
        for (let m = 0; m < nComp; m++) {
          if (r <= piCdf[m]) {
            mPick = m;
            break;
          }
        }
        sampleOneFromDp(mPick, prefEx, wEx, remU, kExch, rng, exchC);
      }

      for (let t = 0; t < ALPHABET_SIZE; t++) {
        const l = leafC[t];
        const avail = Math.max(0, uClamped[t] - l - exchC[t]);
        if (l === 0) {
          accPZeroDraw[t] += 1 - hypergeomAtLeastOne(remPoolTotal, avail, drawK);
          cntLZero[t]++;
        }
        const maxC = Math.min(uClamped[t], targetRackN);
        for (let c = 2; c <= maxC; c++) {
          const needDraw = Math.max(0, c - l);
          accCopyGe[t][c] += needDraw === 0 ? 1 : hypergeomAtLeastC(remPoolTotal, avail, drawK, needDraw);
        }
      }
    }
    for (let t = 0; t < ALPHABET_SIZE; t++) {
      const pZeroDrawGivenL0 =
        cntLZero[t] > 0
          ? accPZeroDraw[t] / cntLZero[t]
          : 1 - hypergeomAtLeastOne(remPoolTotal, uClamped[t], drawK);
      const p1 = Math.max(keepProbs[t], Math.min(1, 1 - pKeepZero[t] * pZeroDrawGivenL0));
      holdProbs[t] = p1;
      pHoldGe[t][1] = p1;
      const maxC = Math.min(uClamped[t], targetRackN);
      for (let c = 2; c <= maxC; c++) {
        pHoldGe[t][c] = Math.max(0, Math.min(pHoldGe[t][c - 1], accCopyGe[t][c] / nSamp));
      }
    }
  }

  // Select the top `targetRackN` individual tile copies sorted descending by P(R_t >= copyIndex)
  const copyCandidates: PredictedRackTile[] = [];
  for (let t = 0; t < ALPHABET_SIZE; t++) {
    const maxC = Math.min(uClamped[t], targetRackN);
    for (let c = 1; c <= maxC; c++) {
      copyCandidates.push({
        tile: t,
        ch: LETTER_CHARS[t],
        prob: pHoldGe[t][c],
        uniformProb: hypergeomAtLeastC(uTot, uClamped[t], targetRackN, c),
        copyIndex: c,
      });
    }
  }
  copyCandidates.sort((a, b) => {
    if (Math.abs(b.prob - a.prob) > 1e-9) return b.prob - a.prob;
    return a.tile - b.tile;
  });
  const predictedRack = copyCandidates.slice(0, targetRackN);

  return {
    holdProbs,
    keepProbs,
    uniformHoldProbs,
    predictedRack,
    topLeaves,
    unifGateProb,
    kKeep,
    kExch,
    oppRackSize,
  };
}

export interface BeliefParticleSet {
  numSamples: number;
  /** Flat [numSamples * 27] sampled opponent kept leave counts */
  oppLeaves: Uint8Array;
  /** Optional flat [numSamples * 27] sampled opponent exchanged tile counts (when kExch > 0) */
  oppExchanged: Uint8Array | null;
}

/**
 * Draw `numSamples` uniform-weight (opp_leaves, opp_exchanged?) multiset particles
 * from Zeroberry-Belief v2 using exact backward DP + defensive uniform hedge.
 * Shuffled in unison so Stage 1 / Stage 2 walk disjoint without-replacement slices.
 */
export function sampleBeliefParticles(params: {
  piLogits: ArrayLike<number>;
  fKeep: ArrayLike<number>;
  fExch?: ArrayLike<number> | null;
  unseenCounts: ArrayLike<number>;
  kKeep: number;
  kExch: number;
  numSamples: number;
  defensiveEps?: number;
  logitScale?: number;
  seed?: number;
}): BeliefParticleSet | null {
  const {
    piLogits,
    fKeep,
    fExch = null,
    unseenCounts,
    kKeep: rawKKeep,
    kExch: rawKExch,
    numSamples,
    defensiveEps = 0.15,
    logitScale = 1.0,
    seed = 20261218,
  } = params;

  const N = Math.max(0, Math.floor(numSamples));
  if (N === 0) return null;

  const uClamped = new Int32Array(ALPHABET_SIZE);
  let uTot = 0;
  for (let t = 0; t < ALPHABET_SIZE; t++) {
    const c = Math.max(0, Math.min(MAX_TILE_MULT, Math.round(unseenCounts[t] ?? 0)));
    uClamped[t] = c;
    uTot += c;
  }
  const kKeep = Math.max(0, Math.min(MAX_RACK_K, Math.min(rawKKeep, uTot)));
  const kExch = Math.max(0, Math.min(MAX_RACK_K, Math.min(rawKExch, Math.max(0, uTot - kKeep))));
  if (kKeep === 0 && kExch === 0) return null;

  const nComp = piLogits.length;
  let maxPi = -Infinity;
  for (let m = 0; m < nComp; m++) {
    if (piLogits[m] > maxPi) maxPi = piLogits[m];
  }
  const piProbs = new Float64Array(nComp);
  let piSum = 0;
  for (let m = 0; m < nComp; m++) {
    const e = Math.exp(piLogits[m] - maxPi);
    piProbs[m] = e;
    piSum += e;
  }
  for (let m = 0; m < nComp; m++) {
    piProbs[m] = piSum > 0 ? piProbs[m] / piSum : 1 / Math.max(1, nComp);
  }
  const piCdf = new Float64Array(nComp);
  for (let m = 0; m < nComp; m++) {
    piCdf[m] = (m > 0 ? piCdf[m - 1] : 0) + piProbs[m];
  }
  const eps = Math.max(0, Math.min(1, defensiveEps));
  const nUnif = Math.round(eps * N);
  const rng = mulberry32(seed >>> 0);

  const pool = new Uint8Array(uTot);
  let po = 0;
  for (let t = 0; t < ALPHABET_SIZE; t++) {
    for (let k = 0; k < uClamped[t]; k++) pool[po++] = t;
  }

  let wKeep: Float64Array | null = null;
  let prefKeep: Float64Array | null = null;
  if (kKeep > 0) {
    wKeep = buildWPot(fKeep, nComp, uClamped, kKeep, logitScale);
    prefKeep = forwardDp(wKeep, nComp, uClamped, kKeep);
  }

  const oppLeaves = new Uint8Array(N * ALPHABET_SIZE);
  const oppExchanged = kExch > 0 && fExch ? new Uint8Array(N * ALPHABET_SIZE) : null;
  const tmpLeaf = new Uint8Array(ALPHABET_SIZE);
  const tmpExch = new Uint8Array(ALPHABET_SIZE);
  const remU = new Int32Array(ALPHABET_SIZE);

  for (let s = 0; s < N; s++) {
    const isUnif = s < nUnif;
    if (kKeep > 0) {
      if (isUnif || !prefKeep || !wKeep) {
        sampleOneUniform(pool, kKeep, rng, tmpLeaf);
      } else {
        const r = rng();
        let mPick = nComp - 1;
        for (let m = 0; m < nComp; m++) {
          if (r <= piCdf[m]) {
            mPick = m;
            break;
          }
        }
        sampleOneFromDp(mPick, prefKeep, wKeep, uClamped, kKeep, rng, tmpLeaf);
      }
      oppLeaves.set(tmpLeaf, s * ALPHABET_SIZE);
    }

    if (oppExchanged && fExch && kExch > 0) {
      let remTot = 0;
      for (let t = 0; t < ALPHABET_SIZE; t++) {
        const rem = Math.max(0, uClamped[t] - (kKeep > 0 ? tmpLeaf[t] : 0));
        remU[t] = rem;
        remTot += rem;
      }
      if (isUnif || remTot < kExch) {
        const remArr = new Uint8Array(remTot);
        let ro = 0;
        for (let t = 0; t < ALPHABET_SIZE; t++) {
          for (let k = 0; k < remU[t]; k++) remArr[ro++] = t;
        }
        sampleOneUniform(remArr, Math.min(kExch, remTot), rng, tmpExch);
      } else {
        const wEx = buildWPot(fExch, nComp, remU, kExch, logitScale);
        const prefEx = forwardDp(wEx, nComp, remU, kExch);
        const r = rng();
        let mPick = nComp - 1;
        for (let m = 0; m < nComp; m++) {
          if (r <= piCdf[m]) {
            mPick = m;
            break;
          }
        }
        sampleOneFromDp(mPick, prefEx, wEx, remU, kExch, rng, tmpExch);
      }
      oppExchanged.set(tmpExch, s * ALPHABET_SIZE);
    }
  }

  // Fisher-Yates shuffle particles in unison so Stage 1 & Stage 2 slices are i.i.d. without replacement
  for (let i = N - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    if (j === i) continue;
    const oi = i * ALPHABET_SIZE;
    const oj = j * ALPHABET_SIZE;
    for (let t = 0; t < ALPHABET_SIZE; t++) {
      const tmp = oppLeaves[oi + t];
      oppLeaves[oi + t] = oppLeaves[oj + t];
      oppLeaves[oj + t] = tmp;
      if (oppExchanged) {
        const te = oppExchanged[oi + t];
        oppExchanged[oi + t] = oppExchanged[oj + t];
        oppExchanged[oj + t] = te;
      }
    }
  }

  return { numSamples: N, oppLeaves, oppExchanged };
}
