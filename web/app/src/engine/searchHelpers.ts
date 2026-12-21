import { ALPHABET_SIZE, BOARD_DIM, BOARD_SQUARES } from "./types";
import type { BeliefParticleSet } from "./beliefDp";

/**
 * Exact board square transpose involution `[225]` matching
 * `zeroberry/models/qnet.py::get_transpose_sq_perm`:
 * square `(r, c)` <-> `(c, r)` (`perm[sq] = c * 15 + r`).
 */
export const TRANSPOSE_SQ_PERM: Int32Array = (() => {
  const perm = new Int32Array(BOARD_SQUARES);
  for (let sq = 0; sq < BOARD_SQUARES; sq++) {
    const r = Math.floor(sq / BOARD_DIM);
    const c = sq % BOARD_DIM;
    perm[sq] = c * BOARD_DIM + r;
  }
  return perm;
})();

/**
 * Transpose spatial after-state tensors for exact 2x TTA matching
 * `zeroberry/models/afterstate.py::AfterStateRerankerPolicy._eval_as_batch`:
 *   - `board_tiles`, `board_is_blank`, `newly_placed`: `[K, 225]` permuted by `TRANSPOSE_SQ_PERM`
 *   - `cross_sets`, `cross_scores`, `anchors`: `[K, 225, 2]` permuted by `TRANSPOSE_SQ_PERM` AND H/V channel-flipped!
 * (`playable_cs` is computed inside `zeroberry_as.onnx` from these tensors, so it transposes identically.)
 */
export function transposeAfterstateSpatial(
  K: number,
  bt: Int32Array,
  bb: Int32Array,
  cs: Int32Array,
  csc: Int32Array,
  anc: Int32Array,
  np: Int32Array
): {
  btT: Int32Array;
  bbT: Int32Array;
  csT: Int32Array;
  cscT: Int32Array;
  ancT: Int32Array;
  npT: Int32Array;
} {
  const btT = new Int32Array(K * BOARD_SQUARES);
  const bbT = new Int32Array(K * BOARD_SQUARES);
  const npT = new Int32Array(K * BOARD_SQUARES);
  const csT = new Int32Array(K * BOARD_SQUARES * 2);
  const cscT = new Int32Array(K * BOARD_SQUARES * 2);
  const ancT = new Int32Array(K * BOARD_SQUARES * 2);

  for (let item = 0; item < K; item++) {
    const sqBase = item * BOARD_SQUARES;
    const dirBase = sqBase * 2;
    for (let sq = 0; sq < BOARD_SQUARES; sq++) {
      const srcSq = TRANSPOSE_SQ_PERM[sq];
      btT[sqBase + sq] = bt[sqBase + srcSq];
      bbT[sqBase + sq] = bb[sqBase + srcSq];
      npT[sqBase + sq] = np[sqBase + srcSq];

      const dstD = dirBase + sq * 2;
      const srcD = dirBase + srcSq * 2;
      csT[dstD] = cs[srcD + 1];
      csT[dstD + 1] = cs[srcD];
      cscT[dstD] = csc[srcD + 1];
      cscT[dstD + 1] = csc[srcD];
      ancT[dstD] = anc[srcD + 1];
      ancT[dstD + 1] = anc[srcD];
    }
  }

  return { btT, bbT, csT, cscT, ancT, npT };
}

export interface SearchPresetConfig {
  tier: "fast" | "full";
  propK: number;
  useTta: boolean;
  useEnsemble: boolean;
  hybridBagThresh: number;
  searchM: number;
  worldsR1: number;
  halveM2: number;
  worldsR2: number;
  halveM3: number;
  worldsR3: number;
  oppAsK: number;
  lateBagThresh: number;
  lateSearchM: number;
  lateHalveM2: number;
  lateWorldsCap: number;
  lateWorldsR1: number;
  lateWorldsR2: number;
  latePegV2: boolean;
  latePegAllLegal: boolean;
  lateRolloutAsK: number;
  lateMaxPlies: number;
  lateEgSolve: boolean;
  lateEgSoftSec: number;
  lateEgHardSec: number;
  exactBag1M: number;
  bag1EgSoftSec: number;
  bag1EgHardSec: number;
  exactBag2M: number;
  bag2EgSoftSec: number;
  bag2EgHardSec: number;
  egPlies: number;
  egSoftSec: number;
  egHardSec: number;
  egCloseFwMargin: number;
  pruneGap: number;
  earlyExitGap: number;
  decidedWpThresh: number;
  seFloor: number;
  beliefSamples: number;
  beliefMaxBag: number;
}

export function getSearchPreset(tier: "fast" | "full"): SearchPresetConfig {
  if (tier === "full") {
    // Exact v1.0 search_config from artifacts/weights/v1.0/nwl23/manifest.json
    // (full 3-model AS ensemble AS-a/b/c + 2x TTA + Belief v2 + CRN + Late PEG v2 + exact bag 0/1/2)
    return {
      tier: "full",
      propK: 24,
      useTta: true,
      useEnsemble: true,
      // Online search runs pure WP throughout (search_hybrid_bag = 0 in eval_vs_macondo.py)
      // so all posterior shrinkage uses WP units matching calibrated_tau!
      hybridBagThresh: 0,
      searchM: 18,
      worldsR1: 128,
      halveM2: 6,
      worldsR2: 256,
      halveM3: 3,
      worldsR3: 384,
      oppAsK: 8,
      lateBagThresh: 14,
      lateSearchM: 18,
      lateHalveM2: 6,
      lateWorldsCap: 160,
      lateWorldsR1: 64,
      lateWorldsR2: 256,
      latePegV2: true,
      latePegAllLegal: true,
      lateRolloutAsK: 8,
      lateMaxPlies: 20,
      lateEgSolve: true,
      lateEgSoftSec: 0.01,
      lateEgHardSec: 0.03,
      exactBag1M: 48,
      bag1EgSoftSec: 0.03,
      bag1EgHardSec: 0.1,
      exactBag2M: 28,
      bag2EgSoftSec: 0.05,
      bag2EgHardSec: 0.15,
      egPlies: 15,
      egSoftSec: 1.0,
      egHardSec: 3.0,
      egCloseFwMargin: 20,
      pruneGap: 0.07,
      earlyExitGap: 0.08,
      decidedWpThresh: 0.99,
      seFloor: 0.005,
      beliefSamples: 1024,
      beliefMaxBag: 86,
    };
  }
  return {
    tier: "fast",
    propK: 20,
    useTta: false,
    useEnsemble: false,
    hybridBagThresh: 0,
    searchM: 10,
    worldsR1: 24,
    halveM2: 4,
    worldsR2: 48,
    halveM3: 0,
    worldsR3: 0,
    oppAsK: 4,
    lateBagThresh: 14,
    lateSearchM: 12,
    lateHalveM2: 4,
    lateWorldsCap: 48,
    lateWorldsR1: 24,
    lateWorldsR2: 48,
    latePegV2: false,
    latePegAllLegal: false,
    lateRolloutAsK: 0,
    lateMaxPlies: 20,
    lateEgSolve: true,
    lateEgSoftSec: 0.012,
    lateEgHardSec: 0.03,
    exactBag1M: 16,
    bag1EgSoftSec: 0.025,
    bag1EgHardSec: 0.06,
    exactBag2M: 10,
    bag2EgSoftSec: 0.02,
    bag2EgHardSec: 0.05,
    egPlies: 0,
    egSoftSec: 0.8,
    egHardSec: 2.0,
    egCloseFwMargin: 20,
    pruneGap: 0.07,
    earlyExitGap: 0.08,
    decidedWpThresh: 0.99,
    seFloor: 0.005,
    beliefSamples: 256,
    beliefMaxBag: 86,
  };
}

/** Lookup split-half calibrated tau(bag_size) matching zeroberry/search.py */
export function getCalibratedTau(
  bagSize: number,
  calibratedTau?: number[] | null,
  fallbackTau = 0.045
): number {
  if (calibratedTau && calibratedTau.length === 4) {
    if (bagSize >= 35) return calibratedTau[0];
    if (bagSize >= 15) return calibratedTau[1];
    if (bagSize >= 8) return calibratedTau[2];
    return calibratedTau[3];
  }
  return fallbackTau;
}

/** Deterministic SplitMix32-backed 64-bit seed stream for CRN shared worlds */
export function generateWorldSeeds(
  baseSeed: number,
  count: number
): { lo: Uint32Array; hi: Uint32Array } {
  const lo = new Uint32Array(count);
  const hi = new Uint32Array(count);
  let state = (baseSeed >>> 0) || 0x9e3779b9;
  const nextU32 = () => {
    state = (state + 0x9e3779b9) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
    return (z ^ (z >>> 16)) >>> 0;
  };
  for (let i = 0; i < count; i++) {
    lo[i] = nextU32() || 1;
    hi[i] = (nextU32() & 0x7fffffff) >>> 0;
  }
  return { lo, hi };
}

export interface ShrinkageResult {
  /** Empirical Bayes posterior delta vs anchor candidate 0 */
  postDeltas: Float64Array;
  /** Paired standard error vs anchor candidate 0 (same unit as worldVal) */
  pairedSe: Float64Array;
  /** Raw mean of worldVal[k] across R worlds */
  rawMeans: Float64Array;
}

/**
 * Precision-weighted Empirical Bayes shrinkage over paired CRN differences,
 * matching zeroberry/search.py::OnlineASSearchPolicy._shrinkage_posterior_deltas verbatim.
 *
 * `worldVal` is flat `[M * R]` (candidate-major: `worldVal[k * R + w]`).
 */
export function shrinkagePosteriorDeltas(
  priorVal: ArrayLike<number>,
  worldVal: Float64Array,
  M: number,
  R: number,
  tau: number,
  seFloor = 0.005,
  deterministicWorld = false
): ShrinkageResult {
  const postDeltas = new Float64Array(M);
  const pairedSe = new Float64Array(M);
  const rawMeans = new Float64Array(M);

  for (let k = 0; k < M; k++) {
    let sum = 0;
    const off = k * R;
    for (let w = 0; w < R; w++) sum += worldVal[off + w];
    rawMeans[k] = R > 0 ? sum / R : priorVal[k];
  }

  const tau2 = tau * tau;
  const seFloor2 = seFloor * seFloor;

  for (let k = 1; k < M; k++) {
    const offK = k * R;
    let dSum = 0;
    for (let w = 0; w < R; w++) {
      dSum += worldVal[offK + w] - worldVal[w];
    }
    const dBar = R > 0 ? dSum / R : 0;

    let s2: number;
    if (deterministicWorld) {
      s2 = seFloor2;
    } else if (R > 1) {
      let sqSum = 0;
      for (let w = 0; w < R; w++) {
        const diff = worldVal[offK + w] - worldVal[w] - dBar;
        sqSum += diff * diff;
      }
      const varD = sqSum / (R - 1);
      // 1/R variance floor prevents small-R zero-variance collapse on discrete 0/0.5/1 outcomes
      s2 = Math.max(varD / R, 0.01 / R, seFloor2);
    } else {
      s2 = Math.max(0.04, seFloor2);
    }

    pairedSe[k] = Math.sqrt(s2);
    if (tau2 <= 0) {
      postDeltas[k] = dBar;
    } else {
      const wEmp = tau2 / (tau2 + s2);
      const mu0 = priorVal[k] - priorVal[0];
      postDeltas[k] = wEmp * dBar + (1 - wEmp) * mu0;
    }
  }

  return { postDeltas, pairedSe, rawMeans };
}

/** Exact bag==1 tile probability distribution (hypergeometric or Belief v2 marginalized) */
export function computeBag1Dist(
  unseen: ArrayLike<number>,
  particles: BeliefParticleSet | null
): { tiles: Uint8Array; probs: Float64Array } {
  const letters: number[] = [];
  let uTot = 0;
  for (let t = 0; t < ALPHABET_SIZE; t++) {
    const c = unseen[t] ?? 0;
    if (c > 0) {
      letters.push(t);
      uTot += c;
    }
  }
  const U = letters.length;
  const tiles = new Uint8Array(letters);
  const probs = new Float64Array(U);
  if (U === 0 || uTot <= 0) return { tiles, probs };

  for (let i = 0; i < U; i++) {
    probs[i] = (unseen[letters[i]] ?? 0) / uTot;
  }

  if (particles && !particles.oppExchanged && particles.numSamples > 0) {
    const post = new Float64Array(U);
    let validCount = 0;
    for (let v = 0; v < particles.numSamples; v++) {
      const base = v * ALPHABET_SIZE;
      let remSum = 0;
      let ok = true;
      for (let i = 0; i < U; i++) {
        const rem = (unseen[letters[i]] ?? 0) - particles.oppLeaves[base + letters[i]];
        if (rem < 0) {
          ok = false;
          break;
        }
        remSum += rem;
      }
      if (!ok || remSum <= 0) continue;
      validCount++;
      for (let i = 0; i < U; i++) {
        const rem = (unseen[letters[i]] ?? 0) - particles.oppLeaves[base + letters[i]];
        post[i] += rem / remSum;
      }
    }
    if (validCount > 0) {
      let ps = 0;
      for (let i = 0; i < U; i++) ps += post[i];
      if (ps > 0) {
        for (let i = 0; i < U; i++) probs[i] = post[i] / ps;
      }
    }
  }

  return { tiles, probs };
}

export interface Bag2PairDist {
  unordT0: Uint8Array;
  unordT1: Uint8Array;
  unordP: Float64Array;
  ordT0: Uint8Array;
  ordT1: Uint8Array;
  ordP: Float64Array;
}

/** Exact bag==2 ordered & unordered pair distributions (hypergeometric or Belief v2 marginalized) */
export function computeBag2Dist(
  unseen: ArrayLike<number>,
  particles: BeliefParticleSet | null
): Bag2PairDist {
  const letters: number[] = [];
  let uTot = 0;
  for (let t = 0; t < ALPHABET_SIZE; t++) {
    const c = unseen[t] ?? 0;
    if (c > 0) {
      letters.push(t);
      uTot += c;
    }
  }
  const U = letters.length;
  if (U === 0 || uTot < 2) {
    return {
      unordT0: new Uint8Array(0),
      unordT1: new Uint8Array(0),
      unordP: new Float64Array(0),
      ordT0: new Uint8Array(0),
      ordT1: new Uint8Array(0),
      ordP: new Float64Array(0),
    };
  }

  const pOrd = new Float64Array(U * U);
  const denom = uTot * (uTot - 1);
  for (let a = 0; a < U; a++) {
    const ca = unseen[letters[a]] ?? 0;
    for (let b = 0; b < U; b++) {
      const cb = unseen[letters[b]] ?? 0;
      pOrd[a * U + b] = (ca * (a === b ? Math.max(0, cb - 1) : cb)) / denom;
    }
  }

  if (particles && !particles.oppExchanged && particles.numSamples > 0) {
    const post = new Float64Array(U * U);
    const rem = new Float64Array(U);
    let validCount = 0;
    for (let v = 0; v < particles.numSamples; v++) {
      const base = v * ALPHABET_SIZE;
      let remSum = 0;
      let ok = true;
      for (let i = 0; i < U; i++) {
        const r = (unseen[letters[i]] ?? 0) - particles.oppLeaves[base + letters[i]];
        if (r < 0) {
          ok = false;
          break;
        }
        rem[i] = r;
        remSum += r;
      }
      if (!ok || remSum < 2) continue;
      validCount++;
      const invDen = 1.0 / (remSum * (remSum - 1));
      for (let a = 0; a < U; a++) {
        if (rem[a] <= 0) continue;
        for (let b = 0; b < U; b++) {
          const rb = a === b ? Math.max(0, rem[b] - 1) : rem[b];
          if (rb > 0) {
            post[a * U + b] += rem[a] * rb * invDen;
          }
        }
      }
    }
    if (validCount > 0) {
      let ps = 0;
      for (let i = 0; i < U * U; i++) ps += post[i];
      if (ps > 0) {
        for (let i = 0; i < U * U; i++) pOrd[i] = post[i] / ps;
      }
    }
  }

  const unordT0: number[] = [];
  const unordT1: number[] = [];
  const unordP: number[] = [];
  const ordT0: number[] = [];
  const ordT1: number[] = [];
  const ordP: number[] = [];

  for (let a = 0; a < U; a++) {
    for (let b = 0; b < U; b++) {
      const pab = pOrd[a * U + b];
      if (pab > 0) {
        ordT0.push(letters[a]);
        ordT1.push(letters[b]);
        ordP.push(pab);
      }
      if (a <= b) {
        const pu = a === b ? pab : pab + pOrd[b * U + a];
        if (pu > 0) {
          unordT0.push(letters[a]);
          unordT1.push(letters[b]);
          unordP.push(pu);
        }
      }
    }
  }

  return {
    unordT0: new Uint8Array(unordT0),
    unordT1: new Uint8Array(unordT1),
    unordP: new Float64Array(unordP),
    ordT0: new Uint8Array(ordT0),
    ordT1: new Uint8Array(ordT1),
    ordP: new Float64Array(ordP),
  };
}
