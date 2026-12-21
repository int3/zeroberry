/// <reference lib="webworker" />
import * as ort from "onnxruntime-web/webgpu";
import { classifyMove, computePlayerStats, computeRankScore } from "../analyzer/classify";
import {
  computeBeliefMarginalsAndLeaves,
  sampleBeliefParticles,
  type BeliefParticleSet,
} from "./beliefDp";
import {
  computeBag1Dist,
  computeBag2Dist,
  generateWorldSeeds,
  getCalibratedTau,
  getSearchPreset,
  sampleCrnWorldRacks,
  shouldAdaptiveHalve,
  shrinkagePosteriorDeltas,
  TRANSPOSE_SQ_PERM,
  transposeAfterstateSpatial,
  type SearchPresetConfig,
} from "./searchHelpers";
import {
  ALPHABET_SIZE,
  BOARD_SQUARES,
  countsToRackString,
  type AnalyzedTurn,
  type CandidateAttribution,
  type CandidateMoveEval,
  type ExactSolveInfo,
  type GameAnalysisReport,
  type GameObservation,
  type GcgMeta,
  type HumanTilePlacement,
  type PositionEval,
  type RackBeliefResult,
  type SearchSummary,
  type SearchTier,
  type WebManifest,
} from "./types";

interface ZeroberryWasmModule {
  HEAPU8: Uint8Array;
  HEAP32: Int32Array;
  HEAPF32: Float32Array;
  UTF8ToString(ptr: number): string;
  stringToNewUTF8(str: string): number;
  _malloc(bytes: number): number;
  _free(ptr: number): void;
  _zb_init(kwgPtr: number, kwgLen: number): number;
  _zb_destroy(): void;
  _zb_get_last_error(): number;
  _zb_new_game(seedLo: number, seedHi: number, startingPlayer: number): number;
  _zb_seek_play_ply(targetPly: number): number;
  _zb_get_obs(
    bt: number,
    bb: number,
    cs: number,
    csc: number,
    anc: number,
    rack: number,
    unseen: number,
    scalars: number
  ): number;
  _zb_get_scores(s0: number, s1: number): number;
  _zb_get_racks(r0: number, r1: number): number;
  _zb_gen_moves(): number;
  _zb_copy_moves(
    mt: number,
    row: number,
    col: number,
    dir: number,
    tlen: number,
    tp: number,
    tiles: number,
    tib: number,
    score: number,
    leave: number,
    bingo: number
  ): number;
  _zb_format_move(moveIdx: number, buf: number, bufLen: number): number;
  _zb_play_move_idx(moveIdx: number): number;
  _zb_find_human_placement(
    n: number,
    rows: number,
    cols: number,
    letters: number,
    blanks: number
  ): number;
  _zb_find_human_exchange(counts: number): number;
  _zb_find_pass_move(): number;
  _zb_extract_afterstates(
    k: number,
    moveIndices: number,
    outBt: number,
    outBb: number,
    outCs: number,
    outCsc: number,
    outAnc: number,
    outNp: number,
    outLv: number,
    outUn: number,
    outSc: number,
    outMt: number,
    outMs: number,
    outTp: number,
    outBg: number
  ): number;
  _zb_solve_endgame(
    plies: number,
    softSec: number,
    hardSec: number,
    firstWin: number,
    actualMoveIdx: number,
    outBestIdx: number,
    outSpreadDelta: number,
    outDepth: number,
    outIsExact: number,
    outActualValid: number,
    outActualSpreadDelta: number,
    outPvBuf: number,
    outPvBufLen: number
  ): number;
  _zb_gcg_load(gcgPtr: number): number;
  _zb_gcg_get_meta_json(): number;
  _zb_gcg_seek(eventIndex: number): number;
  _zb_gcg_match_event_move(eventIndex: number): number;
  _zb_belief_cf_run(
    usePrevPlay: number,
    placedCounts: number,
    unseenAfter: number,
    actualScore: number,
    actualTilesPlayed: number,
    actualRow: number,
    actualCol: number,
    actualDir: number,
    actualTlen: number,
    actualTiles: number,
    actualTib: number,
    outCf4: number,
    outActiveC: number,
    outNumActive: number,
    outBoardBt: number,
    outBoardBb: number,
    outBoardCs: number,
    outBoardCsc: number,
    outBoardAnc: number,
    outObsRack: number,
    outObsUnseen: number,
    outObsScalars: number,
    outMoveOffsets: number,
    outMatchedLocal: number
  ): number;
  _zb_belief_cf_copy_moves(
    envIdx: number,
    moveType: number,
    row: number,
    col: number,
    dir: number,
    tilesLength: number,
    tilesPlayed: number,
    tiles: number,
    tileIsBlank: number,
    score: number,
    leaveCounts: number,
    isBingo: number
  ): number;
  _zb_search_fork_crn(
    n: number,
    candMoveIdx: number,
    seedLo: number,
    seedHi: number,
    oppLeaves: number,
    oppExch: number,
    outGameOver: number,
    outS0: number,
    outS1: number
  ): number;
  _zb_search_fork_bag1(
    n: number,
    candMoveIdx: number,
    bagTiles: number,
    outGameOver: number,
    outS0: number,
    outS1: number
  ): number;
  _zb_search_fork_bag2(
    n: number,
    candMoveIdx: number,
    bagT0: number,
    bagT1: number,
    outGameOver: number,
    outS0: number,
    outS1: number
  ): number;
  _zb_search_step_batch(
    n: number,
    activeMask: number,
    moveIndices: number,
    outGameOver: number,
    outS0: number,
    outS1: number
  ): number;
  _zb_search_read_obs(
    k: number,
    slotIndices: number,
    outBt: number,
    outBb: number,
    outCs: number,
    outCsc: number,
    outAnc: number,
    outRack: number,
    outUnseen: number,
    outScalars6: number,
    outPlayerOnTurn: number,
    outBagSize: number
  ): number;
  _zb_search_copy_moves(
    envIdx: number,
    localIdx: number,
    moveType: number,
    row: number,
    col: number,
    dir: number,
    tilesLength: number,
    tilesPlayed: number,
    tiles: number,
    tileIsBlank: number,
    score: number,
    leaveCounts: number,
    isBingo: number
  ): number;
  _zb_search_extract_afterstates(
    k: number,
    slotIndices: number,
    moveIndices: number,
    outBt: number,
    outBb: number,
    outCs: number,
    outCsc: number,
    outAnc: number,
    outNp: number,
    outLv: number,
    outUn: number,
    outSc: number,
    outMt: number,
    outMs: number,
    outTp: number,
    outBg: number
  ): number;
  _zb_search_solve_endgame_slot(
    slotIdx: number,
    plies: number,
    softSec: number,
    hardSec: number,
    firstWin: number,
    outBestIdx: number,
    outSpreadDelta: number,
    outDepth: number,
    outIsExact: number
  ): number;
}

interface RawObs {
  boardTiles: Int32Array;
  boardIsBlank: Int32Array;
  crossSets: Int32Array;
  crossScores: Int32Array;
  anchors: Int32Array;
  myRack: Int32Array;
  unseenCounts: Int32Array;
  scalars: Int32Array;
  obs: GameObservation;
}

interface RawMoves {
  n: number;
  moveType: Int32Array;
  row: Int32Array;
  col: Int32Array;
  dir: Int32Array;
  tilesLength: Int32Array;
  tilesPlayed: Int32Array;
  tiles: Int32Array;
  tileIsBlank: Int32Array;
  score: Int32Array;
  leaveCounts: Int32Array;
  isBingo: Int32Array;
}

interface PublicMoveRecord {
  eventIndex: number; // GCG eventIndex in Analyzer mode, or 0-based ply index in Play mode
  playerIndex: 0 | 1;
  moveType: 0 | 1 | 2;
  tilesPlayed: number;
  kKeep: number;
  kExch: number;
  score: number;
  bagBefore: number;
  oppSpreadBefore: number;
  row: number;
  col: number;
  dir: number;
  tilesLength: number;
  tiles: number[]; // [15]
  tileIsBlank: number[]; // [15]
  placedCounts: number[]; // [27]
  boardTilesBefore: number[]; // [225]
  boardTilesAfter: number[]; // [225]
  moveStr: string;
  isChallengedPhony?: boolean;
}

let M: ZeroberryWasmModule | null = null;
let manifest: WebManifest | null = null;
let qSession: ort.InferenceSession | null = null;
let asSession: ort.InferenceSession | null = null;
let extraAsSessions: ort.InferenceSession[] = [];
let extraAsFetchPromise: Promise<ArrayBuffer[]> | null = null;
let rolloutAsSession: ort.InferenceSession | null = null;
let rolloutAsFetchPromise: Promise<ArrayBuffer> | null = null;
let cachedVLeafSession: ort.InferenceSession | null = null;
let cachedVLeafFetchPromise: Promise<ArrayBuffer> | null = null;
let beliefSession: ort.InferenceSession | null = null;
let beliefObserverQSession: ort.InferenceSession | null = null;
let beliefLoadPromise: Promise<boolean> | null = null;

// Explicit ORT fetch lists so extra CachedVLeaf trunk outputs on zeroberry_as.onnx are NEVER
// copied back to CPU during normal single-pass, ensemble, or rollout calls.
const AS_FULL_FETCHES = [
  "wdl_probs",
  "spread_pred",
  "delta_spread",
  "opp_reply_score",
  "tile_to_board_attn",
];
const AS_POOL_FETCHES = ["wdl_probs", "spread_pred"];
const AS_ATTRIB_FETCHES = ["delta_spread"];
const AS_VLEAF_FETCHES = ["tokens", "sq_tile_fit", "wdl_logits", "spread_pred", "bag_after"];
const Q_POOL_FETCHES = ["wdl_probs", "spread_pred"];
let activeBackend: "webgpu" | "wasm" = "wasm";
let currentAnalysisToken = 0;
let currentSearchToken = 0;
let activeClientSearchId = 0;
const searchCancelListeners = new Set<() => void>();
let playPublicHistory: PublicMoveRecord[] = [];
let gcgPublicHistory: PublicMoveRecord[] = [];

function notifySearchCancelled() {
  for (const fn of searchCancelListeners) fn();
  searchCancelListeners.clear();
}

function raceWithSearchCancel<T>(promise: Promise<T>, searchToken: number): Promise<T> {
  if (searchToken !== currentSearchToken) {
    return Promise.reject(new Error("Search cancelled"));
  }
  return new Promise<T>((resolve, reject) => {
    let settled = false;
    const onCancel = () => {
      if (settled) return;
      settled = true;
      searchCancelListeners.delete(onCancel);
      reject(new Error("Search cancelled"));
    };
    searchCancelListeners.add(onCancel);
    promise.then(
      (val) => {
        if (settled) return;
        settled = true;
        searchCancelListeners.delete(onCancel);
        if (searchToken !== currentSearchToken) {
          reject(new Error("Search cancelled"));
        } else {
          resolve(val);
        }
      },
      (err) => {
        if (settled) return;
        settled = true;
        searchCancelListeners.delete(onCancel);
        reject(err);
      }
    );
  });
}

function postProgress(phase: string, detail: string, progress?: number) {
  self.postMessage({ type: "init-progress", phase, detail, progress });
}

function postSearchProgress(
  stage: string,
  done: number,
  total: number,
  startMs: number,
  detail?: string,
  clientSearchId = activeClientSearchId
) {
  self.postMessage({
    type: "search-progress",
    clientSearchId,
    stage,
    detail,
    done,
    total,
    elapsedMs: performance.now() - startMs,
  });
}

function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function lastWasmError(): string {
  if (!M) return "WASM not initialized";
  return M.UTF8ToString(M._zb_get_last_error());
}

function allocI32(len: number): { ptr: number; copy: () => Int32Array; set: (arr: ArrayLike<number>) => void; free: () => void } {
  if (!M) throw new Error("WASM not initialized");
  const ptr = M._malloc(len * 4);
  if (!ptr) throw new Error(`WASM malloc failed (${len} i32s)`);
  return {
    ptr,
    copy: () => Int32Array.from(new Int32Array(M!.HEAP32.buffer, ptr, len)),
    set: (arr: ArrayLike<number>) => {
      new Int32Array(M!.HEAP32.buffer, ptr, len).set(arr);
    },
    free: () => M!._free(ptr),
  };
}

function allocF32(len: number): { ptr: number; copy: () => Float32Array; free: () => void } {
  if (!M) throw new Error("WASM not initialized");
  const ptr = M._malloc(len * 4);
  if (!ptr) throw new Error(`WASM malloc failed (${len} f32s)`);
  return {
    ptr,
    copy: () => Float32Array.from(new Float32Array(M!.HEAPF32.buffer, ptr, len)),
    free: () => M!._free(ptr),
  };
}

function allocU8(len: number): { ptr: number; set: (arr: ArrayLike<number>) => void; free: () => void } {
  if (!M) throw new Error("WASM not initialized");
  const ptr = M._malloc(Math.max(1, len));
  if (!ptr) throw new Error(`WASM malloc failed (${len} u8s)`);
  return {
    ptr,
    set: (arr: ArrayLike<number>) => {
      new Uint8Array(M!.HEAPU8.buffer, ptr, len).set(arr);
    },
    free: () => M!._free(ptr),
  };
}

function buildPublicMoveRecord(params: {
  eventIndex: number;
  obsBefore: GameObservation;
  obsAfter: GameObservation;
  moveType: 0 | 1 | 2;
  tilesPlayed: number;
  score: number;
  row: number;
  col: number;
  dir: number;
  tilesLength: number;
  tiles: number[];
  tileIsBlank: number[];
  moveStr: string;
}): PublicMoveRecord {
  const {
    eventIndex,
    obsBefore,
    obsAfter,
    moveType,
    tilesPlayed,
    score,
    row,
    col,
    dir,
    tilesLength,
    tiles,
    tileIsBlank,
    moveStr,
  } = params;
  const playerIndex = obsBefore.playerOnTurn;
  const oppSpreadBefore =
    playerIndex === 0
      ? obsBefore.score0 - obsBefore.score1
      : obsBefore.score1 - obsBefore.score0;
  // Mover's rack size right after their move (now off-turn, so obsAfter.oppRackSize)
  const moverRackAfter = obsAfter.oppRackSize;
  let kKeep = 0;
  let kExch = 0;
  if (moveType === 0) {
    const drawn = Math.min(obsBefore.bagSize, tilesPlayed);
    kKeep = Math.max(0, moverRackAfter - drawn);
  } else if (moveType === 1) {
    kExch = tilesPlayed;
    kKeep = Math.max(0, 7 - kExch);
  } else {
    kKeep = moverRackAfter;
  }

  const placedCounts = new Array<number>(ALPHABET_SIZE).fill(0);
  if (moveType === 0) {
    for (let k = 0; k < Math.min(tilesLength, 15); k++) {
      const t = tiles[k] ?? 0;
      if (t <= 0) continue;
      const tid = tileIsBlank[k] ? 0 : t;
      placedCounts[tid]++;
    }
  }

  return {
    eventIndex,
    playerIndex,
    moveType,
    tilesPlayed,
    kKeep,
    kExch,
    score,
    bagBefore: obsBefore.bagSize,
    oppSpreadBefore,
    row,
    col,
    dir,
    tilesLength,
    tiles: tiles.slice(0, 15),
    tileIsBlank: tileIsBlank.slice(0, 15),
    placedCounts,
    boardTilesBefore: [...obsBefore.boardTiles],
    boardTilesAfter: [...obsAfter.boardTiles],
    moveStr,
  };
}

function recordMoveFromCandidate(
  eventIndex: number,
  obsBefore: GameObservation,
  obsAfter: GameObservation,
  cand: CandidateMoveEval,
  scoreOverride?: number
): PublicMoveRecord {
  return buildPublicMoveRecord({
    eventIndex,
    obsBefore,
    obsAfter,
    moveType: cand.moveType,
    tilesPlayed: cand.tilesPlayed,
    score: scoreOverride ?? cand.score,
    row: cand.row,
    col: cand.col,
    dir: cand.dir,
    tilesLength: cand.tilesLength,
    tiles: cand.tiles,
    tileIsBlank: cand.tileIsBlank,
    moveStr: cand.moveStr,
  });
}

function recordMoveFromMoveIdx(
  eventIndex: number,
  obsBefore: GameObservation,
  obsAfter: GameObservation,
  moves: RawMoves,
  moveIdx: number,
  moveStr: string,
  scoreOverride?: number
): PublicMoveRecord {
  const mt = (moves.moveType[moveIdx] as 0 | 1 | 2) ?? 2;
  const tiles = Array.from(moves.tiles.subarray(moveIdx * 15, moveIdx * 15 + 15));
  const tileIsBlank = Array.from(
    moves.tileIsBlank.subarray(moveIdx * 15, moveIdx * 15 + 15)
  );
  return buildPublicMoveRecord({
    eventIndex,
    obsBefore,
    obsAfter,
    moveType: mt,
    tilesPlayed: moves.tilesPlayed[moveIdx],
    score: scoreOverride ?? moves.score[moveIdx],
    row: moves.row[moveIdx],
    col: moves.col[moveIdx],
    dir: moves.dir[moveIdx],
    tilesLength: moves.tilesLength[moveIdx],
    tiles,
    tileIsBlank,
    moveStr,
  });
}

function assetUrl(filename: string): string {
  // In Vite dev, worker runs at /src/engine/worker.ts while public assets live at /assets/.
  // In Vite prod (including GitHub Pages subpaths like /ZeroBerry/), worker is bundled into
  // <appRoot>/assets/worker-*.js alongside all static assets, so resolving relative to
  // import.meta.url always lands in <appRoot>/assets/<filename>.
  return import.meta.env.DEV
    ? new URL(`/assets/${filename}`, self.location.origin).href
    : new URL(filename, import.meta.url).href;
}

function selectAsSessions(opts?: {
  sessionOverride?: ort.InferenceSession | null;
  useTta?: boolean;
  useEnsemble?: boolean;
  modelIdx?: number;
  excludeModelIdx?: number;
}): { sessions: ort.InferenceSession[]; effTta: boolean } {
  if (opts?.sessionOverride) {
    return { sessions: [opts.sessionOverride], effTta: false };
  }
  if (!asSession) throw new Error("AS session not initialized");
  const all = [asSession, ...extraAsSessions];
  if (opts?.modelIdx != null && opts.modelIdx >= 0 && opts.modelIdx < all.length) {
    return { sessions: [all[opts.modelIdx]], effTta: false };
  }
  if (!opts?.useEnsemble) {
    return { sessions: [all[0]], effTta: Boolean(opts?.useTta) };
  }
  if (
    opts?.excludeModelIdx != null &&
    all.length > 1 &&
    opts.excludeModelIdx >= 0 &&
    opts.excludeModelIdx < all.length
  ) {
    return {
      sessions: all.filter((_, i) => i !== opts.excludeModelIdx),
      effTta: Boolean(opts?.useTta),
    };
  }
  return { sessions: all, effTta: Boolean(opts?.useTta) };
}

async function ensureFullSearchSessions(
  searchToken: number,
  tStart?: number
): Promise<{ hasEnsemble: boolean; hasRolloutAs: boolean; hasCachedVLeaf: boolean }> {
  const extraFiles = manifest?.assets.extra_as_models ?? [];
  const rolloutFile = manifest?.assets.rollout_as_model ?? null;
  const vleafFile = manifest?.assets.cached_vleaf_model ?? null;

  const needExtra = extraFiles.length > 0 && extraAsSessions.length < extraFiles.length;
  const needRollout = rolloutFile != null && rolloutAsSession == null;
  const needVLeaf = vleafFile != null && cachedVLeafSession == null;

  if (!needExtra && !needRollout && !needVLeaf) {
    return {
      hasEnsemble: extraFiles.length > 0 && extraAsSessions.length === extraFiles.length,
      hasRolloutAs: rolloutAsSession != null,
      hasCachedVLeaf: cachedVLeafSession != null,
    };
  }
  if (searchToken !== currentSearchToken) throw new Error("Search cancelled");

  const extraBytes =
    manifest?.models.extra_as?.reduce((acc, m) => acc + (m.size_bytes ?? 0), 0) ?? 0;
  const rolloutBytes = manifest?.models.rollout_as?.size_bytes ?? 0;
  const vleafBytes = manifest?.models.cached_vleaf?.size_bytes ?? 0;
  const totalBytes =
    (needExtra ? extraBytes : 0) + (needRollout ? rolloutBytes : 0) + (needVLeaf ? vleafBytes : 0);
  const mbStr = totalBytes > 0 ? `~${Math.round(totalBytes / (1024 * 1024))} MB` : "~33 MB";

  const fetchBuf = (fname: string): Promise<ArrayBuffer> => {
    const url = assetUrl(fname);
    return fetch(url).then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch ${url} (${r.status})`);
      return r.arrayBuffer();
    });
  };

  if (needExtra && !extraAsFetchPromise) {
    extraAsFetchPromise = Promise.all(extraFiles.map(fetchBuf)).catch((err) => {
      extraAsFetchPromise = null;
      throw err;
    });
  }
  if (needRollout && !rolloutAsFetchPromise && rolloutFile) {
    rolloutAsFetchPromise = fetchBuf(rolloutFile).catch((err) => {
      rolloutAsFetchPromise = null;
      throw err;
    });
  }
  if (needVLeaf && !cachedVLeafFetchPromise && vleafFile) {
    cachedVLeafFetchPromise = fetchBuf(vleafFile).catch((err) => {
      cachedVLeafFetchPromise = null;
      throw err;
    });
  }

  const compileSteps =
    (needExtra ? extraFiles.length - extraAsSessions.length : 0) +
    (needRollout ? 1 : 0) +
    (needVLeaf ? 1 : 0);
  const totalSteps = compileSteps + 1;

  if (tStart != null) {
    postSearchProgress(
      `Loading v1.1 Full Search models (${mbStr})…`,
      0,
      totalSteps,
      tStart,
      "Downloading AS-b/c, 4L160 & CachedVLeaf (cached after first run)"
    );
  }

  // Download all missing assets in parallel, cancellable without stalling rpcQueue
  const [extraBufs, rolloutBuf, vleafBuf] = await raceWithSearchCancel(
    Promise.all([
      needExtra && extraAsFetchPromise ? extraAsFetchPromise : Promise.resolve(null),
      needRollout && rolloutAsFetchPromise ? rolloutAsFetchPromise : Promise.resolve(null),
      needVLeaf && cachedVLeafFetchPromise ? cachedVLeafFetchPromise : Promise.resolve(null),
    ]),
    searchToken
  );
  if (searchToken !== currentSearchToken) throw new Error("Search cancelled");

  const eps = activeBackend === "webgpu" ? (["webgpu", "wasm"] as const) : (["wasm"] as const);
  const createWithFallback = async (buf: Uint8Array, label: string) => {
    for (const ep of eps) {
      try {
        return await ort.InferenceSession.create(buf, {
          executionProviders: [ep],
          graphOptimizationLevel: "all",
        });
      } catch (err) {
        if (ep === "wasm") throw err;
        console.warn(`${label} WebGPU session creation failed, falling back to WASM:`, err);
      }
    }
    throw new Error(`No ONNX backend available for ${label}`);
  };

  let stepDone = 0;
  if (extraBufs) {
    for (let i = extraAsSessions.length; i < extraBufs.length; i++) {
      if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
      stepDone++;
      const label = `AS-${String.fromCharCode(98 + i)}`;
      if (tStart != null) {
        postSearchProgress(
          `Loading v1.1 Full Search models (${mbStr})…`,
          stepDone,
          totalSteps,
          tStart,
          `Compiling ${label} on ${activeBackend.toUpperCase()}…`
        );
      }
      await yieldToEventLoop();
      if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
      extraAsSessions.push(await createWithFallback(new Uint8Array(extraBufs[i]), label));
    }
  }

  if (rolloutBuf && !rolloutAsSession) {
    if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
    stepDone++;
    if (tStart != null) {
      postSearchProgress(
        `Loading v1.1 Full Search models (${mbStr})…`,
        stepDone,
        totalSteps,
        tStart,
        `Compiling AS-4L160 on ${activeBackend.toUpperCase()}…`
      );
    }
    await yieldToEventLoop();
    if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
    rolloutAsSession = await createWithFallback(new Uint8Array(rolloutBuf), "AS-4L160");
  }

  if (vleafBuf && !cachedVLeafSession) {
    if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
    stepDone++;
    if (tStart != null) {
      postSearchProgress(
        `Loading v1.1 Full Search models (${mbStr})…`,
        stepDone,
        totalSteps,
        tStart,
        `Compiling CachedVLeaf-10L on ${activeBackend.toUpperCase()}…`
      );
    }
    await yieldToEventLoop();
    if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
    cachedVLeafSession = await createWithFallback(new Uint8Array(vleafBuf), "CachedVLeaf-10L");
  }

  if (tStart != null && searchToken === currentSearchToken) {
    postSearchProgress(
      `v1.1 models ready (AS ens3 + 4L160 + CachedVLeaf)`,
      totalSteps,
      totalSteps,
      tStart
    );
  }

  return {
    hasEnsemble: extraFiles.length > 0 && extraAsSessions.length === extraFiles.length,
    hasRolloutAs: rolloutAsSession != null,
    hasCachedVLeaf: cachedVLeafSession != null,
  };
}

async function ensureBeliefSessions(): Promise<boolean> {
  if (!manifest?.capabilities.rack_belief || !manifest.assets.belief_model) {
    return false;
  }
  if (beliefSession) return true;
  if (beliefLoadPromise) return beliefLoadPromise;

  beliefLoadPromise = (async () => {
    try {
      const beliefUrl = assetUrl(manifest!.assets.belief_model!);
      const obsQUrl = manifest!.assets.belief_observer_q_model
        ? assetUrl(manifest!.assets.belief_observer_q_model)
        : null;

      const [bBuf, oqBuf] = await Promise.all([
        fetch(beliefUrl).then((r) => {
          if (!r.ok) throw new Error(`Failed to fetch ${beliefUrl}`);
          return r.arrayBuffer();
        }),
        obsQUrl
          ? fetch(obsQUrl).then((r) => {
              if (!r.ok) throw new Error(`Failed to fetch ${obsQUrl}`);
              return r.arrayBuffer();
            })
          : Promise.resolve(null),
      ]);

      const eps = activeBackend === "webgpu" ? (["webgpu", "wasm"] as const) : (["wasm"] as const);
      const createWithFallback = async (buf: Uint8Array) => {
        for (const ep of eps) {
          try {
            return await ort.InferenceSession.create(buf, {
              executionProviders: [ep],
              graphOptimizationLevel: "all",
            });
          } catch (err) {
            if (ep === "wasm") throw err;
          }
        }
        throw new Error("No ONNX backend available for belief session");
      };

      beliefSession = await createWithFallback(new Uint8Array(bBuf));
      if (oqBuf) {
        beliefObserverQSession = await createWithFallback(new Uint8Array(oqBuf));
      }
      return true;
    } catch (err) {
      console.warn("Failed loading Zeroberry-Belief v2 sessions:", err);
      beliefLoadPromise = null;
      return false;
    }
  })();

  return beliefLoadPromise;
}

async function computeBeliefWithParticles(
  eventIndex: number | null,
  numParticles = 0
): Promise<{ belief: RackBeliefResult; particles: BeliefParticleSet | null } | null> {
  if (!M || !manifest) return null;
  const loaded = await ensureBeliefSessions();
  if (!loaded || !beliefSession) return null;

  const t0 = performance.now();
  const bcfg = manifest.belief_config ?? {
    hist_len: 12,
    cf_dim: 6,
    n_mix: 4,
    use_unif_component: true,
    defensive_eps: 0.15,
    logit_scale: 1.0,
    min_bag: 1,
    max_bag: 86,
  };

  if (eventIndex != null) {
    if (M._zb_gcg_seek(eventIndex) !== 0) {
      return null;
    }
  }
  const rawAfter = readRawObs();
  const obsAfter = rawAfter.obs;
  if (obsAfter.gameOver) return null;
  if (obsAfter.bagSize < bcfg.min_bag || obsAfter.bagSize > bcfg.max_bag) {
    return null;
  }

  const curPlayer = obsAfter.playerOnTurn;
  const oppPlayer = (1 - curPlayer) as 0 | 1;
  const historySource = eventIndex != null ? gcgPublicHistory : playPublicHistory;
  const oppMoves = historySource.filter(
    (rec) =>
      rec.playerIndex === oppPlayer &&
      (eventIndex == null || rec.eventIndex < eventIndex)
  );
  if (oppMoves.length === 0) return null;

  const lastOpp = oppMoves[oppMoves.length - 1];
  // If opponent's immediately preceding turn was a challenged-off phony (tiles withdrawn),
  // Belief v2 was never trained on withdrawn phonies — return null (uniform fallback).
  if (lastOpp.isChallengedPhony) return null;
  const oppRackSize = obsAfter.oppRackSize;
  let kKeep = 0;
  let kExch = 0;
  if (lastOpp.moveType === 0) {
    const drawn = Math.min(lastOpp.bagBefore, lastOpp.tilesPlayed);
    kKeep = Math.max(0, oppRackSize - drawn);
  } else if (lastOpp.moveType === 1) {
    kExch = lastOpp.tilesPlayed;
    kKeep = Math.max(0, 7 - kExch);
  } else {
    kKeep = oppRackSize;
  }
  if (kKeep <= 0 && kExch <= 0) return null;

  let unseenSum = 0;
  for (let t = 0; t < ALPHABET_SIZE; t++) unseenSum += rawAfter.unseenCounts[t];
  if (unseenSum < kKeep + kExch) return null;

  // Build [1, H, 36] public opponent move history (index 0 = most recent opp move)
  const histLen = bcfg.hist_len;
  const histData = new Float32Array(histLen * 36);
  for (let h = 0; h < histLen && h < oppMoves.length; h++) {
    const rec = oppMoves[oppMoves.length - 1 - h];
    const off = h * 36;
    if (rec.moveType >= 0 && rec.moveType <= 2) {
      histData[off + rec.moveType] = 1.0;
    }
    histData[off + 3] = rec.tilesPlayed / 7.0;
    histData[off + 4] = rec.kKeep / 7.0;
    histData[off + 5] = Math.max(-1.0, Math.min(4.0, rec.score / 50.0));
    histData[off + 6] = rec.bagBefore / 86.0;
    histData[off + 7] = Math.max(-3.0, Math.min(3.0, rec.oppSpreadBefore / 100.0));
    histData[off + 8] = 1.0;
    if (rec.moveType === 0) {
      for (let ml = 0; ml < ALPHABET_SIZE; ml++) {
        histData[off + 9 + ml] = (rec.placedCounts[ml] ?? 0) / 7.0;
      }
    }
  }

  // Build [1, 12] belief scalars (matches zeroberry/models/belief.py::build_belief_scalars)
  const oppSpread = obsAfter.oppScore - obsAfter.myScore;
  const scalarsData = new Float32Array(12);
  scalarsData[0] = obsAfter.bagSize / 86.0;
  scalarsData[1] = oppRackSize / 7.0;
  scalarsData[2] = kKeep / 7.0;
  scalarsData[3] = kExch / 7.0;
  scalarsData[4] = Math.max(-3.0, Math.min(3.0, oppSpread / 100.0));
  scalarsData[5] = Math.min(obsAfter.turnNumber, 40) / 40.0;
  scalarsData[6] = obsAfter.consecZero / 6.0;
  if (lastOpp.moveType >= 0 && lastOpp.moveType <= 2) {
    scalarsData[7 + lastOpp.moveType] = 1.0;
  }
  scalarsData[10] = Math.max(-1.0, Math.min(4.0, lastOpp.score / 50.0));
  scalarsData[11] = obsAfter.bagSize <= 7 ? 1.0 : obsAfter.bagSize <= 20 ? 0.5 : 0.0;

  // last_placed_mask [1, 225]: squares placed on opponent's last move
  const lastPlacedMask = new Int32Array(BOARD_SQUARES);
  for (let i = 0; i < BOARD_SQUARES; i++) {
    if (lastOpp.boardTilesAfter[i] !== 0 && lastOpp.boardTilesBefore[i] === 0) {
      lastPlacedMask[i] = 1;
    }
  }

  // 27-tile public counterfactual movegen + Observer-Q regret features [1, 27, cf_dim]
  const cfDim = bcfg.cf_dim;
  const cfData = new Float32Array(ALPHABET_SIZE * cfDim);
  let usedCounterfactualQ = false;

  if (lastOpp.moveType === 0 && lastOpp.tilesPlayed >= 1 && lastOpp.tilesPlayed <= 6) {
    const usePrevPlay = eventIndex == null ? 1 : 0;
    let cfReady = true;
    if (eventIndex != null) {
      if (M._zb_gcg_seek(lastOpp.eventIndex) !== 0) {
        cfReady = false;
      }
    }

    if (cfReady) {
      const cfAllocs: { free: () => void }[] = [];
      const trackI32 = (len: number) => {
        const b = allocI32(len);
        cfAllocs.push(b);
        return b;
      };
      const trackF32 = (len: number) => {
        const b = allocF32(len);
        cfAllocs.push(b);
        return b;
      };

      try {
        const pPlaced = trackI32(ALPHABET_SIZE);
        const pUnseen = trackI32(ALPHABET_SIZE);
        const pActTiles = trackI32(15);
        const pActTib = trackI32(15);
        const pCf4 = trackF32(ALPHABET_SIZE * 4);
        const pActiveC = trackI32(ALPHABET_SIZE);
        const pNumActive = trackI32(1);
        const pBt = trackI32(BOARD_SQUARES);
        const pBb = trackI32(BOARD_SQUARES);
        const pCs = trackI32(BOARD_SQUARES * 2);
        const pCsc = trackI32(BOARD_SQUARES * 2);
        const pAnc = trackI32(BOARD_SQUARES * 2);
        const pObsRack = trackI32(ALPHABET_SIZE * ALPHABET_SIZE);
        const pObsUnseen = trackI32(ALPHABET_SIZE * ALPHABET_SIZE);
        const pObsSc = trackI32(ALPHABET_SIZE * 6);
        const pOffsets = trackI32(ALPHABET_SIZE + 1);
        const pMatched = trackI32(ALPHABET_SIZE);

        pPlaced.set(lastOpp.placedCounts);
        pUnseen.set(rawAfter.unseenCounts);
        pActTiles.set(lastOpp.tiles);
        pActTib.set(lastOpp.tileIsBlank);

        const totalMoves = M._zb_belief_cf_run(
          usePrevPlay,
          pPlaced.ptr,
          pUnseen.ptr,
          lastOpp.score,
          lastOpp.tilesPlayed,
          lastOpp.row,
          lastOpp.col,
          lastOpp.dir,
          lastOpp.tilesLength,
          pActTiles.ptr,
          pActTib.ptr,
          pCf4.ptr,
          pActiveC.ptr,
          pNumActive.ptr,
          pBt.ptr,
          pBb.ptr,
          pCs.ptr,
          pCsc.ptr,
          pAnc.ptr,
          pObsRack.ptr,
          pObsUnseen.ptr,
          pObsSc.ptr,
          pOffsets.ptr,
          pMatched.ptr
        );

        if (totalMoves >= 0) {
          const cf4 = pCf4.copy();
          for (let c = 0; c < ALPHABET_SIZE; c++) {
            for (let f = 0; f < Math.min(4, cfDim); f++) {
              cfData[c * cfDim + f] = cf4[c * 4 + f];
            }
          }

          const numActive = pNumActive.copy()[0];
          if (cfDim >= 6 && beliefObserverQSession && numActive > 0 && totalMoves > 0) {
            const activeC = pActiveC.copy().subarray(0, numActive);
            const offsets = pOffsets.copy().subarray(0, numActive + 1);
            const matchedLoc = pMatched.copy().subarray(0, numActive);
            const boardBt = pBt.copy();
            const boardBb = pBb.copy();
            const boardCs = pCs.copy();
            const boardCsc = pCsc.copy();
            const boardAnc = pAnc.copy();
            const obsRackAll = pObsRack.copy();
            const obsUnseenAll = pObsUnseen.copy();
            const obsScAll = pObsSc.copy();

            const moveAllocs: { free: () => void }[] = [];
            const trackMoveI32 = (len: number) => {
              const b = allocI32(len);
              moveAllocs.push(b);
              return b;
            };

            let allMt: Int32Array;
            let allRow: Int32Array;
            let allCol: Int32Array;
            let allDir: Int32Array;
            let allTl: Int32Array;
            let allTp: Int32Array;
            let allTiles: Int32Array;
            let allTib: Int32Array;
            let allSc: Int32Array;
            let allLv: Int32Array;
            let allBg: Int32Array;
            let copyOk = false;

            try {
              const mEnv = trackMoveI32(totalMoves);
              const mMt = trackMoveI32(totalMoves);
              const mRow = trackMoveI32(totalMoves);
              const mCol = trackMoveI32(totalMoves);
              const mDir = trackMoveI32(totalMoves);
              const mTl = trackMoveI32(totalMoves);
              const mTp = trackMoveI32(totalMoves);
              const mTiles = trackMoveI32(totalMoves * 15);
              const mTib = trackMoveI32(totalMoves * 15);
              const mSc = trackMoveI32(totalMoves);
              const mLv = trackMoveI32(totalMoves * ALPHABET_SIZE);
              const mBg = trackMoveI32(totalMoves);

              M._zb_belief_cf_copy_moves(
                mEnv.ptr, mMt.ptr, mRow.ptr, mCol.ptr, mDir.ptr, mTl.ptr,
                mTp.ptr, mTiles.ptr, mTib.ptr, mSc.ptr, mLv.ptr, mBg.ptr
              );
              allMt = mMt.copy();
              allRow = mRow.copy();
              allCol = mCol.copy();
              allDir = mDir.copy();
              allTl = mTl.copy();
              allTp = mTp.copy();
              allTiles = mTiles.copy();
              allTib = mTib.copy();
              allSc = mSc.copy();
              allLv = mLv.copy();
              allBg = mBg.copy();
              copyOk = true;
            } catch (err) {
              console.warn("Belief Observer-Q CSR allocation failed; using movegen CF4 only:", err);
              allMt = new Int32Array(0);
              allRow = new Int32Array(0);
              allCol = new Int32Array(0);
              allDir = new Int32Array(0);
              allTl = new Int32Array(0);
              allTp = new Int32Array(0);
              allTiles = new Int32Array(0);
              allTib = new Int32Array(0);
              allSc = new Int32Array(0);
              allLv = new Int32Array(0);
              allBg = new Int32Array(0);
            } finally {
              for (const b of moveAllocs) b.free();
            }

            if (copyOk) {
              // Chunk envs so each Observer-Q ORT call stays safely within WebGPU buffer limits
              // (especially important when opponent's last move used a blank and T is large).
              const MAX_CHUNK_MOVES = 4096;
              try {
                let bStart = 0;
                while (bStart < numActive) {
                  let bEnd = bStart + 1;
                  while (
                    bEnd < numActive &&
                    offsets[bEnd + 1] - offsets[bStart] <= MAX_CHUNK_MOVES
                  ) {
                    bEnd++;
                  }
                  const chunkB = bEnd - bStart;
                  const mvLo = offsets[bStart];
                  const mvHi = offsets[bEnd];
                  const chunkT = mvHi - mvLo;

                  if (chunkT > 0) {
                    const localEnvIdx = new Int32Array(chunkT);
                    for (let lb = 0; lb < chunkB; lb++) {
                      const eLo = offsets[bStart + lb] - mvLo;
                      const eHi = offsets[bStart + lb + 1] - mvLo;
                      localEnvIdx.fill(lb, eLo, eHi);
                    }

                    const oqFeeds: Record<string, ort.Tensor> = {
                      board_tiles: new ort.Tensor("int32", boardBt, [1, BOARD_SQUARES]),
                      board_is_blank: new ort.Tensor("int32", boardBb, [1, BOARD_SQUARES]),
                      cross_sets: new ort.Tensor("int32", boardCs, [1, BOARD_SQUARES, 2]),
                      cross_scores: new ort.Tensor("int32", boardCsc, [1, BOARD_SQUARES, 2]),
                      anchors: new ort.Tensor("int32", boardAnc, [1, BOARD_SQUARES, 2]),
                      my_rack: new ort.Tensor(
                        "int32",
                        obsRackAll.slice(bStart * ALPHABET_SIZE, bEnd * ALPHABET_SIZE),
                        [chunkB, ALPHABET_SIZE]
                      ),
                      unseen_counts: new ort.Tensor(
                        "int32",
                        obsUnseenAll.slice(bStart * ALPHABET_SIZE, bEnd * ALPHABET_SIZE),
                        [chunkB, ALPHABET_SIZE]
                      ),
                      scalars: new ort.Tensor(
                        "int32",
                        obsScAll.slice(bStart * 6, bEnd * 6),
                        [chunkB, 6]
                      ),
                      move_env_idx: new ort.Tensor("int32", localEnvIdx, [chunkT]),
                      move_type: new ort.Tensor("int32", allMt.slice(mvLo, mvHi), [chunkT]),
                      row: new ort.Tensor("int32", allRow.slice(mvLo, mvHi), [chunkT]),
                      col: new ort.Tensor("int32", allCol.slice(mvLo, mvHi), [chunkT]),
                      dir: new ort.Tensor("int32", allDir.slice(mvLo, mvHi), [chunkT]),
                      tiles_length: new ort.Tensor("int32", allTl.slice(mvLo, mvHi), [chunkT]),
                      tiles_played: new ort.Tensor("int32", allTp.slice(mvLo, mvHi), [chunkT]),
                      tiles: new ort.Tensor("int32", allTiles.slice(mvLo * 15, mvHi * 15), [chunkT, 15]),
                      tile_is_blank: new ort.Tensor("int32", allTib.slice(mvLo * 15, mvHi * 15), [chunkT, 15]),
                      score: new ort.Tensor("int32", allSc.slice(mvLo, mvHi), [chunkT]),
                      leave_counts: new ort.Tensor(
                        "int32",
                        allLv.slice(mvLo * ALPHABET_SIZE, mvHi * ALPHABET_SIZE),
                        [chunkT, ALPHABET_SIZE]
                      ),
                      is_bingo: new ort.Tensor("int32", allBg.slice(mvLo, mvHi), [chunkT]),
                    };

                    const oqOut = await beliefObserverQSession.run(oqFeeds);
                    const qWp = oqOut.wp.data as Float32Array;
                    const qSp = oqOut.spread_pred.data as Float32Array;

                    for (let lb = 0; lb < chunkB; lb++) {
                      const b = bStart + lb;
                      const ci = activeC[b];
                      const lo = offsets[b] - mvLo;
                      const hi = offsets[b + 1] - mvLo;
                      const mLoc = matchedLoc[b];
                      if (hi <= lo || mLoc < 0 || lo + mLoc >= hi) continue;
                      let maxWp = -Infinity;
                      let maxSp = -Infinity;
                      for (let j = lo; j < hi; j++) {
                        if (qWp[j] > maxWp) maxWp = qWp[j];
                        if (qSp[j] > maxSp) maxSp = qSp[j];
                      }
                      const actWp = qWp[lo + mLoc];
                      const actSp = qSp[lo + mLoc];
                      cfData[ci * cfDim + 4] = Math.max(0.0, Math.min(1.0, maxWp - actWp));
                      cfData[ci * cfDim + 5] = Math.max(0.0, Math.min(3.0, (maxSp - actSp) / 50.0));
                    }
                  }
                  bStart = bEnd;
                }
                usedCounterfactualQ = true;
              } catch (err) {
                console.warn("Belief Observer-Q inference failed; falling back to CF4:", err);
                for (let c = 0; c < ALPHABET_SIZE; c++) {
                  cfData[c * cfDim + 4] = 0;
                  cfData[c * cfDim + 5] = 0;
                }
              }
            }
          }
        }
      } finally {
        for (const b of cfAllocs) b.free();
      }
    }
  }

  // Run Zeroberry-Belief v2 ONNX forward pass (B=1)
  const bFeeds: Record<string, ort.Tensor> = {
    board_tiles: new ort.Tensor("int32", rawAfter.boardTiles, [1, BOARD_SQUARES]),
    board_is_blank: new ort.Tensor("int32", rawAfter.boardIsBlank, [1, BOARD_SQUARES]),
    last_placed_mask: new ort.Tensor("int32", lastPlacedMask, [1, BOARD_SQUARES]),
    unseen: new ort.Tensor("int32", rawAfter.unseenCounts, [1, ALPHABET_SIZE]),
    my_rack: new ort.Tensor("int32", rawAfter.myRack, [1, ALPHABET_SIZE]),
    scalars: new ort.Tensor("float32", scalarsData, [1, 12]),
    hist: new ort.Tensor("float32", histData, [1, histLen, 36]),
    cf_feats: new ort.Tensor("float32", cfData, [1, ALPHABET_SIZE, cfDim]),
  };
  const bOut = await beliefSession.run(bFeeds);
  const piLogits = bOut.pi_logits.data as Float32Array;
  const fKeep = bOut.f_keep.data as Float32Array;
  const fExch = bOut.f_exch.data as Float32Array;

  const seedVal = (obsAfter.turnNumber * 7919 + obsAfter.score0 * 31 + obsAfter.score1 * 17 + 1337) >>> 0;
  const dpRes = computeBeliefMarginalsAndLeaves({
    piLogits,
    fKeep,
    fExch: kExch > 0 ? fExch : null,
    unseen: rawAfter.unseenCounts,
    kKeep,
    kExch,
    oppRackSize,
    defensiveEps: bcfg.defensive_eps,
    logitScale: bcfg.logit_scale,
    useUnifComponent: bcfg.use_unif_component,
    seed: seedVal,
  });

  const particles =
    numParticles > 0
      ? sampleBeliefParticles({
          piLogits,
          fKeep,
          fExch: kExch > 0 ? fExch : null,
          unseenCounts: rawAfter.unseenCounts,
          kKeep,
          kExch,
          numSamples: numParticles,
          defensiveEps: bcfg.defensive_eps,
          logitScale: bcfg.logit_scale,
          seed: (seedVal ^ 0x517cc1b7) >>> 0,
        })
      : null;

  return {
    belief: {
      ...dpRes,
      lastOppMoveStr: lastOpp.moveStr,
      usedCounterfactualQ,
      latencyMs: performance.now() - t0,
    },
    particles,
  };
}

async function computeBeliefForState(eventIndex: number | null): Promise<RackBeliefResult | null> {
  const res = await computeBeliefWithParticles(eventIndex, 0);
  return res?.belief ?? null;
}

function readRawObs(): RawObs {
  if (!M) throw new Error("WASM not initialized");
  const bt = allocI32(BOARD_SQUARES);
  const bb = allocI32(BOARD_SQUARES);
  const cs = allocI32(BOARD_SQUARES * 2);
  const csc = allocI32(BOARD_SQUARES * 2);
  const anc = allocI32(BOARD_SQUARES * 2);
  const rack = allocI32(ALPHABET_SIZE);
  const unseen = allocI32(ALPHABET_SIZE);
  const scalars = allocI32(10);
  const r0 = allocI32(ALPHABET_SIZE);
  const r1 = allocI32(ALPHABET_SIZE);
  const s0 = allocI32(1);
  const s1 = allocI32(1);
  try {
    const rc = M._zb_get_obs(
      bt.ptr, bb.ptr, cs.ptr, csc.ptr, anc.ptr, rack.ptr, unseen.ptr, scalars.ptr
    );
    if (rc !== 0) throw new Error(`zb_get_obs failed: ${lastWasmError()}`);
    M._zb_get_racks(r0.ptr, r1.ptr);
    M._zb_get_scores(s0.ptr, s1.ptr);

    const boardTiles = bt.copy();
    const boardIsBlank = bb.copy();
    const crossSets = cs.copy();
    const crossScores = csc.copy();
    const anchors = anc.copy();
    const myRack = rack.copy();
    const unseenCounts = unseen.copy();
    const sc = scalars.copy();
    const rack0 = r0.copy();
    const rack1 = r1.copy();
    const score0 = s0.copy()[0];
    const score1 = s1.copy()[0];

    const obs: GameObservation = {
      boardTiles: Array.from(boardTiles),
      boardIsBlank: Array.from(boardIsBlank),
      myRack: Array.from(myRack),
      unseenCounts: Array.from(unseenCounts),
      rack0: Array.from(rack0),
      rack1: Array.from(rack1),
      score0,
      score1,
      myScore: sc[0],
      oppScore: sc[1],
      bagSize: sc[2],
      oppRackSize: sc[3],
      consecZero: sc[4],
      turnNumber: sc[5],
      playerOnTurn: (sc[6] === 1 ? 1 : 0) as 0 | 1,
      startingPlayer: (sc[7] === 1 ? 1 : 0) as 0 | 1,
      gameOver: sc[8] === 1,
      endReason: sc[9],
    };

    return {
      boardTiles,
      boardIsBlank,
      crossSets,
      crossScores,
      anchors,
      myRack,
      unseenCounts,
      scalars: sc,
      obs,
    };
  } finally {
    bt.free(); bb.free(); cs.free(); csc.free(); anc.free();
    rack.free(); unseen.free(); scalars.free(); r0.free(); r1.free(); s0.free(); s1.free();
  }
}

function copyGeneratedMoves(n: number): RawMoves {
  if (!M) throw new Error("WASM not initialized");
  if (n <= 0) {
    return {
      n: 0,
      moveType: new Int32Array(0),
      row: new Int32Array(0),
      col: new Int32Array(0),
      dir: new Int32Array(0),
      tilesLength: new Int32Array(0),
      tilesPlayed: new Int32Array(0),
      tiles: new Int32Array(0),
      tileIsBlank: new Int32Array(0),
      score: new Int32Array(0),
      leaveCounts: new Int32Array(0),
      isBingo: new Int32Array(0),
    };
  }
  const mt = allocI32(n);
  const row = allocI32(n);
  const col = allocI32(n);
  const dir = allocI32(n);
  const tlen = allocI32(n);
  const tp = allocI32(n);
  const tiles = allocI32(n * 15);
  const tib = allocI32(n * 15);
  const score = allocI32(n);
  const leave = allocI32(n * ALPHABET_SIZE);
  const bingo = allocI32(n);
  try {
    const rc = M._zb_copy_moves(
      mt.ptr, row.ptr, col.ptr, dir.ptr, tlen.ptr, tp.ptr,
      tiles.ptr, tib.ptr, score.ptr, leave.ptr, bingo.ptr
    );
    if (rc !== n) throw new Error(`zb_copy_moves mismatch: ${rc} vs ${n}`);
    return {
      n,
      moveType: mt.copy(),
      row: row.copy(),
      col: col.copy(),
      dir: dir.copy(),
      tilesLength: tlen.copy(),
      tilesPlayed: tp.copy(),
      tiles: tiles.copy(),
      tileIsBlank: tib.copy(),
      score: score.copy(),
      leaveCounts: leave.copy(),
      isBingo: bingo.copy(),
    };
  } finally {
    mt.free(); row.free(); col.free(); dir.free(); tlen.free();
    tp.free(); tiles.free(); tib.free(); score.free(); leave.free(); bingo.free();
  }
}

function genAndReadMoves(): RawMoves {
  if (!M) throw new Error("WASM not initialized");
  const n = M._zb_gen_moves();
  if (n < 0) throw new Error(`zb_gen_moves failed: ${lastWasmError()}`);
  return copyGeneratedMoves(n);
}

function formatMoveIdx(moveIdx: number): string {
  if (!M) return "";
  const ptr = M._malloc(128);
  try {
    const rc = M._zb_format_move(moveIdx, ptr, 128);
    if (rc !== 0) return `#${moveIdx}`;
    return M.UTF8ToString(ptr);
  } finally {
    M._free(ptr);
  }
}

function runExactEndgameSolve(
  curLead: number,
  actualMoveIdx: number | null = null,
  opts?: {
    plies?: number;
    softSec?: number;
    hardSec?: number;
    closeFwMargin?: number;
    allowNonExact?: boolean;
    effPl0?: number;
  }
): ExactSolveInfo | null {
  if (!M) return null;
  const plies = opts?.plies ?? 0;
  const softSec = opts?.softSec ?? 0.25;
  const hardSec = opts?.hardSec ?? 0.45;
  const closeFwMargin = opts?.closeFwMargin ?? 0;
  const allowNonExact = Boolean(opts?.allowNonExact);
  const effPl0 = opts?.effPl0 ?? 24;

  const solveOnce = (firstWin: number): ExactSolveInfo | null => {
    const bestIdx = allocI32(1);
    const spDelta = allocI32(1);
    const depth = allocI32(1);
    const isExactBuf = allocI32(1);
    const actValidBuf = allocI32(1);
    const actDeltaBuf = allocI32(1);
    const pvPtr = M!._malloc(512);
    try {
      const rc = M!._zb_solve_endgame(
        plies,
        softSec,
        hardSec,
        firstWin,
        actualMoveIdx != null ? actualMoveIdx : -1,
        bestIdx.ptr,
        spDelta.ptr,
        depth.ptr,
        isExactBuf.ptr,
        actValidBuf.ptr,
        actDeltaBuf.ptr,
        pvPtr,
        512
      );
      if (rc !== 1) return null;
      const idx = bestIdx.copy()[0];
      const delta = spDelta.copy()[0];
      const d = depth.copy()[0];
      const isExact = isExactBuf.copy()[0] === 1;
      const actValid = actValidBuf.copy()[0] === 1;
      const actDelta = actDeltaBuf.copy()[0];
      if (idx < 0 || d < 2) return null;
      const pv = M!.UTF8ToString(pvPtr);
      const moveStr = formatMoveIdx(idx);
      return {
        moveIdx: idx,
        moveStr,
        spreadDelta: delta,
        finalSpread: curLead + delta,
        depth: d,
        isExact,
        actualValid: actValid,
        actualFinalSpread: actValid ? curLead + actDelta : undefined,
        pv,
      };
    } finally {
      bestIdx.free(); spDelta.free(); depth.free(); isExactBuf.free();
      actValidBuf.free(); actDeltaBuf.free(); M!._free(pvPtr);
    }
  };

  let bestRes = solveOnce(0);
  if (
    closeFwMargin > 0 &&
    Math.abs(curLead) <= closeFwMargin &&
    (!bestRes || bestRes.depth < effPl0)
  ) {
    const fwRes = solveOnce(1);
    if (fwRes && (!bestRes || fwRes.depth > bestRes.depth)) {
      bestRes = fwRes;
    }
  }
  if (!bestRes) return null;
  if (!bestRes.isExact && !allowNonExact) return null;
  return bestRes;
}

async function createOrtSessions(
  qBuf: Uint8Array,
  asBuf: Uint8Array
): Promise<{ backend: "webgpu" | "wasm" }> {
  // Let onnxruntime-web/webgpu's bundled loader resolve its own .wasm via import.meta.url
  // (works natively in both Vite dev and Vite production builds without external CDN).
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";

  // Try WebGPU first if available in this worker context
  let hasWebGpu = false;
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
    if (gpu) {
      const adapter = await gpu.requestAdapter();
      hasWebGpu = adapter != null;
    }
  } catch {
    hasWebGpu = false;
  }

  if (hasWebGpu) {
    try {
      postProgress("models", "Compiling Zeroberry-Q & Zeroberry-AS on WebGPU…", 0.72);
      const qs = await ort.InferenceSession.create(qBuf, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
      });
      const ass = await ort.InferenceSession.create(asBuf, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
      });
      qSession = qs;
      asSession = ass;
      activeBackend = "webgpu";
      return { backend: "webgpu" };
    } catch (err) {
      console.warn("WebGPU session creation failed, falling back to WASM SIMD:", err);
      qSession = null;
      asSession = null;
    }
  }

  postProgress("models", "Initializing Zeroberry-Q & Zeroberry-AS on WASM SIMD…", 0.75);
  qSession = await ort.InferenceSession.create(qBuf, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  asSession = await ort.InferenceSession.create(asBuf, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  activeBackend = "wasm";
  return { backend: "wasm" };
}

async function fallbackToWasmSessions(qBuf: Uint8Array, asBuf: Uint8Array) {
  qSession = await ort.InferenceSession.create(qBuf, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  asSession = await ort.InferenceSession.create(asBuf, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  activeBackend = "wasm";
}

let cachedQBuf: Uint8Array | null = null;
let cachedAsBuf: Uint8Array | null = null;

async function initEngine(): Promise<{ manifest: WebManifest; backend: "webgpu" | "wasm" }> {
  if (M && manifest && qSession && asSession) {
    return { manifest, backend: activeBackend };
  }

  postProgress("manifest", "Loading model manifest…", 0.08);
  const manRes = await fetch(assetUrl("manifest.json"));
  if (!manRes.ok) throw new Error(`Failed to fetch manifest.json (${manRes.status})`);
  manifest = (await manRes.json()) as WebManifest;

  postProgress("assets", "Fetching NWL23 lexicon & neural weights…", 0.22);
  const [kwgBuf, qBuf, asBuf] = await Promise.all([
    fetch(assetUrl(manifest.assets.kwg)).then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch ${manifest!.assets.kwg}`);
      return r.arrayBuffer();
    }),
    fetch(assetUrl(manifest.assets.q_model)).then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch ${manifest!.assets.q_model}`);
      return r.arrayBuffer();
    }),
    fetch(assetUrl(manifest.assets.as_model)).then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch ${manifest!.assets.as_model}`);
      return r.arrayBuffer();
    }),
  ]);
  cachedQBuf = new Uint8Array(qBuf);
  cachedAsBuf = new Uint8Array(asBuf);

  postProgress("wasm", "Initializing MAGPIE WASM rules & endgame engine…", 0.52);
  const wasmJsUrl = assetUrl(manifest.assets.wasm_js);
  const wasmFactoryMod = await import(/* @vite-ignore */ wasmJsUrl);
  const createWasm = wasmFactoryMod.default as (opts?: Record<string, unknown>) => Promise<ZeroberryWasmModule>;
  M = await createWasm({
    locateFile: (file: string) => assetUrl(file),
  });

  const kwgArr = new Uint8Array(kwgBuf);
  const kwgPtr = M._malloc(kwgArr.length);
  M.HEAPU8.set(kwgArr, kwgPtr);
  const rc = M._zb_init(kwgPtr, kwgArr.length);
  M._free(kwgPtr);
  if (rc !== 0) throw new Error(`zb_init failed: ${lastWasmError()}`);

  const { backend } = await createOrtSessions(cachedQBuf, cachedAsBuf);

  // Verify WebGPU executes a real inference cleanly; fall back to WASM if runtime shader fails
  if (backend === "webgpu") {
    try {
      postProgress("warmup", "Warming up WebGPU pipelines…", 0.9);
      M._zb_new_game(42, 0, 0);
      await evaluateCurrentPosition({ maxCandidatesReturn: 4, skipExactSolve: true });
    } catch (err) {
      console.warn("WebGPU warmup failed, seamlessly switching to WASM SIMD:", err);
      await fallbackToWasmSessions(cachedQBuf, cachedAsBuf);
    }
  }

  postProgress("ready", `Ready (${activeBackend.toUpperCase()})`, 1.0);
  return { manifest, backend: activeBackend };
}

/**
 * Evaluate current WASM game position with Zeroberry Strong pipeline:
 *   1. If bag == 0: run MAGPIE's exact pure-rules endgame solver.
 *   2. Run Zeroberry-Q over all legal moves (1 pass) -> spatial heatmaps + tile attention + Q ranks.
 *   3. Select top-K (manifest.as_top_k = 16) + force-include played/exact/greedy move.
 *   4. Extract K post-move after-states in WASM -> run Zeroberry-AS (1 batched pass).
 *   5. Rank by AS win probability (with blowout spread tie-breaking), promoting exact solve if bag==0.
 */
async function evaluateCurrentPosition(opts?: {
  forceIncludeMoveIdx?: number | null;
  forceIncludeIndices?: number[];
  topKOverride?: number;
  scoreAllLegal?: boolean;
  useTta?: boolean;
  useEnsemble?: boolean;
  maxCandidatesReturn?: number;
  skipExactSolve?: boolean;
  egPlies?: number;
  egSoftSec?: number;
  egHardSec?: number;
  egCloseFwMargin?: number;
  allowNonExactEndgame?: boolean;
  searchToken?: number;
  progressStartMs?: number;
}): Promise<PositionEval> {
  if (!M || !manifest || !qSession || !asSession) {
    throw new Error("Engine not initialized");
  }
  const t0 = performance.now();
  const rawObs = readRawObs();
  if (rawObs.obs.gameOver) {
    return {
      candidates: [],
      bestMove: null,
      playedMove: null,
      greedyMove: null,
      spatialProbs: new Array(BOARD_SQUARES * 4).fill(0),
      tileToBoardAttn: new Array(ALPHABET_SIZE * BOARD_SQUARES).fill(0),
      exactSolve: null,
      qOverriddenByAs: false,
      backend: activeBackend,
      latencyMs: 0,
      qLatencyMs: 0,
      asLatencyMs: 0,
      numLegalMoves: 0,
      rackBeliefProbs: null,
    };
  }

  const moves = genAndReadMoves();
  const T = moves.n;
  if (T === 0) {
    return {
      candidates: [],
      bestMove: null,
      playedMove: null,
      greedyMove: null,
      spatialProbs: new Array(BOARD_SQUARES * 4).fill(0),
      tileToBoardAttn: new Array(ALPHABET_SIZE * BOARD_SQUARES).fill(0),
      exactSolve: null,
      qOverriddenByAs: false,
      backend: activeBackend,
      latencyMs: performance.now() - t0,
      qLatencyMs: 0,
      asLatencyMs: 0,
      numLegalMoves: 0,
      rackBeliefProbs: null,
    };
  }

  const curLead = rawObs.obs.myScore - rawObs.obs.oppScore;

  // 1. Exact (or depth-limited in Search mode) bag == 0 endgame solve
  let exactSolve: ExactSolveInfo | null = null;
  if (!opts?.skipExactSolve && rawObs.obs.bagSize === 0) {
    let myRackSum = 0;
    for (let t = 0; t < ALPHABET_SIZE; t++) myRackSum += rawObs.myRack[t];
    const effPl0 = Math.min(24, myRackSum + rawObs.obs.oppRackSize + 5);
    exactSolve = runExactEndgameSolve(curLead, opts?.forceIncludeMoveIdx ?? null, {
      plies: opts?.egPlies,
      softSec: opts?.egSoftSec,
      hardSec: opts?.egHardSec,
      closeFwMargin: opts?.egCloseFwMargin,
      allowNonExact: opts?.allowNonExactEndgame,
      effPl0,
    });
  }

  // 2. Zeroberry-Q forward pass over all T legal moves
  const tQ0 = performance.now();
  const sc6 = rawObs.scalars.subarray(0, 6);
  const qFeeds: Record<string, ort.Tensor> = {
    board_tiles: new ort.Tensor("int32", rawObs.boardTiles, [1, BOARD_SQUARES]),
    board_is_blank: new ort.Tensor("int32", rawObs.boardIsBlank, [1, BOARD_SQUARES]),
    cross_sets: new ort.Tensor("int32", rawObs.crossSets, [1, BOARD_SQUARES, 2]),
    cross_scores: new ort.Tensor("int32", rawObs.crossScores, [1, BOARD_SQUARES, 2]),
    anchors: new ort.Tensor("int32", rawObs.anchors, [1, BOARD_SQUARES, 2]),
    my_rack: new ort.Tensor("int32", rawObs.myRack, [1, ALPHABET_SIZE]),
    unseen_counts: new ort.Tensor("int32", rawObs.unseenCounts, [1, ALPHABET_SIZE]),
    scalars: new ort.Tensor("int32", Int32Array.from(sc6), [1, 6]),
    move_env_idx: new ort.Tensor("int32", new Int32Array(T), [T]),
    move_type: new ort.Tensor("int32", moves.moveType, [T]),
    row: new ort.Tensor("int32", moves.row, [T]),
    col: new ort.Tensor("int32", moves.col, [T]),
    dir: new ort.Tensor("int32", moves.dir, [T]),
    tiles_length: new ort.Tensor("int32", moves.tilesLength, [T]),
    tiles_played: new ort.Tensor("int32", moves.tilesPlayed, [T]),
    tiles: new ort.Tensor("int32", moves.tiles, [T, 15]),
    tile_is_blank: new ort.Tensor("int32", moves.tileIsBlank, [T, 15]),
    score: new ort.Tensor("int32", moves.score, [T]),
    leave_counts: new ort.Tensor("int32", moves.leaveCounts, [T, ALPHABET_SIZE]),
    is_bingo: new ort.Tensor("int32", moves.isBingo, [T]),
  };
  const qOut = await qSession.run(qFeeds);
  const qLatencyMs = performance.now() - tQ0;

  const qWdl = qOut.wdl_probs.data as Float32Array;
  const qSpread = qOut.spread_pred.data as Float32Array;
  const spatialProbs = Array.from(qOut.spatial_probs.data as Float32Array);
  const tileToBoardAttn = Array.from(qOut.tile_to_board_attn.data as Float32Array);

  // Deduplicate empty-board vertical mirror openings (added by WASM only to match human / GCG
  // vertical openings) so Top-K AS evaluation, Q ranks, search, and UI list show distinct plays.
  // If a .gcg game opened vertically (forceIncludeMoveIdx has dir === 1), keep that played
  // vertical orientation and drop its horizontal twin instead.
  let isEmptyBoard = true;
  for (let sq = 0; sq < BOARD_SQUARES; sq++) {
    if (rawObs.boardTiles[sq] !== 0) {
      isEmptyBoard = false;
      break;
    }
  }
  const forceIdx =
    opts?.forceIncludeMoveIdx != null && opts.forceIncludeMoveIdx >= 0 && opts.forceIncludeMoveIdx < T
      ? opts.forceIncludeMoveIdx
      : -1;

  let evalIndices: number[];
  if (isEmptyBoard) {
    const openingKey = (i: number): string => {
      const startOff = moves.dir[i] === 0 ? moves.col[i] : moves.row[i];
      const tlen = moves.tilesLength[i];
      const base = i * 15;
      let s = `${startOff}:${tlen}:`;
      for (let k = 0; k < tlen; k++) {
        s += `${moves.tiles[base + k]}.${moves.tileIsBlank[base + k]},`;
      }
      return s;
    };
    const forcedVertKey =
      forceIdx >= 0 && moves.moveType[forceIdx] === 0 && moves.dir[forceIdx] === 1
        ? openingKey(forceIdx)
        : null;
    const seenKeys = new Set<string>();
    evalIndices = [];
    // Pass 1: non-placements + horizontal openings (swapping in played vertical opening if matched)
    for (let i = 0; i < T; i++) {
      if (moves.moveType[i] !== 0) {
        evalIndices.push(i);
        continue;
      }
      if (moves.dir[i] === 0) {
        const key = openingKey(i);
        if (forcedVertKey !== null && key === forcedVertKey) {
          if (!seenKeys.has(key)) {
            seenKeys.add(key);
            evalIndices.push(forceIdx);
          }
        } else if (!seenKeys.has(key)) {
          seenKeys.add(key);
          evalIndices.push(i);
        }
      }
    }
    // Pass 2: keep any vertical placement that had no horizontal twin (e.g. forced vertical fallback)
    for (let i = 0; i < T; i++) {
      if (moves.moveType[i] === 0 && moves.dir[i] === 1) {
        const key = openingKey(i);
        if (!seenKeys.has(key)) {
          seenKeys.add(key);
          evalIndices.push(i);
        }
      }
    }
  } else {
    evalIndices = Array.from({ length: T }, (_, i) => i);
  }

  const satThresh = manifest.blowout_saturation_threshold ?? 0.94;
  const qWp = new Float32Array(T);
  const qRankScore = new Float32Array(T);
  for (let i = 0; i < T; i++) {
    const wp = qWdl[i * 3 + 2] + 0.5 * qWdl[i * 3 + 1];
    qWp[i] = wp;
    qRankScore[i] = computeRankScore(wp, qSpread[i], satThresh);
  }

  let greedyIdx = evalIndices[0] ?? 0;
  let greedyMaxScore = -1e9;
  for (const i of evalIndices) {
    if (
      moves.score[i] > greedyMaxScore ||
      (moves.score[i] === greedyMaxScore && qRankScore[i] > qRankScore[greedyIdx])
    ) {
      greedyMaxScore = moves.score[i];
      greedyIdx = i;
    }
  }

  // Sort deduplicated indices by Q rank descending
  const allOrder = [...evalIndices];
  allOrder.sort((a, b) => qRankScore[b] - qRankScore[a]);
  const qRankOf = new Int32Array(T);
  for (let r = 0; r < allOrder.length; r++) qRankOf[allOrder[r]] = r + 1;
  const qTop1Idx = allOrder[0];

  // Top-K selection (or ALL legal moves when scoreAllLegal=true) + force-include played/exact/forced/greedy
  const selectedSet = new Set<number>();
  if (opts?.scoreAllLegal) {
    for (const i of allOrder) selectedSet.add(i);
  } else {
    const topK = Math.min(allOrder.length, opts?.topKOverride ?? (manifest.as_top_k || 16));
    for (let i = 0; i < topK; i++) selectedSet.add(allOrder[i]);
  }
  if (forceIdx >= 0) {
    selectedSet.add(forceIdx);
  }
  if (opts?.forceIncludeIndices) {
    for (const fi of opts.forceIncludeIndices) {
      if (fi >= 0 && fi < T) selectedSet.add(fi);
    }
  }
  if (exactSolve && exactSolve.moveIdx >= 0 && exactSolve.moveIdx < T) {
    selectedSet.add(exactSolve.moveIdx);
  }
  selectedSet.add(greedyIdx);

  const selectedIndices = Array.from(selectedSet);
  const K = selectedIndices.length;
  const { sessions: asSessions, effTta: useTta } = selectAsSessions({
    useTta: opts?.useTta,
    useEnsemble: opts?.useEnsemble,
  });
  const nModels = asSessions.length;
  const nViews = nModels * (useTta ? 2 : 1);
  const invViews = 1.0 / nViews;
  const modelTag = nModels > 1 ? `AS ens${nModels}` : "AS-a";

  // 3. Extract K after-states in WASM & run Zeroberry-AS in safe chunks (supports all-legal PEG, 3-model ensemble & 2x TTA!)
  const tAs0 = performance.now();
  const asWdl = new Float32Array(K * 3);
  const asSpread = new Float32Array(K);
  const asDeltaSpread = new Float32Array(K);
  const asOppReply = new Float32Array(K);
  const attnByMoveIdx = new Map<number, number[]>();
  const keepAllAttn = K <= 64;
  let bestSeenRankScore = -Infinity;
  let bestSeenMoveIdx = -1;
  const totalViewPasses = Math.ceil(K / MAX_AS_CHUNK) * nViews;
  let completedViewPasses = 0;

  for (let start = 0; start < K; start += MAX_AS_CHUNK) {
    if (opts?.searchToken != null && opts.searchToken !== currentSearchToken) {
      throw new Error("Search cancelled");
    }
    const end = Math.min(start + MAX_AS_CHUNK, K);
    const chunkK = end - start;

    const idxBuf = allocI32(chunkK);
    const asBt = allocI32(chunkK * BOARD_SQUARES);
    const asBb = allocI32(chunkK * BOARD_SQUARES);
    const asCs = allocI32(chunkK * BOARD_SQUARES * 2);
    const asCsc = allocI32(chunkK * BOARD_SQUARES * 2);
    const asAnc = allocI32(chunkK * BOARD_SQUARES * 2);
    const asNp = allocI32(chunkK * BOARD_SQUARES);
    const asLv = allocI32(chunkK * ALPHABET_SIZE);
    const asUn = allocI32(chunkK * ALPHABET_SIZE);
    const asSc = allocI32(chunkK * 6);
    const asMt = allocI32(chunkK);
    const asMs = allocI32(chunkK);
    const asTp = allocI32(chunkK);
    const asBg = allocI32(chunkK);

    let btArr: Int32Array;
    let bbArr: Int32Array;
    let csArr: Int32Array;
    let cscArr: Int32Array;
    let ancArr: Int32Array;
    let npArr: Int32Array;
    let lvArr: Int32Array;
    let unArr: Int32Array;
    let scArr: Int32Array;
    let mtArr: Int32Array;
    let msArr: Int32Array;
    let tpArr: Int32Array;
    let bgArr: Int32Array;
    try {
      idxBuf.set(selectedIndices.slice(start, end));
      const rc = M._zb_extract_afterstates(
        chunkK, idxBuf.ptr, asBt.ptr, asBb.ptr, asCs.ptr, asCsc.ptr, asAnc.ptr,
        asNp.ptr, asLv.ptr, asUn.ptr, asSc.ptr, asMt.ptr, asMs.ptr, asTp.ptr, asBg.ptr
      );
      if (rc !== 0) throw new Error(`zb_extract_afterstates failed: ${lastWasmError()}`);
      btArr = asBt.copy();
      bbArr = asBb.copy();
      csArr = asCs.copy();
      cscArr = asCsc.copy();
      ancArr = asAnc.copy();
      npArr = asNp.copy();
      lvArr = asLv.copy();
      unArr = asUn.copy();
      scArr = asSc.copy();
      mtArr = asMt.copy();
      msArr = asMs.copy();
      tpArr = asTp.copy();
      bgArr = asBg.copy();
    } finally {
      idxBuf.free(); asBt.free(); asBb.free(); asCs.free(); asCsc.free(); asAnc.free();
      asNp.free(); asLv.free(); asUn.free(); asSc.free(); asMt.free(); asMs.free();
      asTp.free(); asBg.free();
    }

    const lvTensor = new ort.Tensor("int32", lvArr, [chunkK, ALPHABET_SIZE]);
    const unTensor = new ort.Tensor("int32", unArr, [chunkK, ALPHABET_SIZE]);
    const scTensor = new ort.Tensor("int32", scArr, [chunkK, 6]);
    const mtTensor = new ort.Tensor("int32", mtArr, [chunkK]);
    const msTensor = new ort.Tensor("int32", msArr, [chunkK]);
    const tpTensor = new ort.Tensor("int32", tpArr, [chunkK]);
    const bgTensor = new ort.Tensor("int32", bgArr, [chunkK]);

    const asFeeds: Record<string, ort.Tensor> = {
      board_tiles: new ort.Tensor("int32", btArr, [chunkK, BOARD_SQUARES]),
      board_is_blank: new ort.Tensor("int32", bbArr, [chunkK, BOARD_SQUARES]),
      cross_sets: new ort.Tensor("int32", csArr, [chunkK, BOARD_SQUARES, 2]),
      cross_scores: new ort.Tensor("int32", cscArr, [chunkK, BOARD_SQUARES, 2]),
      anchors: new ort.Tensor("int32", ancArr, [chunkK, BOARD_SQUARES, 2]),
      newly_placed: new ort.Tensor("int32", npArr, [chunkK, BOARD_SQUARES]),
      leave_counts: lvTensor,
      unseen_counts: unTensor,
      pre_scalars: scTensor,
      move_type: mtTensor,
      move_score: msTensor,
      tiles_played: tpTensor,
      is_bingo: bgTensor,
    };

    let asFeedsT: Record<string, ort.Tensor> | null = null;
    if (useTta) {
      const tr = transposeAfterstateSpatial(chunkK, btArr, bbArr, csArr, cscArr, ancArr, npArr);
      asFeedsT = {
        board_tiles: new ort.Tensor("int32", tr.btT, [chunkK, BOARD_SQUARES]),
        board_is_blank: new ort.Tensor("int32", tr.bbT, [chunkK, BOARD_SQUARES]),
        cross_sets: new ort.Tensor("int32", tr.csT, [chunkK, BOARD_SQUARES, 2]),
        cross_scores: new ort.Tensor("int32", tr.cscT, [chunkK, BOARD_SQUARES, 2]),
        anchors: new ort.Tensor("int32", tr.ancT, [chunkK, BOARD_SQUARES, 2]),
        newly_placed: new ort.Tensor("int32", tr.npT, [chunkK, BOARD_SQUARES]),
        leave_counts: lvTensor,
        unseen_counts: unTensor,
        pre_scalars: scTensor,
        move_type: mtTensor,
        move_score: msTensor,
        tiles_played: tpTensor,
        is_bingo: bgTensor,
      };
    }

    const wdlAcc = new Float32Array(chunkK * 3);
    const spAcc = new Float32Array(chunkK);
    const dspAcc = new Float32Array(chunkK);
    const oppAcc = new Float32Array(chunkK);
    let primaryAttn: Float32Array | null = null;
    let primaryAttnT: Float32Array | null = null;

    for (let mi = 0; mi < nModels; mi++) {
      if (opts?.searchToken != null && opts.searchToken !== currentSearchToken) {
        throw new Error("Search cancelled");
      }
      const sess = asSessions[mi];
      const out = await sess.run(asFeeds, AS_FULL_FETCHES);
      const oWdl = out.wdl_probs.data as Float32Array;
      const oSp = out.spread_pred.data as Float32Array;
      const oDsp = out.delta_spread.data as Float32Array;
      const oOpp = out.opp_reply_score.data as Float32Array;
      if (mi === 0) primaryAttn = out.tile_to_board_attn.data as Float32Array;
      for (let lj = 0; lj < chunkK; lj++) {
        wdlAcc[lj * 3 + 0] += oWdl[lj * 3 + 0];
        wdlAcc[lj * 3 + 1] += oWdl[lj * 3 + 1];
        wdlAcc[lj * 3 + 2] += oWdl[lj * 3 + 2];
        spAcc[lj] += oSp[lj];
        dspAcc[lj] += oDsp[lj];
        oppAcc[lj] += oOpp[lj];
      }
      completedViewPasses++;

      if (useTta && asFeedsT) {
        if (opts?.searchToken != null && opts.searchToken !== currentSearchToken) {
          throw new Error("Search cancelled");
        }
        const outT = await sess.run(asFeedsT, AS_FULL_FETCHES);
        const oWdlT = outT.wdl_probs.data as Float32Array;
        const oSpT = outT.spread_pred.data as Float32Array;
        const oDspT = outT.delta_spread.data as Float32Array;
        const oOppT = outT.opp_reply_score.data as Float32Array;
        if (mi === 0) primaryAttnT = outT.tile_to_board_attn.data as Float32Array;
        for (let lj = 0; lj < chunkK; lj++) {
          wdlAcc[lj * 3 + 0] += oWdlT[lj * 3 + 0];
          wdlAcc[lj * 3 + 1] += oWdlT[lj * 3 + 1];
          wdlAcc[lj * 3 + 2] += oWdlT[lj * 3 + 2];
          spAcc[lj] += oSpT[lj];
          dspAcc[lj] += oDspT[lj];
          oppAcc[lj] += oOppT[lj];
        }
        completedViewPasses++;
      }

      if (opts?.progressStartMs != null && (nModels > 1 || K > MAX_AS_CHUNK)) {
        const stageLabel = opts.scoreAllLegal
          ? `Stage 1 · All-legal ${modelTag}${useTta ? " + 2× TTA" : ""}`
          : `Stage 1 · Root ${modelTag}${useTta ? " + 2× TTA" : ""}`;
        const curDoneMoves = mi === nModels - 1 ? end : start + Math.round((chunkK * (mi + 1)) / nModels);
        postSearchProgress(
          stageLabel,
          completedViewPasses,
          totalViewPasses,
          opts.progressStartMs,
          `${curDoneMoves}/${K} moves · AS-${String.fromCharCode(97 + mi)}`
        );
      }
      if (opts?.searchToken != null) {
        await yieldToEventLoop();
        if (opts.searchToken !== currentSearchToken) throw new Error("Search cancelled");
      }
    }

    const extractAttn = (localJ: number): number[] => {
      const len = ALPHABET_SIZE * BOARD_SQUARES;
      const off = localJ * len;
      if (!primaryAttn) return new Array<number>(len).fill(0);
      if (!primaryAttnT) {
        return Array.from(primaryAttn.subarray(off, off + len));
      }
      const outA = new Array<number>(len);
      for (let t = 0; t < ALPHABET_SIZE; t++) {
        const tOff = off + t * BOARD_SQUARES;
        const dstOff = t * BOARD_SQUARES;
        for (let sq = 0; sq < BOARD_SQUARES; sq++) {
          outA[dstOff + sq] = 0.5 * (primaryAttn[tOff + sq] + primaryAttnT[tOff + TRANSPOSE_SQ_PERM[sq]]);
        }
      }
      return outA;
    };

    for (let lj = 0; lj < chunkK; lj++) {
      const j = start + lj;
      const moveIdx = selectedIndices[j];
      const pL = wdlAcc[lj * 3 + 0] * invViews;
      const pD = wdlAcc[lj * 3 + 1] * invViews;
      const pW = wdlAcc[lj * 3 + 2] * invViews;
      const sp = spAcc[lj] * invViews;
      const dsp = dspAcc[lj] * invViews;
      const opp = oppAcc[lj] * invViews;

      asWdl[j * 3 + 0] = pL;
      asWdl[j * 3 + 1] = pD;
      asWdl[j * 3 + 2] = pW;
      asSpread[j] = sp;
      asDeltaSpread[j] = dsp;
      asOppReply[j] = opp;

      const rs = computeRankScore(pW + 0.5 * pD, sp, satThresh);
      if (keepAllAttn) {
        if (j < 8 || moveIdx === forceIdx) {
          attnByMoveIdx.set(moveIdx, extractAttn(lj));
        }
      } else {
        if (moveIdx === forceIdx) {
          attnByMoveIdx.set(moveIdx, extractAttn(lj));
        } else if (rs > bestSeenRankScore) {
          if (bestSeenMoveIdx >= 0 && bestSeenMoveIdx !== forceIdx) {
            attnByMoveIdx.delete(bestSeenMoveIdx);
          }
          bestSeenRankScore = rs;
          bestSeenMoveIdx = moveIdx;
          attnByMoveIdx.set(moveIdx, extractAttn(lj));
        }
      }
    }

    if (opts?.progressStartMs != null && nModels === 1 && K <= MAX_AS_CHUNK) {
      const stageLabel = opts.scoreAllLegal
        ? `Stage 1 · All-legal ${modelTag}${useTta ? " + 2× TTA" : ""}`
        : `Stage 1 · Root ${modelTag}${useTta ? " + 2× TTA" : ""}`;
      postSearchProgress(stageLabel, end, K, opts.progressStartMs, `${end}/${K} moves`);
    }
  }
  const asLatencyMs = performance.now() - tAs0;

  const evals: CandidateMoveEval[] = [];
  for (let j = 0; j < K; j++) {
    const i = selectedIndices[j];
    const pLoss = asWdl[j * 3 + 0];
    const pDraw = asWdl[j * 3 + 1];
    const pWin = asWdl[j * 3 + 2];
    const modelWp = pWin + 0.5 * pDraw;
    const modelSpread = asSpread[j];
    let wp = modelWp;
    let spread = modelSpread;
    let deltaSpread = asDeltaSpread[j];
    const oppReplyScore = asOppReply[j];
    const isExact = exactSolve != null && exactSolve.isExact && exactSolve.moveIdx === i;

    if (isExact && exactSolve) {
      spread = exactSolve.finalSpread;
      deltaSpread = exactSolve.finalSpread - (curLead + moves.score[i]);
      wp = exactSolve.finalSpread > 0 ? 1.0 : exactSolve.finalSpread < 0 ? 0.0 : 0.5;
    }

    const leaveSlice = Array.from(moves.leaveCounts.subarray(i * ALPHABET_SIZE, (i + 1) * ALPHABET_SIZE));
    const rankScore = isExact
      ? 10.0 + computeRankScore(wp, spread, satThresh)
      : computeRankScore(wp, spread, satThresh);

    evals.push({
      moveIdx: i,
      moveStr: formatMoveIdx(i),
      moveType: moves.moveType[i] as 0 | 1 | 2,
      row: moves.row[i],
      col: moves.col[i],
      dir: (moves.dir[i] === 1 ? 1 : 0) as 0 | 1,
      tilesLength: moves.tilesLength[i],
      tilesPlayed: moves.tilesPlayed[i],
      tiles: Array.from(moves.tiles.subarray(i * 15, (i + 1) * 15)),
      tileIsBlank: Array.from(moves.tileIsBlank.subarray(i * 15, (i + 1) * 15)),
      score: moves.score[i],
      leaveCounts: leaveSlice,
      leaveStr: countsToRackString(leaveSlice),
      isBingo: moves.isBingo[i] === 1,
      wp,
      wdl: isExact && exactSolve
        ? exactSolve.finalSpread > 0
          ? [0, 0, 1]
          : exactSolve.finalSpread < 0
            ? [1, 0, 0]
            : [0, 1, 0]
        : [pLoss, pDraw, pWin],
      spread,
      deltaSpread,
      modelWp,
      modelSpread,
      oppReplyScore,
      rankScore,
      qRank: qRankOf[i],
      asRank: 0,
      qWp: qWp[i],
      qSpread: qSpread[i],
      isExactSolve: isExact,
      pv: isExact && exactSolve ? exactSolve.pv : undefined,
      solveDepth: isExact && exactSolve ? exactSolve.depth : undefined,
      asTileToBoardAttn: attnByMoveIdx.get(i),
    });
  }

  evals.sort((a, b) => b.rankScore - a.rankScore);
  for (let r = 0; r < evals.length; r++) {
    evals[r].asRank = r + 1;
  }

  const bestMove = evals[0] ?? null;
  const playedMove =
    opts?.forceIncludeMoveIdx != null
      ? evals.find((c) => c.moveIdx === opts.forceIncludeMoveIdx) ?? null
      : null;
  const greedyMove = evals.find((c) => c.moveIdx === greedyIdx) ?? null;

  // Keep top N candidates (default 8) plus playedMove and any forceIncludeIndices (e.g. PASS in PEG)
  const limit = opts?.maxCandidatesReturn ?? 8;
  const trimmed = evals.slice(0, limit);
  const trimmedIds = new Set(trimmed.map((c) => c.moveIdx));
  if (playedMove && !trimmedIds.has(playedMove.moveIdx)) {
    trimmed.push(playedMove);
    trimmedIds.add(playedMove.moveIdx);
  }
  if (exactSolve && exactSolve.moveIdx >= 0 && !trimmedIds.has(exactSolve.moveIdx)) {
    const foundExact = evals.find((c) => c.moveIdx === exactSolve.moveIdx);
    if (foundExact) {
      trimmed.push(foundExact);
      trimmedIds.add(foundExact.moveIdx);
    }
  }
  if (opts?.forceIncludeIndices) {
    for (const fi of opts.forceIncludeIndices) {
      if (!trimmedIds.has(fi)) {
        const found = evals.find((c) => c.moveIdx === fi);
        if (found) {
          trimmed.push(found);
          trimmedIds.add(fi);
        }
      }
    }
  }
  // Drop large per-candidate AS attention arrays except for top-1 & playedMove to keep postMessage fast
  for (let idx = 0; idx < trimmed.length; idx++) {
    if (idx > 0 && trimmed[idx].moveIdx !== playedMove?.moveIdx) {
      delete trimmed[idx].asTileToBoardAttn;
    }
  }

  const qOverriddenByAs = bestMove != null && bestMove.moveIdx !== qTop1Idx;

  return {
    candidates: trimmed,
    bestMove,
    playedMove,
    greedyMove,
    spatialProbs,
    tileToBoardAttn,
    exactSolve,
    qOverriddenByAs,
    backend: activeBackend,
    latencyMs: performance.now() - t0,
    qLatencyMs,
    asLatencyMs,
    numLegalMoves: evalIndices.length,
    rackBeliefProbs: null,
  };
}

/* ---------------- Online CRN + Belief v2 + PEG + Exact Bag 0/1/2 Search ---------------- */

const SEARCH_CHUNK_SLOTS = 32;
const SEARCH_CHUNK_SLOTS_TWO_BLANKS = 16;
const MAX_Q_CHUNK_ENVS = 32;
const MAX_Q_CHUNK_MOVES = 16384;
const MAX_AS_CHUNK = 128;

interface PoolQResult {
  bestLocalIdx: Int32Array;
  bestWp: Float32Array;
  topKLocalIdx: Int32Array[]; // length = liveSlots.length, each up to topK local move indices
  playerOnTurn: Int32Array;
  bagSize: Int32Array;
}

async function runBatchedQOnPool(
  liveSlots: number[],
  totalMovesInStore: number,
  topK = 1
): Promise<PoolQResult> {
  if (!M || !qSession || !manifest) throw new Error("Engine not initialized");
  const B = liveSlots.length;
  const bestLocalIdx = new Int32Array(B);
  const bestWp = new Float32Array(B);
  bestWp.fill(0.5);
  const topKLocalIdx: Int32Array[] = Array.from({ length: B }, () => new Int32Array(0));

  const pSlots = allocI32(B);
  const pBt = allocI32(B * BOARD_SQUARES);
  const pBb = allocI32(B * BOARD_SQUARES);
  const pCs = allocI32(B * BOARD_SQUARES * 2);
  const pCsc = allocI32(B * BOARD_SQUARES * 2);
  const pAnc = allocI32(B * BOARD_SQUARES * 2);
  const pRack = allocI32(B * ALPHABET_SIZE);
  const pUn = allocI32(B * ALPHABET_SIZE);
  const pSc6 = allocI32(B * 6);
  const pPot = allocI32(B);
  const pBag = allocI32(B);

  let btAll: Int32Array;
  let bbAll: Int32Array;
  let csAll: Int32Array;
  let cscAll: Int32Array;
  let ancAll: Int32Array;
  let rackAll: Int32Array;
  let unAll: Int32Array;
  let sc6All: Int32Array;
  let playerOnTurn: Int32Array;
  let bagSize: Int32Array;
  try {
    pSlots.set(liveSlots);
    const rc = M._zb_search_read_obs(
      B, pSlots.ptr, pBt.ptr, pBb.ptr, pCs.ptr, pCsc.ptr, pAnc.ptr,
      pRack.ptr, pUn.ptr, pSc6.ptr, pPot.ptr, pBag.ptr
    );
    if (rc !== 0) throw new Error(`zb_search_read_obs failed: ${lastWasmError()}`);
    btAll = pBt.copy();
    bbAll = pBb.copy();
    csAll = pCs.copy();
    cscAll = pCsc.copy();
    ancAll = pAnc.copy();
    rackAll = pRack.copy();
    unAll = pUn.copy();
    sc6All = pSc6.copy();
    playerOnTurn = pPot.copy();
    bagSize = pBag.copy();
  } finally {
    pSlots.free(); pBt.free(); pBb.free(); pCs.free(); pCsc.free(); pAnc.free();
    pRack.free(); pUn.free(); pSc6.free(); pPot.free(); pBag.free();
  }

  if (totalMovesInStore <= 0) {
    return { bestLocalIdx, bestWp, topKLocalIdx, playerOnTurn, bagSize };
  }

  // Copy CSR move arrays out of WASM in sequential passes so large blank-rack batches
  // never allocate all 67*N int32s simultaneously inside the 512 MB WASM linear heap.
  const copyField = (
    len: number,
    invoke: (ptr: number) => number
  ): Int32Array => {
    const buf = allocI32(len);
    try {
      const copied = invoke(buf.ptr);
      if (copied !== totalMovesInStore) {
        throw new Error(`zb_search_copy_moves mismatch: ${copied} vs ${totalMovesInStore}`);
      }
      return buf.copy();
    } finally {
      buf.free();
    }
  };

  let rawEnv: Int32Array;
  let rawLoc: Int32Array;
  let rawMt: Int32Array;
  let rawRow: Int32Array;
  let rawCol: Int32Array;
  let rawDir: Int32Array;
  let rawTl: Int32Array;
  let rawTp: Int32Array;
  let rawSc: Int32Array;
  let rawBg: Int32Array;
  {
    const mEnv = allocI32(totalMovesInStore);
    const mLoc = allocI32(totalMovesInStore);
    const mMt = allocI32(totalMovesInStore);
    const mRow = allocI32(totalMovesInStore);
    const mCol = allocI32(totalMovesInStore);
    const mDir = allocI32(totalMovesInStore);
    const mTl = allocI32(totalMovesInStore);
    const mTp = allocI32(totalMovesInStore);
    const mSc = allocI32(totalMovesInStore);
    const mBg = allocI32(totalMovesInStore);
    try {
      const copied = M._zb_search_copy_moves(
        mEnv.ptr, mLoc.ptr, mMt.ptr, mRow.ptr, mCol.ptr, mDir.ptr,
        mTl.ptr, mTp.ptr, 0, 0, mSc.ptr, 0, mBg.ptr
      );
      if (copied !== totalMovesInStore) {
        throw new Error(`zb_search_copy_moves mismatch: ${copied} vs ${totalMovesInStore}`);
      }
      rawEnv = mEnv.copy();
      rawLoc = mLoc.copy();
      rawMt = mMt.copy();
      rawRow = mRow.copy();
      rawCol = mCol.copy();
      rawDir = mDir.copy();
      rawTl = mTl.copy();
      rawTp = mTp.copy();
      rawSc = mSc.copy();
      rawBg = mBg.copy();
    } finally {
      mEnv.free(); mLoc.free(); mMt.free(); mRow.free(); mCol.free(); mDir.free();
      mTl.free(); mTp.free(); mSc.free(); mBg.free();
    }
  }
  const rawTiles = copyField(totalMovesInStore * 15, (p) =>
    M!._zb_search_copy_moves(0, 0, 0, 0, 0, 0, 0, 0, p, 0, 0, 0, 0)
  );
  const rawTib = copyField(totalMovesInStore * 15, (p) =>
    M!._zb_search_copy_moves(0, 0, 0, 0, 0, 0, 0, 0, 0, p, 0, 0, 0)
  );
  const rawLv = copyField(totalMovesInStore * ALPHABET_SIZE, (p) =>
    M!._zb_search_copy_moves(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, p, 0)
  );

  // Group CSR moves by liveSlots batch index (slot order is monotonically increasing in store)
  const slotToLb = new Int32Array(64);
  slotToLb.fill(-1);
  for (let lb = 0; lb < B; lb++) slotToLb[liveSlots[lb]] = lb;

  const countsByLb = new Int32Array(B);
  for (let i = 0; i < totalMovesInStore; i++) {
    const lb = slotToLb[rawEnv[i]];
    if (lb >= 0) countsByLb[lb]++;
  }
  const offsets = new Int32Array(B + 1);
  for (let lb = 0; lb < B; lb++) offsets[lb + 1] = offsets[lb] + countsByLb[lb];
  const filteredTotal = offsets[B];
  if (filteredTotal === 0) {
    return { bestLocalIdx, bestWp, topKLocalIdx, playerOnTurn, bagSize };
  }

  // Pack filtered moves contiguously in lb order
  const cursor = Int32Array.from(offsets.subarray(0, B));
  const fLoc = new Int32Array(filteredTotal);
  const fMt = new Int32Array(filteredTotal);
  const fRow = new Int32Array(filteredTotal);
  const fCol = new Int32Array(filteredTotal);
  const fDir = new Int32Array(filteredTotal);
  const fTl = new Int32Array(filteredTotal);
  const fTp = new Int32Array(filteredTotal);
  const fTiles = new Int32Array(filteredTotal * 15);
  const fTib = new Int32Array(filteredTotal * 15);
  const fSc = new Int32Array(filteredTotal);
  const fLv = new Int32Array(filteredTotal * ALPHABET_SIZE);
  const fBg = new Int32Array(filteredTotal);

  for (let i = 0; i < totalMovesInStore; i++) {
    const lb = slotToLb[rawEnv[i]];
    if (lb < 0) continue;
    const dst = cursor[lb]++;
    fLoc[dst] = rawLoc[i];
    fMt[dst] = rawMt[i];
    fRow[dst] = rawRow[i];
    fCol[dst] = rawCol[i];
    fDir[dst] = rawDir[i];
    fTl[dst] = rawTl[i];
    fTp[dst] = rawTp[i];
    fSc[dst] = rawSc[i];
    fBg[dst] = rawBg[i];
    fTiles.set(rawTiles.subarray(i * 15, i * 15 + 15), dst * 15);
    fTib.set(rawTib.subarray(i * 15, i * 15 + 15), dst * 15);
    fLv.set(rawLv.subarray(i * ALPHABET_SIZE, (i + 1) * ALPHABET_SIZE), dst * ALPHABET_SIZE);
  }

  const satThresh = manifest.blowout_saturation_threshold ?? 0.94;
  let bStart = 0;
  while (bStart < B) {
    let bEnd = bStart + 1;
    while (
      bEnd < B &&
      bEnd - bStart < MAX_Q_CHUNK_ENVS &&
      offsets[bEnd + 1] - offsets[bStart] <= MAX_Q_CHUNK_MOVES
    ) {
      bEnd++;
    }
    const chunkB = bEnd - bStart;
    const mvLo = offsets[bStart];
    const mvHi = offsets[bEnd];
    const chunkT = mvHi - mvLo;

    if (chunkT > 0) {
      const localEnvIdx = new Int32Array(chunkT);
      for (let cb = 0; cb < chunkB; cb++) {
        const eLo = offsets[bStart + cb] - mvLo;
        const eHi = offsets[bStart + cb + 1] - mvLo;
        localEnvIdx.fill(cb, eLo, eHi);
      }
      const qFeeds: Record<string, ort.Tensor> = {
        board_tiles: new ort.Tensor("int32", btAll.slice(bStart * BOARD_SQUARES, bEnd * BOARD_SQUARES), [chunkB, BOARD_SQUARES]),
        board_is_blank: new ort.Tensor("int32", bbAll.slice(bStart * BOARD_SQUARES, bEnd * BOARD_SQUARES), [chunkB, BOARD_SQUARES]),
        cross_sets: new ort.Tensor("int32", csAll.slice(bStart * BOARD_SQUARES * 2, bEnd * BOARD_SQUARES * 2), [chunkB, BOARD_SQUARES, 2]),
        cross_scores: new ort.Tensor("int32", cscAll.slice(bStart * BOARD_SQUARES * 2, bEnd * BOARD_SQUARES * 2), [chunkB, BOARD_SQUARES, 2]),
        anchors: new ort.Tensor("int32", ancAll.slice(bStart * BOARD_SQUARES * 2, bEnd * BOARD_SQUARES * 2), [chunkB, BOARD_SQUARES, 2]),
        my_rack: new ort.Tensor("int32", rackAll.slice(bStart * ALPHABET_SIZE, bEnd * ALPHABET_SIZE), [chunkB, ALPHABET_SIZE]),
        unseen_counts: new ort.Tensor("int32", unAll.slice(bStart * ALPHABET_SIZE, bEnd * ALPHABET_SIZE), [chunkB, ALPHABET_SIZE]),
        scalars: new ort.Tensor("int32", sc6All.slice(bStart * 6, bEnd * 6), [chunkB, 6]),
        move_env_idx: new ort.Tensor("int32", localEnvIdx, [chunkT]),
        move_type: new ort.Tensor("int32", fMt.slice(mvLo, mvHi), [chunkT]),
        row: new ort.Tensor("int32", fRow.slice(mvLo, mvHi), [chunkT]),
        col: new ort.Tensor("int32", fCol.slice(mvLo, mvHi), [chunkT]),
        dir: new ort.Tensor("int32", fDir.slice(mvLo, mvHi), [chunkT]),
        tiles_length: new ort.Tensor("int32", fTl.slice(mvLo, mvHi), [chunkT]),
        tiles_played: new ort.Tensor("int32", fTp.slice(mvLo, mvHi), [chunkT]),
        tiles: new ort.Tensor("int32", fTiles.slice(mvLo * 15, mvHi * 15), [chunkT, 15]),
        tile_is_blank: new ort.Tensor("int32", fTib.slice(mvLo * 15, mvHi * 15), [chunkT, 15]),
        score: new ort.Tensor("int32", fSc.slice(mvLo, mvHi), [chunkT]),
        leave_counts: new ort.Tensor("int32", fLv.slice(mvLo * ALPHABET_SIZE, mvHi * ALPHABET_SIZE), [chunkT, ALPHABET_SIZE]),
        is_bingo: new ort.Tensor("int32", fBg.slice(mvLo, mvHi), [chunkT]),
      };

      const qOut = await qSession.run(qFeeds, Q_POOL_FETCHES);
      const qWdl = qOut.wdl_probs.data as Float32Array;
      const qSp = qOut.spread_pred.data as Float32Array;

      for (let cb = 0; cb < chunkB; cb++) {
        const lb = bStart + cb;
        const eLo = offsets[lb] - mvLo;
        const eHi = offsets[lb + 1] - mvLo;
        if (eHi <= eLo) continue;

        if (topK <= 1) {
          let bestR = -Infinity;
          let bestJ = eLo;
          let bestW = 0.5;
          for (let j = eLo; j < eHi; j++) {
            const wp = qWdl[j * 3 + 2] + 0.5 * qWdl[j * 3 + 1];
            const rs = computeRankScore(wp, qSp[j], satThresh);
            if (rs > bestR) {
              bestR = rs;
              bestJ = j;
              bestW = wp;
            }
          }
          bestLocalIdx[lb] = fLoc[mvLo + bestJ];
          bestWp[lb] = bestW;
        } else {
          const nEnv = eHi - eLo;
          const idxs = new Int32Array(nEnv);
          const scores = new Float32Array(nEnv);
          const wps = new Float32Array(nEnv);
          for (let i = 0; i < nEnv; i++) {
            const j = eLo + i;
            const wp = qWdl[j * 3 + 2] + 0.5 * qWdl[j * 3 + 1];
            idxs[i] = i;
            wps[i] = wp;
            scores[i] = computeRankScore(wp, qSp[j], satThresh);
          }
          // Partial selection of topK moves
          const kKeep = Math.min(topK, nEnv);
          const picked = new Int32Array(kKeep);
          for (let k = 0; k < kKeep; k++) {
            let maxPos = k;
            let maxVal = scores[idxs[k]];
            for (let m = k + 1; m < nEnv; m++) {
              if (scores[idxs[m]] > maxVal) {
                maxVal = scores[idxs[m]];
                maxPos = m;
              }
            }
            const tmp = idxs[k];
            idxs[k] = idxs[maxPos];
            idxs[maxPos] = tmp;
            picked[k] = fLoc[mvLo + eLo + idxs[k]];
          }
          bestLocalIdx[lb] = picked[0];
          bestWp[lb] = wps[idxs[0]];
          topKLocalIdx[lb] = picked;
        }
      }
    }
    bStart = bEnd;
  }

  return { bestLocalIdx, bestWp, topKLocalIdx, playerOnTurn, bagSize };
}

async function runBatchedASOnPool(
  slotIndices: number[],
  moveIndices: number[],
  opts?: {
    sessionOverride?: ort.InferenceSession | null;
    useTta?: boolean;
    useEnsemble?: boolean;
    modelIdx?: number;
    excludeModelIdx?: number;
    searchToken?: number;
  }
): Promise<{ wp: Float32Array; spread: Float32Array }> {
  if (!M || !asSession) throw new Error("Engine not initialized");
  const totalK = slotIndices.length;
  const wpOut = new Float32Array(totalK);
  const spOut = new Float32Array(totalK);
  if (totalK === 0) return { wp: wpOut, spread: spOut };

  const { sessions, effTta } = selectAsSessions(opts);
  const nViews = sessions.length * (effTta ? 2 : 1);
  const invViews = 1.0 / nViews;

  for (let start = 0; start < totalK; start += MAX_AS_CHUNK) {
    if (opts?.searchToken != null && opts.searchToken !== currentSearchToken) {
      throw new Error("Search cancelled");
    }
    const end = Math.min(start + MAX_AS_CHUNK, totalK);
    const K = end - start;
    const pSlots = allocI32(K);
    const pMoves = allocI32(K);
    const asBt = allocI32(K * BOARD_SQUARES);
    const asBb = allocI32(K * BOARD_SQUARES);
    const asCs = allocI32(K * BOARD_SQUARES * 2);
    const asCsc = allocI32(K * BOARD_SQUARES * 2);
    const asAnc = allocI32(K * BOARD_SQUARES * 2);
    const asNp = allocI32(K * BOARD_SQUARES);
    const asLv = allocI32(K * ALPHABET_SIZE);
    const asUn = allocI32(K * ALPHABET_SIZE);
    const asSc = allocI32(K * 6);
    const asMt = allocI32(K);
    const asMs = allocI32(K);
    const asTp = allocI32(K);
    const asBg = allocI32(K);

    let btArr: Int32Array;
    let bbArr: Int32Array;
    let csArr: Int32Array;
    let cscArr: Int32Array;
    let ancArr: Int32Array;
    let npArr: Int32Array;
    let lvArr: Int32Array;
    let unArr: Int32Array;
    let scArr: Int32Array;
    let mtArr: Int32Array;
    let msArr: Int32Array;
    let tpArr: Int32Array;
    let bgArr: Int32Array;
    try {
      pSlots.set(slotIndices.slice(start, end));
      pMoves.set(moveIndices.slice(start, end));
      const rc = M._zb_search_extract_afterstates(
        K, pSlots.ptr, pMoves.ptr,
        asBt.ptr, asBb.ptr, asCs.ptr, asCsc.ptr, asAnc.ptr,
        asNp.ptr, asLv.ptr, asUn.ptr, asSc.ptr, asMt.ptr, asMs.ptr, asTp.ptr, asBg.ptr
      );
      if (rc !== 0) throw new Error(`zb_search_extract_afterstates failed: ${lastWasmError()}`);
      btArr = asBt.copy();
      bbArr = asBb.copy();
      csArr = asCs.copy();
      cscArr = asCsc.copy();
      ancArr = asAnc.copy();
      npArr = asNp.copy();
      lvArr = asLv.copy();
      unArr = asUn.copy();
      scArr = asSc.copy();
      mtArr = asMt.copy();
      msArr = asMs.copy();
      tpArr = asTp.copy();
      bgArr = asBg.copy();
    } finally {
      pSlots.free(); pMoves.free(); asBt.free(); asBb.free(); asCs.free(); asCsc.free();
      asAnc.free(); asNp.free(); asLv.free(); asUn.free(); asSc.free(); asMt.free();
      asMs.free(); asTp.free(); asBg.free();
    }

    const lvTensor = new ort.Tensor("int32", lvArr, [K, ALPHABET_SIZE]);
    const unTensor = new ort.Tensor("int32", unArr, [K, ALPHABET_SIZE]);
    const scTensor = new ort.Tensor("int32", scArr, [K, 6]);
    const mtTensor = new ort.Tensor("int32", mtArr, [K]);
    const msTensor = new ort.Tensor("int32", msArr, [K]);
    const tpTensor = new ort.Tensor("int32", tpArr, [K]);
    const bgTensor = new ort.Tensor("int32", bgArr, [K]);

    const asFeeds: Record<string, ort.Tensor> = {
      board_tiles: new ort.Tensor("int32", btArr, [K, BOARD_SQUARES]),
      board_is_blank: new ort.Tensor("int32", bbArr, [K, BOARD_SQUARES]),
      cross_sets: new ort.Tensor("int32", csArr, [K, BOARD_SQUARES, 2]),
      cross_scores: new ort.Tensor("int32", cscArr, [K, BOARD_SQUARES, 2]),
      anchors: new ort.Tensor("int32", ancArr, [K, BOARD_SQUARES, 2]),
      newly_placed: new ort.Tensor("int32", npArr, [K, BOARD_SQUARES]),
      leave_counts: lvTensor,
      unseen_counts: unTensor,
      pre_scalars: scTensor,
      move_type: mtTensor,
      move_score: msTensor,
      tiles_played: tpTensor,
      is_bingo: bgTensor,
    };

    let asFeedsT: Record<string, ort.Tensor> | null = null;
    if (effTta) {
      const tr = transposeAfterstateSpatial(K, btArr, bbArr, csArr, cscArr, ancArr, npArr);
      asFeedsT = {
        board_tiles: new ort.Tensor("int32", tr.btT, [K, BOARD_SQUARES]),
        board_is_blank: new ort.Tensor("int32", tr.bbT, [K, BOARD_SQUARES]),
        cross_sets: new ort.Tensor("int32", tr.csT, [K, BOARD_SQUARES, 2]),
        cross_scores: new ort.Tensor("int32", tr.cscT, [K, BOARD_SQUARES, 2]),
        anchors: new ort.Tensor("int32", tr.ancT, [K, BOARD_SQUARES, 2]),
        newly_placed: new ort.Tensor("int32", tr.npT, [K, BOARD_SQUARES]),
        leave_counts: lvTensor,
        unseen_counts: unTensor,
        pre_scalars: scTensor,
        move_type: mtTensor,
        move_score: msTensor,
        tiles_played: tpTensor,
        is_bingo: bgTensor,
      };
    }

    const wpAcc = new Float32Array(K);
    const spAcc = new Float32Array(K);
    for (let mi = 0; mi < sessions.length; mi++) {
      if (opts?.searchToken != null && opts.searchToken !== currentSearchToken) {
        throw new Error("Search cancelled");
      }
      const sess = sessions[mi];
      const out = await sess.run(asFeeds, AS_POOL_FETCHES);
      const wdl = out.wdl_probs.data as Float32Array;
      const sp = out.spread_pred.data as Float32Array;
      for (let j = 0; j < K; j++) {
        wpAcc[j] += wdl[j * 3 + 2] + 0.5 * wdl[j * 3 + 1];
        spAcc[j] += sp[j];
      }
      if (effTta && asFeedsT) {
        if (opts?.searchToken != null && opts.searchToken !== currentSearchToken) {
          throw new Error("Search cancelled");
        }
        const outT = await sess.run(asFeedsT, AS_POOL_FETCHES);
        const wdlT = outT.wdl_probs.data as Float32Array;
        const spT = outT.spread_pred.data as Float32Array;
        for (let j = 0; j < K; j++) {
          wpAcc[j] += wdlT[j * 3 + 2] + 0.5 * wdlT[j * 3 + 1];
          spAcc[j] += spT[j];
        }
      }
    }

    for (let j = 0; j < K; j++) {
      wpOut[start + j] = wpAcc[j] * invViews;
      spOut[start + j] = spAcc[j] * invViews;
    }
    if (opts?.searchToken != null && totalK > MAX_AS_CHUNK) {
      await yieldToEventLoop();
    }
  }
  return { wp: wpOut, spread: spOut };
}

const MAX_VLEAF_M_CHUNK = 9;

/**
 * Board-cached Stage 2.1 world evaluator matching `zeroberry/models/vleaf.py::CachedVLeafEvaluator`:
 *   1. Extracts deterministic post-move afterstates for the `M` root candidates via WASM.
 *   2. Runs a single blind `AS-a` trunk pass (`AS_VLEAF_FETCHES`, no TTA) per candidate.
 *   3. Samples exact CRN-coupled `[M, R, 27]` `(opp_rack, my_rack_after)` worlds from public unseen + Belief v2.
 *   4. Runs `zeroberry_cached_vleaf.onnx` (encode_cache + score_worlds on-GPU) across all `M * R` worlds.
 */
async function evalCachedVLeafStage1(params: {
  candMoveIndices: number[];
  rootRaw: RawObs;
  worldSeeds: { lo: Uint32Array; hi: Uint32Array };
  oppLeaves?: Uint8Array | null;
  oppExch?: Uint8Array | null;
  useSpread: boolean;
  stageLabel: string;
  progressOffset: number;
  progressTotal: number;
  tStart: number;
  searchToken: number;
}): Promise<{ worldVal: Float64Array; worldWp: Float64Array; worldSpread: Float64Array }> {
  const {
    candMoveIndices,
    rootRaw,
    worldSeeds,
    oppLeaves = null,
    oppExch = null,
    useSpread,
    stageLabel,
    progressOffset,
    progressTotal,
    tStart,
    searchToken,
  } = params;
  if (!M || !asSession || !cachedVLeafSession) {
    throw new Error("CachedVLeaf sessions not initialized");
  }
  const M_c = candMoveIndices.length;
  const R = worldSeeds.lo.length;
  const worldVal = new Float64Array(M_c * R);
  const worldWp = new Float64Array(M_c * R);
  const worldSpread = new Float64Array(M_c * R);

  for (let mStart = 0; mStart < M_c; mStart += MAX_VLEAF_M_CHUNK) {
    if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
    const mEnd = Math.min(mStart + MAX_VLEAF_M_CHUNK, M_c);
    const chunkM = mEnd - mStart;

    const idxBuf = allocI32(chunkM);
    const asBt = allocI32(chunkM * BOARD_SQUARES);
    const asBb = allocI32(chunkM * BOARD_SQUARES);
    const asCs = allocI32(chunkM * BOARD_SQUARES * 2);
    const asCsc = allocI32(chunkM * BOARD_SQUARES * 2);
    const asAnc = allocI32(chunkM * BOARD_SQUARES * 2);
    const asNp = allocI32(chunkM * BOARD_SQUARES);
    const asLv = allocI32(chunkM * ALPHABET_SIZE);
    const asUn = allocI32(chunkM * ALPHABET_SIZE);
    const asSc = allocI32(chunkM * 6);
    const asMt = allocI32(chunkM);
    const asMs = allocI32(chunkM);
    const asTp = allocI32(chunkM);
    const asBg = allocI32(chunkM);

    let btArr: Int32Array;
    let bbArr: Int32Array;
    let csArr: Int32Array;
    let cscArr: Int32Array;
    let ancArr: Int32Array;
    let npArr: Int32Array;
    let lvArr: Int32Array;
    let unArr: Int32Array;
    let scArr: Int32Array;
    let mtArr: Int32Array;
    let msArr: Int32Array;
    let tpArr: Int32Array;
    let bgArr: Int32Array;
    try {
      idxBuf.set(candMoveIndices.slice(mStart, mEnd));
      const rc = M._zb_extract_afterstates(
        chunkM, idxBuf.ptr, asBt.ptr, asBb.ptr, asCs.ptr, asCsc.ptr, asAnc.ptr,
        asNp.ptr, asLv.ptr, asUn.ptr, asSc.ptr, asMt.ptr, asMs.ptr, asTp.ptr, asBg.ptr
      );
      if (rc !== 0) throw new Error(`zb_extract_afterstates failed: ${lastWasmError()}`);
      btArr = asBt.copy();
      bbArr = asBb.copy();
      csArr = asCs.copy();
      cscArr = asCsc.copy();
      ancArr = asAnc.copy();
      npArr = asNp.copy();
      lvArr = asLv.copy();
      unArr = asUn.copy();
      scArr = asSc.copy();
      mtArr = asMt.copy();
      msArr = asMs.copy();
      tpArr = asTp.copy();
      bgArr = asBg.copy();
    } finally {
      idxBuf.free(); asBt.free(); asBb.free(); asCs.free(); asCsc.free(); asAnc.free();
      asNp.free(); asLv.free(); asUn.free(); asSc.free(); asMt.free(); asMs.free();
      asTp.free(); asBg.free();
    }

    const lvTensor = new ort.Tensor("int32", lvArr, [chunkM, ALPHABET_SIZE]);
    const unTensor = new ort.Tensor("int32", unArr, [chunkM, ALPHABET_SIZE]);
    const asFeeds: Record<string, ort.Tensor> = {
      board_tiles: new ort.Tensor("int32", btArr, [chunkM, BOARD_SQUARES]),
      board_is_blank: new ort.Tensor("int32", bbArr, [chunkM, BOARD_SQUARES]),
      cross_sets: new ort.Tensor("int32", csArr, [chunkM, BOARD_SQUARES, 2]),
      cross_scores: new ort.Tensor("int32", cscArr, [chunkM, BOARD_SQUARES, 2]),
      anchors: new ort.Tensor("int32", ancArr, [chunkM, BOARD_SQUARES, 2]),
      newly_placed: new ort.Tensor("int32", npArr, [chunkM, BOARD_SQUARES]),
      leave_counts: lvTensor,
      unseen_counts: unTensor,
      pre_scalars: new ort.Tensor("int32", scArr, [chunkM, 6]),
      move_type: new ort.Tensor("int32", mtArr, [chunkM]),
      move_score: new ort.Tensor("int32", msArr, [chunkM]),
      tiles_played: new ort.Tensor("int32", tpArr, [chunkM]),
      is_bingo: new ort.Tensor("int32", bgArr, [chunkM]),
    };

    const asOut = await asSession.run(asFeeds, AS_VLEAF_FETCHES);
    if (searchToken !== currentSearchToken) throw new Error("Search cancelled");

    const { oppRack, myRackAfter } = sampleCrnWorldRacks({
      unseenPre: rootRaw.unseenCounts,
      bagSize: rootRaw.obs.bagSize,
      oppRackSize: rootRaw.obs.oppRackSize,
      candMoveTypes: mtArr,
      candTilesPlayed: tpArr,
      candLeaves: lvArr,
      worldSeeds,
      worldOppLeaves: oppLeaves,
      worldOppExch: oppExch,
    });

    const vleafFeeds: Record<string, ort.Tensor> = {
      tokens: asOut.tokens,
      sq_tile_fit: asOut.sq_tile_fit,
      base_wdl_logits: asOut.wdl_logits,
      base_spread_pred: asOut.spread_pred,
      bag_after: asOut.bag_after,
      unseen_after: unTensor,
      leave_counts: lvTensor,
      opp_rack: new ort.Tensor("int32", oppRack, [chunkM, R, ALPHABET_SIZE]),
      my_rack_after: new ort.Tensor("int32", myRackAfter, [chunkM, R, ALPHABET_SIZE]),
    };

    const vlOut = await cachedVLeafSession.run(vleafFeeds);
    const vlWdl = vlOut.wdl_probs.data as Float32Array;
    const vlSp = vlOut.spread_pred.data as Float32Array;

    for (let lm = 0; lm < chunkM; lm++) {
      const m = mStart + lm;
      for (let r = 0; r < R; r++) {
        const srcIdx = lm * R + r;
        const dstIdx = m * R + r;
        const wp = vlWdl[srcIdx * 3 + 2] + 0.5 * vlWdl[srcIdx * 3 + 1];
        const sp = vlSp[srcIdx];
        worldWp[dstIdx] = wp;
        worldSpread[dstIdx] = sp;
        worldVal[dstIdx] = useSpread ? sp / 100.0 : wp;
      }
    }

    postSearchProgress(
      stageLabel,
      progressOffset + mEnd * R,
      progressTotal,
      tStart,
      `${mEnd}/${M_c} cands × ${R} worlds (CachedVLeaf-10L)`
    );
    await yieldToEventLoop();
  }

  return { worldVal, worldWp, worldSpread };
}

function solvePoolSlotEndgame(
  slotIdx: number,
  softSec: number,
  hardSec: number,
  firstWin = 1
): { bestIdx: number; spreadDelta: number; depth: number; isExact: boolean } | null {
  if (!M) return null;
  const pBi = allocI32(1);
  const pSp = allocI32(1);
  const pDp = allocI32(1);
  const pEx = allocI32(1);
  try {
    const rc = M._zb_search_solve_endgame_slot(
      slotIdx, 0, softSec, hardSec, firstWin,
      pBi.ptr, pSp.ptr, pDp.ptr, pEx.ptr
    );
    if (rc !== 1) return null;
    const bestIdx = pBi.copy()[0];
    if (bestIdx < 0) return null;
    return {
      bestIdx,
      spreadDelta: pSp.copy()[0],
      depth: pDp.copy()[0],
      isExact: pEx.copy()[0] === 1,
    };
  } finally {
    pBi.free(); pSp.free(); pDp.free(); pEx.free();
  }
}

async function rolloutLateChunkToTerminal(params: {
  nUsed: number;
  rootMover: number;
  initialGameOver: Int32Array;
  initialS0: Int32Array;
  initialS1: Int32Array;
  initialTotalMoves: number;
  maxPlies: number;
  useEgSolve: boolean;
  egSoftSec: number;
  egHardSec: number;
  rolloutAsK: number;
  useRolloutAsModel: boolean;
  searchToken: number;
}): Promise<Float64Array> {
  const {
    nUsed,
    rootMover,
    initialGameOver,
    initialS0,
    initialS1,
    initialTotalMoves,
    maxPlies,
    useEgSolve,
    egSoftSec,
    egHardSec,
    rolloutAsK,
    useRolloutAsModel,
    searchToken,
  } = params;
  if (!M || !manifest) throw new Error("Engine not initialized");

  const wpChunk = new Float64Array(nUsed);
  const liveMask = new Uint8Array(nUsed);
  const triedEg = new Uint8Array(nUsed);

  const recordTerm = (s: number, s0: number, s1: number) => {
    const sp = rootMover === 0 ? s0 - s1 : s1 - s0;
    wpChunk[s] = sp > 0 ? 1.0 : sp < 0 ? 0.0 : 0.5;
  };

  for (let s = 0; s < nUsed; s++) {
    if (initialGameOver[s] === 1) {
      recordTerm(s, initialS0[s], initialS1[s]);
    } else {
      liveMask[s] = 1;
    }
  }

  let curTotalMoves = initialTotalMoves;
  const satThresh = manifest.blowout_saturation_threshold ?? 0.94;

  for (let ply = 0; ply < maxPlies; ply++) {
    if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
    const liveSlots: number[] = [];
    for (let s = 0; s < nUsed; s++) {
      if (liveMask[s] === 1) liveSlots.push(s);
    }
    if (liveSlots.length === 0) break;

    // Read lightweight bag/player/scores for live slots to trigger 1-shot bag==0 exact solves
    const pSlots = allocI32(liveSlots.length);
    const pSc6 = allocI32(liveSlots.length * 6);
    const pPot = allocI32(liveSlots.length);
    const pBag = allocI32(liveSlots.length);
    let sc6Cur: Int32Array;
    let potCur: Int32Array;
    let bagCur: Int32Array;
    try {
      pSlots.set(liveSlots);
      const rc = M._zb_search_read_obs(
        liveSlots.length, pSlots.ptr, 0, 0, 0, 0, 0, 0, 0, pSc6.ptr, pPot.ptr, pBag.ptr
      );
      if (rc !== 0) throw new Error(`zb_search_read_obs failed: ${lastWasmError()}`);
      sc6Cur = pSc6.copy();
      potCur = pPot.copy();
      bagCur = pBag.copy();
    } finally {
      pSlots.free(); pSc6.free(); pPot.free(); pBag.free();
    }

    const acts = new Int32Array(nUsed);
    acts.fill(-1);
    const needPolSlots: number[] = [];
    let egSolvesInPly = 0;

    for (let i = 0; i < liveSlots.length; i++) {
      const s = liveSlots[i];
      if (useEgSolve && bagCur[i] === 0 && triedEg[s] === 0) {
        triedEg[s] = 1;
        egSolvesInPly++;
        const eg = solvePoolSlotEndgame(s, egSoftSec, egHardSec, 1);
        if (egSolvesInPly % 4 === 0) {
          await yieldToEventLoop();
          if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
        }
        if (eg && eg.isExact) {
          const finMoverSp = sc6Cur[i * 6 + 0] - sc6Cur[i * 6 + 1] + eg.spreadDelta;
          const rootSp = potCur[i] === rootMover ? finMoverSp : -finMoverSp;
          wpChunk[s] = rootSp > 0 ? 1.0 : rootSp < 0 ? 0.0 : 0.5;
          liveMask[s] = 0;
          continue;
        } else if (eg && eg.depth >= 2) {
          acts[s] = eg.bestIdx;
          continue;
        }
      }
      needPolSlots.push(s);
    }

    if (needPolSlots.length > 0) {
      const qRes = await runBatchedQOnPool(needPolSlots, curTotalMoves, rolloutAsK > 0 ? rolloutAsK : 1);
      if (rolloutAsK > 0) {
        const asSlots: number[] = [];
        const asMoves: number[] = [];
        const asStarts = new Int32Array(needPolSlots.length);
        const asCounts = new Int32Array(needPolSlots.length);
        for (let i = 0; i < needPolSlots.length; i++) {
          const topMoves = qRes.topKLocalIdx[i];
          asStarts[i] = asSlots.length;
          asCounts[i] = topMoves.length;
          for (let k = 0; k < topMoves.length; k++) {
            asSlots.push(needPolSlots[i]);
            asMoves.push(topMoves[k]);
          }
        }
        // Matches search.py fast_single=True: rollout_as (4L160) on bag >= rollout_as_min_bag else AS-a, no TTA
        const asRes = await runBatchedASOnPool(asSlots, asMoves, {
          sessionOverride: useRolloutAsModel && rolloutAsSession ? rolloutAsSession : null,
          modelIdx: 0,
          useTta: false,
          useEnsemble: false,
          searchToken,
        });
        for (let i = 0; i < needPolSlots.length; i++) {
          const cnt = asCounts[i];
          if (cnt <= 0) {
            acts[needPolSlots[i]] = 0;
            continue;
          }
          const st = asStarts[i];
          let bestK = 0;
          let bestRs = -Infinity;
          for (let k = 0; k < cnt; k++) {
            const rs = computeRankScore(asRes.wp[st + k], asRes.spread[st + k], satThresh);
            if (rs > bestRs) {
              bestRs = rs;
              bestK = k;
            }
          }
          acts[needPolSlots[i]] = asMoves[st + bestK];
        }
      } else {
        for (let i = 0; i < needPolSlots.length; i++) {
          acts[needPolSlots[i]] = qRes.bestLocalIdx[i];
        }
      }
    }

    const stepMask = new Int32Array(nUsed);
    let anyStep = false;
    for (let s = 0; s < nUsed; s++) {
      if (liveMask[s] === 1) {
        stepMask[s] = 1;
        anyStep = true;
      }
    }
    if (!anyStep) break;

    const pMask = allocI32(nUsed);
    const pMoves = allocI32(nUsed);
    const pGo = allocI32(nUsed);
    const pS0 = allocI32(nUsed);
    const pS1 = allocI32(nUsed);
    let goArr: Int32Array;
    let s0Arr: Int32Array;
    let s1Arr: Int32Array;
    try {
      pMask.set(stepMask);
      pMoves.set(acts);
      curTotalMoves = M._zb_search_step_batch(nUsed, pMask.ptr, pMoves.ptr, pGo.ptr, pS0.ptr, pS1.ptr);
      if (curTotalMoves < 0) throw new Error(`zb_search_step_batch failed: ${lastWasmError()}`);
      goArr = pGo.copy();
      s0Arr = pS0.copy();
      s1Arr = pS1.copy();
    } finally {
      pMask.free(); pMoves.free(); pGo.free(); pS0.free(); pS1.free();
    }

    for (let s = 0; s < nUsed; s++) {
      if (liveMask[s] === 1 && goArr[s] === 1) {
        recordTerm(s, s0Arr[s], s1Arr[s]);
        liveMask[s] = 0;
      }
    }
  }

  // Remaining live slots get Q evaluation from rootMover perspective
  const remSlots: number[] = [];
  for (let s = 0; s < nUsed; s++) {
    if (liveMask[s] === 1) remSlots.push(s);
  }
  if (remSlots.length > 0) {
    const qRem = await runBatchedQOnPool(remSlots, curTotalMoves, 1);
    for (let i = 0; i < remSlots.length; i++) {
      const s = remSlots[i];
      const sameSide = qRem.playerOnTurn[i] === rootMover;
      wpChunk[s] = sameSide ? qRem.bestWp[i] : 1.0 - qRem.bestWp[i];
    }
  }

  return wpChunk;
}

async function evalWorldsForCands(params: {
  candMoveIndices: number[];
  worldSeeds: { lo: Uint32Array; hi: Uint32Array };
  rootMover: number;
  bagSize: number;
  useSpread: boolean;
  isLate: boolean;
  cfg: SearchPresetConfig;
  allowLateAs: boolean;
  leafMode?: "as_ply2_k1" | "as_sym_de_ply2";
  oppLeaves?: Uint8Array | null; // [R * 27]
  oppExch?: Uint8Array | null;   // [R * 27]
  stageLabel: string;
  progressOffset: number;
  progressTotal: number;
  tStart: number;
  searchToken: number;
  chunkSlots?: number;
}): Promise<{ worldVal: Float64Array; worldWp: Float64Array; worldSpread: Float64Array }> {
  const {
    candMoveIndices,
    worldSeeds,
    rootMover,
    bagSize,
    useSpread,
    isLate,
    cfg,
    allowLateAs,
    leafMode = "as_ply2_k1",
    oppLeaves = null,
    oppExch = null,
    stageLabel,
    progressOffset,
    progressTotal,
    tStart,
    searchToken,
    chunkSlots = SEARCH_CHUNK_SLOTS,
  } = params;
  if (!M || !manifest) throw new Error("Engine not initialized");

  const satThresh = manifest.blowout_saturation_threshold ?? 0.94;
  const useRolloutAsHere =
    cfg.useRolloutAs && rolloutAsSession != null && bagSize >= cfg.rolloutAsMinBag;
  const M_c = candMoveIndices.length;
  const R = worldSeeds.lo.length;
  const total = M_c * R;
  const worldVal = new Float64Array(total);
  const worldWp = new Float64Array(total);
  const worldSpread = new Float64Array(total);

  for (let start = 0; start < total; start += chunkSlots) {
    if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
    const end = Math.min(start + chunkSlots, total);
    const nUsed = end - start;

    const mIds = new Int32Array(nUsed);
    const wIds = new Int32Array(nUsed);
    const candsChunk = new Int32Array(nUsed);
    const sloChunk = new Uint32Array(nUsed);
    const shiChunk = new Uint32Array(nUsed);
    const lvChunk = oppLeaves ? new Uint8Array(nUsed * ALPHABET_SIZE) : null;
    const exChunk = oppExch ? new Uint8Array(nUsed * ALPHABET_SIZE) : null;

    for (let k = 0; k < nUsed; k++) {
      const flat = start + k;
      const w = Math.floor(flat / M_c);
      const m = flat % M_c;
      mIds[k] = m;
      wIds[k] = w;
      candsChunk[k] = candMoveIndices[m];
      sloChunk[k] = worldSeeds.lo[w];
      shiChunk[k] = worldSeeds.hi[w];
      if (lvChunk && oppLeaves) {
        lvChunk.set(oppLeaves.subarray(w * ALPHABET_SIZE, (w + 1) * ALPHABET_SIZE), k * ALPHABET_SIZE);
      }
      if (exChunk && oppExch) {
        exChunk.set(oppExch.subarray(w * ALPHABET_SIZE, (w + 1) * ALPHABET_SIZE), k * ALPHABET_SIZE);
      }
    }

    const pCand = allocI32(nUsed);
    const pSlo = allocI32(nUsed);
    const pShi = allocI32(nUsed);
    const pGo = allocI32(nUsed);
    const pS0 = allocI32(nUsed);
    const pS1 = allocI32(nUsed);
    const pLv = lvChunk ? allocU8(lvChunk.length) : null;
    const pEx = exChunk ? allocU8(exChunk.length) : null;

    let totMoves1: number;
    let go1: Int32Array;
    let s0_1: Int32Array;
    let s1_1: Int32Array;
    try {
      pCand.set(candsChunk);
      pSlo.set(sloChunk);
      pShi.set(shiChunk);
      if (pLv && lvChunk) pLv.set(lvChunk);
      if (pEx && exChunk) pEx.set(exChunk);

      totMoves1 = M._zb_search_fork_crn(
        nUsed, pCand.ptr, pSlo.ptr, pShi.ptr,
        pLv ? pLv.ptr : 0, pEx ? pEx.ptr : 0,
        pGo.ptr, pS0.ptr, pS1.ptr
      );
      if (totMoves1 < 0) throw new Error(`zb_search_fork_crn failed: ${lastWasmError()}`);
      go1 = pGo.copy();
      s0_1 = pS0.copy();
      s1_1 = pS1.copy();
    } finally {
      pCand.free(); pSlo.free(); pShi.free(); pGo.free(); pS0.free(); pS1.free();
      pLv?.free(); pEx?.free();
    }

    if (isLate) {
      const wpChunk = await rolloutLateChunkToTerminal({
        nUsed,
        rootMover,
        initialGameOver: go1,
        initialS0: s0_1,
        initialS1: s1_1,
        initialTotalMoves: totMoves1,
        maxPlies: cfg.lateMaxPlies,
        useEgSolve: cfg.lateEgSolve,
        egSoftSec: cfg.lateEgSoftSec,
        egHardSec: cfg.lateEgHardSec,
        rolloutAsK: allowLateAs ? cfg.lateRolloutAsK : 0,
        useRolloutAsModel: useRolloutAsHere,
        searchToken,
      });
      for (let k = 0; k < nUsed; k++) {
        const idx = mIds[k] * R + wIds[k];
        worldWp[idx] = wpChunk[k];
        worldVal[idx] = wpChunk[k];
      }
    } else {
      // Midgame 2-ply CRN evaluation matching zeroberry/search.py:
      // - "as_ply2_k1": Q picks ply-1 & ply-2, single AS-a (no TTA) when leafFastSingle=true else full AS ensemble (+ TTA).
      // - "as_sym_de_ply2" (cross-model double-estimator, search.py lines 739-821):
      //   ply-1 opp & ply-2 mover picked by rollout_as (4L160 in v1.1, top-oppAsK), leaf evaluated by strictly
      //   disjoint AS-a (no TTA) when leafFastSingle=true (else AS-c if no separate rollout_as, or disjoint ensemble + TTA).
      const live1: number[] = [];
      for (let s = 0; s < nUsed; s++) {
        if (go1[s] === 1) {
          const sp = rootMover === 0 ? s0_1[s] - s1_1[s] : s1_1[s] - s0_1[s];
          const wp = sp > 0 ? 1.0 : sp < 0 ? 0.0 : 0.5;
          const idx = mIds[s] * R + wIds[s];
          worldWp[idx] = wp;
          worldSpread[idx] = sp;
          worldVal[idx] = useSpread ? sp / 100.0 : wp;
        } else {
          live1.push(s);
        }
      }

      if (live1.length > 0) {
        const stepMask = new Int32Array(nUsed);
        const stepMoves = new Int32Array(nUsed);

        if (leafMode === "as_sym_de_ply2") {
          const qOpp = await runBatchedQOnPool(live1, totMoves1, Math.max(1, cfg.oppAsK));
          const oppSlots: number[] = [];
          const oppMoves: number[] = [];
          const oppStarts = new Int32Array(live1.length);
          const oppCounts = new Int32Array(live1.length);
          for (let i = 0; i < live1.length; i++) {
            const topM = qOpp.topKLocalIdx[i];
            oppStarts[i] = oppSlots.length;
            oppCounts[i] = topM.length;
            for (let k = 0; k < topM.length; k++) {
              oppSlots.push(live1[i]);
              oppMoves.push(topM[k]);
            }
          }
          // Ply-1 opponent picked by rollout_as (4L160 in v1.1) else primary AS-a (no TTA)
          const oppAs = await runBatchedASOnPool(oppSlots, oppMoves, {
            sessionOverride: useRolloutAsHere ? rolloutAsSession : null,
            modelIdx: 0,
            useTta: false,
            useEnsemble: false,
            searchToken,
          });
          for (let i = 0; i < live1.length; i++) {
            stepMask[live1[i]] = 1;
            const cnt = oppCounts[i];
            if (cnt <= 0) {
              stepMoves[live1[i]] = 0;
              continue;
            }
            const st = oppStarts[i];
            let bestK = 0;
            let bestRs = -Infinity;
            for (let k = 0; k < cnt; k++) {
              const rs = computeRankScore(oppAs.wp[st + k], oppAs.spread[st + k], satThresh);
              if (rs > bestRs) {
                bestRs = rs;
                bestK = k;
              }
            }
            stepMoves[live1[i]] = oppMoves[st + bestK];
          }
        } else {
          const qOpp = await runBatchedQOnPool(live1, totMoves1, 1);
          for (let i = 0; i < live1.length; i++) {
            stepMask[live1[i]] = 1;
            stepMoves[live1[i]] = qOpp.bestLocalIdx[i];
          }
        }

        const pMask = allocI32(nUsed);
        const pMoves = allocI32(nUsed);
        const pGo2 = allocI32(nUsed);
        const pS0_2 = allocI32(nUsed);
        const pS1_2 = allocI32(nUsed);
        let totMoves2: number;
        let go2: Int32Array;
        let s0_2: Int32Array;
        let s1_2: Int32Array;
        try {
          pMask.set(stepMask);
          pMoves.set(stepMoves);
          totMoves2 = M._zb_search_step_batch(nUsed, pMask.ptr, pMoves.ptr, pGo2.ptr, pS0_2.ptr, pS1_2.ptr);
          if (totMoves2 < 0) throw new Error(`zb_search_step_batch failed: ${lastWasmError()}`);
          go2 = pGo2.copy();
          s0_2 = pS0_2.copy();
          s1_2 = pS1_2.copy();
        } finally {
          pMask.free(); pMoves.free(); pGo2.free(); pS0_2.free(); pS1_2.free();
        }

        const live2: number[] = [];
        for (const s of live1) {
          if (go2[s] === 1) {
            const sp = rootMover === 0 ? s0_2[s] - s1_2[s] : s1_2[s] - s0_2[s];
            const wp = sp > 0 ? 1.0 : sp < 0 ? 0.0 : 0.5;
            const idx = mIds[s] * R + wIds[s];
            worldWp[idx] = wp;
            worldSpread[idx] = sp;
            worldVal[idx] = useSpread ? sp / 100.0 : wp;
          } else {
            live2.push(s);
          }
        }

        if (live2.length > 0) {
          if (leafMode === "as_sym_de_ply2") {
            const qPly2 = await runBatchedQOnPool(live2, totMoves2, Math.max(1, cfg.oppAsK));
            const mv2Slots: number[] = [];
            const mv2Moves: number[] = [];
            const mv2Starts = new Int32Array(live2.length);
            const mv2Counts = new Int32Array(live2.length);
            for (let i = 0; i < live2.length; i++) {
              const topM = qPly2.topKLocalIdx[i];
              mv2Starts[i] = mv2Slots.length;
              mv2Counts[i] = topM.length;
              for (let k = 0; k < topM.length; k++) {
                mv2Slots.push(live2[i]);
                mv2Moves.push(topM[k]);
              }
            }
            // Ply-2 mover picked by rollout_as (4L160 in v1.1) else secondary AS-b (model 1 if ensemble else 0, no TTA)
            const hasExtra = cfg.useEnsemble && extraAsSessions.length >= 1;
            const m2Idx = useRolloutAsHere ? 0 : hasExtra ? 1 : 0;
            const mv2As = await runBatchedASOnPool(mv2Slots, mv2Moves, {
              sessionOverride: useRolloutAsHere ? rolloutAsSession : null,
              modelIdx: m2Idx,
              useTta: false,
              useEnsemble: false,
              searchToken,
            });
            const ply2Moves = new Array<number>(live2.length);
            for (let i = 0; i < live2.length; i++) {
              const cnt = mv2Counts[i];
              if (cnt <= 0) {
                ply2Moves[i] = 0;
                continue;
              }
              const st = mv2Starts[i];
              let bestK = 0;
              let bestRs = -Infinity;
              for (let k = 0; k < cnt; k++) {
                const rs = computeRankScore(mv2As.wp[st + k], mv2As.spread[st + k], satThresh);
                if (rs > bestRs) {
                  bestRs = rs;
                  bestK = k;
                }
              }
              ply2Moves[i] = mv2Moves[st + bestK];
            }
            // Cross-model double-estimator leaf matching zeroberry/search.py lines 791-821:
            // - leafFastSingle=true: single model, no TTA -> AS-a (0) when rollout_as (4L160) is disjoint,
            //   else AS-c (2) when >=3 models exist!
            // - leafFastSingle=false: ensemble + TTA excluding m2Idx (or full ensemble when disjoint).
            const asLeaf = cfg.leafFastSingle
              ? await runBatchedASOnPool(live2, ply2Moves, {
                  modelIdx: useRolloutAsHere
                    ? 0
                    : cfg.useEnsemble && extraAsSessions.length >= 2
                      ? 2
                      : 0,
                  useTta: false,
                  useEnsemble: false,
                  searchToken,
                })
              : await runBatchedASOnPool(live2, ply2Moves, {
                  useTta: cfg.useTta,
                  useEnsemble: cfg.useEnsemble,
                  excludeModelIdx: useRolloutAsHere ? undefined : hasExtra ? m2Idx : undefined,
                  searchToken,
                });
            for (let i = 0; i < live2.length; i++) {
              const s = live2[i];
              const idx = mIds[s] * R + wIds[s];
              const sameSide = qPly2.playerOnTurn[i] === rootMover;
              const wp = sameSide ? asLeaf.wp[i] : 1.0 - asLeaf.wp[i];
              const sp = sameSide ? asLeaf.spread[i] : -asLeaf.spread[i];
              worldWp[idx] = wp;
              worldSpread[idx] = sp;
              worldVal[idx] = useSpread ? sp / 100.0 : wp;
            }
          } else {
            const qPly2 = await runBatchedQOnPool(live2, totMoves2, 1);
            const ply2Moves = Array.from(qPly2.bestLocalIdx);
            // Matches search.py lines 940-943: leaf_fast_single=true -> single AS-a (no TTA)!
            const asLeaf = cfg.leafFastSingle
              ? await runBatchedASOnPool(live2, ply2Moves, {
                  modelIdx: 0,
                  useTta: false,
                  useEnsemble: false,
                  searchToken,
                })
              : await runBatchedASOnPool(live2, ply2Moves, {
                  useTta: cfg.useTta,
                  useEnsemble: cfg.useEnsemble,
                  searchToken,
                });
            for (let i = 0; i < live2.length; i++) {
              const s = live2[i];
              const idx = mIds[s] * R + wIds[s];
              const sameSide = qPly2.playerOnTurn[i] === rootMover;
              const wp = sameSide ? asLeaf.wp[i] : 1.0 - asLeaf.wp[i];
              const sp = sameSide ? asLeaf.spread[i] : -asLeaf.spread[i];
              worldWp[idx] = wp;
              worldSpread[idx] = sp;
              worldVal[idx] = useSpread ? sp / 100.0 : wp;
            }
          }
        }
      }
    }

    postSearchProgress(
      stageLabel,
      progressOffset + end,
      progressTotal,
      tStart,
      `${end}/${total} rollouts`
    );
    await yieldToEventLoop();
  }

  return { worldVal, worldWp, worldSpread };
}

async function solveBag1Exact(params: {
  cands: CandidateMoveEval[];
  unseenCounts: Int32Array;
  rootMover: number;
  particles: BeliefParticleSet | null;
  cfg: SearchPresetConfig;
  tStart: number;
  searchToken: number;
}): Promise<{ exactWp: Float64Array; numWorldsPerCand: number }> {
  const { cands, unseenCounts, rootMover, particles, cfg, tStart, searchToken } = params;
  if (!M) throw new Error("Engine not initialized");
  const { tiles, probs } = computeBag1Dist(unseenCounts, particles);
  const M_c = cands.length;
  const U = tiles.length;
  const exactWp = new Float64Array(M_c);
  if (U === 0 || M_c === 0) return { exactWp, numWorldsPerCand: 0 };

  const total = M_c * U;
  for (let start = 0; start < total; start += SEARCH_CHUNK_SLOTS) {
    if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
    const end = Math.min(start + SEARCH_CHUNK_SLOTS, total);
    const nUsed = end - start;

    const mIds = new Int32Array(nUsed);
    const uIds = new Int32Array(nUsed);
    const candArr = new Int32Array(nUsed);
    const tileArr = new Uint8Array(nUsed);
    for (let k = 0; k < nUsed; k++) {
      const flat = start + k;
      const u = Math.floor(flat / M_c);
      const m = flat % M_c;
      mIds[k] = m;
      uIds[k] = u;
      candArr[k] = cands[m].moveIdx;
      tileArr[k] = tiles[u];
    }

    const pCand = allocI32(nUsed);
    const pBT = allocU8(nUsed);
    const pGo = allocI32(nUsed);
    const pS0 = allocI32(nUsed);
    const pS1 = allocI32(nUsed);
    let totMoves: number;
    let go: Int32Array;
    let s0: Int32Array;
    let s1: Int32Array;
    try {
      pCand.set(candArr);
      pBT.set(tileArr);
      totMoves = M._zb_search_fork_bag1(nUsed, pCand.ptr, pBT.ptr, pGo.ptr, pS0.ptr, pS1.ptr);
      if (totMoves < 0) throw new Error(`zb_search_fork_bag1 failed: ${lastWasmError()}`);
      go = pGo.copy();
      s0 = pS0.copy();
      s1 = pS1.copy();
    } finally {
      pCand.free(); pBT.free(); pGo.free(); pS0.free(); pS1.free();
    }

    const wpChunk = await rolloutLateChunkToTerminal({
      nUsed,
      rootMover,
      initialGameOver: go,
      initialS0: s0,
      initialS1: s1,
      initialTotalMoves: totMoves,
      maxPlies: cfg.lateMaxPlies,
      useEgSolve: true,
      egSoftSec: cfg.bag1EgSoftSec,
      egHardSec: cfg.bag1EgHardSec,
      rolloutAsK: cfg.lateRolloutAsK,
      useRolloutAsModel: cfg.useRolloutAs && rolloutAsSession != null && 1 >= cfg.rolloutAsMinBag,
      searchToken,
    });
    for (let k = 0; k < nUsed; k++) {
      exactWp[mIds[k]] += probs[uIds[k]] * wpChunk[k];
    }
    postSearchProgress(
      `Stage 2 · Exact bag=1 (${M_c}×${U} worlds)`,
      end,
      total,
      tStart,
      `${end}/${total} solves`
    );
    await yieldToEventLoop();
  }
  return { exactWp, numWorldsPerCand: U };
}

async function solveBag2Exact(params: {
  cands: CandidateMoveEval[];
  unseenCounts: Int32Array;
  rootMover: number;
  particles: BeliefParticleSet | null;
  cfg: SearchPresetConfig;
  tStart: number;
  searchToken: number;
}): Promise<{ exactWp: Float64Array; numPairsAvg: number }> {
  const { cands, unseenCounts, rootMover, particles, cfg, tStart, searchToken } = params;
  if (!M) throw new Error("Engine not initialized");
  const dist = computeBag2Dist(unseenCounts, particles);
  const M_c = cands.length;
  const exactWp = new Float64Array(M_c);
  if (M_c === 0 || dist.unordP.length === 0) return { exactWp, numPairsAvg: 0 };

  const taskM: number[] = [];
  const taskCand: number[] = [];
  const taskT0: number[] = [];
  const taskT1: number[] = [];
  const taskW: number[] = [];
  for (let m = 0; m < M_c; m++) {
    const c = cands[m];
    const isEmptyBag = c.moveType === 0 && c.tilesPlayed >= 2;
    const t0Arr = isEmptyBag ? dist.unordT0 : dist.ordT0;
    const t1Arr = isEmptyBag ? dist.unordT1 : dist.ordT1;
    const pArr = isEmptyBag ? dist.unordP : dist.ordP;
    for (let j = 0; j < pArr.length; j++) {
      taskM.push(m);
      taskCand.push(c.moveIdx);
      taskT0.push(t0Arr[j]);
      taskT1.push(t1Arr[j]);
      taskW.push(pArr[j]);
    }
  }

  const total = taskM.length;
  for (let start = 0; start < total; start += SEARCH_CHUNK_SLOTS) {
    if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
    const end = Math.min(start + SEARCH_CHUNK_SLOTS, total);
    const nUsed = end - start;

    const pCand = allocI32(nUsed);
    const pT0 = allocU8(nUsed);
    const pT1 = allocU8(nUsed);
    const pGo = allocI32(nUsed);
    const pS0 = allocI32(nUsed);
    const pS1 = allocI32(nUsed);
    let totMoves: number;
    let go: Int32Array;
    let s0: Int32Array;
    let s1: Int32Array;
    try {
      pCand.set(taskCand.slice(start, end));
      pT0.set(taskT0.slice(start, end));
      pT1.set(taskT1.slice(start, end));
      totMoves = M._zb_search_fork_bag2(nUsed, pCand.ptr, pT0.ptr, pT1.ptr, pGo.ptr, pS0.ptr, pS1.ptr);
      if (totMoves < 0) throw new Error(`zb_search_fork_bag2 failed: ${lastWasmError()}`);
      go = pGo.copy();
      s0 = pS0.copy();
      s1 = pS1.copy();
    } finally {
      pCand.free(); pT0.free(); pT1.free(); pGo.free(); pS0.free(); pS1.free();
    }

    const wpChunk = await rolloutLateChunkToTerminal({
      nUsed,
      rootMover,
      initialGameOver: go,
      initialS0: s0,
      initialS1: s1,
      initialTotalMoves: totMoves,
      maxPlies: cfg.lateMaxPlies,
      useEgSolve: true,
      egSoftSec: cfg.bag2EgSoftSec,
      egHardSec: cfg.bag2EgHardSec,
      rolloutAsK: cfg.lateRolloutAsK,
      useRolloutAsModel: cfg.useRolloutAs && rolloutAsSession != null && 2 >= cfg.rolloutAsMinBag,
      searchToken,
    });
    for (let k = 0; k < nUsed; k++) {
      exactWp[taskM[start + k]] += taskW[start + k] * wpChunk[k];
    }
    postSearchProgress(
      `Stage 2 · Exact bag=2 (${M_c} cands · ${total} pairs)`,
      end,
      total,
      tStart,
      `${end}/${total} pairs`
    );
    await yieldToEventLoop();
  }

  return { exactWp, numPairsAvg: Math.round(total / Math.max(1, M_c)) };
}

async function runOnlineSearch(opts: {
  tier: "fast" | "full";
  eventIndex: number | null;
  forceIncludeMoveIdx: number | null;
  skipEarlyGapExit: boolean;
  searchToken: number;
}): Promise<{ obs: GameObservation; eval: PositionEval; belief: RackBeliefResult | null }> {
  if (!M || !manifest) throw new Error("Engine not initialized");
  const tStart = performance.now();
  const cfg = getSearchPreset(opts.tier, manifest.search_config, manifest.capabilities);
  const { searchToken } = opts;

  if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
  const stageTimingsMs: Record<string, number> = {};

  // 1. Run Belief v2 + multiset backward-DP particle sampling BEFORE seeking root
  const tBelief0 = performance.now();
  postSearchProgress(
    "Stage 0 · Zeroberry-Belief v2",
    0,
    1,
    tStart,
    `Inferring opponent rack (${cfg.beliefSamples} particles)`
  );
  let beliefRes: { belief: RackBeliefResult; particles: BeliefParticleSet | null } | null = null;
  try {
    beliefRes = await computeBeliefWithParticles(opts.eventIndex, cfg.beliefSamples);
  } catch (err) {
    console.warn("Belief v2 failed during search; continuing with uniform worlds:", err);
    beliefRes = null;
  }
  stageTimingsMs.stage0_belief = performance.now() - tBelief0;
  // Restore root position cleanly (computeBeliefWithParticles may have sought to prev GCG event)
  if (opts.eventIndex != null) {
    if (M._zb_gcg_seek(opts.eventIndex) !== 0) {
      throw new Error(`Failed seeking to event ${opts.eventIndex}: ${lastWasmError()}`);
    }
  }
  await yieldToEventLoop();
  if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
  const rootRaw = readRawObs();
  const rootObs = rootRaw.obs;
  const bagSz = rootObs.bagSize;
  const curLead = rootObs.myScore - rootObs.oppScore;
  const rootMover = rootObs.playerOnTurn;

  // Lazy-load AS-b, AS-c, AS-4L160 & CachedVLeaf-10L on first Full Search (cached in worker)
  let useEnsemble = false;
  let useRolloutAs = false;
  let hasCachedVLeaf = false;
  if ((cfg.useEnsemble || cfg.useRolloutAs || cfg.stage1LeafMode === "cached_vleaf") && !rootObs.gameOver) {
    const tLazy0 = performance.now();
    const loaded = await ensureFullSearchSessions(searchToken, tStart);
    stageTimingsMs.lazy_load = performance.now() - tLazy0;
    useEnsemble = cfg.useEnsemble && loaded.hasEnsemble;
    useRolloutAs = cfg.useRolloutAs && loaded.hasRolloutAs;
    hasCachedVLeaf =
      cfg.stage1LeafMode === "cached_vleaf" &&
      loaded.hasCachedVLeaf &&
      Boolean(manifest.models.as.has_vleaf_outputs);
    if (cfg.stage1LeafMode === "cached_vleaf" && !hasCachedVLeaf) {
      throw new Error(
        "Full v1.1 search requires CachedVLeaf-10L and AS-a trunk outputs (manifest/assets incomplete)"
      );
    }
    if (cfg.useRolloutAs && !useRolloutAs) {
      throw new Error("Full v1.1 search requires rollout AS-4L160 model (manifest/assets incomplete)");
    }
    await yieldToEventLoop();
    if (searchToken !== currentSearchToken) throw new Error("Search cancelled");
  }
  const effCfg: SearchPresetConfig = {
    ...cfg,
    useEnsemble,
    useRolloutAs,
    stage1LeafMode: cfg.stage1LeafMode,
  };
  const ensembleSize = useEnsemble ? 1 + extraAsSessions.length : 1;

  const allLegalPeg =
    effCfg.latePegAllLegal && bagSz >= 1 && bagSz <= Math.min(7, effCfg.lateBagThresh);

  // Force-include moves for Stage 1 & Stage 2:
  // - Full v1.1 (`allLegalPeg` on 1<=bag<=7): ALL legal moves are scored by AS ens3 + 2x TTA,
  //   and PASS is force-included in Stage 2a (matching zeroberry/search.py lines 1665-1670!).
  // - Fast preview (no all-legal): force-include PASS + best empty/1-stick/2-stick/1-tile.
  const pegExtras: number[] = [];
  if (!rootObs.gameOver && bagSz >= 1 && bagSz <= effCfg.lateBagThresh) {
    const preMoves = genAndReadMoves();
    if (allLegalPeg) {
      for (let i = 0; i < preMoves.n; i++) {
        if (preMoves.moveType[i] === 2) {
          pegExtras.push(i);
          break;
        }
      }
    } else if (!effCfg.latePegV2) {
      const extraSet = new Set<number>();
      let bestEmpty = -1, bestEmptySc = -1e9;
      let bestStick1 = -1, bestStick1Sc = -1e9;
      let bestStick2 = -1, bestStick2Sc = -1e9;
      let bestOneTile = -1, bestOneTileSc = -1e9;
      for (let i = 0; i < preMoves.n; i++) {
        const mt = preMoves.moveType[i];
        const tp = preMoves.tilesPlayed[i];
        const sc = preMoves.score[i];
        if (mt === 2) extraSet.add(i);
        if (mt === 0) {
          if (tp >= bagSz && sc > bestEmptySc) { bestEmptySc = sc; bestEmpty = i; }
          if (bagSz >= 2 && tp === bagSz - 1 && sc > bestStick1Sc) { bestStick1Sc = sc; bestStick1 = i; }
          if (bagSz >= 3 && tp === bagSz - 2 && sc > bestStick2Sc) { bestStick2Sc = sc; bestStick2 = i; }
          if (bagSz >= 2 && tp === 1 && sc > bestOneTileSc) { bestOneTileSc = sc; bestOneTile = i; }
        }
      }
      for (const idx of [bestEmpty, bestStick1, bestStick2, bestOneTile]) {
        if (idx >= 0) extraSet.add(idx);
      }
      pegExtras.push(...extraSet);
    }
  }

  // 2. Root Stage 1: Q -> AS (full 3-model ensemble + 2x TTA for Full Search; all-legal on 1<=bag<=7) + exact bag==0
  const tS1_0 = performance.now();
  const s1ModelLabel = ensembleSize > 1 ? `AS ens${ensembleSize}` : "AS-a";
  postSearchProgress(
    allLegalPeg
      ? `Stage 1 · All-legal ${s1ModelLabel}${effCfg.useTta ? " + 2× TTA" : ""}`
      : `Stage 1 · Root ${s1ModelLabel}${effCfg.useTta ? " + 2× TTA" : ""}`,
    0,
    1,
    tStart,
    allLegalPeg ? "Scoring every legal move…" : `Top-${effCfg.propK} candidates`
  );
  const rootEval = await evaluateCurrentPosition({
    forceIncludeMoveIdx: opts.forceIncludeMoveIdx,
    forceIncludeIndices: pegExtras,
    topKOverride: effCfg.propK,
    scoreAllLegal: allLegalPeg,
    useTta: effCfg.useTta,
    useEnsemble: effCfg.useEnsemble,
    maxCandidatesReturn: 64,
    egPlies: effCfg.egPlies,
    egSoftSec: effCfg.egSoftSec,
    egHardSec: effCfg.egHardSec,
    egCloseFwMargin: effCfg.egCloseFwMargin,
    allowNonExactEndgame: true,
    searchToken,
    progressStartMs: tStart,
  });
  stageTimingsMs.stage1_root = performance.now() - tS1_0;
  if (searchToken !== currentSearchToken) throw new Error("Search cancelled");

  const belief = beliefRes?.belief ?? null;
  const effParticles =
    beliefRes?.particles && bagSz >= 1 && bagSz <= effCfg.beliefMaxBag ? beliefRes.particles : null;
  const usedBelief = effParticles != null;

  const allCands = rootEval.candidates;
  const satThresh = manifest.blowout_saturation_threshold ?? 0.94;
  const hybridThresh = effCfg.hybridBagThresh;
  const useSpread = hybridThresh > 0 && bagSz > hybridThresh;
  const isLateRoot = !useSpread && bagSz > 0 && bagSz <= effCfg.lateBagThresh;
  const isLateEval = !useSpread && bagSz <= effCfg.lateBagThresh;
  const usePegV2Late = isLateRoot && effCfg.latePegV2 && bagSz <= 7;

  // Order Stage-1 candidates by spread (bag > 21) or pure-model WP+blowout rankScore (bag <= 21)
  const stage1Cands = [...allCands];
  if (useSpread) {
    stage1Cands.sort((a, b) => b.modelSpread - a.modelSpread);
  } else {
    stage1Cands.sort(
      (a, b) =>
        computeRankScore(b.modelWp, b.modelSpread, satThresh) -
        computeRankScore(a.modelWp, a.modelSpread, satThresh)
    );
  }
  const asTop1 = stage1Cands[0] ?? null;
  const asTop1Str = asTop1?.moveStr ?? "";

  const finalizeEval = (
    sortedCands: CandidateMoveEval[],
    summary: SearchSummary
  ): { obs: GameObservation; eval: PositionEval; belief: RackBeliefResult | null } => {
    const trimmed = sortedCands.slice(0, 8);
    if (opts.forceIncludeMoveIdx != null) {
      const played = sortedCands.find((c) => c.moveIdx === opts.forceIncludeMoveIdx);
      if (played && !trimmed.some((c) => c.moveIdx === played.moveIdx)) {
        trimmed.push(played);
      }
    }
    // Keep original AS #1 visible if search flipped #1 so user can see the flip clearly!
    if (summary.flippedFromAs && asTop1 && !trimmed.some((c) => c.moveIdx === asTop1.moveIdx)) {
      trimmed.push(asTop1);
    }
    const bestMove = trimmed[0] ?? null;
    const playedMove =
      opts.forceIncludeMoveIdx != null
        ? trimmed.find((c) => c.moveIdx === opts.forceIncludeMoveIdx) ?? rootEval.playedMove
        : null;
    return {
      obs: rootObs,
      eval: {
        ...rootEval,
        candidates: trimmed,
        bestMove,
        playedMove,
        latencyMs: performance.now() - tStart,
        rackBeliefProbs: belief?.holdProbs ?? null,
        searchSummary: summary,
      },
      belief,
    };
  };

  // Trivial / bag==0 endgame exit (exact solve OR depth >= 2 fallback matching search.py)
  const bag0SolverUsable =
    bagSz === 0 &&
    rootEval.exactSolve != null &&
    (rootEval.exactSolve.isExact || rootEval.exactSolve.depth >= 2);
  if (allCands.length <= 1 || bag0SolverUsable) {
    const isExactBag0 = Boolean(bag0SolverUsable && rootEval.exactSolve?.isExact);
    const mode: SearchSummary["mode"] = bag0SolverUsable
      ? isExactBag0
        ? "exact_bag0"
        : "depth_bag0"
      : "early_exit";
    let ordered = [...allCands];
    if (bag0SolverUsable && rootEval.exactSolve) {
      const solveIdx = ordered.findIndex((c) => c.moveIdx === rootEval.exactSolve!.moveIdx);
      if (solveIdx >= 0) {
        const solvedCand: CandidateMoveEval = {
          ...ordered[solveIdx],
          pv: rootEval.exactSolve.pv,
          solveDepth: rootEval.exactSolve.depth,
          searchRank: 1,
          searchUnit: isExactBag0 ? "exact" : "wp",
        };
        ordered.splice(solveIdx, 1);
        ordered.unshift(solvedCand);
      }
    } else if (ordered[0]) {
      ordered[0] = { ...ordered[0], searchRank: 1, searchUnit: "wp" };
    }
    return finalizeEval(ordered, {
      tier: opts.tier,
      mode,
      candidatesSearched: ordered.length,
      worldsEvaluated: 0,
      finalistWorlds: 0,
      usedBelief: false,
      usedSpreadMode: false,
      usedTta: effCfg.useTta,
      ensembleSize,
      scoredAllLegal: allLegalPeg,
      stagesRun: 1,
      stageTimingsMs,
      flippedFromAs: Boolean(
        bag0SolverUsable && asTop1 && ordered[0] && ordered[0].moveIdx !== asTop1.moveIdx
      ),
      asTop1MoveStr: asTop1Str,
      latencyMs: performance.now() - tStart,
    });
  }

  const cValAll = stage1Cands.map((c) => (useSpread ? c.modelSpread / 100.0 : c.modelWp));

  // 3a. Exact pure-rules bag==1 hypergeometric / Belief-marginalized enumeration
  if (
    bagSz === 1 &&
    stage1Cands[0].modelWp < effCfg.decidedWpThresh &&
    stage1Cands[0].modelWp > 1 - effCfg.decidedWpThresh
  ) {
    const tB1 = performance.now();
    const keep = stage1Cands.slice(0, Math.min(effCfg.exactBag1M, stage1Cands.length));
    const bag1Extras =
      effCfg.tier === "full"
        ? pegExtras
        : [...pegExtras, ...(opts.forceIncludeMoveIdx != null ? [opts.forceIncludeMoveIdx] : [])];
    for (const fi of bag1Extras) {
      const found = stage1Cands.find((c) => c.moveIdx === fi);
      if (found && !keep.some((x) => x.moveIdx === found.moveIdx)) keep.push(found);
    }
    const { exactWp, numWorldsPerCand } = await solveBag1Exact({
      cands: keep,
      unseenCounts: rootRaw.unseenCounts,
      rootMover,
      particles: effParticles,
      cfg: effCfg,
      tStart,
      searchToken,
    });
    stageTimingsMs.bag1_exact = performance.now() - tB1;
    const ranked = keep.map((c, i) => ({
      ...c,
      wp: exactWp[i],
      searchWorlds: numWorldsPerCand,
      searchSe: 0,
      searchUnit: "exact" as const,
    }));
    ranked.sort((a, b) => {
      if (Math.abs(b.wp - a.wp) > 1e-12) return b.wp - a.wp;
      if (Math.abs(b.modelWp - a.modelWp) > 1e-9) return b.modelWp - a.modelWp;
      return b.modelSpread - a.modelSpread;
    });
    ranked.forEach((c, idx) => { c.searchRank = idx + 1; });
    return finalizeEval(ranked, {
      tier: opts.tier,
      mode: "exact_bag1",
      candidatesSearched: keep.length,
      worldsEvaluated: keep.length * numWorldsPerCand,
      finalistWorlds: numWorldsPerCand,
      usedBelief,
      usedSpreadMode: false,
      usedTta: effCfg.useTta,
      ensembleSize,
      scoredAllLegal: allLegalPeg,
      stagesRun: 2,
      stageTimingsMs,
      flippedFromAs: Boolean(asTop1 && ranked[0] && ranked[0].moveIdx !== asTop1.moveIdx),
      asTop1MoveStr: asTop1Str,
      latencyMs: performance.now() - tStart,
    });
  }

  // 3b. Exact pure-rules bag==2 hypergeometric / Belief-marginalized enumeration
  if (
    bagSz === 2 &&
    stage1Cands[0].modelWp < effCfg.decidedWpThresh &&
    stage1Cands[0].modelWp > 1 - effCfg.decidedWpThresh
  ) {
    const tB2 = performance.now();
    const keep = stage1Cands.slice(0, Math.min(effCfg.exactBag2M, stage1Cands.length));
    const bag2Extras =
      effCfg.tier === "full"
        ? pegExtras
        : [...pegExtras, ...(opts.forceIncludeMoveIdx != null ? [opts.forceIncludeMoveIdx] : [])];
    for (const fi of bag2Extras) {
      const found = stage1Cands.find((c) => c.moveIdx === fi);
      if (found && !keep.some((x) => x.moveIdx === found.moveIdx)) keep.push(found);
    }
    const { exactWp, numPairsAvg } = await solveBag2Exact({
      cands: keep,
      unseenCounts: rootRaw.unseenCounts,
      rootMover,
      particles: effParticles,
      cfg: effCfg,
      tStart,
      searchToken,
    });
    stageTimingsMs.bag2_exact = performance.now() - tB2;
    const ranked = keep.map((c, i) => ({
      ...c,
      wp: exactWp[i],
      searchWorlds: numPairsAvg,
      searchSe: 0,
      searchUnit: "exact" as const,
    }));
    ranked.sort((a, b) => {
      if (Math.abs(b.wp - a.wp) > 1e-12) return b.wp - a.wp;
      if (Math.abs(b.modelWp - a.modelWp) > 1e-9) return b.modelWp - a.modelWp;
      return b.modelSpread - a.modelSpread;
    });
    ranked.forEach((c, idx) => { c.searchRank = idx + 1; });
    return finalizeEval(ranked, {
      tier: opts.tier,
      mode: "exact_bag2",
      candidatesSearched: keep.length,
      worldsEvaluated: keep.length * numPairsAvg,
      finalistWorlds: numPairsAvg,
      usedBelief,
      usedSpreadMode: false,
      usedTta: effCfg.useTta,
      ensembleSize,
      scoredAllLegal: allLegalPeg,
      stagesRun: 2,
      stageTimingsMs,
      flippedFromAs: Boolean(asTop1 && ranked[0] && ranked[0].moveIdx !== asTop1.moveIdx),
      asTop1MoveStr: asTop1Str,
      latencyMs: performance.now() - tStart,
    });
  }

  // 4. Smart early exit (decided game, or clear Stage-1 WP winner)
  const isDecided =
    stage1Cands[0].modelWp >= effCfg.decidedWpThresh ||
    stage1Cands[0].modelWp <= 1 - effCfg.decidedWpThresh;
  const skipGapExit = opts.skipEarlyGapExit || usePegV2Late;
  const clearGap =
    !skipGapExit &&
    stage1Cands.length >= 2 &&
    stage1Cands[0].modelWp - stage1Cands[1].modelWp >= effCfg.earlyExitGap;
  if (isDecided || clearGap) {
    stage1Cands.forEach((c, idx) => {
      c.searchRank = idx + 1;
      c.searchUnit = useSpread ? "spread" : "wp";
    });
    return finalizeEval(stage1Cands, {
      tier: opts.tier,
      mode: "early_exit",
      candidatesSearched: stage1Cands.length,
      worldsEvaluated: 0,
      finalistWorlds: 0,
      usedBelief,
      usedSpreadMode: useSpread,
      usedTta: effCfg.useTta,
      ensembleSize,
      scoredAllLegal: allLegalPeg,
      stagesRun: 1,
      stageTimingsMs,
      flippedFromAs: false,
      asTop1MoveStr: asTop1Str,
      latencyMs: performance.now() - tStart,
    });
  }

  // 5. Prune Stage-1 contenders matching zeroberry/search.py lines 1774-1825 verbatim!
  const effSearchM = usePegV2Late
    ? Math.max(effCfg.lateSearchM, 32)
    : isLateRoot
      ? effCfg.lateSearchM
      : effCfg.searchM;
  const effPruneGap = usePegV2Late
    ? 0.4
    : isLateRoot && effCfg.tier === "fast"
      ? 0.35
      : effCfg.pruneGap;
  const keepIndices: number[] = [];
  const keepInitSet = new Set<number>();
  for (let i = 0; i < stage1Cands.length; i++) {
    if (stage1Cands[0].modelWp - stage1Cands[i].modelWp <= effPruneGap) {
      keepIndices.push(i);
      keepInitSet.add(i);
    }
  }
  const minKeep =
    effCfg.tier === "fast" && opts.skipEarlyGapExit
      ? Math.min(4, stage1Cands.length)
      : Math.min(2, stage1Cands.length);
  for (let i = 0; i < stage1Cands.length && keepIndices.length < minKeep; i++) {
    if (!keepInitSet.has(i)) {
      keepIndices.push(i);
      keepInitSet.add(i);
    }
  }
  if (keepIndices.length > effSearchM) {
    keepIndices.length = effSearchM;
  }
  const keepSet = new Set(keepIndices);
  const stage2Extras =
    effCfg.tier === "full"
      ? pegExtras
      : [...pegExtras, ...(opts.forceIncludeMoveIdx != null ? [opts.forceIncludeMoveIdx] : [])];
  for (const fi of stage2Extras) {
    const pos = stage1Cands.findIndex((c) => c.moveIdx === fi);
    if (pos >= 0 && !keepSet.has(pos)) {
      keepIndices.push(pos);
      keepSet.add(pos);
    }
  }

  const candsM = keepIndices.map((i) => stage1Cands[i]);
  const priorValM = keepIndices.map((i) => cValAll[i]);
  const M_c = candsM.length;

  const tau = getCalibratedTau(
    bagSz,
    manifest.search_config?.calibrated_tau,
    manifest.search_config?.prior_tau_wp ?? 0.045
  );

  // Exact v1.1 per-stage budgets matching zeroberry/search.py lines 1849-2075:
  const R1 =
    bagSz === 0
      ? 1
      : usePegV2Late
        ? Math.min(effCfg.worldsR1, 64)
        : isLateRoot
          ? effCfg.lateWorldsCap > 0
            ? Math.min(effCfg.worldsR1, Math.min(64, effCfg.lateWorldsCap))
            : effCfg.lateWorldsR1
          : effCfg.worldsR1;
  const effHalveM2 = usePegV2Late ? effCfg.lateHalveM2 : effCfg.halveM2;
  const M2 = Math.min(effHalveM2, M_c);
  const R2 = usePegV2Late
    ? effCfg.lateWorldsR2
    : isLateRoot
      ? effCfg.lateWorldsCap > 0
        ? Math.min(effCfg.worldsR2, effCfg.lateWorldsCap)
        : effCfg.lateWorldsR2
      : effCfg.worldsR2;
  let runStage2 = bagSz > 0 && M2 >= 2 && R2 > 0;
  let runStage3 =
    runStage2 && !usePegV2Late && effCfg.halveM3 >= 2 && effCfg.worldsR3 > 0 && M2 >= 2;
  const M3 = runStage3 ? Math.min(effCfg.halveM3, M2) : 0;
  const R3 = runStage3
    ? isLateRoot && effCfg.lateWorldsCap > 0
      ? Math.min(effCfg.worldsR3, effCfg.lateWorldsCap)
      : effCfg.worldsR3
    : 0;

  const s1ModeIsCachedVLeaf = effCfg.stage1LeafMode === "cached_vleaf";
  const useCachedVLeafNow =
    !isLateEval &&
    s1ModeIsCachedVLeaf &&
    cachedVLeafSession != null &&
    Boolean(manifest.models.as.has_vleaf_outputs) &&
    rootObs.consecZero < 5;
  const usedRolloutAsEligible =
    effCfg.useRolloutAs && rolloutAsSession != null && bagSz >= effCfg.rolloutAsMinBag;
  let didUseRolloutAs = false;
  const searchChunkSlots =
    (rootRaw.myRack[0] ?? 0) >= 2 ? SEARCH_CHUNK_SLOTS_TWO_BLANKS : SEARCH_CHUNK_SLOTS;
  const totalWorldEvals = M_c * R1 + (runStage2 ? M2 * R2 : 0) + (runStage3 ? M3 * R3 : 0);

  const baseSeed =
    ((rootObs.turnNumber + 1) * 2654435761 ^
      (rootObs.score0 * 7919) ^
      (rootObs.score1 * 104729) ^
      (bagSz * 31337)) >>>
    0;
  const seedsR1 = generateWorldSeeds(baseSeed, R1);

  // Without-replacement permutation walk across Stage 2.1, 2.2, and 2.3 (zero double-resampling collapse!)
  const permPool = effParticles && effParticles.numSamples > 0
    ? Int32Array.from({ length: effParticles.numSamples }, (_, i) => i)
    : null;
  let permCursor = 0;
  let permSeed = (baseSeed ^ 0x517cc1b7) >>> 0;
  const reshufflePerm = () => {
    if (!permPool) return;
    for (let i = permPool.length - 1; i > 0; i--) {
      permSeed = (Math.imul(permSeed, 1664525) + 1013904223) >>> 0;
      const j = permSeed % (i + 1);
      const tmp = permPool[i];
      permPool[i] = permPool[j];
      permPool[j] = tmp;
    }
    permCursor = 0;
  };
  const takeParticles = (nW: number): { lv: Uint8Array | null; ex: Uint8Array | null } => {
    if (!effParticles || !permPool || permPool.length === 0) return { lv: null, ex: null };
    const N = permPool.length;
    const lv = new Uint8Array(nW * ALPHABET_SIZE);
    const ex = effParticles.oppExchanged ? new Uint8Array(nW * ALPHABET_SIZE) : null;
    for (let w = 0; w < nW; w++) {
      if (permCursor >= N) reshufflePerm();
      const idx = permPool[permCursor++];
      lv.set(effParticles.oppLeaves.subarray(idx * ALPHABET_SIZE, (idx + 1) * ALPHABET_SIZE), w * ALPHABET_SIZE);
      if (ex && effParticles.oppExchanged) {
        ex.set(effParticles.oppExchanged.subarray(idx * ALPHABET_SIZE, (idx + 1) * ALPHABET_SIZE), w * ALPHABET_SIZE);
      }
    }
    return { lv, ex };
  };

  // Stage 2.1: wide CRN screen (CachedVLeaf-10L on midgame in Full v1.1, else as_ply2_k1 / late terminal)
  const tS21_0 = performance.now();
  const pR1 = takeParticles(R1);
  const s1AllowLateAs = !isLateRoot || M_c <= 8;
  const rolloutModelTag = usedRolloutAsEligible ? "4L160" : "AS";
  const s1LateTag =
    s1AllowLateAs && effCfg.lateRolloutAsK > 0
      ? ` (${rolloutModelTag}-${effCfg.lateRolloutAsK} + EG)`
      : " (Q + EG)";
  if (isLateEval && s1AllowLateAs && effCfg.lateRolloutAsK > 0 && usedRolloutAsEligible) {
    didUseRolloutAs = true;
  }
  const res1 = useCachedVLeafNow
    ? await evalCachedVLeafStage1({
        candMoveIndices: candsM.map((c) => c.moveIdx),
        rootRaw,
        worldSeeds: seedsR1,
        oppLeaves: pR1.lv,
        oppExch: pR1.ex,
        useSpread,
        stageLabel: `Stage 2.1 · ${M_c}×${R1} worlds (CachedVLeaf-10L)`,
        progressOffset: 0,
        progressTotal: totalWorldEvals,
        tStart,
        searchToken,
      })
    : await evalWorldsForCands({
        candMoveIndices: candsM.map((c) => c.moveIdx),
        worldSeeds: seedsR1,
        rootMover,
        bagSize: bagSz,
        useSpread,
        isLate: isLateEval,
        cfg: effCfg,
        allowLateAs: s1AllowLateAs,
        leafMode: "as_ply2_k1",
        oppLeaves: pR1.lv,
        oppExch: pR1.ex,
        stageLabel: `Stage 2.1 · ${M_c}×${R1} worlds${isLateEval ? s1LateTag : " (as_ply2)"}`,
        progressOffset: 0,
        progressTotal: totalWorldEvals,
        tStart,
        searchToken,
        chunkSlots: searchChunkSlots,
      });
  stageTimingsMs.stage2_1 = performance.now() - tS21_0;

  const shrink1 = shrinkagePosteriorDeltas(
    priorValM,
    res1.worldVal,
    M_c,
    R1,
    tau,
    effCfg.seFloor,
    bagSz === 0
  );

  // Per-candidate search state updated progressively by Stage 2.1 -> 2.2 -> 2.3
  const finalPostVal = new Float64Array(M_c);
  const finalPairedSe = new Float64Array(M_c);
  const finalWorlds = new Int32Array(M_c);
  const finalWpEst = new Float64Array(M_c);
  const finalSpEst = new Float64Array(M_c);
  const candStageTier = new Int32Array(M_c).fill(1);

  const shrinkWp1 = useSpread
    ? shrinkagePosteriorDeltas(
        candsM.map((c) => c.modelWp),
        res1.worldWp,
        M_c,
        R1,
        tau,
        effCfg.seFloor
      )
    : shrink1;

  for (let i = 0; i < M_c; i++) {
    finalPostVal[i] = shrink1.rawMeans[0] + shrink1.postDeltas[i];
    finalPairedSe[i] = shrink1.pairedSe[i];
    finalWorlds[i] = R1;
    if (useSpread) {
      finalSpEst[i] = finalPostVal[i] * 100.0;
      finalWpEst[i] = Math.max(0.001, Math.min(0.999, shrinkWp1.rawMeans[0] + shrinkWp1.postDeltas[i]));
    } else {
      finalWpEst[i] = Math.max(0.0, Math.min(1.0, finalPostVal[i]));
      finalSpEst[i] = candsM[i].modelSpread;
    }
  }

  let finalistWorlds = R1;
  let actualWorldsEvaluated = M_c * R1;
  let stagesRun = 1;
  let adaptiveHalved = false;

  // Optional adaptive early stop before Stage 2.2 (search.py lines 1947-1974):
  // skipped when s1ModeIsCachedVLeaf because s1_mode ("cached_vleaf") != leaf_mode ("as_ply2_k1")!
  if (
    runStage2 &&
    !usePegV2Late &&
    (!isLateRoot || s1AllowLateAs) &&
    !s1ModeIsCachedVLeaf &&
    effCfg.adaptiveHalveZ > 0 &&
    R1 > 1 &&
    M_c >= 2 &&
    shouldAdaptiveHalve(shrink1.postDeltas, res1.worldVal, M_c, R1, effCfg.adaptiveHalveZ, effCfg.seFloor)
  ) {
    runStage2 = false;
    runStage3 = false;
    adaptiveHalved = true;
  }

  // Stage 2.2: sequential halving on top M2 finalists
  if (runStage2) {
    const tS22_0 = performance.now();
    stagesRun = 2;
    const order1 = Array.from({ length: M_c }, (_, i) => i);
    order1.sort((a, b) => {
      const diff = shrink1.postDeltas[b] - shrink1.postDeltas[a];
      if (Math.abs(diff) > 1e-12) return diff;
      return priorValM[b] - priorValM[a];
    });
    const subIdx = order1.slice(0, M2);
    // In late_peg_v2 or cached_vleaf Stage 1, ALWAYS retain incumbent AS #1 (index 0) into Stage 2 (search.py line 1983)!
    if ((usePegV2Late || s1ModeIsCachedVLeaf) && !subIdx.includes(0)) {
      subIdx[subIdx.length - 1] = 0;
    }

    const M2Eff = subIdx.length;
    const seedsR2 = generateWorldSeeds((baseSeed ^ 0x4f505049) >>> 0, R2);
    const pR2 = takeParticles(R2);
    const s2LateTag =
      effCfg.lateRolloutAsK > 0 ? ` (${rolloutModelTag}-${effCfg.lateRolloutAsK} + EG)` : " (Q + EG)";
    if (isLateEval && effCfg.lateRolloutAsK > 0 && usedRolloutAsEligible) {
      didUseRolloutAs = true;
    }
    const res2 = await evalWorldsForCands({
      candMoveIndices: subIdx.map((i) => candsM[i].moveIdx),
      worldSeeds: seedsR2,
      rootMover,
      bagSize: bagSz,
      useSpread,
      isLate: isLateEval,
      cfg: effCfg,
      allowLateAs: true,
      leafMode: "as_ply2_k1",
      oppLeaves: pR2.lv,
      oppExch: pR2.ex,
      stageLabel: `Stage 2.2 · ${M2Eff}×${R2} worlds${isLateEval ? s2LateTag : " (as_ply2_k1)"}`,
      progressOffset: M_c * R1,
      progressTotal: totalWorldEvals,
      tStart,
      searchToken,
      chunkSlots: searchChunkSlots,
    });
    stageTimingsMs.stage2_2 = performance.now() - tS22_0;
    actualWorldsEvaluated += M2Eff * R2;

    // Exact pooling rule from zeroberry/search.py lines 2000-2008:
    // - late_peg_v2 (bag 3..7): NEVER pool Stage 2.1 -> decide SOLELY on fresh R2=256 worlds!
    // - midgame with cached_vleaf Stage 1: NEVER pool cached_vleaf into as_ply2_k1 -> fresh unpooled R2=384!
    // - bag 8..14: ONLY pool if Stage 2.1 also ran AS rollouts (s1AllowLateAs).
    // - midgame without cached_vleaf (Fast preview): pool Stage 2.1 + Stage 2.2.
    const poolStages12 =
      !usePegV2Late && ((!isLateRoot && !s1ModeIsCachedVLeaf) || (isLateRoot && s1AllowLateAs));
    const RComb = poolStages12 ? R1 + R2 : R2;
    finalistWorlds = RComb;

    const valComb = new Float64Array(M2Eff * RComb);
    const wpComb = new Float64Array(M2Eff * RComb);
    for (let j = 0; j < M2Eff; j++) {
      const origI = subIdx[j];
      if (poolStages12) {
        valComb.set(res1.worldVal.subarray(origI * R1, (origI + 1) * R1), j * RComb);
        valComb.set(res2.worldVal.subarray(j * R2, (j + 1) * R2), j * RComb + R1);
        wpComb.set(res1.worldWp.subarray(origI * R1, (origI + 1) * R1), j * RComb);
        wpComb.set(res2.worldWp.subarray(j * R2, (j + 1) * R2), j * RComb + R1);
      } else {
        valComb.set(res2.worldVal.subarray(j * R2, (j + 1) * R2), j * RComb);
        wpComb.set(res2.worldWp.subarray(j * R2, (j + 1) * R2), j * RComb);
      }
    }

    const priorSub = subIdx.map((i) => priorValM[i]);
    const shrink2 = shrinkagePosteriorDeltas(priorSub, valComb, M2Eff, RComb, tau, effCfg.seFloor);
    const shrinkWp2 = useSpread
      ? shrinkagePosteriorDeltas(
          subIdx.map((i) => candsM[i].modelWp),
          wpComb,
          M2Eff,
          RComb,
          tau,
          effCfg.seFloor
        )
      : shrink2;

    for (let j = 0; j < M2Eff; j++) {
      const origI = subIdx[j];
      candStageTier[origI] = 2;
      finalPostVal[origI] = shrink2.rawMeans[0] + shrink2.postDeltas[j];
      finalPairedSe[origI] = shrink2.pairedSe[j];
      finalWorlds[origI] = RComb;
      if (useSpread) {
        finalSpEst[origI] = finalPostVal[origI] * 100.0;
        finalWpEst[origI] = Math.max(
          0.001,
          Math.min(0.999, shrinkWp2.rawMeans[0] + shrinkWp2.postDeltas[j])
        );
      } else {
        finalWpEst[origI] = Math.max(0.0, Math.min(1.0, finalPostVal[origI]));
      }
    }

    // Adaptive halving before Stage 2.3 (search.py lines 2022-2041):
    // skip Stage 2.3 when Stage 2.2 leader is separated from runner-up by >= adaptive_halve_z * SE!
    if (
      runStage3 &&
      effCfg.adaptiveHalveZ > 0 &&
      RComb > 1 &&
      M2Eff >= 2 &&
      shouldAdaptiveHalve(shrink2.postDeltas, valComb, M2Eff, RComb, effCfg.adaptiveHalveZ, effCfg.seFloor)
    ) {
      runStage3 = false;
      adaptiveHalved = true;
    }

    // Stage 2.3: final shootout on top M3 finalists (bag >= 8 in Full Search; search.py lines 2043-2072)
    if (runStage3) {
      const tS23_0 = performance.now();
      stagesRun = 3;
      const order2 = Array.from({ length: M2Eff }, (_, j) => j);
      order2.sort((a, b) => {
        const diff = shrink2.postDeltas[b] - shrink2.postDeltas[a];
        if (Math.abs(diff) > 1e-12) return diff;
        return priorSub[b] - priorSub[a];
      });
      const sub3 = order2.slice(0, M3);
      const finalIdx = sub3.map((j) => subIdx[j]);
      const M3Eff = finalIdx.length;

      const seedsR3 = generateWorldSeeds((baseSeed ^ 0x3c6ef372) >>> 0, R3);
      const pR3 = takeParticles(R3);
      const s3LeafMode: "as_ply2_k1" | "as_sym_de_ply2" = isLateEval ? "as_ply2_k1" : "as_sym_de_ply2";
      const s3LateTag =
        effCfg.lateRolloutAsK > 0 ? ` (${rolloutModelTag}-${effCfg.lateRolloutAsK} + EG)` : " (Q + EG)";
      if (usedRolloutAsEligible && (!isLateEval || effCfg.lateRolloutAsK > 0)) {
        didUseRolloutAs = true;
      }
      const res3 = await evalWorldsForCands({
        candMoveIndices: finalIdx.map((i) => candsM[i].moveIdx),
        worldSeeds: seedsR3,
        rootMover,
        bagSize: bagSz,
        useSpread,
        isLate: isLateEval,
        cfg: effCfg,
        allowLateAs: true,
        leafMode: s3LeafMode,
        oppLeaves: pR3.lv,
        oppExch: pR3.ex,
        stageLabel: `Stage 2.3 · ${M3Eff}×${R3} worlds${isLateEval ? s3LateTag : ` (as_sym_de_ply2 · ${rolloutModelTag})`}`,
        progressOffset: M_c * R1 + M2Eff * R2,
        progressTotal: totalWorldEvals,
        tStart,
        searchToken,
        chunkSlots: searchChunkSlots,
      });
      stageTimingsMs.stage2_3 = performance.now() - tS23_0;
      actualWorldsEvaluated += M3Eff * R3;

      // Exact Stage 2.3 pooling rule (search.py line 2062):
      // Pool on late game (8..14); do NOT pool on midgame because as_sym_de_ply2 != as_ply2_k1!
      const poolStages23 = isLateRoot;
      const RComb3 = poolStages23 ? RComb + R3 : R3;
      finalistWorlds = RComb3;

      const valComb3 = new Float64Array(M3Eff * RComb3);
      const wpComb3 = new Float64Array(M3Eff * RComb3);
      for (let j = 0; j < M3Eff; j++) {
        const subPos = sub3[j];
        if (poolStages23) {
          valComb3.set(valComb.subarray(subPos * RComb, (subPos + 1) * RComb), j * RComb3);
          valComb3.set(res3.worldVal.subarray(j * R3, (j + 1) * R3), j * RComb3 + RComb);
          wpComb3.set(wpComb.subarray(subPos * RComb, (subPos + 1) * RComb), j * RComb3);
          wpComb3.set(res3.worldWp.subarray(j * R3, (j + 1) * R3), j * RComb3 + RComb);
        } else {
          valComb3.set(res3.worldVal.subarray(j * R3, (j + 1) * R3), j * RComb3);
          wpComb3.set(res3.worldWp.subarray(j * R3, (j + 1) * R3), j * RComb3);
        }
      }

      const priorSub3 = finalIdx.map((i) => priorValM[i]);
      const shrink3 = shrinkagePosteriorDeltas(priorSub3, valComb3, M3Eff, RComb3, tau, effCfg.seFloor);
      const shrinkWp3 = useSpread
        ? shrinkagePosteriorDeltas(
            finalIdx.map((i) => candsM[i].modelWp),
            wpComb3,
            M3Eff,
            RComb3,
            tau,
            effCfg.seFloor
          )
        : shrink3;

      for (let j = 0; j < M3Eff; j++) {
        const origI = finalIdx[j];
        candStageTier[origI] = 3;
        finalPostVal[origI] = shrink3.rawMeans[0] + shrink3.postDeltas[j];
        finalPairedSe[origI] = shrink3.pairedSe[j];
        finalWorlds[origI] = RComb3;
        if (useSpread) {
          finalSpEst[origI] = finalPostVal[origI] * 100.0;
          finalWpEst[origI] = Math.max(
            0.001,
            Math.min(0.999, shrinkWp3.rawMeans[0] + shrinkWp3.postDeltas[j])
          );
        } else {
          finalWpEst[origI] = Math.max(0.0, Math.min(1.0, finalPostVal[origI]));
        }
      }
    }
  }

  // Merge search results back into candidate list & sort by stage tier + posterior value + prior tie-break
  const searchedList = candsM.map((c, i) => {
    const sp = useSpread ? finalSpEst[i] : c.modelSpread;
    const wp = finalWpEst[i];
    const deltaSpread = sp - (curLead + c.score);
    return {
      ...c,
      wp,
      spread: sp,
      deltaSpread,
      rankScore: useSpread ? sp : computeRankScore(wp, sp, satThresh),
      searchWorlds: finalWorlds[i],
      searchSe: useSpread ? finalPairedSe[i] * 100.0 : finalPairedSe[i],
      searchUnit: (useSpread ? "spread" : "wp") as "spread" | "wp",
      _postVal: finalPostVal[i],
      _priorVal: priorValM[i],
      _stageTier: candStageTier[i],
    };
  });

  searchedList.sort((a, b) => {
    if (b._stageTier !== a._stageTier) return b._stageTier - a._stageTier;
    if (Math.abs(b._postVal - a._postVal) > 1e-12) return b._postVal - a._postVal;
    if (Math.abs(b._priorVal - a._priorVal) > 1e-12) return b._priorVal - a._priorVal;
    return b.rankScore - a.rankScore;
  });

  const cleanRanked: CandidateMoveEval[] = searchedList.map((item, idx) => {
    const { _postVal: _pv, _priorVal: _pr, _stageTier: _st, ...cand } = item;
    void _pv;
    void _pr;
    void _st;
    return { ...cand, searchRank: idx + 1 };
  });

  return finalizeEval(cleanRanked, {
    tier: opts.tier,
    mode: isLateEval ? "late_peg" : "midgame_crn",
    candidatesSearched: M_c,
    worldsEvaluated: actualWorldsEvaluated,
    finalistWorlds,
    usedBelief,
    usedSpreadMode: useSpread,
    usedTta: effCfg.useTta,
    ensembleSize,
    scoredAllLegal: allLegalPeg,
    stagesRun,
    usedCachedVLeaf: useCachedVLeafNow,
    usedRolloutAs: didUseRolloutAs,
    adaptiveHalved,
    stageTimingsMs,
    flippedFromAs: Boolean(asTop1 && cleanRanked[0] && cleanRanked[0].moveIdx !== asTop1.moveIdx),
    asTop1MoveStr: asTop1Str,
    latencyMs: performance.now() - tStart,
  });
}

async function analyzeGcgGame(gcgText: string, analysisToken: number): Promise<GameAnalysisReport> {
  if (!M) throw new Error("Engine not initialized");
  const tStart = performance.now();

  // Strip cross-tables.com pragmas unsupported by MAGPIE's strict GCG parser (e.g. #incomplete)
  const sanitizedGcg = gcgText
    .split(/\r?\n/)
    .filter((line) => !/^#incomplete\b/i.test(line.trim()))
    .join("\n");
  const ptr = M.stringToNewUTF8(sanitizedGcg);
  let nEvents: number;
  try {
    nEvents = M._zb_gcg_load(ptr);
  } finally {
    M._free(ptr);
  }
  if (nEvents <= 0) {
    throw new Error(`Invalid or incompatible GCG under NWL23: ${lastWasmError()}`);
  }

  const meta = JSON.parse(M.UTF8ToString(M._zb_gcg_get_meta_json())) as GcgMeta;
  const playableEvents = meta.events.filter(
    (e) => e.type === "play" || e.type === "exchange" || e.type === "pass"
  );
  const totalPlies = playableEvents.length;

  self.postMessage({
    type: "analysis-start",
    token: analysisToken,
    meta,
    totalPlies,
  });

  const turns: AnalyzedTurn[] = [];
  gcgPublicHistory = [];
  let plyCounter = 0;

  for (let idx = 0; idx < meta.events.length; idx++) {
    if (analysisToken !== currentAnalysisToken) {
      throw new Error("Analysis cancelled");
    }
    const ev = meta.events[idx];
    if (ev.type !== "play" && ev.type !== "exchange" && ev.type !== "pass") {
      continue;
    }
    plyCounter++;

    if (M._zb_gcg_seek(ev.index) !== 0) {
      throw new Error(`Failed seeking to event ${ev.index}: ${lastWasmError()}`);
    }
    const obsBefore = readRawObs().obs;
    const nMoves = M._zb_gen_moves();
    if (nMoves < 0) throw new Error(`Move gen failed at event ${ev.index}`);

    const nextEv = meta.events[idx + 1];
    const isChallengedPhony = nextEv?.type === "phony_returned";
    const matchedIdx = isChallengedPhony ? -1 : M._zb_gcg_match_event_move(ev.index);

    const evalBefore = await evaluateCurrentPosition({
      forceIncludeMoveIdx: matchedIdx >= 0 ? matchedIdx : null,
      maxCandidatesReturn: 8,
    });

    // Seek to position AFTER this event, stepping past any immediate phony rollback / challenge bonus
    let afterEventIdx = Math.min(meta.numEvents, ev.index + 1);
    while (
      afterEventIdx < meta.numEvents &&
      (meta.events[afterEventIdx].type === "phony_returned" ||
        meta.events[afterEventIdx].type === "challenge_bonus")
    ) {
      afterEventIdx++;
    }
    M._zb_gcg_seek(afterEventIdx);
    const obsAfter = readRawObs().obs;

    const isPhony = isChallengedPhony || (ev.type === "play" && matchedIdx < 0);
    const isUnrated = !isPhony && matchedIdx < 0;

    const { annotation, wpLoss, spreadLoss } = classifyMove({
      bestMove: evalBefore.bestMove,
      playedMove: evalBefore.playedMove,
      greedyMove: evalBefore.greedyMove,
      candidates: evalBefore.candidates,
      exactSolve: evalBefore.exactSolve,
      isPhony,
      isUnrated,
    });

    const moverBestWp = evalBefore.bestMove?.wp ?? 0.5;
    const moverPlayedWp = evalBefore.playedMove?.wp ?? moverBestWp;
    const fallbackLead =
      ev.playerIndex === 0
        ? obsAfter.score0 - obsAfter.score1
        : obsAfter.score1 - obsAfter.score0;
    const moverPlayedSpread = evalBefore.playedMove?.spread ?? fallbackLead;

    // Express graph WP and Spread always from Player 0's perspective!
    const p0WpBefore = ev.playerIndex === 0 ? moverBestWp : 1.0 - moverBestWp;
    const p0WpAfter = ev.playerIndex === 0 ? moverPlayedWp : 1.0 - moverPlayedWp;
    const p0SpreadAfter = ev.playerIndex === 0 ? moverPlayedSpread : -moverPlayedSpread;

    const playedMoveStr =
      evalBefore.playedMove?.moveStr ||
      (ev.type === "pass" ? "pass" : ev.cgpMove || ev.type);

    // Record strictly public move summary for Zeroberry-Belief v2
    if (isChallengedPhony) {
      const rec = buildPublicMoveRecord({
        eventIndex: ev.index,
        obsBefore,
        obsAfter,
        moveType: 2,
        tilesPlayed: 0,
        score: 0,
        row: 0,
        col: 0,
        dir: 0,
        tilesLength: 0,
        tiles: new Array<number>(15).fill(0),
        tileIsBlank: new Array<number>(15).fill(0),
        moveStr: playedMoveStr,
      });
      rec.isChallengedPhony = true;
      gcgPublicHistory.push(rec);
    } else if (evalBefore.playedMove) {
      gcgPublicHistory.push(
        recordMoveFromCandidate(
          ev.index,
          obsBefore,
          obsAfter,
          evalBefore.playedMove,
          ev.score
        )
      );
    } else if (!isChallengedPhony) {
      // Fallback for rare unmatched exchange/pass or phony-unrolled events
      const mt: 0 | 1 | 2 = ev.type === "play" ? 0 : ev.type === "exchange" ? 1 : 2;
      let tPlayed = 0;
      const placedCounts = new Array<number>(ALPHABET_SIZE).fill(0);
      if (mt === 0) {
        for (let sq = 0; sq < BOARD_SQUARES; sq++) {
          if (obsAfter.boardTiles[sq] !== 0 && obsBefore.boardTiles[sq] === 0) {
            tPlayed++;
            const tid = obsAfter.boardIsBlank[sq] ? 0 : obsAfter.boardTiles[sq];
            placedCounts[tid]++;
          }
        }
      } else if (mt === 1) {
        const mEx = ev.cgpMove.match(/^-([A-Z?]+)/i);
        tPlayed = mEx ? mEx[1].length : 1;
      }
      const rec = buildPublicMoveRecord({
        eventIndex: ev.index,
        obsBefore,
        obsAfter,
        moveType: mt,
        tilesPlayed: tPlayed,
        score: ev.score,
        row: 0,
        col: 0,
        dir: 0,
        tilesLength: 0,
        tiles: new Array<number>(15).fill(0),
        tileIsBlank: new Array<number>(15).fill(0),
        moveStr: playedMoveStr,
      });
      rec.placedCounts = placedCounts;
      gcgPublicHistory.push(rec);
    }

    const turn: AnalyzedTurn = {
      eventIndex: ev.index,
      ply: plyCounter,
      playerIndex: ev.playerIndex,
      playerName: ev.playerIndex === 0 ? meta.player0Name : meta.player1Name,
      rack: ev.rack || countsToRackString(obsBefore.myRack),
      playedMoveStr,
      playedScore: ev.score,
      cumScore0After: obsAfter.score0,
      cumScore1After: obsAfter.score1,
      note: ev.note,
      obsBefore,
      obsAfter,
      evalBefore,
      annotation,
      wpLoss,
      spreadLoss,
      p0WpAfter,
      p0SpreadAfter,
      p0WpBefore,
    };

    turns.push(turn);
    self.postMessage({
      type: "analysis-progress",
      token: analysisToken,
      done: plyCounter,
      total: totalPlies,
      turn,
    });
  }

  // Final board state after all events (including end-rack points/penalties)
  M._zb_gcg_seek(meta.numEvents);
  const finalObs = readRawObs().obs;

  const p0Stats = computePlayerStats(turns, 0, meta.player0Name, finalObs.score0);
  const p1Stats = computePlayerStats(turns, 1, meta.player1Name, finalObs.score1);

  return {
    meta,
    turns,
    finalObs,
    playerStats: [p0Stats, p1Stats],
    totalLatencyMs: performance.now() - tStart,
    backend: activeBackend,
  };
}

// ---------------- RPC Dispatcher ----------------
// Serialize all WASM/ONNX operations via a FIFO promise queue so onnxruntime-web's
// single Asyncify/WebGPU runtime stack is never entered concurrently (only cancelAnalysis
// bypasses the queue immediately).
let rpcQueue: Promise<void> = Promise.resolve();

async function handleRpc(
  id: number,
  cmd: string,
  payload?: Record<string, unknown>
): Promise<void> {
  try {
    switch (cmd) {
      case "init": {
        const res = await initEngine();
        self.postMessage({ id, ok: true, data: res });
        break;
      }

      case "newGame": {
        if (!M) throw new Error("Engine not initialized");
        const seed = Number(payload?.seed ?? Math.floor(Math.random() * 0x7fffffff));
        const startingPlayer = Number(payload?.startingPlayer ?? 0);
        if (M._zb_new_game(seed >>> 0, 0, startingPlayer) !== 0) {
          throw new Error(lastWasmError());
        }
        playPublicHistory = [];
        const obs = readRawObs().obs;
        const evalRes = payload?.evaluate ? await evaluateCurrentPosition() : null;
        self.postMessage({ id, ok: true, data: { obs, eval: evalRes } });
        break;
      }

      case "evalPosition": {
        const evalRes = await evaluateCurrentPosition({
          forceIncludeMoveIdx: (payload?.forceIncludeMoveIdx as number | null) ?? null,
          maxCandidatesReturn: (payload?.maxCandidatesReturn as number) ?? 8,
        });
        const obs = readRawObs().obs;
        self.postMessage({ id, ok: true, data: { obs, eval: evalRes } });
        break;
      }

      case "playAiMove": {
        if (!M) throw new Error("Engine not initialized");
        const obsBefore = readRawObs().obs;
        if (obsBefore.gameOver) {
          self.postMessage({ id, ok: true, data: { obs: obsBefore, moveStr: null, score: 0 } });
          break;
        }
        const searchTier = (payload?.searchTier as SearchTier | undefined) ?? "off";
        let evalBefore: PositionEval;
        let belief: RackBeliefResult | null = null;
        if (searchTier === "fast" || searchTier === "full") {
          const token = ++currentSearchToken;
          activeClientSearchId = Number(payload?.clientSearchId ?? 0);
          try {
            const res = await runOnlineSearch({
              tier: searchTier,
              eventIndex: null,
              forceIncludeMoveIdx: null,
              skipEarlyGapExit: false,
              searchToken: token,
            });
            evalBefore = res.eval;
            belief = res.belief;
          } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            if (msg === "Search cancelled") {
              // Fall back immediately to single-pass move so Play mode never gets stuck on AI's turn
              evalBefore = await evaluateCurrentPosition();
            } else {
              throw new Error(`${msg} (switch AI tier to Search or Instant to continue)`);
            }
          }
        } else {
          evalBefore = await evaluateCurrentPosition();
        }
        const best = evalBefore.bestMove;
        if (!best) throw new Error("No legal AI move available");
        const rc = M._zb_play_move_idx(best.moveIdx);
        if (rc !== 0) throw new Error(`Failed playing AI move: ${lastWasmError()}`);
        const obsAfter = readRawObs().obs;
        playPublicHistory.push(
          recordMoveFromCandidate(playPublicHistory.length, obsBefore, obsAfter, best)
        );
        self.postMessage({
          id,
          ok: true,
          data: {
            obsBefore,
            obsAfter,
            evalBefore,
            playedEval: best,
            moveStr: best.moveStr,
            score: best.score,
            belief,
          },
        });
        break;
      }

      case "searchPosition": {
        const tier = ((payload?.tier as "fast" | "full" | undefined) ?? "fast");
        const eventIndex = (payload?.eventIndex as number | null | undefined) ?? null;
        const forceIncludeMoveIdx = (payload?.forceIncludeMoveIdx as number | null | undefined) ?? null;
        const skipEarlyGapExit = payload?.skipEarlyGapExit !== false;
        const token = ++currentSearchToken;
        activeClientSearchId = Number(payload?.clientSearchId ?? 0);
        const res = await runOnlineSearch({
          tier,
          eventIndex,
          forceIncludeMoveIdx,
          skipEarlyGapExit,
          searchToken: token,
        });
        self.postMessage({ id, ok: true, data: res });
        break;
      }

      case "cancelSearch": {
        currentSearchToken++;
        notifySearchCancelled();
        self.postMessage({ id, ok: true, data: null });
        break;
      }

      case "playMoveIdx": {
        if (!M) throw new Error("Engine not initialized");
        const moveIdx = Number(payload?.moveIdx);
        const obsBefore = readRawObs().obs;
        const nLegal = M._zb_gen_moves();
        if (nLegal <= 0) throw new Error("No legal moves");
        const movesSnap = copyGeneratedMoves(nLegal);
        const moveStr = formatMoveIdx(moveIdx);
        const rc = M._zb_play_move_idx(moveIdx);
        if (rc !== 0) throw new Error(`Illegal move index ${moveIdx}: ${lastWasmError()}`);
        const obsAfter = readRawObs().obs;
        playPublicHistory.push(
          recordMoveFromMoveIdx(playPublicHistory.length, obsBefore, obsAfter, movesSnap, moveIdx, moveStr)
        );
        self.postMessage({ id, ok: true, data: { obsBefore, obsAfter, moveStr } });
        break;
      }

      case "playHumanPlacement": {
        if (!M) throw new Error("Engine not initialized");
        const placements = (payload?.placements as HumanTilePlacement[]) ?? [];
        if (placements.length === 0) throw new Error("Place at least one tile on the board");
        const obsBefore = readRawObs().obs;
        const nLegal = M._zb_gen_moves();
        if (nLegal <= 0) throw new Error("No legal moves available");

        const n = placements.length;
        const rows = allocI32(n);
        const cols = allocI32(n);
        const lets = allocI32(n);
        const blks = allocI32(n);
        let moveIdx = -1;
        try {
          rows.set(placements.map((p) => p.row));
          cols.set(placements.map((p) => p.col));
          lets.set(placements.map((p) => p.letter));
          blks.set(placements.map((p) => (p.isBlank ? 1 : 0)));
          moveIdx = M._zb_find_human_placement(n, rows.ptr, cols.ptr, lets.ptr, blks.ptr);
        } finally {
          rows.free(); cols.free(); lets.free(); blks.free();
        }
        if (moveIdx < 0) {
          throw new Error("Invalid word or placement under NWL23");
        }

        // Optional Brain evaluation of human move so user can see instant feedback
        let evalBefore: PositionEval | null = null;
        if (payload?.evaluateMove) {
          evalBefore = await evaluateCurrentPosition({ forceIncludeMoveIdx: moveIdx });
        }
        const movesSnap = evalBefore?.playedMove ? null : copyGeneratedMoves(nLegal);
        const moveStr = formatMoveIdx(moveIdx);
        const rc = M._zb_play_move_idx(moveIdx);
        if (rc !== 0) throw new Error(lastWasmError());
        const obsAfter = readRawObs().obs;
        const playedEval = evalBefore?.playedMove ?? null;
        const score =
          obsBefore.playerOnTurn === 0
            ? obsAfter.score0 - obsBefore.score0
            : obsAfter.score1 - obsBefore.score1;
        if (playedEval) {
          playPublicHistory.push(
            recordMoveFromCandidate(playPublicHistory.length, obsBefore, obsAfter, playedEval, score)
          );
        } else if (movesSnap) {
          playPublicHistory.push(
            recordMoveFromMoveIdx(playPublicHistory.length, obsBefore, obsAfter, movesSnap, moveIdx, moveStr, score)
          );
        }

        self.postMessage({
          id,
          ok: true,
          data: { obsBefore, obsAfter, evalBefore, playedEval, moveStr, score, moveIdx },
        });
        break;
      }

      case "playHumanExchange": {
        if (!M) throw new Error("Engine not initialized");
        const counts = (payload?.counts as number[]) ?? [];
        const obsBefore = readRawObs().obs;
        if (obsBefore.bagSize < 7) {
          throw new Error("Exchanges require at least 7 tiles remaining in the bag");
        }
        const nLegalEx = M._zb_gen_moves();
        if (nLegalEx <= 0) throw new Error("No legal moves");
        const cntBuf = allocI32(ALPHABET_SIZE);
        let moveIdx = -1;
        try {
          cntBuf.set(counts);
          moveIdx = M._zb_find_human_exchange(cntBuf.ptr);
        } finally {
          cntBuf.free();
        }
        if (moveIdx < 0) throw new Error("Invalid tile selection for exchange");
        const evalBefore = payload?.evaluateMove
          ? await evaluateCurrentPosition({ forceIncludeMoveIdx: moveIdx })
          : null;
        const movesSnap = evalBefore?.playedMove ? null : copyGeneratedMoves(nLegalEx);
        const moveStr = formatMoveIdx(moveIdx);
        if (M._zb_play_move_idx(moveIdx) !== 0) throw new Error(lastWasmError());
        const obsAfter = readRawObs().obs;
        if (evalBefore?.playedMove) {
          playPublicHistory.push(
            recordMoveFromCandidate(playPublicHistory.length, obsBefore, obsAfter, evalBefore.playedMove, 0)
          );
        } else if (movesSnap) {
          playPublicHistory.push(
            recordMoveFromMoveIdx(playPublicHistory.length, obsBefore, obsAfter, movesSnap, moveIdx, moveStr, 0)
          );
        }
        self.postMessage({
          id,
          ok: true,
          data: {
            obsBefore,
            obsAfter,
            evalBefore,
            playedEval: evalBefore?.playedMove ?? null,
            moveStr,
            score: 0,
            moveIdx,
          },
        });
        break;
      }

      case "playPass": {
        if (!M) throw new Error("Engine not initialized");
        const obsBefore = readRawObs().obs;
        const nLegalPass = M._zb_gen_moves();
        if (nLegalPass <= 0) throw new Error("No legal moves");
        const moveIdx = M._zb_find_pass_move();
        if (moveIdx < 0) throw new Error("Pass move not found");
        const evalBefore = payload?.evaluateMove
          ? await evaluateCurrentPosition({ forceIncludeMoveIdx: moveIdx })
          : null;
        const movesSnap = evalBefore?.playedMove ? null : copyGeneratedMoves(nLegalPass);
        if (M._zb_play_move_idx(moveIdx) !== 0) throw new Error(lastWasmError());
        const obsAfter = readRawObs().obs;
        if (evalBefore?.playedMove) {
          playPublicHistory.push(
            recordMoveFromCandidate(playPublicHistory.length, obsBefore, obsAfter, evalBefore.playedMove, 0)
          );
        } else if (movesSnap) {
          playPublicHistory.push(
            recordMoveFromMoveIdx(playPublicHistory.length, obsBefore, obsAfter, movesSnap, moveIdx, "pass", 0)
          );
        }
        self.postMessage({
          id,
          ok: true,
          data: {
            obsBefore,
            obsAfter,
            evalBefore,
            playedEval: evalBefore?.playedMove ?? null,
            moveStr: "pass",
            score: 0,
            moveIdx,
          },
        });
        break;
      }

      case "seekPlayPly": {
        if (!M) throw new Error("Engine not initialized");
        const ply = Number(payload?.ply ?? 0);
        if (M._zb_seek_play_ply(ply) !== 0) throw new Error(lastWasmError());
        playPublicHistory = playPublicHistory.slice(0, ply);
        const obs = readRawObs().obs;
        self.postMessage({ id, ok: true, data: { obs } });
        break;
      }

      case "analyzeGcg": {
        const gcgText = String(payload?.gcgText ?? "");
        const token = ++currentAnalysisToken;
        const report = await analyzeGcgGame(gcgText, token);
        self.postMessage({ id, ok: true, data: report });
        break;
      }

      case "cancelAnalysis": {
        currentAnalysisToken++;
        self.postMessage({ id, ok: true, data: null });
        break;
      }

      case "computeAttribution": {
        if (!M || !asSession) throw new Error("Engine not initialized");
        const eventIndex = payload?.eventIndex as number | null | undefined;
        const candidates = (payload?.candidates as CandidateMoveEval[]) ?? [];
        if (candidates.length === 0) {
          self.postMessage({ id, ok: true, data: { attributions: [], latencyMs: 0 } });
          break;
        }
        const t0 = performance.now();
        if (eventIndex != null) {
          if (M._zb_gcg_seek(eventIndex) !== 0) {
            throw new Error(`Failed seeking to event ${eventIndex}: ${lastWasmError()}`);
          }
        }
        const rawObs = readRawObs();
        const curLead = rawObs.obs.myScore - rawObs.obs.oppScore;
        const rackTotal = rawObs.myRack.reduce((a, b) => a + b, 0);
        const K = candidates.length;
        const B = K + 1; // 0..K-1 = candidate leaves on pre_board; K = empty-leave baseline

        const bt = new Int32Array(B * BOARD_SQUARES);
        const bb = new Int32Array(B * BOARD_SQUARES);
        const cs = new Int32Array(B * BOARD_SQUARES * 2);
        const csc = new Int32Array(B * BOARD_SQUARES * 2);
        const anc = new Int32Array(B * BOARD_SQUARES * 2);
        const np = new Int32Array(B * BOARD_SQUARES); // all zeros (pre_board unchanged)
        const lv = new Int32Array(B * ALPHABET_SIZE);
        const un = new Int32Array(B * ALPHABET_SIZE);
        const sc = new Int32Array(B * 6);
        const mt = new Int32Array(B);
        const ms = new Int32Array(B);
        const tp = new Int32Array(B);
        const bg = new Int32Array(B);

        const sc6 = rawObs.scalars.subarray(0, 6);
        for (let i = 0; i < B; i++) {
          bt.set(rawObs.boardTiles, i * BOARD_SQUARES);
          bb.set(rawObs.boardIsBlank, i * BOARD_SQUARES);
          cs.set(rawObs.crossSets, i * BOARD_SQUARES * 2);
          csc.set(rawObs.crossScores, i * BOARD_SQUARES * 2);
          anc.set(rawObs.anchors, i * BOARD_SQUARES * 2);
          sc.set(sc6, i * 6);
          un.set(rawObs.unseenCounts, i * ALPHABET_SIZE);

          if (i < K) {
            const c = candidates[i];
            lv.set(c.leaveCounts, i * ALPHABET_SIZE);
            // For exchanges, returned tiles re-enter unseen pool (matches real afterstate)
            if (c.moveType === 1) {
              for (let ml = 0; ml < ALPHABET_SIZE; ml++) {
                const returned = rawObs.myRack[ml] - (c.leaveCounts[ml] ?? 0);
                un[i * ALPHABET_SIZE + ml] = Math.max(0, rawObs.unseenCounts[ml] + returned);
              }
            }
            mt[i] = c.moveType;
            ms[i] = 0;
            tp[i] = c.tilesPlayed;
            bg[i] = 0;
          } else {
            // Baseline row K: empty leave on pre_board (0 tiles left, 7-tile equivalent draw)
            mt[i] = 0;
            ms[i] = 0;
            tp[i] = Math.max(1, rackTotal);
            bg[i] = 0;
          }
        }

        const feeds: Record<string, ort.Tensor> = {
          board_tiles: new ort.Tensor("int32", bt, [B, BOARD_SQUARES]),
          board_is_blank: new ort.Tensor("int32", bb, [B, BOARD_SQUARES]),
          cross_sets: new ort.Tensor("int32", cs, [B, BOARD_SQUARES, 2]),
          cross_scores: new ort.Tensor("int32", csc, [B, BOARD_SQUARES, 2]),
          anchors: new ort.Tensor("int32", anc, [B, BOARD_SQUARES, 2]),
          newly_placed: new ort.Tensor("int32", np, [B, BOARD_SQUARES]),
          leave_counts: new ort.Tensor("int32", lv, [B, ALPHABET_SIZE]),
          unseen_counts: new ort.Tensor("int32", un, [B, ALPHABET_SIZE]),
          pre_scalars: new ort.Tensor("int32", sc, [B, 6]),
          move_type: new ort.Tensor("int32", mt, [B]),
          move_score: new ort.Tensor("int32", ms, [B]),
          tiles_played: new ort.Tensor("int32", tp, [B]),
          is_bingo: new ort.Tensor("int32", bg, [B]),
        };

        const out = await asSession.run(feeds, AS_ATTRIB_FETCHES);
        const cfDelta = out.delta_spread.data as Float32Array;
        const tempoBase = cfDelta[K];

        const attributions: CandidateAttribution[] = candidates.map((c, i) => {
          const vPre = cfDelta[i];
          const modelDeltaSpread = c.modelSpread - (curLead + c.score);
          const leaveVal = vPre - tempoBase;
          // Exchanges & passes leave the board identical, so board impact is exactly 0
          const boardVal = c.moveType === 0 ? modelDeltaSpread - vPre : 0;
          return {
            moveIdx: c.moveIdx,
            leaveVal,
            boardVal,
            tempoBase,
          };
        });

        self.postMessage({
          id,
          ok: true,
          data: { attributions, latencyMs: performance.now() - t0 },
        });
        break;
      }

      case "computeBelief": {
        const eventIndex = (payload?.eventIndex as number | null | undefined) ?? null;
        const belief = await computeBeliefForState(eventIndex);
        self.postMessage({ id, ok: true, data: { belief } });
        break;
      }

      default:
        throw new Error(`Unknown worker command: ${cmd}`);
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({ id, ok: false, error: message });
  }
}

self.onmessage = (event: MessageEvent) => {
  const msg = event.data as { id: number; cmd: string; payload?: Record<string, unknown> };
  const { id, cmd, payload } = msg;

  if (cmd === "cancelAnalysis") {
    currentAnalysisToken++;
    self.postMessage({ id, ok: true, data: null });
    return;
  }
  if (cmd === "cancelSearch") {
    currentSearchToken++;
    notifySearchCancelled();
    self.postMessage({ id, ok: true, data: null });
    return;
  }

  rpcQueue = rpcQueue.then(() => handleRpc(id, cmd, payload));
};
