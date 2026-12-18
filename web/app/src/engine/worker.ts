/// <reference lib="webworker" />
import * as ort from "onnxruntime-web/webgpu";
import { classifyMove, computePlayerStats, computeRankScore } from "../analyzer/classify";
import { computeBeliefMarginalsAndLeaves } from "./beliefDp";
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
let beliefSession: ort.InferenceSession | null = null;
let beliefObserverQSession: ort.InferenceSession | null = null;
let beliefLoadPromise: Promise<boolean> | null = null;
let activeBackend: "webgpu" | "wasm" = "wasm";
let currentAnalysisToken = 0;
let playPublicHistory: PublicMoveRecord[] = [];
let gcgPublicHistory: PublicMoveRecord[] = [];

function postProgress(phase: string, detail: string, progress?: number) {
  self.postMessage({ type: "init-progress", phase, detail, progress });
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

async function computeBeliefForState(eventIndex: number | null): Promise<RackBeliefResult | null> {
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
    seed: (obsAfter.turnNumber * 7919 + obsAfter.score0 * 31 + obsAfter.score1 * 17 + 1337) >>> 0,
  });

  return {
    ...dpRes,
    lastOppMoveStr: lastOpp.moveStr,
    usedCounterfactualQ,
    latencyMs: performance.now() - t0,
  };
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
  actualMoveIdx: number | null = null
): ExactSolveInfo | null {
  if (!M) return null;
  const bestIdx = allocI32(1);
  const spDelta = allocI32(1);
  const depth = allocI32(1);
  const isExactBuf = allocI32(1);
  const actValidBuf = allocI32(1);
  const actDeltaBuf = allocI32(1);
  const pvPtr = M._malloc(512);
  try {
    const rc = M._zb_solve_endgame(
      0,
      0.25,
      0.45,
      0,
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
    if (idx < 0 || !isExact) return null;
    const pv = M.UTF8ToString(pvPtr);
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
    actValidBuf.free(); actDeltaBuf.free(); M._free(pvPtr);
  }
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
  maxCandidatesReturn?: number;
  skipExactSolve?: boolean;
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

  // 1. Exact bag == 0 endgame solve (only trusted when solver finishes to exact completion)
  let exactSolve: ExactSolveInfo | null = null;
  if (!opts?.skipExactSolve && rawObs.obs.bagSize === 0) {
    exactSolve = runExactEndgameSolve(curLead, opts?.forceIncludeMoveIdx ?? null);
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

  const satThresh = manifest.blowout_saturation_threshold ?? 0.94;
  const qWp = new Float32Array(T);
  const qRankScore = new Float32Array(T);
  let greedyIdx = 0;
  let greedyMaxScore = -1e9;
  for (let i = 0; i < T; i++) {
    const wp = qWdl[i * 3 + 2] + 0.5 * qWdl[i * 3 + 1];
    qWp[i] = wp;
    qRankScore[i] = computeRankScore(wp, qSpread[i], satThresh);
    if (moves.score[i] > greedyMaxScore || (moves.score[i] === greedyMaxScore && qRankScore[i] > qRankScore[greedyIdx])) {
      greedyMaxScore = moves.score[i];
      greedyIdx = i;
    }
  }

  // Sort indices by Q rank descending
  const allOrder = Array.from({ length: T }, (_, i) => i);
  allOrder.sort((a, b) => qRankScore[b] - qRankScore[a]);
  const qRankOf = new Int32Array(T);
  for (let r = 0; r < T; r++) qRankOf[allOrder[r]] = r + 1;
  const qTop1Idx = allOrder[0];

  // Top-K selection + force-include playedMove, exactSolve move, and max-score Greedy move
  const topK = Math.min(T, manifest.as_top_k || 16);
  const selectedSet = new Set<number>();
  for (let i = 0; i < topK; i++) selectedSet.add(allOrder[i]);
  if (opts?.forceIncludeMoveIdx != null && opts.forceIncludeMoveIdx >= 0 && opts.forceIncludeMoveIdx < T) {
    selectedSet.add(opts.forceIncludeMoveIdx);
  }
  if (exactSolve && exactSolve.moveIdx >= 0 && exactSolve.moveIdx < T) {
    selectedSet.add(exactSolve.moveIdx);
  }
  selectedSet.add(greedyIdx);

  const selectedIndices = Array.from(selectedSet);
  const K = selectedIndices.length;

  // 3. Extract K after-states in WASM & run Zeroberry-AS
  const tAs0 = performance.now();
  const idxBuf = allocI32(K);
  idxBuf.set(selectedIndices);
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

  let asFeeds: Record<string, ort.Tensor>;
  try {
    const rc = M._zb_extract_afterstates(
      K, idxBuf.ptr, asBt.ptr, asBb.ptr, asCs.ptr, asCsc.ptr, asAnc.ptr,
      asNp.ptr, asLv.ptr, asUn.ptr, asSc.ptr, asMt.ptr, asMs.ptr, asTp.ptr, asBg.ptr
    );
    if (rc !== 0) throw new Error(`zb_extract_afterstates failed: ${lastWasmError()}`);
    asFeeds = {
      board_tiles: new ort.Tensor("int32", asBt.copy(), [K, BOARD_SQUARES]),
      board_is_blank: new ort.Tensor("int32", asBb.copy(), [K, BOARD_SQUARES]),
      cross_sets: new ort.Tensor("int32", asCs.copy(), [K, BOARD_SQUARES, 2]),
      cross_scores: new ort.Tensor("int32", asCsc.copy(), [K, BOARD_SQUARES, 2]),
      anchors: new ort.Tensor("int32", asAnc.copy(), [K, BOARD_SQUARES, 2]),
      newly_placed: new ort.Tensor("int32", asNp.copy(), [K, BOARD_SQUARES]),
      leave_counts: new ort.Tensor("int32", asLv.copy(), [K, ALPHABET_SIZE]),
      unseen_counts: new ort.Tensor("int32", asUn.copy(), [K, ALPHABET_SIZE]),
      pre_scalars: new ort.Tensor("int32", asSc.copy(), [K, 6]),
      move_type: new ort.Tensor("int32", asMt.copy(), [K]),
      move_score: new ort.Tensor("int32", asMs.copy(), [K]),
      tiles_played: new ort.Tensor("int32", asTp.copy(), [K]),
      is_bingo: new ort.Tensor("int32", asBg.copy(), [K]),
    };
  } finally {
    idxBuf.free(); asBt.free(); asBb.free(); asCs.free(); asCsc.free(); asAnc.free();
    asNp.free(); asLv.free(); asUn.free(); asSc.free(); asMt.free(); asMs.free();
    asTp.free(); asBg.free();
  }

  const asOut = await asSession.run(asFeeds);
  const asLatencyMs = performance.now() - tAs0;

  const asWdl = asOut.wdl_probs.data as Float32Array;
  const asSpread = asOut.spread_pred.data as Float32Array;
  const asDeltaSpread = asOut.delta_spread.data as Float32Array;
  const asOppReply = asOut.opp_reply_score.data as Float32Array;
  const asAttn = asOut.tile_to_board_attn.data as Float32Array;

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
      asTileToBoardAttn: j < 8 ? Array.from(asAttn.subarray(j * ALPHABET_SIZE * BOARD_SQUARES, (j + 1) * ALPHABET_SIZE * BOARD_SQUARES)) : undefined,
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

  // Keep top N candidates (default 8) plus playedMove if outside top N
  const limit = opts?.maxCandidatesReturn ?? 8;
  const trimmed = evals.slice(0, limit);
  if (playedMove && !trimmed.some((c) => c.moveIdx === playedMove.moveIdx)) {
    trimmed.push(playedMove);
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
    numLegalMoves: T,
    rackBeliefProbs: null,
  };
}

async function analyzeGcgGame(gcgText: string, analysisToken: number): Promise<GameAnalysisReport> {
  if (!M) throw new Error("Engine not initialized");
  const tStart = performance.now();

  const ptr = M.stringToNewUTF8(gcgText);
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
        const evalBefore = await evaluateCurrentPosition();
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
          },
        });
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

        const out = await asSession.run(feeds);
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

  rpcQueue = rpcQueue.then(() => handleRpc(id, cmd, payload));
};
