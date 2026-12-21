export const BOARD_DIM = 15;
export const BOARD_SQUARES = 225;
export const ALPHABET_SIZE = 27;

/** Index 0 = blank ('?'), 1..26 = 'A'..'Z' */
export const LETTER_CHARS = [
  "?", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
  "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
] as const;

export const TILE_INIT_COUNTS = [
  2, 9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2,
  6, 8, 2, 1, 6, 4,  6, 4, 2, 2, 1, 2, 1,
] as const;

export const TILE_SCORES = [
  0, 1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3,
  1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10,
] as const;

/** 0=normal, 1=DL, 2=TL, 3=DW, 4=TW, 5=center star (DW) */
export type BonusCode = 0 | 1 | 2 | 3 | 4 | 5;

export const BONUS_GRID: BonusCode[] = (() => {
  const g = new Array<BonusCode>(BOARD_SQUARES).fill(0);
  const set = (coords: [number, number][], code: BonusCode) => {
    for (const [r, c] of coords) g[r * BOARD_DIM + c] = code;
  };
  set(
    [
      [0, 0], [0, 7], [0, 14], [7, 0], [7, 14], [14, 0], [14, 7], [14, 14],
    ],
    4
  );
  set(
    [
      [1, 1], [2, 2], [3, 3], [4, 4],
      [1, 13], [2, 12], [3, 11], [4, 10],
      [13, 1], [12, 2], [11, 3], [10, 4],
      [13, 13], [12, 12], [11, 11], [10, 10],
    ],
    3
  );
  set([[7, 7]], 5);
  set(
    [
      [1, 5], [1, 9], [5, 1], [5, 5], [5, 9], [5, 13],
      [9, 1], [9, 5], [9, 9], [9, 13], [13, 5], [13, 9],
    ],
    2
  );
  set(
    [
      [0, 3], [0, 11], [2, 6], [2, 8], [3, 0], [3, 7], [3, 14],
      [6, 2], [6, 6], [6, 8], [6, 12], [7, 3], [7, 11],
      [8, 2], [8, 6], [8, 8], [8, 12], [11, 0], [11, 7], [11, 14],
      [12, 6], [12, 8], [14, 3], [14, 11],
    ],
    1
  );
  return g;
})();

export function countsToRackString(counts: ArrayLike<number>): string {
  let out = "";
  for (let i = 1; i < ALPHABET_SIZE; i++) {
    const c = counts[i] ?? 0;
    for (let k = 0; k < c; k++) out += LETTER_CHARS[i];
  }
  const blanks = counts[0] ?? 0;
  for (let k = 0; k < blanks; k++) out += "?";
  return out;
}

export interface WebManifest {
  schema_version: number;
  version: string;
  lexicon: string;
  as_top_k: number;
  rank_mode: "wp" | "spread" | "hybrid";
  blowout_saturation_threshold: number;
  assets: {
    kwg: string;
    wasm_js: string;
    wasm_bin: string;
    q_model: string;
    as_model: string;
    extra_as_models?: string[];
    rollout_as_model?: string;
    cached_vleaf_model?: string;
    belief_model?: string;
    belief_observer_q_model?: string;
  };
  models: {
    q: {
      run_id: string;
      step: number;
      num_parameters: number;
      n_layers?: number;
      d_model?: number;
      size_bytes: number;
      precision: string;
    };
    as: {
      run_id: string;
      step: number;
      num_parameters: number;
      n_layers?: number;
      d_model?: number;
      use_playable_cs?: boolean;
      has_vleaf_outputs?: boolean;
      size_bytes: number;
      precision: string;
    };
    extra_as?: {
      id: string;
      filename: string;
      run_id: string;
      step: number;
      num_parameters: number;
      n_layers?: number;
      d_model?: number;
      use_playable_cs?: boolean;
      size_bytes: number;
      precision: string;
    }[];
    rollout_as?: {
      filename: string;
      run_id: string;
      step: number;
      num_parameters: number;
      n_layers?: number;
      d_model?: number;
      use_playable_cs?: boolean;
      size_bytes: number;
      precision: string;
    };
    cached_vleaf?: {
      filename: string;
      run_id: string;
      step: number;
      num_parameters: number;
      n_layers?: number;
      d_leaf?: number;
      size_bytes: number;
      precision: string;
    };
    belief?: {
      run_id: string;
      step: number;
      num_parameters: number;
      hist_len: number;
      cf_dim: number;
      n_mix: number;
      use_unif_component: boolean;
      size_bytes: number;
      precision: string;
    };
    belief_observer_q?: {
      run_id: string;
      step: number;
      num_parameters: number;
      size_bytes: number;
      precision: string;
    };
  };
  belief_config?: {
    hist_len: number;
    cf_dim: number;
    n_mix: number;
    use_unif_component: boolean;
    defensive_eps: number;
    logit_scale: number;
    min_bag: number;
    max_bag: number;
  };
  capabilities: {
    spatial_aux: boolean;
    opp_reply_score: boolean;
    tile_attention: boolean;
    playable_cs: boolean;
    as_ensemble?: boolean;
    rollout_as?: boolean;
    cached_vleaf?: boolean;
    rack_belief: boolean;
    batched_q?: boolean;
  };
  search_config?: {
    calibrated_tau: number[];
    hybrid_bag_threshold: number;
    late_bag_thresh: number;
    prior_tau_wp: number;
    stage1_leaf_mode?: string;
    adaptive_halve_z?: number;
    leaf_fast_single?: boolean;
    opp_as_k?: number;
    rollout_as_min_bag?: number;
    worlds_r1?: number;
    worlds_r2?: number;
    worlds_r3?: number;
  };
}

export interface GameObservation {
  boardTiles: number[]; // [225] 0..26
  boardIsBlank: number[]; // [225] 0/1
  myRack: number[]; // [27]
  unseenCounts: number[]; // [27]
  rack0: number[]; // [27]
  rack1: number[]; // [27]
  score0: number;
  score1: number;
  myScore: number;
  oppScore: number;
  bagSize: number;
  oppRackSize: number;
  consecZero: number;
  turnNumber: number;
  playerOnTurn: 0 | 1;
  startingPlayer: 0 | 1;
  gameOver: boolean;
  endReason: number;
}

export interface CandidateMoveEval {
  moveIdx: number;
  moveStr: string;
  moveType: 0 | 1 | 2; // 0=play, 1=exchange, 2=pass
  row: number;
  col: number;
  dir: 0 | 1; // 0=H, 1=V
  tilesLength: number;
  tilesPlayed: number;
  tiles: number[]; // [15]
  tileIsBlank: number[]; // [15]
  score: number;
  leaveCounts: number[]; // [27]
  leaveStr: string;
  isBingo: boolean;
  // Zeroberry-AS (or exact solve) values:
  wp: number; // P(win) + 0.5*P(draw) (exact 0/0.5/1 when isExactSolve is true)
  wdl: [number, number, number]; // [loss, draw, win]
  spread: number; // predicted final spread (or exact final spread when isExactSolve)
  deltaSpread: number; // future equity (points) = spread - (curLead + score)
  /** Always the raw Zeroberry-AS model estimates (for same-scale move comparison) */
  modelWp: number;
  modelSpread: number;
  oppReplyScore: number; // predicted opponent immediate reply score (points)
  rankScore: number;
  // Q-proposal diagnostics (to highlight Q -> AS shifts!):
  qRank: number; // 1-indexed rank under Zeroberry-Q
  asRank: number; // 1-indexed rank under Zeroberry-AS
  qWp: number;
  qSpread: number;
  isExactSolve?: boolean;
  pv?: string;
  solveDepth?: number;
  /** Optional CRN / exact bag 1-2 search fields (populated when Search ran on this turn) */
  searchRank?: number;
  searchWorlds?: number;
  /** Paired SE vs search anchor (in points if midgame spread mode, else WP in [0,1]) */
  searchSe?: number;
  searchUnit?: "spread" | "wp" | "exact";
  /** Optional post-move AS tile-to-board attention [27 * 225] */
  asTileToBoardAttn?: number[];
}

export type SearchTier = "off" | "fast" | "full";

export interface SearchProgress {
  stage: string;
  detail?: string;
  done: number;
  total: number;
  elapsedMs: number;
}

export interface SearchSummary {
  tier: "fast" | "full";
  mode:
    | "exact_bag0"
    | "depth_bag0"
    | "exact_bag1"
    | "exact_bag2"
    | "late_peg"
    | "midgame_crn"
    | "early_exit";
  candidatesSearched: number;
  worldsEvaluated: number;
  finalistWorlds: number;
  usedBelief: boolean;
  usedSpreadMode: boolean;
  usedTta?: boolean;
  ensembleSize?: number;
  scoredAllLegal?: boolean;
  stagesRun?: number;
  usedCachedVLeaf?: boolean;
  usedRolloutAs?: boolean;
  adaptiveHalved?: boolean;
  stageTimingsMs?: Record<string, number>;
  flippedFromAs: boolean;
  asTop1MoveStr: string;
  latencyMs: number;
}

export interface ExactSolveInfo {
  moveIdx: number;
  moveStr: string;
  spreadDelta: number;
  finalSpread: number;
  depth: number;
  isExact: boolean;
  actualValid?: boolean;
  actualFinalSpread?: number;
  pv: string;
}

export interface CandidateAttribution {
  moveIdx: number;
  /** Implied leave quality in points: V_AS(pre_board, leave) - V_AS(pre_board, empty_leave) */
  leaveVal: number;
  /** Implied board geometry/risk impact in points: V_AS(post_board, leave) - V_AS(pre_board, leave) */
  boardVal: number;
  /** Pre-move board tempo baseline in points: V_AS(pre_board, empty_leave) */
  tempoBase: number;
}

export interface LikelyLeaf {
  rackStr: string;
  prob: number;
}

export interface PredictedRackTile {
  /** Tile index 0..26 (0 = blank '?') */
  tile: number;
  ch: string;
  /** Exact P(opp holds >= copyIndex copies of this tile) in [0, 1] */
  prob: number;
  /** Uniform hypergeometric baseline P_unif(opp holds >= copyIndex copies) */
  uniformProb: number;
  /** 1-based copy number (1 = first copy of this letter, 2 = second copy, etc.) */
  copyIndex: number;
}

export interface RackBeliefResult {
  /** Exact P(opp holds >= 1 copy of tile t right now), length 27 */
  holdProbs: number[];
  /** Exact P(opp kept >= 1 copy of tile t from last turn), length 27 */
  keepProbs: number[];
  /** Uniform hypergeometric baseline P_unif(opp holds >= 1 copy of tile t), length 27 */
  uniformHoldProbs: number[];
  /** Top oppRackSize predicted tiles sorted descending by exact copy confidence */
  predictedRack: PredictedRackTile[];
  /** Top likely kept leaves from exact backward DP */
  topLeaves: LikelyLeaf[];
  /** Learned uniform-hedge mixture gate pi_0 (0..1) */
  unifGateProb: number;
  kKeep: number;
  kExch: number;
  oppRackSize: number;
  lastOppMoveStr: string;
  usedCounterfactualQ: boolean;
  latencyMs: number;
}

export type EngineBackend = "webgpu" | "wasm" | "python-mps" | "python-cuda" | "python-cpu";

export function formatBackendLabel(backend: EngineBackend): string {
  switch (backend) {
    case "webgpu":
      return "WebGPU";
    case "wasm":
      return "WASM SIMD";
    case "python-mps":
      return "Python MPS";
    case "python-cuda":
      return "Python CUDA";
    case "python-cpu":
      return "Python CPU";
  }
}

export function isGpuBackend(backend: EngineBackend): boolean {
  return backend === "webgpu" || backend === "python-mps" || backend === "python-cuda";
}

export interface PositionEval {
  candidates: CandidateMoveEval[];
  bestMove: CandidateMoveEval | null;
  playedMove: CandidateMoveEval | null;
  greedyMove: CandidateMoveEval | null;
  /** [225 * 4]: my_placed, opp_reply, my_placed_win, opp_reply_win */
  spatialProbs: number[];
  /** [27 * 225]: pre-move Q trunk tile->board attention */
  tileToBoardAttn: number[];
  exactSolve: ExactSolveInfo | null;
  qOverriddenByAs: boolean;
  backend: EngineBackend;
  latencyMs: number;
  qLatencyMs: number;
  asLatencyMs: number;
  numLegalMoves: number;
  /** Optional learned rack belief posterior [27] (Zeroberry-Belief v2); null if unavailable */
  rackBeliefProbs: number[] | null;
  /** Populated when CRN / exact bag 0-2 online search ran on this position */
  searchSummary?: SearchSummary | null;
}

export type MoveAnnotation = "!!" | "!" | "" | "?!" | "?" | "??" | "phony" | "unrated";

export interface GcgEventMeta {
  index: number;
  type:
    | "play"
    | "exchange"
    | "pass"
    | "phony_returned"
    | "challenge_bonus"
    | "end_rack_points"
    | "end_rack_penalty"
    | "time_penalty"
    | "unknown";
  playerIndex: 0 | 1;
  rack: string;
  cgpMove: string;
  score: number;
  cumScore: number;
  scoreAdj: number;
  note: string;
}

export interface GcgMeta {
  player0Name: string;
  player0Nick: string;
  player1Name: string;
  player1Nick: string;
  title: string;
  description: string;
  lexicon: string;
  numEvents: number;
  events: GcgEventMeta[];
}

export interface AnalyzedTurn {
  eventIndex: number;
  ply: number; // 1-indexed move ply
  playerIndex: 0 | 1;
  playerName: string;
  rack: string;
  playedMoveStr: string;
  playedScore: number;
  cumScore0After: number;
  cumScore1After: number;
  note: string;
  obsBefore: GameObservation;
  obsAfter: GameObservation;
  evalBefore: PositionEval;
  annotation: MoveAnnotation;
  /** WP loss in [0, 1] relative to Zeroberry's best move */
  wpLoss: number;
  /** Spread loss in points relative to Zeroberry's best move */
  spreadLoss: number;
  /** Player 0's win probability AFTER the played move (for continuous eval graph) */
  p0WpAfter: number;
  /** Player 0's predicted final spread AFTER the played move */
  p0SpreadAfter: number;
  /** Player 0's win probability BEFORE the played move (best move) */
  p0WpBefore: number;
}

export interface PlayerReviewStats {
  playerIndex: 0 | 1;
  name: string;
  finalScore: number;
  turns: number;
  accuracyPct: number;
  avgWpLossPct: number;
  counts: Record<Exclude<MoveAnnotation, "phony" | "unrated">, number>;
}

export interface GameAnalysisReport {
  meta: GcgMeta;
  turns: AnalyzedTurn[];
  finalObs: GameObservation;
  playerStats: [PlayerReviewStats, PlayerReviewStats];
  totalLatencyMs: number;
  backend: EngineBackend;
}

export interface HumanTilePlacement {
  row: number;
  col: number;
  letter: number; // 1..26
  isBlank: boolean;
}

export interface PlayMoveRecord {
  ply: number;
  playerIndex: 0 | 1;
  playerName: string;
  rackBefore: string;
  moveStr: string;
  score: number;
  score0After: number;
  score1After: number;
  evalBefore?: PositionEval | null;
  playedEval?: CandidateMoveEval | null;
  annotation?: MoveAnnotation;
}
