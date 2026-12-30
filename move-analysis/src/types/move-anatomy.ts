export interface MovePlacementTile {
  row: number;
  col: number;
  letter: string;
  isBlank: boolean;
}

export interface MoveAnatomyThreat {
  move: string;
  displayMove: string;
  score: number;
  isBingo: boolean;
  isBingoLane?: boolean;
  isYeSetup?: boolean;
  examples?: string[];
  freqPct: number;
  avgWinPctWhenPlayed: number;
  staticWinPctWhenPlayed?: number;
  winSwingPct: number;
  expectedDamagePct?: number;
  tiles: MovePlacementTile[];
  sampleOppRack: string;
}

export interface PVStep {
  plyOffset: number;
  mover: "us" | "opp";
  moverName: string;
  move: string;
  displayMove: string;
  score: number;
  isBingo: boolean;
  isExchange: boolean;
  isExactSolve: boolean;
  bagAfter: number;
  usScoreAfter: number;
  oppScoreAfter: number;
  rackBefore: string;
  tiles: MovePlacementTile[];
}

export interface PVLine {
  id: string;
  label: string;
  summary: string;
  oppRackStart: string;
  finalUsScore: number;
  finalOppScore: number;
  finalSpread: number;
  outcome: "win" | "loss" | "draw";
  exactEndgame: boolean;
  steps: PVStep[];
}

export interface SpreadHistogram {
  binEdges: number[];
  counts: number[];
  meanSpread: number;
  p10Spread: number;
  p50Spread: number;
  p90Spread: number;
}

export type PriorKey = "uniform" | "v15" | "oracle";

export interface R19ReplyClass {
  label: string;
  examples: string[];
  nRacks: number;
  massPct: number;
  alleeDropPct: number;
  gapShiftSharePct: number;
}

export interface SearchBreakdown {
  bagAfter: number;
  tilesReturnedToBag: string;
  yeSetup: {
    ratePct: number;
    winPct: number;
    staticWinPct: number;
  };
  oppBingo: {
    ratePct: number;
    winPct: number;
    topCounterBingos: CounterBingoExample[];
  };
  other: {
    ratePct: number;
    winPct: number;
  };
}

export interface BingoLaneStat {
  label: string;
  moveKey: string;
  freqPct: number;
  avgScore: number;
  winPct: number;
  winSwingPct: number;
  examples: string[];
  tiles: MovePlacementTile[];
}

export interface CounterBingoExample {
  displayMove: string;
  score: number;
  count: number;
}

export interface CounterplaySummary {
  whenOppBingos: {
    oppBingoPct: number;
    winPctWhenOppBingos: number;
    counterBingoPct: number;
    winPctOnCounterBingo: number;
    topCounterBingos: CounterBingoExample[];
    lanes: BingoLaneStat[];
  };
  whenOppMissesBingo: {
    noBingoPct: number;
    winPctWhenNoBingo: number;
    avgOppScore: number;
    ourBingoPct: number;
    oppNextTurnBingoPct: number;
    topOurReplies: Array<{ displayMove: string; score: number; freqPct: number }>;
  };
  overallOurBingoPct: number;
  tilesReturnedToBag: string;
  topOurBingos: CounterBingoExample[];
}

export interface PrevTurnClueMove {
  id: string;
  displayMove: string;
  score: number;
  tileSignal: string;
  signalKind: "held" | "absent";
  explanation: string;
  tiles: MovePlacementTile[];
}

export interface PrevTurnState {
  ply: number;
  moverName: string;
  oppName: string;
  moverScore: number;
  oppScore: number;
  bagSize: number;
  playedDisplay: string;
  playedScore: number;
  playedTiles: MovePlacementTile[];
  boardTiles: number[];
  boardIsBlank: number[];
  skippedMoves: PrevTurnClueMove[];
}

export interface CandidatePriorStats {
  rank: number;
  wpPct: number;
  staticWpPct?: number;
  ci95Pct: number;
  deltaVsBestPct: number;
  zVsBest: number;
  exactPct: number;
  oppBingoRatePct: number;
  yeSetupRatePct?: number;
  avgOppReplyScore: number;
  topThreats: MoveAnatomyThreat[];
  /** Sparse [sqIdx, fraction] pairs for non-zero reply landing rates (or dense [225]) */
  threatHeatmap: Array<[number, number]> | number[];
  bingoHeatmap: Array<[number, number]> | number[];
  spreadHist: SpreadHistogram;
  pvLines: PVLine[];
  searchBreakdown?: SearchBreakdown;
  counterplay?: CounterplaySummary;
}

export interface CandidateAnatomy {
  move: string;
  displayMove: string;
  score: number;
  leave: string;
  isExchange: boolean;
  isPlayed: boolean;
  isMacondoPick?: boolean;
  tiles: MovePlacementTile[];
  intuitionRank: number;
  intuitionWpPct: number;
  intuitionSpread: number;
  priors: Record<PriorKey, CandidatePriorStats>;
}

export interface UnseenTileCopy {
  tile: string;
  copyIndex: number;
  totalCopies: number;
  uniformProbPct: number;
  v15ProbPct: number;
  oracleProbPct: number;
}

export interface TileBeliefRow {
  tile: string;
  unseenCount: number;
  uniformProbPct: number;
  v15ProbPct?: number;
  v14ProbPct: number;
  actualCount: number;
}

export interface JointBeliefPattern {
  label: string;
  tiles: string[];
  uniformPct: number;
  v15Pct?: number;
  v14Pct: number;
  trueHolds: boolean;
}

export interface TopLeaveRow {
  leave: string;
  v15Pct?: number;
  v14Pct: number;
  uniformPct: number;
  bitsOverUniform: number;
  isTrueLeave: boolean;
}

export interface BeliefCounterfactual {
  tile: string;
  direction: "held" | "absent";
  uniformPct: number;
  v14Pct: number;
  missedMove: string;
  missedScore: number;
  qSpreadGain: number;
  explanation: string;
}

export interface ConditionalSwingBucket {
  id: string;
  label: string;
  uniformSharePct: number;
  v14SharePct: number;
  moveA: string;
  moveB: string;
  moveAWpPct: number;
  moveBWpPct: number;
  deltaPct: number;
  deltaCi95Pct: number;
  nWorlds: number;
}

export interface PositionAnatomyData {
  id: string;
  title: string;
  subtitle: string;
  gameMeta: {
    tournament: string;
    ply: number;
    moverName: string;
    oppName: string;
    moverScore: number;
    oppScore: number;
    bagSize: number;
    moverRack: string;
    trueOppLeave: string;
    trueOppRack: string;
    prevOppMove: string;
    prevOppScore: number;
    playedMove: string;
    nLegalMoves: number;
    unseenTiles: string;
  };
  board: {
    tiles: number[];
    isBlank: number[];
    lastOppSquares: number[];
  };
  prevTurn?: PrevTurnState;
  computeMeta: {
    version: string;
    worldsPerPrior: number;
    racksEnumerated?: number;
    spreadWorlds: number;
    egBudget: number;
    exactSolvePct: number;
    elapsedSec: number;
    generatedAt: string;
  };
  r19ReplyClasses?: R19ReplyClass[];
  r19ReplyClassesByPrior?: Partial<Record<PriorKey, R19ReplyClass[]>>;
  belief: {
    exactEnumeration: boolean;
    nUniqueLeaves: number;
    trueLeaveBits: number;
    unseenTileCopies?: UnseenTileCopy[];
    tiles: TileBeliefRow[];
    jointPatterns: JointBeliefPattern[];
    topLeaves: TopLeaveRow[];
    counterfactuals: BeliefCounterfactual[];
    conditionalSwings: ConditionalSwingBucket[];
    swingMoveA: string;
    swingMoveB: string;
  };
  candidates: CandidateAnatomy[];
}

export type AnatomyTab = "counterplay" | "outcomes";
export type ThreatOverlayMode = "off" | "replies" | "bingos";
export type BoardTimeMode = "ply22" | "ply21";

export interface AnatomyViewState {
  positionId: string;
  prior: PriorKey;
  selectedMove: string;
  tab: AnatomyTab;
  overlay: ThreatOverlayMode;
  boardMode: BoardTimeMode;
  previewThreatMove: string | null;
  previewUsMove?: string | null;
  previewClueMoveId: string | null;
  pvLineId: string | null;
  pvPly: number;
  revealActualRack: boolean;
}

export interface ScrollyBeat {
  id: string;
  kicker: string;
  title: string;
  bodyHtml: string;
  state: Partial<AnatomyViewState>;
}
