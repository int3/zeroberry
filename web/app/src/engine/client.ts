import type {
  AnalyzedTurn,
  CandidateAttribution,
  CandidateMoveEval,
  GameAnalysisReport,
  GameObservation,
  GcgMeta,
  HumanTilePlacement,
  PositionEval,
  RackBeliefResult,
  SearchProgress,
  SearchTier,
  WebManifest,
} from "./types";

export interface InitProgress {
  phase: string;
  detail: string;
  progress?: number;
}

export interface AnalysisProgress {
  done: number;
  total: number;
  turn: AnalyzedTurn;
}

type PendingResolve = {
  resolve: (val: unknown) => void;
  reject: (err: Error) => void;
};

export class ZeroberryEngineClient {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, PendingResolve>();
  private onInitProgress?: (p: InitProgress) => void;
  private onAnalysisStart?: (meta: GcgMeta, totalPlies: number) => void;
  private onAnalysisProgress?: (p: AnalysisProgress) => void;
  private onSearchProgress?: (p: SearchProgress) => void;
  private activeSearchProgressId = 0;

  constructor() {
    this.worker = new Worker(new URL("./worker.ts", import.meta.url), {
      type: "module",
    });
    this.worker.onmessage = (ev: MessageEvent) => {
      const msg = ev.data;
      if (msg.type === "init-progress") {
        this.onInitProgress?.({
          phase: msg.phase,
          detail: msg.detail,
          progress: msg.progress,
        });
        return;
      }
      if (msg.type === "analysis-start") {
        this.onAnalysisStart?.(msg.meta, msg.totalPlies);
        return;
      }
      if (msg.type === "analysis-progress") {
        this.onAnalysisProgress?.({
          done: msg.done,
          total: msg.total,
          turn: msg.turn,
        });
        return;
      }
      if (msg.type === "search-progress") {
        if (
          typeof msg.clientSearchId === "number" &&
          msg.clientSearchId !== this.activeSearchProgressId
        ) {
          return;
        }
        this.onSearchProgress?.({
          stage: msg.stage,
          detail: msg.detail,
          done: msg.done,
          total: msg.total,
          elapsedMs: msg.elapsedMs,
        });
        return;
      }
      if (typeof msg.id === "number") {
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        this.pending.delete(msg.id);
        if (msg.ok) {
          entry.resolve(msg.data);
        } else {
          entry.reject(new Error(msg.error || "Worker error"));
        }
      }
    };
    this.worker.onerror = (err) => {
      const e = new Error(err.message || "Web Worker crashed");
      for (const [, p] of this.pending) p.reject(e);
      this.pending.clear();
    };
  }

  private call<T>(cmd: string, payload?: Record<string, unknown>): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
      });
      this.worker.postMessage({ id, cmd, payload });
    });
  }

  init(onProgress?: (p: InitProgress) => void): Promise<{
    manifest: WebManifest;
    backend: "webgpu" | "wasm";
  }> {
    this.onInitProgress = onProgress;
    return this.call("init");
  }

  newGame(seed: number, startingPlayer: 0 | 1, evaluate = false): Promise<{
    obs: GameObservation;
    eval: PositionEval | null;
  }> {
    return this.call("newGame", { seed, startingPlayer, evaluate });
  }

  evalPosition(maxCandidatesReturn = 8): Promise<{
    obs: GameObservation;
    eval: PositionEval;
  }> {
    return this.call("evalPosition", { maxCandidatesReturn });
  }

  playAiMove(opts?: {
    searchTier?: SearchTier;
    onProgress?: (p: SearchProgress) => void;
  }): Promise<{
    obsBefore: GameObservation;
    obsAfter: GameObservation;
    evalBefore: PositionEval;
    playedEval: CandidateMoveEval;
    moveStr: string;
    score: number;
    belief?: RackBeliefResult | null;
  }> {
    const clientSearchId = ++this.activeSearchProgressId;
    this.onSearchProgress = opts?.onProgress;
    return this.call("playAiMove", {
      searchTier: opts?.searchTier ?? "off",
      clientSearchId,
    });
  }

  searchPosition(opts: {
    tier: "fast" | "full";
    eventIndex?: number | null;
    forceIncludeMoveIdx?: number | null;
    skipEarlyGapExit?: boolean;
    onProgress?: (p: SearchProgress) => void;
  }): Promise<{
    obs: GameObservation;
    eval: PositionEval;
    belief: RackBeliefResult | null;
  }> {
    const clientSearchId = ++this.activeSearchProgressId;
    this.onSearchProgress = opts.onProgress;
    return this.call("searchPosition", {
      tier: opts.tier,
      eventIndex: opts.eventIndex ?? null,
      forceIncludeMoveIdx: opts.forceIncludeMoveIdx ?? null,
      skipEarlyGapExit: opts.skipEarlyGapExit ?? true,
      clientSearchId,
    });
  }

  cancelSearch(): Promise<null> {
    this.activeSearchProgressId++;
    this.onSearchProgress = undefined;
    return this.call("cancelSearch");
  }

  playHumanPlacement(
    placements: HumanTilePlacement[],
    evaluateMove = false
  ): Promise<{
    obsBefore: GameObservation;
    obsAfter: GameObservation;
    evalBefore: PositionEval | null;
    playedEval: CandidateMoveEval | null;
    moveStr: string;
    score: number;
    moveIdx: number;
  }> {
    return this.call("playHumanPlacement", { placements, evaluateMove });
  }

  playHumanExchange(
    counts: number[],
    evaluateMove = false
  ): Promise<{
    obsBefore: GameObservation;
    obsAfter: GameObservation;
    evalBefore: PositionEval | null;
    playedEval: CandidateMoveEval | null;
    moveStr: string;
    score: number;
    moveIdx: number;
  }> {
    return this.call("playHumanExchange", { counts, evaluateMove });
  }

  playPass(evaluateMove = false): Promise<{
    obsBefore: GameObservation;
    obsAfter: GameObservation;
    evalBefore: PositionEval | null;
    playedEval: CandidateMoveEval | null;
    moveStr: string;
    score: number;
    moveIdx: number;
  }> {
    return this.call("playPass", { evaluateMove });
  }

  seekPlayPly(ply: number): Promise<{ obs: GameObservation }> {
    return this.call("seekPlayPly", { ply });
  }

  analyzeGcg(
    gcgText: string,
    callbacks?: {
      onStart?: (meta: GcgMeta, totalPlies: number) => void;
      onProgress?: (p: AnalysisProgress) => void;
    }
  ): Promise<GameAnalysisReport> {
    this.onAnalysisStart = callbacks?.onStart;
    this.onAnalysisProgress = callbacks?.onProgress;
    return this.call("analyzeGcg", { gcgText });
  }

  cancelAnalysis(): Promise<null> {
    return this.call("cancelAnalysis");
  }

  computeAttribution(
    candidates: CandidateMoveEval[],
    eventIndex?: number | null
  ): Promise<{ attributions: CandidateAttribution[]; latencyMs: number }> {
    return this.call("computeAttribution", {
      candidates,
      eventIndex: eventIndex ?? null,
    });
  }

  computeBelief(eventIndex?: number | null): Promise<{ belief: RackBeliefResult | null }> {
    return this.call("computeBelief", {
      eventIndex: eventIndex ?? null,
    });
  }

  dispose() {
    this.worker.terminate();
  }
}
