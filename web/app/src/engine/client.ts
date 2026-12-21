import type {
  AnalyzedTurn,
  CandidateAttribution,
  CandidateMoveEval,
  EngineBackend,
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
  private worker: Worker | null = null;
  private ws: WebSocket | null = null;
  private disposed = false;
  private nextId = 1;
  private pending = new Map<number, PendingResolve>();
  private onInitProgress?: (p: InitProgress) => void;
  private onAnalysisStart?: (meta: GcgMeta, totalPlies: number) => void;
  private onAnalysisProgress?: (p: AnalysisProgress) => void;
  private onSearchProgress?: (p: SearchProgress) => void;
  private activeSearchProgressId = 0;

  private handleIncoming(msg: Record<string, unknown>) {
    if (msg.type === "init-progress") {
      this.onInitProgress?.({
        phase: String(msg.phase ?? ""),
        detail: String(msg.detail ?? ""),
        progress: typeof msg.progress === "number" ? msg.progress : undefined,
      });
      return;
    }
    if (msg.type === "analysis-start") {
      this.onAnalysisStart?.(msg.meta as GcgMeta, Number(msg.totalPlies ?? 0));
      return;
    }
    if (msg.type === "analysis-progress") {
      this.onAnalysisProgress?.({
        done: Number(msg.done ?? 0),
        total: Number(msg.total ?? 0),
        turn: msg.turn as AnalyzedTurn,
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
        stage: String(msg.stage ?? ""),
        detail: typeof msg.detail === "string" ? msg.detail : undefined,
        done: Number(msg.done ?? 0),
        total: Number(msg.total ?? 1),
        elapsedMs: Number(msg.elapsedMs ?? 0),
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
        entry.reject(new Error(String(msg.error || "Engine error")));
      }
    }
  }

  private rejectAll(err: Error) {
    for (const [, p] of this.pending) p.reject(err);
    this.pending.clear();
  }

  private attachWorker(): Worker {
    if (this.worker) return this.worker;
    const w = new Worker(new URL("./worker.ts", import.meta.url), {
      type: "module",
    });
    w.onmessage = (ev: MessageEvent) => this.handleIncoming(ev.data as Record<string, unknown>);
    w.onerror = (err) => this.rejectAll(new Error(err.message || "Web Worker crashed"));
    this.worker = w;
    return w;
  }

  private async tryConnectLocalServer(): Promise<boolean> {
    try {
      const ctrl = new AbortController();
      const timer = window.setTimeout(() => ctrl.abort(), 800);
      let resp: Response;
      try {
        resp = await fetch("./api/health", { signal: ctrl.signal, cache: "no-store" });
      } finally {
        window.clearTimeout(timer);
      }
      if (!resp.ok) return false;
      const contentType = resp.headers.get("content-type") ?? "";
      if (!contentType.includes("application/json")) return false;
      const health = (await resp.json()) as { ok?: boolean; mode?: string; wsPath?: string };
      if (!health.ok || health.mode !== "python-local" || !health.wsPath) return false;

      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsPath = health.wsPath.startsWith("/") ? health.wsPath : `/${health.wsPath}`;
      const wsUrl = `${proto}//${window.location.host}${wsPath}`;

      await new Promise<void>((resolve, reject) => {
        const ws = new WebSocket(wsUrl);
        ws.onopen = () => {
          if (this.disposed) {
            ws.close();
            reject(new Error("Client disposed"));
            return;
          }
          this.ws = ws;
          resolve();
        };
        ws.onmessage = (ev) => {
          try {
            this.handleIncoming(JSON.parse(String(ev.data)) as Record<string, unknown>);
          } catch {
            // ignore malformed frames
          }
        };
        ws.onerror = () => {
          if (!this.ws) reject(new Error("Local WebSocket connection failed"));
        };
        ws.onclose = () => {
          if (this.ws === ws) {
            this.ws = null;
            this.rejectAll(new Error("Disconnected from local Python Zeroberry server"));
          }
        };
      });
      return true;
    } catch {
      return false;
    }
  }

  private call<T>(cmd: string, payload?: Record<string, unknown>): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      if (this.disposed) {
        reject(new Error("Client disposed"));
        return;
      }
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
      });
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ id, cmd, payload }));
      } else {
        this.attachWorker().postMessage({ id, cmd, payload });
      }
    });
  }

  async init(onProgress?: (p: InitProgress) => void): Promise<{
    manifest: WebManifest;
    backend: EngineBackend;
  }> {
    this.onInitProgress = onProgress;
    onProgress?.({ phase: "connect", detail: "Checking for local Python server…", progress: 0.05 });
    const connectedLocal = await this.tryConnectLocalServer();
    if (connectedLocal) {
      onProgress?.({ phase: "ready", detail: "Connected to local Python Zeroberry server", progress: 0.95 });
    } else {
      this.attachWorker();
    }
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
    this.disposed = true;
    this.rejectAll(new Error("Client disposed"));
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
  }
}
