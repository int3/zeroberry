import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen,
  Brain,
  Cpu,
  ExternalLink,
  Eye,
  EyeOff,
  Gamepad2,
  Github,
  Info,
  Microscope,
  Moon,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  Sun,
  Terminal,
  X,
  Zap,
} from "lucide-react";
import { annotationMeta, classifyMove, computePlayerStats } from "./analyzer/classify";
import { Board, type BoardOverlayMode } from "./components/Board";
import { BrainPanel } from "./components/BrainPanel";
import { EvalBar } from "./components/EvalBar";
import { EvalChart } from "./components/EvalChart";
import { GameAnalyzerPanel, type FullGameSearchProgress } from "./components/GameAnalyzerPanel";
import { RackAndControls } from "./components/RackAndControls";
import { ZeroberryLogo } from "./components/ZeroberryLogo";
import { CURATED_GAMES, type CuratedGame } from "./data/games";
import { ZeroberryEngineClient, type InitProgress } from "./engine/client";
import {
  buildHashString,
  decodeGcgFromHash,
  encodeGcgForHash,
  parseHashState,
  replaceHashState,
} from "./utils/permalink";
import {
  ALPHABET_SIZE,
  BOARD_DIM,
  formatBackendLabel,
  isGpuBackend,
  LETTER_CHARS,
  countsToRackString,
  type AnalyzedTurn,
  type CandidateAttribution,
  type CandidateMoveEval,
  type EngineBackend,
  type GameAnalysisReport,
  type GameObservation,
  type HumanTilePlacement,
  type PlayMoveRecord,
  type PositionEval,
  type RackBeliefResult,
  type SearchProgress,
  type SearchTier,
  type WebManifest,
} from "./engine/types";

type AppMode = "play" | "analyze";

const WELCOME_STORAGE_KEY = "zeroberry_welcome_seen_v1";

function squaresFromDiff(before: number[], after: number[]): Set<number> {
  const s = new Set<number>();
  for (let i = 0; i < before.length; i++) {
    if (before[i] === 0 && after[i] > 0) s.add(i);
  }
  return s;
}

export default function App() {
  const clientRef = useRef<ZeroberryEngineClient | null>(null);
  const initialHashRef = useRef(parseHashState());
  const didInitFromHashRef = useRef(false);
  const pendingTargetPlyRef = useRef<number | null>(null);

  // Engine boot state
  const [ready, setReady] = useState(false);
  const [initProgress, setInitProgress] = useState<InitProgress>({
    phase: "boot",
    detail: "Starting Zeroberry Web Worker…",
    progress: 0.04,
  });
  const [initError, setInitError] = useState<string | null>(null);
  const [manifest, setManifest] = useState<WebManifest | null>(null);
  const [backend, setBackend] = useState<EngineBackend>("wasm");

  // Top-level mode (default to Analyze Game, or honor URL hash)
  const [mode, setMode] = useState<AppMode>(initialHashRef.current.mode ?? "analyze");
  const [showAbout, setShowAbout] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(WELCOME_STORAGE_KEY) !== "1";
    } catch {
      return false;
    }
  });
  const dismissAbout = useCallback(() => {
    setShowAbout(false);
    try {
      window.localStorage.setItem(WELCOME_STORAGE_KEY, "1");
    } catch {
      // ignore storage errors
    }
  }, []);

  // Theme ("light" matches editorial writeup palette; "dark" is default)
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    if (initialHashRef.current.theme) return initialHashRef.current.theme;
    try {
      return window.localStorage.getItem("zeroberry-theme") === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    try {
      window.localStorage.setItem("zeroberry-theme", theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  // Shared Brain overlay & on-demand Leave/Board attribution state
  const [overlayMode, setOverlayMode] = useState<BoardOverlayMode>(
    initialHashRef.current.overlay ?? "off"
  );
  const [selectedAttnTile, setSelectedAttnTile] = useState<number>(
    initialHashRef.current.tile ?? 19 // 'S' by default
  );
  const [showGhostMove, setShowGhostMove] = useState<boolean>(
    initialHashRef.current.ghost ?? true
  );
  const [hoveredCandidate, setHoveredCandidate] = useState<CandidateMoveEval | null>(null);
  const [attributionLoading, setAttributionLoading] = useState(false);
  const [attributionCache, setAttributionCache] = useState<
    Record<string, Record<number, CandidateAttribution>>
  >({});
  const [beliefLoading, setBeliefLoading] = useState(false);
  const [beliefCache, setBeliefCache] = useState<Record<string, RackBeliefResult | null>>({});
  const [searchedEvalCache, setSearchedEvalCache] = useState<Record<string, PositionEval>>({});
  const [searchBusy, setSearchBusy] = useState(false);
  const [searchProgress, setSearchProgress] = useState<SearchProgress | null>(null);
  const activeSearchIdRef = useRef(0);
  const [fullGameSearchBusy, setFullGameSearchBusy] = useState(false);
  const [fullGameProgress, setFullGameProgress] = useState<FullGameSearchProgress | null>(null);
  const fullGameSearchIdRef = useRef(0);
  const instantTurnsRef = useRef<Record<number, AnalyzedTurn>>({});
  const [playSearchTier, setPlaySearchTier] = useState<SearchTier>("off");
  const playSearchTierRef = useRef<SearchTier>("off");
  playSearchTierRef.current = playSearchTier;
  const [playGameSeq, setPlayGameSeq] = useState(0);

  // ---------------- PLAY MODE STATE ----------------
  const [humanSeat, setHumanSeat] = useState<0 | 1>(0);
  const [playObs, setPlayObs] = useState<GameObservation | null>(null);
  const [playEval, setPlayEval] = useState<PositionEval | null>(null);
  const [playBusy, setPlayBusy] = useState(false);
  const [playError, setPlayError] = useState<string | null>(null);
  const [showBrainInPlay, setShowBrainInPlay] = useState(false);
  const [playHistory, setPlayHistory] = useState<PlayMoveRecord[]>([]);
  const [playLastSquares, setPlayLastSquares] = useState<Set<number>>(new Set());

  // Human board placement state
  const [pendingPlacements, setPendingPlacements] = useState<HumanTilePlacement[]>([]);
  const [cursor, setCursor] = useState<{ row: number; col: number; dir: 0 | 1 } | null>(null);
  const [selectedRackTile, setSelectedRackTile] = useState<{
    letter: number;
    isBlank: boolean;
  } | null>(null);
  const [blankPromptTarget, setBlankPromptTarget] = useState<{ row: number; col: number } | null>(
    null
  );

  // ---------------- ANALYZER MODE STATE ----------------
  const [selectedCuratedId, setSelectedCuratedId] = useState<string | null>(null);
  const [customGcgEncoded, setCustomGcgEncoded] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisProgress, setAnalysisProgress] = useState<{ done: number; total: number } | null>(
    null
  );
  const [streamingTurns, setStreamingTurns] = useState<AnalyzedTurn[]>([]);
  const [analysisReport, setAnalysisReport] = useState<GameAnalysisReport | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [selectedPly, setSelectedPly] = useState<number>(initialHashRef.current.ply ?? 1);
  const [viewAfterMove, setViewAfterMove] = useState<boolean>(
    initialHashRef.current.view === "post"
  );

  // Start a fresh Play game
  const startNewPlayGame = useCallback(
    async (seat: 0 | 1) => {
      const client = clientRef.current;
      if (!client) return;
      setPlayBusy(true);
      setPlayError(null);
      setPendingPlacements([]);
      setCursor(null);
      setSelectedRackTile(null);
      setBlankPromptTarget(null);
      setHoveredCandidate(null);
      setPlayHistory([]);
      setPlayLastSquares(new Set());
      setHumanSeat(seat);
      setPlayGameSeq((s) => s + 1);

      try {
        const seed = Math.floor(Math.random() * 0x7fffffff) + 1;
        // Player 0 always moves first in MAGPIE; if humanSeat === 1, AI is seat 0 and moves first
        const res = await client.newGame(seed, 0, seat === 0);
        setPlayObs(res.obs);
        setPlayEval(res.eval);

        if (seat === 1 && !res.obs.gameOver) {
          const tier = playSearchTierRef.current;
          setSearchProgress(null);
          const aiRes = await client.playAiMove({
            searchTier: tier,
            onProgress: (p) => setSearchProgress(p),
          });
          setSearchProgress(null);
          setPlayObs(aiRes.obsAfter);
          setPlayLastSquares(squaresFromDiff(aiRes.obsBefore.boardTiles, aiRes.obsAfter.boardTiles));
          setPlayHistory([
            {
              ply: 1,
              playerIndex: 0,
              playerName: "Zeroberry",
              rackBefore: countsToRackString(aiRes.obsBefore.myRack),
              moveStr: aiRes.moveStr,
              score: aiRes.score,
              score0After: aiRes.obsAfter.score0,
              score1After: aiRes.obsAfter.score1,
              evalBefore: aiRes.evalBefore,
              playedEval: aiRes.playedEval,
            },
          ]);
          if (!aiRes.obsAfter.gameOver) {
            const nextEv = await client.evalPosition();
            setPlayEval(nextEv.eval);
          } else {
            setPlayEval(null);
          }
        }
      } catch (err) {
        setPlayError(err instanceof Error ? err.message : String(err));
      } finally {
        setSearchProgress(null);
        setPlayBusy(false);
      }
    },
    []
  );

  // Boot worker once on mount
  useEffect(() => {
    const client = new ZeroberryEngineClient();
    clientRef.current = client;
    let cancelled = false;

    client
      .init((p) => {
        if (!cancelled) setInitProgress(p);
      })
      .then(async ({ manifest: man, backend: bk }) => {
        if (cancelled) return;
        setManifest(man);
        setBackend(bk);
        setReady(true);
      })
      .catch((err) => {
        if (!cancelled) {
          setInitError(err instanceof Error ? err.message : String(err));
        }
      });

    return () => {
      cancelled = true;
      client.dispose();
      clientRef.current = null;
    };
  }, [startNewPlayGame]);

  // Run GCG full-game analysis (optionally preserving a deep-linked target ply & view)
  const runGcgAnalysis = useCallback(
    async (
      gcgText: string,
      curatedId: string | null,
      opts?: { targetPly?: number; preserveView?: boolean; preEncodedGcg?: string | null }
    ) => {
      const client = clientRef.current;
      if (!client) return;
      const targetPly = opts?.targetPly ?? 1;
      pendingTargetPlyRef.current = targetPly;

      setSelectedCuratedId(curatedId);
      setCustomGcgEncoded(curatedId ? null : (opts?.preEncodedGcg ?? null));
      setAnalyzing(true);
      setAnalysisError(null);
      setAnalysisReport(null);
      setStreamingTurns([]);
      setSearchedEvalCache({});
      fullGameSearchIdRef.current++;
      activeSearchIdRef.current++;
      void client.cancelSearch();
      setFullGameSearchBusy(false);
      setFullGameProgress(null);
      setSearchBusy(false);
      setSearchProgress(null);
      setAnalysisProgress({ done: 0, total: 1 });
      setSelectedPly(targetPly === 0 ? 0 : 1);
      setHoveredCandidate(null);
      if (!opts?.preserveView) {
        setViewAfterMove(false);
      }

      // Compress custom .gcg in background for shareable `#gcg=...` URLs
      if (!curatedId && !opts?.preEncodedGcg) {
        void encodeGcgForHash(gcgText).then((enc) => {
          setCustomGcgEncoded(enc);
        });
      }

      try {
        const report = await client.analyzeGcg(gcgText, {
          onStart: (_meta, totalPlies) => {
            setAnalysisProgress({ done: 0, total: totalPlies });
          },
          onProgress: (p) => {
            setAnalysisProgress({ done: p.done, total: p.total });
            setStreamingTurns((prev) => [...prev, p.turn]);
            if (pendingTargetPlyRef.current != null && p.turn.ply === pendingTargetPlyRef.current) {
              setSelectedPly(p.turn.ply);
              pendingTargetPlyRef.current = null;
            }
          },
        });
        const instantMap: Record<number, AnalyzedTurn> = {};
        for (const t of report.turns) {
          instantMap[t.eventIndex] = t;
        }
        instantTurnsRef.current = instantMap;
        setAnalysisReport(report);
        if (pendingTargetPlyRef.current != null) {
          const clamped = Math.max(0, Math.min(report.turns.length, pendingTargetPlyRef.current));
          setSelectedPly(clamped);
          pendingTargetPlyRef.current = null;
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (msg !== "Analysis cancelled") {
          setAnalysisError(msg);
        }
      } finally {
        setAnalyzing(false);
      }
    },
    []
  );

  // Hydrate initial game from URL hash (or default to first curated game) once worker is ready
  useEffect(() => {
    if (!ready || mode !== "analyze" || didInitFromHashRef.current) return;
    didInitFromHashRef.current = true;

    const hash = initialHashRef.current;
    const targetPly = hash.ply ?? 1;
    const preserveView = hash.view != null;

    if (hash.gcgEncoded) {
      void decodeGcgFromHash(hash.gcgEncoded).then((decoded) => {
        if (decoded) {
          void runGcgAnalysis(decoded, null, {
            targetPly,
            preserveView,
            preEncodedGcg: hash.gcgEncoded,
          });
        } else if (CURATED_GAMES.length > 0) {
          setAnalysisError("Could not decode .gcg data from URL; loaded default game instead.");
          void runGcgAnalysis(CURATED_GAMES[0].gcg, CURATED_GAMES[0].id);
        }
      });
      return;
    }

    const matched = hash.game ? CURATED_GAMES.find((g) => g.id === hash.game) : null;
    const chosen = matched ?? CURATED_GAMES[0];
    if (chosen) {
      void runGcgAnalysis(chosen.gcg, chosen.id, {
        targetPly: matched ? targetPly : 1,
        preserveView: Boolean(matched && preserveView),
      });
    }
  }, [ready, mode, runGcgAnalysis]);

  // Keep URL hash synced with current mode / game / ply / overlay / ghost / theme (via replaceState)
  useEffect(() => {
    if (!ready) return;
    if (mode === "analyze" && !selectedCuratedId && !customGcgEncoded) return;
    const effectivePly = pendingTargetPlyRef.current ?? selectedPly;
    const nextHash = buildHashString({
      mode,
      gameId: selectedCuratedId,
      gcgEncoded: customGcgEncoded,
      ply: effectivePly,
      viewAfterMove,
      overlayMode,
      selectedAttnTile,
      showGhost: showGhostMove,
      theme,
    });
    replaceHashState(nextHash);
  }, [
    ready,
    mode,
    selectedCuratedId,
    customGcgEncoded,
    selectedPly,
    viewAfterMove,
    overlayMode,
    selectedAttnTile,
    showGhostMove,
    theme,
  ]);

  // Respond if user navigates or pastes a new `#...` hash into the same tab
  useEffect(() => {
    const onHashChange = () => {
      if (!ready) return;
      const h = parseHashState();
      if (h.mode) setMode(h.mode);
      if (h.overlay) setOverlayMode(h.overlay);
      if (h.tile != null) setSelectedAttnTile(h.tile);
      if (h.view) setViewAfterMove(h.view === "post");
      if (h.ghost != null) setShowGhostMove(h.ghost);
      if (h.theme) setTheme(h.theme);

      if (h.mode === "play") return;
      if (h.gcgEncoded && h.gcgEncoded !== customGcgEncoded) {
        void decodeGcgFromHash(h.gcgEncoded).then((decoded) => {
          if (decoded) {
            void runGcgAnalysis(decoded, null, {
              targetPly: h.ply ?? 1,
              preserveView: h.view != null,
              preEncodedGcg: h.gcgEncoded,
            });
          }
        });
      } else if (h.game && h.game !== selectedCuratedId) {
        const g = CURATED_GAMES.find((x) => x.id === h.game);
        if (g) {
          void runGcgAnalysis(g.gcg, g.id, {
            targetPly: h.ply ?? 1,
            preserveView: h.view != null,
          });
        }
      } else if (h.ply != null) {
        const maxP = (analysisReport?.turns ?? streamingTurns).length;
        setSelectedPly(Math.max(0, Math.min(maxP, h.ply)));
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, [ready, selectedCuratedId, customGcgEncoded, analysisReport, streamingTurns, runGcgAnalysis]);

  const handleCopyShareLink = useCallback(async (): Promise<boolean> => {
    if (!selectedCuratedId && !customGcgEncoded) return false;
    const hash = buildHashString({
      mode: "analyze",
      gameId: selectedCuratedId,
      gcgEncoded: customGcgEncoded,
      ply: selectedPly,
      viewAfterMove,
      overlayMode,
      selectedAttnTile,
      showGhost: showGhostMove,
      theme,
    });
    replaceHashState(hash);
    const fullUrl = `${window.location.origin}${window.location.pathname}${window.location.search}${hash}`;
    try {
      await navigator.clipboard.writeText(fullUrl);
      return true;
    } catch {
      return false;
    }
  }, [
    selectedCuratedId,
    customGcgEncoded,
    selectedPly,
    viewAfterMove,
    overlayMode,
    selectedAttnTile,
    showGhostMove,
    theme,
  ]);

  // Lazily start a Play game the first time the user switches to Play mode
  useEffect(() => {
    if (ready && mode === "play" && !playObs && !playBusy) {
      void startNewPlayGame(humanSeat);
    }
  }, [ready, mode, playObs, playBusy, humanSeat, startNewPlayGame]);

  // Helper: remaining human rack counts subtracting pending placements
  const humanRemainingCounts = useMemo(() => {
    if (!playObs) return new Array<number>(ALPHABET_SIZE).fill(0);
    const base = humanSeat === 0 ? playObs.rack0 : playObs.rack1;
    const rem = [...base];
    for (const p of pendingPlacements) {
      const idx = p.isBlank ? 0 : p.letter;
      if (rem[idx] > 0) rem[idx]--;
    }
    return rem;
  }, [playObs, humanSeat, pendingPlacements]);

  // Place a tile at (row, col) in Play mode
  const placePendingTile = useCallback(
    (row: number, col: number, letter: number, isBlank: boolean) => {
      if (!playObs || playObs.boardTiles[row * BOARD_DIM + col] > 0) return;
      if (pendingPlacements.some((p) => p.row === row && p.col === col)) return;
      if (isBlank && letter === 0) {
        setBlankPromptTarget({ row, col });
        return;
      }
      const needIdx = isBlank ? 0 : letter;
      if ((humanRemainingCounts[needIdx] ?? 0) <= 0) return;

      setPendingPlacements((prev) => [...prev, { row, col, letter, isBlank }]);
      setSelectedRackTile(null);
      setPlayError(null);
    },
    [playObs, pendingPlacements, humanRemainingCounts]
  );

  // Advance typing cursor along cursor.dir skipping occupied/pending squares
  const advanceCursor = useCallback(
    (fromRow: number, fromCol: number, dir: 0 | 1, extraPending?: { row: number; col: number }) => {
      if (!playObs) return;
      let r = fromRow;
      let c = fromCol;
      for (let step = 0; step < BOARD_DIM; step++) {
        r += dir === 1 ? 1 : 0;
        c += dir === 0 ? 1 : 0;
        if (r >= BOARD_DIM || c >= BOARD_DIM) {
          setCursor(null);
          return;
        }
        const occ = playObs.boardTiles[r * BOARD_DIM + c] > 0;
        const pend =
          pendingPlacements.some((p) => p.row === r && p.col === c) ||
          (extraPending && extraPending.row === r && extraPending.col === c);
        if (!occ && !pend) {
          setCursor({ row: r, col: c, dir });
          return;
        }
      }
      setCursor(null);
    },
    [playObs, pendingPlacements]
  );

  // Handle board square click in Play mode
  const handleBoardSquareClick = useCallback(
    (row: number, col: number) => {
      if (!playObs || playBusy || playObs.gameOver || playObs.playerOnTurn !== humanSeat) return;

      // Clicking a pending tile recalls it
      const existingIdx = pendingPlacements.findIndex((p) => p.row === row && p.col === col);
      if (existingIdx >= 0) {
        setPendingPlacements((prev) => prev.filter((_, i) => i !== existingIdx));
        setCursor({ row, col, dir: cursor?.dir ?? 0 });
        return;
      }

      if (playObs.boardTiles[row * BOARD_DIM + col] > 0) return;

      // If a rack tile is selected, place it right here
      if (selectedRackTile) {
        if (selectedRackTile.isBlank) {
          setBlankPromptTarget({ row, col });
        } else {
          placePendingTile(row, col, selectedRackTile.letter, false);
        }
        return;
      }

      // Otherwise set/toggle typing cursor direction
      if (cursor && cursor.row === row && cursor.col === col) {
        setCursor({ row, col, dir: cursor.dir === 0 ? 1 : 0 });
      } else {
        setCursor({ row, col, dir: cursor?.dir ?? 0 });
      }
    },
    [playObs, playBusy, humanSeat, pendingPlacements, selectedRackTile, cursor, placePendingTile]
  );

  // Execute human action followed by Zeroberry's Strong response
  const finishHumanTurnAndReply = useCallback(
    async (
      humanAction: () => Promise<{
        obsBefore: GameObservation;
        obsAfter: GameObservation;
        evalBefore: PositionEval | null;
        playedEval: CandidateMoveEval | null;
        moveStr: string;
        score: number;
      }>
    ) => {
      const client = clientRef.current;
      if (!client) return;
      setPlayBusy(true);
      setPlayError(null);
      try {
        const hRes = await humanAction();
        setPendingPlacements([]);
        setCursor(null);
        setSelectedRackTile(null);
        setHoveredCandidate(null);
        setPlayObs(hRes.obsAfter);
        setPlayLastSquares(squaresFromDiff(hRes.obsBefore.boardTiles, hRes.obsAfter.boardTiles));

        let ann: PlayMoveRecord["annotation"];
        if (hRes.evalBefore && hRes.playedEval) {
          ann = classifyMove({
            bestMove: hRes.evalBefore.bestMove,
            playedMove: hRes.playedEval,
            greedyMove: hRes.evalBefore.greedyMove,
            candidates: hRes.evalBefore.candidates,
            exactSolve: hRes.evalBefore.exactSolve,
          }).annotation;
        }

        const humanRec: PlayMoveRecord = {
          ply: playHistory.length + 1,
          playerIndex: humanSeat,
          playerName: "You",
          rackBefore: countsToRackString(hRes.obsBefore.myRack),
          moveStr: hRes.moveStr,
          score: hRes.score,
          score0After: hRes.obsAfter.score0,
          score1After: hRes.obsAfter.score1,
          evalBefore: hRes.evalBefore,
          playedEval: hRes.playedEval,
          annotation: ann,
        };
        setPlayHistory((prev) => [...prev, humanRec]);

        if (hRes.obsAfter.gameOver) {
          setPlayEval(null);
          return;
        }

        // Now Zeroberry responds (Single-Pass, Fast Search, or Deep Search)
        const tier = playSearchTierRef.current;
        setSearchProgress(null);
        const aiRes = await client.playAiMove({
          searchTier: tier,
          onProgress: (p) => setSearchProgress(p),
        });
        setSearchProgress(null);
        setPlayObs(aiRes.obsAfter);
        setPlayLastSquares(squaresFromDiff(aiRes.obsBefore.boardTiles, aiRes.obsAfter.boardTiles));
        const aiRec: PlayMoveRecord = {
          ply: playHistory.length + 2,
          playerIndex: (1 - humanSeat) as 0 | 1,
          playerName: "Zeroberry",
          rackBefore: countsToRackString(aiRes.obsBefore.myRack),
          moveStr: aiRes.moveStr,
          score: aiRes.score,
          score0After: aiRes.obsAfter.score0,
          score1After: aiRes.obsAfter.score1,
          evalBefore: aiRes.evalBefore,
          playedEval: aiRes.playedEval,
        };
        setPlayHistory((prev) => [...prev, aiRec]);

        if (!aiRes.obsAfter.gameOver) {
          const nextEv = await client.evalPosition();
          setPlayEval(nextEv.eval);
        } else {
          setPlayEval(null);
        }
      } catch (err) {
        setPlayError(err instanceof Error ? err.message : String(err));
      } finally {
        setSearchProgress(null);
        setPlayBusy(false);
      }
    },
    [humanSeat, playHistory.length]
  );

  const handleSubmitHumanPlay = useCallback(() => {
    const client = clientRef.current;
    if (!client || pendingPlacements.length === 0) return;
    void finishHumanTurnAndReply(() =>
      client.playHumanPlacement(pendingPlacements, showBrainInPlay)
    );
  }, [pendingPlacements, showBrainInPlay, finishHumanTurnAndReply]);

  const handleHumanExchange = useCallback(
    (counts: number[]) => {
      const client = clientRef.current;
      if (!client) return;
      void finishHumanTurnAndReply(() => client.playHumanExchange(counts, showBrainInPlay));
    },
    [showBrainInPlay, finishHumanTurnAndReply]
  );

  const handleHumanPass = useCallback(() => {
    const client = clientRef.current;
    if (!client) return;
    void finishHumanTurnAndReply(() => client.playPass(showBrainInPlay));
  }, [showBrainInPlay, finishHumanTurnAndReply]);

  const handleUndoPlay = useCallback(async () => {
    const client = clientRef.current;
    if (!client || playHistory.length === 0) return;
    setPlayBusy(true);
    setPlayError(null);
    setPendingPlacements([]);
    setCursor(null);
    try {
      // Rewind to before the human's last move (usually 2 plies back, or 1 if game ended on human turn)
      let targetPly = playHistory.length - 1;
      while (targetPly > 0 && playHistory[targetPly].playerIndex !== humanSeat) {
        targetPly--;
      }
      const res = await client.seekPlayPly(targetPly);
      setPlayObs(res.obs);
      setPlayHistory((prev) => prev.slice(0, targetPly));
      setPlayLastSquares(new Set());
      if (!res.obs.gameOver) {
        const ev = await client.evalPosition();
        setPlayEval(ev.eval);
      } else {
        setPlayEval(null);
      }
    } catch (err) {
      setPlayError(err instanceof Error ? err.message : String(err));
    } finally {
      setPlayBusy(false);
    }
  }, [playHistory, humanSeat]);

  // Keyboard shortcuts for Play typing & Analyzer navigation
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

      if (showAbout && e.key === "Escape") {
        dismissAbout();
        return;
      }

      if (mode === "analyze") {
        const maxPly = (analysisReport?.turns ?? streamingTurns).length;
        if (e.key === "ArrowLeft") {
          e.preventDefault();
          setSelectedPly((p) => Math.max(0, p - 1));
        } else if (e.key === "ArrowRight") {
          e.preventDefault();
          setSelectedPly((p) => Math.min(maxPly, p + 1));
        } else if (e.key === "Home") {
          e.preventDefault();
          setSelectedPly(0);
        } else if (e.key === "End") {
          e.preventDefault();
          setSelectedPly(maxPly);
        }
        return;
      }

      // Play mode keyboard entry
      if (!playObs || playBusy || playObs.gameOver || playObs.playerOnTurn !== humanSeat) return;

      if (e.key === "Escape") {
        setPendingPlacements([]);
        setCursor(null);
        setBlankPromptTarget(null);
        return;
      }
      if (e.key === "Backspace") {
        if (pendingPlacements.length > 0) {
          e.preventDefault();
          const last = pendingPlacements[pendingPlacements.length - 1];
          setPendingPlacements((prev) => prev.slice(0, -1));
          setCursor({ row: last.row, col: last.col, dir: cursor?.dir ?? 0 });
        }
        return;
      }
      if (e.key === "Enter" && pendingPlacements.length > 0) {
        e.preventDefault();
        handleSubmitHumanPlay();
        return;
      }
      if (!cursor) return;
      if (e.key === " ") {
        e.preventDefault();
        setCursor({ ...cursor, dir: cursor.dir === 0 ? 1 : 0 });
        return;
      }
      const ch = e.key.toUpperCase();
      if (ch.length === 1 && ch >= "A" && ch <= "Z") {
        e.preventDefault();
        const letterIdx = ch.charCodeAt(0) - 64;
        const useBlank = e.shiftKey || (humanRemainingCounts[letterIdx] ?? 0) <= 0;
        if (!useBlank && (humanRemainingCounts[letterIdx] ?? 0) > 0) {
          placePendingTile(cursor.row, cursor.col, letterIdx, false);
          advanceCursor(cursor.row, cursor.col, cursor.dir, { row: cursor.row, col: cursor.col });
        } else if ((humanRemainingCounts[0] ?? 0) > 0) {
          placePendingTile(cursor.row, cursor.col, letterIdx, true);
          advanceCursor(cursor.row, cursor.col, cursor.dir, { row: cursor.row, col: cursor.col });
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    showAbout,
    dismissAbout,
    mode,
    analysisReport,
    streamingTurns,
    playObs,
    playBusy,
    humanSeat,
    pendingPlacements,
    cursor,
    humanRemainingCounts,
    placePendingTile,
    advanceCursor,
    handleSubmitHumanPlay,
  ]);

  // Derived Analyzer state for the active ply
  const activeTurns = analysisReport?.turns ?? streamingTurns;
  const activeTurn: AnalyzedTurn | null =
    selectedPly >= 1 && selectedPly <= activeTurns.length ? activeTurns[selectedPly - 1] : null;

  // On-demand counterfactual Leave vs. Board attribution for the currently viewed position
  const activeAttrKey = useMemo(() => {
    if (mode === "analyze") {
      if (!activeTurn || analyzing) return null;
      const gKey = selectedCuratedId ?? customGcgEncoded?.slice(0, 24) ?? "custom";
      return `an:${gKey}:${activeTurn.eventIndex}`;
    }
    if (!showBrainInPlay || !playObs || !playEval || playBusy) return null;
    return `pl:${playGameSeq}:${playObs.turnNumber}:${playObs.score0}:${playObs.score1}:${playEval.candidates[0]?.moveIdx ?? -1}`;
  }, [mode, activeTurn, analyzing, selectedCuratedId, customGcgEncoded, showBrainInPlay, playGameSeq, playObs, playEval, playBusy]);

  const effectiveAnalyzerEval: PositionEval | null = useMemo(() => {
    if (mode === "analyze" && activeAttrKey && searchedEvalCache[activeAttrKey]) {
      return searchedEvalCache[activeAttrKey];
    }
    return activeTurn?.evalBefore ?? null;
  }, [mode, activeAttrKey, searchedEvalCache, activeTurn]);

  const effectivePlayEval: PositionEval | null = useMemo(() => {
    if (mode === "play" && activeAttrKey && searchedEvalCache[activeAttrKey]) {
      return searchedEvalCache[activeAttrKey];
    }
    return playEval;
  }, [mode, activeAttrKey, searchedEvalCache, playEval]);

  // Cancel in-flight single-turn search when user navigates away to another ply or mode
  // (Full-Game Search continues in background while browsing plies, cancelling only on mode change)
  useEffect(() => {
    if (!searchBusy || fullGameSearchBusy) return;
    activeSearchIdRef.current++;
    const client = clientRef.current;
    if (client) void client.cancelSearch();
    setSearchBusy(false);
    setSearchProgress(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeAttrKey]);

  useEffect(() => {
    if (mode === "analyze" || !fullGameSearchBusy) return;
    fullGameSearchIdRef.current++;
    activeSearchIdRef.current++;
    const client = clientRef.current;
    if (client) void client.cancelSearch();
    setFullGameSearchBusy(false);
    setFullGameProgress(null);
    setSearchBusy(false);
    setSearchProgress(null);
  }, [mode, fullGameSearchBusy]);

  const applySearchedEvalToReport = useCallback((eventIndex: number, searchedEval: PositionEval) => {
    setAnalysisReport((prev) => {
      if (!prev) return prev;
      let changed = false;
      const nextTurns = prev.turns.map((turn) => {
        if (turn.eventIndex !== eventIndex) return turn;
        changed = true;
        const bestMove = searchedEval.bestMove;
        const playedMove = searchedEval.playedMove;
        const greedyMove =
          searchedEval.candidates.length > 0
            ? searchedEval.candidates.reduce((best, c) => (c.score > best.score ? c : best), searchedEval.candidates[0])
            : null;
        const cls = classifyMove({
          bestMove,
          playedMove,
          greedyMove,
          candidates: searchedEval.candidates,
          exactSolve: searchedEval.exactSolve,
          isPhony: turn.annotation === "phony",
          isUnrated: turn.annotation === "unrated",
          useSearchWp: Boolean(searchedEval.searchSummary),
        });
        const moverWp = bestMove?.wp ?? turn.evalBefore.bestMove?.wp ?? 0.5;
        const playedWp = playedMove?.wp ?? moverWp;
        const playedSp = playedMove?.spread ?? bestMove?.spread ?? turn.evalBefore.bestMove?.spread ?? 0;
        const p0WpBefore = turn.playerIndex === 0 ? moverWp : 1.0 - moverWp;
        const p0WpAfter = turn.playerIndex === 0 ? playedWp : 1.0 - playedWp;
        const p0SpreadAfter = turn.playerIndex === 0 ? playedSp : -playedSp;
        return {
          ...turn,
          evalBefore: searchedEval,
          annotation: cls.annotation,
          wpLoss: cls.wpLoss,
          spreadLoss: cls.spreadLoss,
          p0WpBefore,
          p0WpAfter,
          p0SpreadAfter,
        };
      });
      if (!changed) return prev;
      const p0Stats = computePlayerStats(
        nextTurns,
        0,
        prev.meta.player0Name,
        prev.playerStats[0]?.finalScore ?? 0
      );
      const p1Stats = computePlayerStats(
        nextTurns,
        1,
        prev.meta.player1Name,
        prev.playerStats[1]?.finalScore ?? 0
      );
      return { ...prev, turns: nextTurns, playerStats: [p0Stats, p1Stats] };
    });
  }, []);

  const handleRunSearch = useCallback(
    async (tier: "fast" | "full") => {
      const client = clientRef.current;
      if (!client || !activeAttrKey || searchBusy || fullGameSearchBusy) return;
      const mySearchId = ++activeSearchIdRef.current;
      const keyAtStart = activeAttrKey;
      const eventIdx = mode === "analyze" ? activeTurn?.eventIndex ?? null : null;
      const playedIdx = mode === "analyze" ? activeTurn?.evalBefore.playedMove?.moveIdx ?? null : null;

      setSearchBusy(true);
      setSearchProgress({
        stage: tier === "full" ? "Starting Full Zeroberry v1.2 search…" : "Starting quick search…",
        done: 0,
        total: 1,
        elapsedMs: 0,
      });
      try {
        const res = await client.searchPosition({
          tier,
          eventIndex: eventIdx,
          forceIncludeMoveIdx: playedIdx,
          onProgress: (p) => {
            if (activeSearchIdRef.current === mySearchId) {
              setSearchProgress(p);
            }
          },
        });
        if (activeSearchIdRef.current !== mySearchId) return;
        setSearchedEvalCache((prev) => ({ ...prev, [keyAtStart]: res.eval }));
        if (res.belief) {
          setBeliefCache((prev) => ({ ...prev, [keyAtStart]: res.belief }));
        }
        if (mode === "analyze" && eventIdx != null) {
          applySearchedEvalToReport(eventIdx, res.eval);
        }
      } catch (err) {
        if (activeSearchIdRef.current !== mySearchId) return;
        const msg = err instanceof Error ? err.message : String(err);
        if (msg !== "Search cancelled") {
          if (mode === "analyze") setAnalysisError(msg);
          else setPlayError(msg);
        }
      } finally {
        if (activeSearchIdRef.current === mySearchId) {
          setSearchBusy(false);
          setSearchProgress(null);
        }
      }
    },
    [activeAttrKey, searchBusy, fullGameSearchBusy, mode, activeTurn, applySearchedEvalToReport]
  );

  const handleRunFullGameSearch = useCallback(async () => {
    const client = clientRef.current;
    if (!client || !analysisReport || analyzing || searchBusy || fullGameSearchBusy) return;
    const gKey = selectedCuratedId ?? (customGcgEncoded ? `c:${customGcgEncoded.slice(0, 16)}` : "custom");
    const pendingTurns = analysisReport.turns.filter((t) => {
      if (t.annotation === "phony" || t.annotation === "unrated") return false;
      if (t.evalBefore.numLegalMoves <= 1) return false;
      const k = `an:${gKey}:${t.eventIndex}`;
      const existing = searchedEvalCache[k] ?? t.evalBefore;
      return existing.searchSummary?.tier !== "full";
    });
    if (pendingTurns.length === 0) return;

    const myFullId = ++fullGameSearchIdRef.current;
    const mySearchId = ++activeSearchIdRef.current;
    const startedAtMs = Date.now();
    setFullGameSearchBusy(true);
    setSearchBusy(true);
    setAnalysisError(null);
    setFullGameProgress({
      donePlies: 0,
      totalPlies: pendingTurns.length,
      currentPly: pendingTurns[0].ply,
      startedAtMs,
      turnStage: "Starting Full Zeroberry v1.1…",
    });

    try {
      for (let i = 0; i < pendingTurns.length; i++) {
        if (fullGameSearchIdRef.current !== myFullId) break;
        const turn = pendingTurns[i];
        const attrKey = `an:${gKey}:${turn.eventIndex}`;
        setFullGameProgress({
          donePlies: i,
          totalPlies: pendingTurns.length,
          currentPly: turn.ply,
          startedAtMs,
          turnStage: `Ply ${turn.ply} (${turn.playerName})…`,
        });
        const res = await client.searchPosition({
          tier: "full",
          eventIndex: turn.eventIndex,
          forceIncludeMoveIdx: turn.evalBefore.playedMove?.moveIdx ?? null,
          skipEarlyGapExit: false,
          onProgress: (p) => {
            if (fullGameSearchIdRef.current !== myFullId) return;
            setSearchProgress(p);
            setFullGameProgress((prev) =>
              prev
                ? {
                    ...prev,
                    currentPly: turn.ply,
                    turnStage: p.stage,
                    turnDetail: p.detail,
                  }
                : prev
            );
          },
        });
        if (fullGameSearchIdRef.current !== myFullId) break;
        setSearchedEvalCache((prev) => ({ ...prev, [attrKey]: res.eval }));
        if (res.belief) {
          setBeliefCache((prev) => ({ ...prev, [attrKey]: res.belief }));
        }
        applySearchedEvalToReport(turn.eventIndex, res.eval);
        setFullGameProgress({
          donePlies: i + 1,
          totalPlies: pendingTurns.length,
          currentPly: turn.ply,
          startedAtMs,
          turnStage: `Completed Ply ${turn.ply}`,
        });
      }
    } catch (err) {
      if (fullGameSearchIdRef.current === myFullId) {
        const msg = err instanceof Error ? err.message : String(err);
        if (msg !== "Search cancelled") {
          setAnalysisError(msg);
        }
      }
    } finally {
      if (fullGameSearchIdRef.current === myFullId) {
        setFullGameSearchBusy(false);
        setFullGameProgress(null);
      }
      if (activeSearchIdRef.current === mySearchId) {
        setSearchBusy(false);
        setSearchProgress(null);
      }
    }
  }, [
    analysisReport,
    analyzing,
    searchBusy,
    fullGameSearchBusy,
    selectedCuratedId,
    customGcgEncoded,
    searchedEvalCache,
    applySearchedEvalToReport,
  ]);

  const handleCancelFullGameSearch = useCallback(() => {
    fullGameSearchIdRef.current++;
    activeSearchIdRef.current++;
    const client = clientRef.current;
    if (client) void client.cancelSearch();
    setFullGameSearchBusy(false);
    setFullGameProgress(null);
    setSearchBusy(false);
    setSearchProgress(null);
  }, []);

  const handleCancelSearch = useCallback(() => {
    fullGameSearchIdRef.current++;
    activeSearchIdRef.current++;
    const client = clientRef.current;
    if (client) void client.cancelSearch();
    setFullGameSearchBusy(false);
    setFullGameProgress(null);
    setSearchBusy(false);
    setSearchProgress(null);
  }, []);

  const handleResetSearch = useCallback(() => {
    if (!activeAttrKey) return;
    setSearchedEvalCache((prev) => {
      if (!Object.prototype.hasOwnProperty.call(prev, activeAttrKey)) return prev;
      const next = { ...prev };
      delete next[activeAttrKey];
      return next;
    });
    if (mode === "analyze" && activeTurn) {
      const orig = instantTurnsRef.current[activeTurn.eventIndex];
      if (orig) {
        setAnalysisReport((prev) => {
          if (!prev) return prev;
          const nextTurns = prev.turns.map((t) => (t.eventIndex === orig.eventIndex ? orig : t));
          const p0Stats = computePlayerStats(
            nextTurns,
            0,
            prev.meta.player0Name,
            prev.playerStats[0]?.finalScore ?? 0
          );
          const p1Stats = computePlayerStats(
            nextTurns,
            1,
            prev.meta.player1Name,
            prev.playerStats[1]?.finalScore ?? 0
          );
          return { ...prev, turns: nextTurns, playerStats: [p0Stats, p1Stats] };
        });
      }
    }
  }, [activeAttrKey, mode, activeTurn]);

  useEffect(() => {
    if (!ready || !activeAttrKey) return;
    const candidates =
      mode === "analyze"
        ? effectiveAnalyzerEval?.candidates ?? []
        : effectivePlayEval?.candidates ?? [];
    if (candidates.length === 0) return;
    const existing = attributionCache[activeAttrKey];
    if (existing && candidates.every((c) => Object.prototype.hasOwnProperty.call(existing, c.moveIdx))) {
      return;
    }
    const client = clientRef.current;
    if (!client) return;

    let cancelled = false;
    setAttributionLoading(true);
    const eventIdx = mode === "analyze" ? activeTurn?.eventIndex ?? null : null;

    client
      .computeAttribution(candidates, eventIdx)
      .then(({ attributions }) => {
        if (cancelled) return;
        const map: Record<number, CandidateAttribution> = { ...(existing ?? {}) };
        for (const a of attributions) map[a.moveIdx] = a;
        setAttributionCache((prev) => ({ ...prev, [activeAttrKey]: map }));
      })
      .catch(() => {
        // non-fatal: keep table usable
      })
      .finally(() => {
        if (!cancelled) setAttributionLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [ready, activeAttrKey, attributionCache, mode, activeTurn, effectiveAnalyzerEval, effectivePlayEval]);

  const activeAttributions = activeAttrKey ? attributionCache[activeAttrKey] ?? null : null;

  // On-demand Zeroberry-Belief v2 opponent rack posterior for the currently viewed position
  useEffect(() => {
    if (!ready || !activeAttrKey || !manifest?.capabilities.rack_belief) return;
    if (Object.prototype.hasOwnProperty.call(beliefCache, activeAttrKey)) return;
    const client = clientRef.current;
    if (!client) return;

    let cancelled = false;
    setBeliefLoading(true);
    const eventIdx = mode === "analyze" ? activeTurn?.eventIndex ?? null : null;

    client
      .computeBelief(eventIdx)
      .then(({ belief }) => {
        if (cancelled) return;
        setBeliefCache((prev) => ({ ...prev, [activeAttrKey]: belief }));
      })
      .catch(() => {
        if (cancelled) return;
        setBeliefCache((prev) => ({ ...prev, [activeAttrKey]: null }));
      })
      .finally(() => {
        if (!cancelled) setBeliefLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [ready, activeAttrKey, manifest, beliefCache, mode, activeTurn]);

  const activeBelief = activeAttrKey ? beliefCache[activeAttrKey] ?? null : null;

  const analyzerBoardObs: GameObservation | null = useMemo(() => {
    if (selectedPly === 0 && activeTurns.length > 0) {
      return activeTurns[0].obsBefore;
    }
    if (activeTurn) {
      return viewAfterMove ? activeTurn.obsAfter : activeTurn.obsBefore;
    }
    return analysisReport?.finalObs ?? null;
  }, [selectedPly, activeTurns, activeTurn, viewAfterMove, analysisReport]);

  // Exact real opponent rack counts for comparison in BrainPanel:
  // - In Analyzer mode: exact unseen pool at bag==0, otherwise opponent's next recorded turn rack
  // - In Play mode: hidden (null) while playing so we never spoil Zeroberry's rack; revealed at bag==0 or game over
  const analyzerRealOppRack = useMemo<number[] | null>(() => {
    const obs = activeTurn?.obsBefore ?? analyzerBoardObs;
    if (!obs) return null;
    if (obs.bagSize === 0) return obs.unseenCounts;
    const oppIdx = (1 - obs.playerOnTurn) as 0 | 1;
    const startIdx = activeTurn ? selectedPly : 0;
    const nextOppTurn = activeTurns.slice(startIdx).find((t) => t.playerIndex === oppIdx);
    if (nextOppTurn) return nextOppTurn.obsBefore.myRack;
    return oppIdx === 0 ? obs.rack0 : obs.rack1;
  }, [activeTurn, analyzerBoardObs, activeTurns, selectedPly]);

  const playRealOppRack = useMemo<number[] | null>(() => {
    if (!playObs) return null;
    if (!playObs.gameOver && playObs.bagSize > 0) return null;
    const oppIdx = (1 - playObs.playerOnTurn) as 0 | 1;
    return oppIdx === 0 ? playObs.rack0 : playObs.rack1;
  }, [playObs]);

  const analyzerLastMoveSquares = useMemo(() => {
    if (!activeTurn || !viewAfterMove) return new Set<number>();
    return squaresFromDiff(activeTurn.obsBefore.boardTiles, activeTurn.obsAfter.boardTiles);
  }, [activeTurn, viewAfterMove]);

  // Eval bar values for Play & Analyzer modes
  const playEvalBar = useMemo(() => {
    if (!playObs) return { p0Wp: 0.5, p0Sp: 0, isExact: false };
    if (playObs.gameOver) {
      const diff = playObs.score0 - playObs.score1;
      return { p0Wp: diff > 0 ? 1 : diff < 0 ? 0 : 0.5, p0Sp: diff, isExact: true };
    }
    const best = effectivePlayEval?.bestMove;
    if (!best) return { p0Wp: 0.5, p0Sp: playObs.score0 - playObs.score1, isExact: false };
    const p0Wp = playObs.playerOnTurn === 0 ? best.wp : 1 - best.wp;
    const p0Sp = playObs.playerOnTurn === 0 ? best.spread : -best.spread;
    return { p0Wp, p0Sp, isExact: Boolean(effectivePlayEval?.exactSolve) };
  }, [playObs, effectivePlayEval]);

  const analyzerEvalBar = useMemo(() => {
    if (!activeTurn) {
      if (selectedPly === 0 && activeTurns.length > 0) {
        return { p0Wp: activeTurns[0].p0WpBefore, p0Sp: 0, isExact: false };
      }
      return { p0Wp: 0.5, p0Sp: 0, isExact: false };
    }
    const ev = effectiveAnalyzerEval ?? activeTurn.evalBefore;
    if (viewAfterMove) {
      const played = ev.playedMove;
      const p0Wp = played
        ? activeTurn.playerIndex === 0
          ? played.wp
          : 1 - played.wp
        : activeTurn.p0WpAfter;
      const p0Sp = played
        ? activeTurn.playerIndex === 0
          ? played.spread
          : -played.spread
        : activeTurn.p0SpreadAfter;
      return {
        p0Wp,
        p0Sp,
        isExact: Boolean(ev.exactSolve),
      };
    }
    const best = ev.bestMove;
    const p0Wp = best
      ? activeTurn.playerIndex === 0
        ? best.wp
        : 1 - best.wp
      : activeTurn.p0WpBefore;
    const p0Sp = best
      ? activeTurn.playerIndex === 0
        ? best.spread
        : -best.spread
      : activeTurn.p0SpreadAfter;
    return { p0Wp, p0Sp, isExact: Boolean(ev.exactSolve) };
  }, [activeTurn, effectiveAnalyzerEval, selectedPly, activeTurns, viewAfterMove]);

  // ---------------- LOADING / ERROR SCREEN ----------------
  if (!ready) {
    return (
      <div className="min-h-screen flex items-center justify-center p-6 bg-white dark:bg-[#090d16]">
        <div className="w-full max-w-md bg-[#f8f8f7] dark:bg-slate-900/90 border border-[#dededb] dark:border-slate-800 rounded-2xl p-6 shadow-xl dark:shadow-2xl space-y-5">
          <div className="flex items-center gap-3">
            <ZeroberryLogo theme={theme} className="w-12 h-12 shrink-0" />
            <div>
              <h1 className="text-xl font-extrabold tracking-tight text-[#282828] dark:text-white">
                Zeroberry
              </h1>
              <p className="text-xs text-[#676767] dark:text-slate-400">
                100% Client-Side Zero-Prior Crossword AI · WASM + ONNX
              </p>
            </div>
          </div>

          {initError ? (
            <div className="rounded-xl bg-[#ef402c]/10 dark:bg-rose-500/15 border border-[#ef402c]/35 dark:border-rose-500/40 p-3 text-xs text-[#bf2a1a] dark:text-rose-200">
              <strong className="block mb-1">Initialization failed</strong>
              {initError}
            </div>
          ) : (
            <div className="space-y-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-[#504945] dark:text-slate-300">{initProgress.detail}</span>
                <span className="font-mono text-[#0155bf] dark:text-indigo-300">
                  {Math.round((initProgress.progress ?? 0) * 100)}%
                </span>
              </div>
              <div className="w-full h-2 bg-[#ebeae7] dark:bg-slate-800 rounded-full overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-[#0155bf] to-[#0e9972] dark:from-indigo-500 dark:via-violet-500 dark:to-emerald-400 transition-all duration-300"
                  style={{ width: `${Math.max(5, Math.round((initProgress.progress ?? 0) * 100))}%` }}
                />
              </div>
              <p className="text-[11px] text-[#676767] dark:text-slate-500">
                Loading NWL23 lexicon (4.7 MB), Zeroberry-Q (3.7 MB), and Zeroberry-AS v1.1
                (14.1 MB) directly in your browser — zero server GPU required.
              </p>
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen flex flex-col bg-white dark:bg-[#090d16] text-[#282828] dark:text-slate-100">
      {/* Top Navigation Header */}
      <header className="sticky top-0 z-30 border-b border-[#dededb] dark:border-slate-800/90 bg-white/95 dark:bg-slate-950/90 backdrop-blur-md">
        <div className="max-w-[1440px] mx-auto px-4 h-14 flex items-center justify-between gap-3">
          {/* Brand */}
          <div className="flex items-center gap-2.5">
            <ZeroberryLogo theme={theme} className="w-9 h-9 shrink-0" />
            <div>
              <div className="flex items-center gap-2">
                <span className="font-extrabold tracking-tight text-[#282828] dark:text-white text-base leading-none">
                  Zeroberry
                </span>
                <span className="hidden sm:inline-block text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#0155bf]/10 dark:bg-indigo-500/15 text-[#0155bf] dark:text-indigo-300 border border-[#0155bf]/25 dark:border-indigo-500/30">
                  {manifest?.version ?? "v1.1"} · {manifest?.lexicon ?? "NWL23"}
                </span>
              </div>
              <p className="hidden md:block text-[11px] text-[#676767] dark:text-slate-400 leading-tight">
                Zero-prior crossword board game AI · 100% in-browser
              </p>
            </div>
          </div>

          {/* Mode Switcher */}
          <nav className="flex items-center gap-1 bg-[#f3f3f2] dark:bg-slate-900 p-1 rounded-xl border border-[#dededb] dark:border-slate-800">
            <button
              type="button"
              onClick={() => {
                setMode("analyze");
                setHoveredCandidate(null);
              }}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
                mode === "analyze"
                  ? "bg-[#0155bf] dark:bg-indigo-600 text-white shadow-sm"
                  : "text-[#504945] dark:text-slate-400 hover:text-[#282828] dark:hover:text-slate-200"
              }`}
            >
              <Microscope className="w-3.5 h-3.5" />
              Analyze Game
            </button>
            <button
              type="button"
              onClick={() => {
                setMode("play");
                setHoveredCandidate(null);
              }}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
                mode === "play"
                  ? "bg-[#0155bf] dark:bg-indigo-600 text-white shadow-sm"
                  : "text-[#504945] dark:text-slate-400 hover:text-[#282828] dark:hover:text-slate-200"
              }`}
            >
              <Gamepad2 className="w-3.5 h-3.5" />
              Play vs. Zeroberry
            </button>
          </nav>

          {/* Right Status Badges & Theme Toggle */}
          <div className="flex items-center gap-2">
            <span
              className={`hidden sm:inline-flex items-center gap-1 text-[11px] font-mono px-2 py-1 rounded-lg border ${
                isGpuBackend(backend)
                  ? "bg-[#0e9972]/10 dark:bg-emerald-500/10 text-[#0b7a5a] dark:text-emerald-300 border-[#0e9972]/30 dark:border-emerald-500/30"
                  : "bg-[#0155bf]/10 dark:bg-sky-500/10 text-[#0155bf] dark:text-sky-300 border-[#0155bf]/25 dark:border-sky-500/30"
              }`}
            >
              <Cpu className="w-3 h-3" />
              {formatBackendLabel(backend)}
            </span>
            <button
              type="button"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              className="p-2 rounded-lg bg-[#f3f3f2] dark:bg-slate-900 hover:bg-[#e8e8e5] dark:hover:bg-slate-800 border border-[#dededb] dark:border-slate-800 text-[#504945] dark:text-slate-300 cursor-pointer transition-colors"
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            >
              {theme === "dark" ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
            <button
              type="button"
              onClick={() => (showAbout ? dismissAbout() : setShowAbout(true))}
              className="p-2 rounded-lg bg-[#f3f3f2] dark:bg-slate-900 hover:bg-[#e8e8e5] dark:hover:bg-slate-800 border border-[#dededb] dark:border-slate-800 text-[#504945] dark:text-slate-300 cursor-pointer transition-colors"
              title="About Zeroberry"
              aria-label="About Zeroberry"
            >
              <Info className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      {/* About Modal (auto-shown on first visit; reopenable anytime via Info button) */}
      {showAbout && (
        <div
          className="fixed inset-0 z-50 bg-black/50 dark:bg-black/70 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={dismissAbout}
          role="dialog"
          aria-modal="true"
          aria-labelledby="about-zeroberry-title"
        >
          <div
            className="bg-white dark:bg-slate-900 border border-[#dededb] dark:border-slate-700 rounded-2xl max-w-lg w-full p-5 space-y-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-2">
              <h2
                id="about-zeroberry-title"
                className="text-base font-bold text-[#282828] dark:text-white flex items-center gap-2"
              >
                <Sparkles className="w-4 h-4 text-[#0155bf] dark:text-indigo-400 shrink-0" />
                About Zeroberry {manifest?.version ?? "v1.1"}
              </h2>
              <button
                type="button"
                onClick={dismissAbout}
                aria-label="Close About Zeroberry"
                className="p-1 rounded-lg hover:bg-[#f3f3f2] dark:hover:bg-slate-800 text-[#676767] dark:text-slate-400 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <p className="text-xs sm:text-[13px] text-[#504945] dark:text-slate-300 leading-relaxed">
              <strong className="text-[#282828] dark:text-white">Zeroberry</strong> is an
              open-source, zero-prior Scrabble engine trained purely from self-play—with no
              hand-crafted tile or leave values—that beats{" "}
              <strong className="text-[#282828] dark:text-slate-100">
                Macondo BestBot + inference
              </strong>{" "}
              at full strength.
            </p>

            {/* Prominent Instant vs Full Search callout */}
            <div className="rounded-xl bg-[#0155bf]/8 dark:bg-indigo-500/12 border border-[#0155bf]/25 dark:border-indigo-400/30 p-3.5 space-y-1.5">
              <div className="text-xs font-semibold text-[#0147a0] dark:text-indigo-300 flex items-center gap-1.5">
                <Search className="w-3.5 h-3.5 shrink-0" />
                Instant (Default) vs. Full Search
              </div>
              <p className="text-xs text-[#3c3836] dark:text-slate-200 leading-relaxed">
                Default analysis uses fast{" "}
                <strong className="text-[#282828] dark:text-white">Instant</strong> mode, which is{" "}
                <strong className="text-[#282828] dark:text-white">not</strong> full-strength
                Zeroberry. Click{" "}
                <span className="px-1.5 py-0.5 rounded-md bg-[#0e9972]/10 text-[#0b7a5a] border border-[#0e9972]/35 dark:bg-emerald-500/15 dark:text-emerald-200 dark:border-emerald-400/35 text-[11px] font-semibold inline-flex items-center gap-1 align-middle whitespace-nowrap">
                  <Zap className="w-3 h-3" />
                  Full Search
                </span>{" "}
                on any move—or{" "}
                <span className="px-1.5 py-0.5 rounded-md bg-[#0e9972]/10 text-[#0b7a5a] border border-[#0e9972]/35 dark:bg-emerald-500/15 dark:text-emerald-200 dark:border-emerald-400/35 text-[11px] font-semibold inline-flex items-center gap-1 align-middle whitespace-nowrap">
                  <Zap className="w-3 h-3" />
                  Analyze Full Game
                </span>
                —for full-strength Zeroberry (slow in-browser).
              </p>
            </div>

            {/* Local native inference note */}
            <div className="rounded-xl bg-[#f3f3f2] dark:bg-slate-950/70 border border-[#dededb] dark:border-slate-800 p-3 flex items-start gap-2.5">
              <Terminal className="w-3.5 h-3.5 text-[#504945] dark:text-slate-400 mt-0.5 shrink-0" />
              <div className="text-xs text-[#504945] dark:text-slate-300 leading-relaxed">
                {backend.startsWith("python-") ? (
                  <>
                    <strong className="text-[#0b7a5a] dark:text-emerald-300">
                      Connected to local Python server ({formatBackendLabel(backend)})
                    </strong>
                    —running native accelerated inference.
                  </>
                ) : (
                  <>
                    <strong className="text-[#282828] dark:text-slate-100">
                      Want faster Full Search?
                    </strong>{" "}
                    Run the local Python server from the GitHub repo for native Apple Silicon or
                    CUDA inference.
                  </>
                )}
              </div>
            </div>

            {/* Links + Dismiss footer */}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#e5e5e2] dark:border-slate-800">
              <div className="flex items-center gap-3 text-xs">
                <a
                  href="https://zeroberry.jezng.com/reports/"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 text-[#0155bf] dark:text-indigo-300 hover:underline font-medium"
                >
                  <BookOpen className="w-3.5 h-3.5" />
                  Technical Report
                  <ExternalLink className="w-3 h-3 opacity-70" />
                </a>
                <a
                  href="https://github.com/int3/zeroberry"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 text-[#504945] dark:text-slate-300 hover:text-[#282828] dark:hover:text-white hover:underline font-medium"
                >
                  <Github className="w-3.5 h-3.5" />
                  GitHub
                  <ExternalLink className="w-3 h-3 opacity-70" />
                </a>
              </div>
              <button
                type="button"
                onClick={dismissAbout}
                className="px-4 py-1.5 rounded-lg bg-[#0155bf] hover:bg-[#0147a0] dark:bg-indigo-500 dark:hover:bg-indigo-400 text-white text-xs font-semibold cursor-pointer transition-colors"
              >
                Got it
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Blank Letter Picker Modal */}
      {blankPromptTarget && (
        <div className="fixed inset-0 z-50 bg-black/50 dark:bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-white dark:bg-slate-900 border border-[#dededb] dark:border-slate-700 rounded-2xl p-4 max-w-sm w-full space-y-3 shadow-2xl">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-[#282828] dark:text-white">
                Choose Blank Tile Letter
              </h3>
              <button
                type="button"
                onClick={() => setBlankPromptTarget(null)}
                className="p-1 rounded hover:bg-[#f3f3f2] dark:hover:bg-slate-800 text-[#676767] dark:text-slate-400 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="grid grid-cols-7 gap-1.5">
              {LETTER_CHARS.slice(1).map((ch, idx) => (
                <button
                  key={ch}
                  type="button"
                  onClick={() => {
                    const t = blankPromptTarget;
                    setBlankPromptTarget(null);
                    placePendingTile(t.row, t.col, idx + 1, true);
                  }}
                  className="h-9 rounded-lg tile-blank text-[#0147a0] dark:text-indigo-950 font-extrabold text-sm hover:brightness-95 dark:hover:brightness-110 cursor-pointer"
                >
                  {ch}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ---------------- MAIN WORKSPACE ---------------- */}
      <main className="flex-1 max-w-[1340px] w-full mx-auto px-3 sm:px-4 py-4">
        {mode === "play" ? (
          <div className="grid grid-cols-1 lg:grid-cols-[minmax(520px,640px)_minmax(500px,1fr)] gap-3.5 items-start">
            {/* Left Column: Scorebar + EvalBar + Board + Rack */}
            <div className="space-y-3">
              {/* Play Header / Scoreboard */}
              <div className="max-w-[656px] mx-auto bg-[#f8f8f7] dark:bg-slate-900/85 border border-[#dededb] dark:border-slate-800 rounded-xl px-4 py-2.5 flex items-center justify-between gap-3 flex-wrap">
                <div className="flex items-center gap-4">
                  <div className="flex items-center gap-2">
                    <span
                      className={`w-2.5 h-2.5 rounded-full ${
                        playObs && !playObs.gameOver && playObs.playerOnTurn === humanSeat
                          ? "bg-[#0e9972] dark:bg-emerald-400 animate-pulse"
                          : "bg-[#c8c7c2] dark:bg-slate-600"
                      }`}
                    />
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-[#676767] dark:text-slate-400">
                        You {humanSeat === 0 ? "(1st)" : "(2nd)"}
                      </div>
                      <div className="text-xl font-black font-mono text-[#282828] dark:text-white leading-none">
                        {playObs ? (humanSeat === 0 ? playObs.score0 : playObs.score1) : 0}
                      </div>
                    </div>
                  </div>

                  <span className="text-[#969696] dark:text-slate-600 font-bold text-sm">vs</span>

                  <div className="flex items-center gap-2">
                    <span
                      className={`w-2.5 h-2.5 rounded-full ${
                        playObs && !playObs.gameOver && playObs.playerOnTurn !== humanSeat
                          ? "bg-[#ef402c] dark:bg-rose-400 animate-pulse"
                          : "bg-[#c8c7c2] dark:bg-slate-600"
                      }`}
                    />
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-[#676767] dark:text-slate-400">
                        Zeroberry {humanSeat === 0 ? "(2nd)" : "(1st)"}
                      </div>
                      <div className="text-xl font-black font-mono text-[#282828] dark:text-white leading-none">
                        {playObs ? (humanSeat === 0 ? playObs.score1 : playObs.score0) : 0}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-1.5 flex-wrap">
                  <div
                    className="inline-flex items-center rounded-lg border border-[#d6d5d0] dark:border-slate-700 overflow-hidden bg-white dark:bg-slate-800 text-[11px]"
                    title="Zeroberry opponent strength in Play mode"
                  >
                    <span className="px-2 py-1.5 text-[#676767] dark:text-slate-400 font-medium inline-flex items-center gap-1 border-r border-[#e5e4e0] dark:border-slate-700">
                      <Search className="w-3 h-3" />
                      AI
                    </span>
                    {(
                      [
                        { id: "off", label: "1-Pass", tip: "Instant single-pass Q → AS-a + exact bag=0" },
                        { id: "fast", label: "Search", tip: "Quick preview CRN + Belief v2 + exact bag ≤ 2 (~2-6s/move)" },
                        { id: "full", label: "Full", tip: "Full Zeroberry v1.1 (R8-Champ-Z4a): AS-a/b/c + 2× TTA + CachedVLeaf-10L + 4L160 + Belief v2 + Late PEG v2 + exact bag ≤ 2" },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        disabled={playBusy}
                        onClick={() => setPlaySearchTier(opt.id)}
                        title={opt.tip}
                        className={`px-2 py-1.5 font-semibold cursor-pointer transition-colors disabled:opacity-50 ${
                          playSearchTier === opt.id
                            ? opt.id === "full"
                              ? "bg-[#d2820c] text-white dark:bg-amber-500 dark:text-slate-950"
                              : opt.id === "fast"
                                ? "bg-[#0e9972] text-white dark:bg-emerald-500 dark:text-slate-950"
                                : "bg-[#0155bf] text-white dark:bg-indigo-600"
                            : "text-[#504945] dark:text-slate-300 hover:bg-[#f3f3f2] dark:hover:bg-slate-700"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowBrainInPlay((v) => !v)}
                    className={`px-2.5 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1 border cursor-pointer ${
                      showBrainInPlay
                        ? "bg-[#0155bf]/10 dark:bg-indigo-500/20 text-[#0155bf] dark:text-indigo-200 border-[#0155bf]/35 dark:border-indigo-400/50"
                        : "bg-white dark:bg-slate-800 text-[#504945] dark:text-slate-300 border-[#d6d5d0] dark:border-slate-700"
                    }`}
                  >
                    {showBrainInPlay ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                    Brain {showBrainInPlay ? "On" : "Hidden"}
                  </button>
                  <button
                    type="button"
                    disabled={playBusy}
                    onClick={() => void startNewPlayGame(humanSeat === 0 ? 1 : 0)}
                    className="px-2.5 py-1.5 rounded-lg bg-white dark:bg-slate-800 hover:bg-[#f3f3f2] dark:hover:bg-slate-700 border border-[#d6d5d0] dark:border-slate-700 text-xs text-[#282828] dark:text-slate-200 inline-flex items-center gap-1 cursor-pointer"
                    title="Swap who goes first and start a new game"
                  >
                    <Play className="w-3 h-3" />
                    Play {humanSeat === 0 ? "2nd" : "1st"}
                  </button>
                  <button
                    type="button"
                    disabled={playBusy}
                    onClick={() => void startNewPlayGame(humanSeat)}
                    className="px-2.5 py-1.5 rounded-lg bg-white dark:bg-slate-800 hover:bg-[#f3f3f2] dark:hover:bg-slate-700 border border-[#d6d5d0] dark:border-slate-700 text-xs text-[#282828] dark:text-slate-200 inline-flex items-center gap-1 cursor-pointer"
                  >
                    <RefreshCw className="w-3 h-3" />
                    New
                  </button>
                </div>
              </div>

              {/* Play AI Live Search Progress */}
              {playBusy && searchProgress && (
                <div className="max-w-[656px] mx-auto rounded-xl bg-[#0155bf]/6 dark:bg-indigo-500/12 border border-[#0155bf]/25 dark:border-indigo-400/30 px-3.5 py-2 space-y-1">
                  <div className="flex items-center justify-between gap-2 text-xs font-mono text-[#0155bf] dark:text-indigo-200">
                    <span className="truncate">
                      Zeroberry searching · {searchProgress.stage}
                      {searchProgress.detail ? ` (${searchProgress.detail})` : ""}
                    </span>
                    <div className="flex items-center gap-2 shrink-0">
                      <span>
                        {searchProgress.total > 1
                          ? `${searchProgress.done}/${searchProgress.total} · `
                          : ""}
                        {(searchProgress.elapsedMs / 1000).toFixed(1)}s
                      </span>
                      <button
                        type="button"
                        onClick={handleCancelSearch}
                        className="px-1.5 py-0.5 rounded bg-[#ef402c]/12 text-[#bf2a1a] border border-[#ef402c]/35 dark:bg-rose-500/20 dark:text-rose-200 dark:border-rose-400/40 text-[10px] font-sans font-semibold inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Square className="w-2.5 h-2.5 fill-current" />
                        Cancel
                      </button>
                    </div>
                  </div>
                  <div className="w-full h-1.5 bg-[#dededb] dark:bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-[#0155bf] to-[#0e9972] dark:from-indigo-400 dark:to-emerald-400 transition-all duration-150"
                      style={{
                        width: `${
                          searchProgress.total > 0
                            ? Math.max(4, Math.min(100, (searchProgress.done / searchProgress.total) * 100))
                            : 10
                        }%`,
                      }}
                    />
                  </div>
                </div>
              )}

              {/* Game Over or Error Banner */}
              {playError && (
                <div className="max-w-[656px] mx-auto rounded-xl bg-[#ef402c]/10 dark:bg-rose-500/15 border border-[#ef402c]/35 dark:border-rose-500/40 px-3.5 py-2 text-xs text-[#bf2a1a] dark:text-rose-200 flex items-center justify-between">
                  <span>{playError}</span>
                  <button
                    type="button"
                    onClick={() => setPlayError(null)}
                    className="text-[#bf2a1a] dark:text-rose-300 hover:opacity-75 cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}

              {playObs?.gameOver && (
                <div className="max-w-[656px] mx-auto rounded-xl bg-[#0e9972]/10 dark:bg-emerald-500/15 border border-[#0e9972]/35 dark:border-emerald-400/40 px-4 py-2.5 text-sm text-[#0b6b4f] dark:text-emerald-100 flex items-center justify-between">
                  <div>
                    <strong>Game Over!</strong> Final score:{" "}
                    <span className="font-mono font-bold">
                      You {humanSeat === 0 ? playObs.score0 : playObs.score1} –{" "}
                      {humanSeat === 0 ? playObs.score1 : playObs.score0} Zeroberry
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => void startNewPlayGame(humanSeat)}
                    className="px-3 py-1 rounded-lg bg-[#0e9972] dark:bg-emerald-600 hover:bg-[#0b7e5d] dark:hover:bg-emerald-500 text-white text-xs font-bold cursor-pointer"
                  >
                    Play Again
                  </button>
                </div>
              )}

              {/* EvalBar + 15x15 Board */}
              <div className="max-w-[656px] mx-auto flex items-stretch gap-2.5">
                {showBrainInPlay && (
                  <EvalBar
                    p0WinProb={humanSeat === 0 ? playEvalBar.p0Wp : 1 - playEvalBar.p0Wp}
                    p0Spread={humanSeat === 0 ? playEvalBar.p0Sp : -playEvalBar.p0Sp}
                    p0Label="You"
                    p1Label="Zeroberry"
                    isExact={playEvalBar.isExact}
                  />
                )}
                <div className="flex-1 min-w-0">
                  <Board
                    boardTiles={playObs?.boardTiles ?? new Array(225).fill(0)}
                    boardIsBlank={playObs?.boardIsBlank ?? new Array(225).fill(0)}
                    lastMoveSquares={playLastSquares}
                    pendingPlacements={pendingPlacements}
                    previewMove={showBrainInPlay ? hoveredCandidate : null}
                    interactive={!playBusy && Boolean(playObs && !playObs.gameOver && playObs.playerOnTurn === humanSeat)}
                    cursor={cursor}
                    onSquareClick={handleBoardSquareClick}
                    onTileDrop={(r, c, letter, isBlank) => placePendingTile(r, c, letter, isBlank)}
                    overlayMode={showBrainInPlay ? overlayMode : "off"}
                    spatialProbs={playEval?.spatialProbs ?? null}
                    tileToBoardAttn={playEval?.tileToBoardAttn ?? null}
                    selectedAttnTile={selectedAttnTile}
                    theme={theme}
                  />
                </div>
              </div>

              {/* Rack & Controls */}
              {playObs && (
                <RackAndControls
                  rackCounts={humanSeat === 0 ? playObs.rack0 : playObs.rack1}
                  pendingPlacements={pendingPlacements}
                  unseenCounts={playObs.unseenCounts}
                  bagSize={playObs.bagSize}
                  disabled={playBusy || playObs.playerOnTurn !== humanSeat}
                  gameOver={playObs.gameOver}
                  canUndo={playHistory.length > 0}
                  selectedRackTile={selectedRackTile}
                  onSelectRackTile={setSelectedRackTile}
                  onSubmitPlay={handleSubmitHumanPlay}
                  onRecallTiles={() => {
                    setPendingPlacements([]);
                    setCursor(null);
                  }}
                  onPass={handleHumanPass}
                  onExchange={handleHumanExchange}
                  onUndo={() => void handleUndoPlay()}
                  onClickUnseenTile={(idx) => {
                    setSelectedAttnTile(idx);
                    setShowBrainInPlay(true);
                    setOverlayMode("tile_attn");
                  }}
                  selectedAttnTile={selectedAttnTile}
                  isAttnActive={showBrainInPlay && overlayMode === "tile_attn"}
                />
              )}
            </div>

            {/* Right Column: Brain Panel + Live Move Log */}
            <div className="space-y-3">
              {showBrainInPlay ? (
                <BrainPanel
                  evalData={effectivePlayEval}
                  obs={playObs}
                  manifest={manifest}
                  loading={playBusy}
                  overlayMode={overlayMode}
                  onOverlayModeChange={setOverlayMode}
                  selectedAttnTile={selectedAttnTile}
                  onSelectAttnTile={setSelectedAttnTile}
                  hoveredMove={hoveredCandidate}
                  onHoverMove={setHoveredCandidate}
                  moverLabel="Your Turn (Hint View)"
                  attributionLoading={attributionLoading}
                  attributions={activeAttributions}
                  beliefLoading={beliefLoading}
                  beliefData={activeBelief}
                  realOppRackCounts={playRealOppRack}
                  searchBusy={searchBusy}
                  searchProgress={searchProgress}
                  onRunSearch={(tier) => void handleRunSearch(tier)}
                  onCancelSearch={handleCancelSearch}
                  onResetSearch={handleResetSearch}
                />
              ) : (
                <div className="bg-[#f8f8f7] dark:bg-slate-900/75 border border-[#dededb] dark:border-slate-800 rounded-xl p-5 text-center space-y-2.5">
                  <Brain className="w-8 h-8 text-[#969696] dark:text-slate-600 mx-auto" />
                  <h3 className="text-sm font-bold text-[#282828] dark:text-slate-200">
                    Zeroberry&apos;s Brain is Hidden
                  </h3>
                  <p className="text-xs text-[#676767] dark:text-slate-400">
                    Playing blind against{" "}
                    {playSearchTier === "off"
                      ? "single-pass Zeroberry (Q → AS-a + exact bag=0)"
                      : playSearchTier === "full"
                        ? "Full Zeroberry v1.1 (AS-a/b/c + 2× TTA + CachedVLeaf-10L + 4L160 + Belief v2 + Late PEG v2 + exact bag ≤ 2)"
                        : "Quick Search preview (AS-a + CRN + Belief v2 + exact bag ≤ 2)"}
                    . Toggle Brain On anytime to inspect heatmaps, danger meters, and candidates.
                  </p>
                  <button
                    type="button"
                    onClick={() => setShowBrainInPlay(true)}
                    className="px-3 py-1.5 rounded-lg bg-[#0155bf] dark:bg-indigo-600 hover:bg-[#01449a] dark:hover:bg-indigo-500 text-white text-xs font-semibold cursor-pointer"
                  >
                    Reveal Zeroberry&apos;s Brain
                  </button>
                </div>
              )}

              {/* Live Move History */}
              <div className="bg-[#f8f8f7] dark:bg-slate-900/80 border border-[#dededb] dark:border-slate-800 rounded-xl p-3 space-y-2">
                <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[#676767] dark:text-slate-400">
                  <span>Move History ({playHistory.length})</span>
                  {playBusy && (
                    <span className="text-[#0155bf] dark:text-indigo-300 animate-pulse">
                      Zeroberry thinking…
                    </span>
                  )}
                </div>
                <div className="max-h-56 overflow-y-auto divide-y divide-[#ebeae7] dark:divide-slate-800/60 rounded-lg border border-[#dededb] dark:border-slate-800 bg-white dark:bg-slate-950/60">
                  {playHistory.length === 0 && (
                    <div className="py-5 text-center text-xs text-[#676767] dark:text-slate-500">
                      Place a word across ★ (H8) to begin.
                    </div>
                  )}
                  {[...playHistory].reverse().map((rec) => {
                    const ann = rec.annotation ? annotationMeta(rec.annotation) : null;
                    return (
                      <div
                        key={rec.ply}
                        className="px-2.5 py-1.5 flex items-center justify-between text-xs gap-2"
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <span className="font-mono text-[10px] text-[#676767] dark:text-slate-500 w-4">
                            {rec.ply}.
                          </span>
                          <span
                            className={`text-[10px] font-bold px-1.5 py-0.5 rounded ${
                              rec.playerName === "You"
                                ? "bg-[#0e9972]/12 dark:bg-emerald-500/15 text-[#0b7a5a] dark:text-emerald-300"
                                : "bg-[#ef402c]/12 dark:bg-rose-500/15 text-[#bf2a1a] dark:text-rose-300"
                            }`}
                          >
                            {rec.playerName}
                          </span>
                          <span className="font-mono font-semibold text-[#282828] dark:text-slate-100 truncate">
                            {rec.moveStr}
                          </span>
                          {ann?.short && (
                            <span
                              className={`px-1 rounded border text-[10px] font-bold ${ann.badgeClass}`}
                            >
                              {ann.short}
                            </span>
                          )}
                        </div>
                        <div className="font-mono text-[11px] text-[#676767] dark:text-slate-400 shrink-0">
                          <span className="text-[#282828] dark:text-slate-200 mr-2">+{rec.score}</span>
                          <span>
                            {rec.score0After}–{rec.score1After}
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>
        ) : (
          /* ---------------- ANALYZE GAME MODE ---------------- */
          <div className="grid grid-cols-1 lg:grid-cols-[minmax(520px,640px)_minmax(500px,1fr)] gap-3.5 items-start">
            {/* Left Column: Turn Header + EvalBar + Board + EvalChart */}
            <div className="space-y-3">
              {/* Turn Info Banner */}
              <div className="max-w-[656px] mx-auto bg-[#f8f8f7] dark:bg-slate-900/85 border border-[#dededb] dark:border-slate-800 rounded-xl px-4 py-2.5 space-y-1.5">
                <div className="flex items-center justify-between gap-3 flex-wrap">
                  <div className="flex items-center gap-3 text-xs">
                    <span className="font-bold text-[#0b7a5a] dark:text-emerald-300">
                      {analysisReport?.meta.player0Name ?? activeTurns[0]?.playerName ?? "Player 1"}{" "}
                      <span className="font-mono text-[#282828] dark:text-white text-sm ml-1">
                        {analyzerBoardObs?.score0 ?? 0}
                      </span>
                    </span>
                    <span className="text-[#969696] dark:text-slate-600">vs</span>
                    <span className="font-bold text-[#bf2a1a] dark:text-rose-300">
                      {analysisReport?.meta.player1Name ?? activeTurns[1]?.playerName ?? "Player 2"}{" "}
                      <span className="font-mono text-[#282828] dark:text-white text-sm ml-1">
                        {analyzerBoardObs?.score1 ?? 0}
                      </span>
                    </span>
                  </div>

                  {activeTurn && (
                    <div className="flex items-center gap-2 text-xs font-mono">
                      <span className="text-[#676767] dark:text-slate-400">Rack:</span>
                      <span className="px-2 py-0.5 rounded bg-[#f7e7c8]/60 dark:bg-amber-100/10 border border-[#d6be96] dark:border-amber-200/20 text-[#282828] dark:text-amber-200 font-bold tracking-widest">
                        {activeTurn.rack}
                      </span>
                      <span className="text-[#676767] dark:text-slate-500">
                        Bag {activeTurn.obsBefore.bagSize}
                      </span>
                    </div>
                  )}
                </div>

                {activeTurn && (
                  <div className="flex items-center justify-between gap-2 text-xs pt-1 border-t border-[#e5e4e0] dark:border-slate-800/80 flex-wrap">
                    <div className="flex items-center gap-2">
                      <span className="text-[#676767] dark:text-slate-400">
                        Ply {activeTurn.ply} ({activeTurn.playerName}):
                      </span>
                      <span className="font-mono font-bold text-[#282828] dark:text-white">
                        {activeTurn.playedMoveStr} (+{activeTurn.playedScore})
                      </span>
                      {(() => {
                        const m = annotationMeta(activeTurn.annotation);
                        return (
                          <span
                            className={`px-1.5 py-0.5 rounded border text-[10px] font-bold ${m.badgeClass}`}
                          >
                            {m.short ? `${m.short} ${m.label}` : m.label}
                          </span>
                        );
                      })()}
                    </div>

                    {(effectiveAnalyzerEval?.bestMove ?? activeTurn.evalBefore.bestMove) && (
                      <div className="text-[11px] font-mono text-[#504945] dark:text-slate-300">
                        {effectiveAnalyzerEval?.searchSummary ? "Search Best:" : "Best:"}{" "}
                        <span className="text-[#0b7a5a] dark:text-emerald-300 font-bold">
                          {(effectiveAnalyzerEval?.bestMove ?? activeTurn.evalBefore.bestMove)!.moveStr}
                        </span>
                        {(() => {
                          const ev = effectiveAnalyzerEval ?? activeTurn.evalBefore;
                          const bestWp = ev.bestMove?.wp ?? 0.5;
                          const playedWp = ev.playedMove?.wp ?? bestWp;
                          const loss = Math.max(0, bestWp - playedWp);
                          return loss > 0.005 ? (
                            <span className="text-[#bf2a1a] dark:text-rose-300 ml-1.5">
                              (-{(loss * 100).toFixed(1)}% WP)
                            </span>
                          ) : null;
                        })()}
                      </div>
                    )}
                  </div>
                )}

                {activeTurn?.note && (
                  <div className="text-[11px] text-[#504945] dark:text-slate-300/90 italic bg-white dark:bg-slate-950/60 border border-[#e5e4e0] dark:border-slate-800/80 rounded-lg px-2.5 py-1.5">
                    &ldquo;{activeTurn.note}&rdquo;
                  </div>
                )}
              </div>

              {/* EvalBar + Board */}
              <div className="max-w-[656px] mx-auto flex items-stretch gap-2.5">
                <EvalBar
                  p0WinProb={analyzerEvalBar.p0Wp}
                  p0Spread={analyzerEvalBar.p0Sp}
                  p0Label={analysisReport?.meta.player0Name ?? "P1"}
                  p1Label={analysisReport?.meta.player1Name ?? "P2"}
                  isExact={analyzerEvalBar.isExact}
                />
                <div className="flex-1 min-w-0">
                  <Board
                    boardTiles={analyzerBoardObs?.boardTiles ?? new Array(225).fill(0)}
                    boardIsBlank={analyzerBoardObs?.boardIsBlank ?? new Array(225).fill(0)}
                    lastMoveSquares={analyzerLastMoveSquares}
                    previewMove={
                      hoveredCandidate ??
                      (!viewAfterMove && showGhostMove
                        ? effectiveAnalyzerEval?.bestMove ?? null
                        : null)
                    }
                    playedMoveHighlight={
                      !viewAfterMove && showGhostMove
                        ? effectiveAnalyzerEval?.playedMove ?? null
                        : null
                    }
                    interactive={false}
                    overlayMode={overlayMode}
                    spatialProbs={activeTurn?.evalBefore.spatialProbs ?? null}
                    tileToBoardAttn={activeTurn?.evalBefore.tileToBoardAttn ?? null}
                    selectedAttnTile={selectedAttnTile}
                    theme={theme}
                  />
                </div>
              </div>

              {/* Advantage Graph */}
              <div className="max-w-[656px] mx-auto">
                <EvalChart
                  turns={activeTurns}
                  selectedPly={selectedPly}
                  onSelectPly={(p) => {
                    pendingTargetPlyRef.current = null;
                    setSelectedPly(p);
                  }}
                  player0Name={analysisReport?.meta.player0Name ?? "Player 1"}
                  player1Name={analysisReport?.meta.player1Name ?? "Player 2"}
                  theme={theme}
                />
              </div>
            </div>

            {/* Right Column: Game Review Controls + Always-On Brain Panel */}
            <div className="space-y-3">
              <GameAnalyzerPanel
                selectedCuratedId={selectedCuratedId}
                onSelectCurated={(g: CuratedGame) => void runGcgAnalysis(g.gcg, g.id)}
                onAnalyzeCustomGcg={(txt) => void runGcgAnalysis(txt, null)}
                analyzing={analyzing}
                progress={analysisProgress}
                report={analysisReport}
                streamingTurns={streamingTurns}
                selectedPly={selectedPly}
                onSelectPly={(p) => {
                  pendingTargetPlyRef.current = null;
                  setSelectedPly(p);
                }}
                viewAfterMove={viewAfterMove}
                onToggleViewAfterMove={setViewAfterMove}
                onCopyLink={handleCopyShareLink}
                canShareLink={Boolean(selectedCuratedId || customGcgEncoded)}
                error={analysisError}
                fullGameSearchBusy={fullGameSearchBusy}
                fullGameProgress={fullGameProgress}
                fullSearchedCount={
                  analysisReport
                    ? analysisReport.turns.filter(
                        (t) => t.evalBefore.searchSummary?.tier === "full"
                      ).length
                    : 0
                }
                fullSearchTotal={
                  analysisReport
                    ? analysisReport.turns.filter(
                        (t) =>
                          t.annotation !== "phony" &&
                          t.annotation !== "unrated" &&
                          t.evalBefore.numLegalMoves > 1
                      ).length
                    : 0
                }
                searchBusy={searchBusy}
                onRunFullGameSearch={() => void handleRunFullGameSearch()}
                onCancelFullGameSearch={handleCancelFullGameSearch}
              />

              <BrainPanel
                evalData={effectiveAnalyzerEval}
                obs={activeTurn?.obsBefore ?? analyzerBoardObs}
                manifest={manifest}
                loading={analyzing && !activeTurn}
                overlayMode={overlayMode}
                onOverlayModeChange={setOverlayMode}
                selectedAttnTile={selectedAttnTile}
                onSelectAttnTile={setSelectedAttnTile}
                showGhostMove={showGhostMove}
                onToggleGhostMove={!viewAfterMove ? () => setShowGhostMove((v) => !v) : undefined}
                hoveredMove={hoveredCandidate}
                onHoverMove={setHoveredCandidate}
                playedMoveIdx={effectiveAnalyzerEval?.playedMove?.moveIdx ?? null}
                moverLabel={activeTurn ? `${activeTurn.playerName} (Ply ${activeTurn.ply})` : undefined}
                attributionLoading={attributionLoading}
                attributions={activeAttributions}
                beliefLoading={beliefLoading}
                beliefData={activeBelief}
                realOppRackCounts={analyzerRealOppRack}
                searchBusy={searchBusy}
                searchProgress={searchProgress}
                onRunSearch={(tier) => void handleRunSearch(tier)}
                onCancelSearch={handleCancelSearch}
                onResetSearch={handleResetSearch}
                exportContext={
                  activeTurn
                    ? {
                        gameTitle: analysisReport
                          ? `${analysisReport.meta.player0Name} vs. ${analysisReport.meta.player1Name}`
                          : undefined,
                        ply: activeTurn.ply,
                        playerName: activeTurn.playerName,
                        rack: activeTurn.rack,
                        playedMoveStr: activeTurn.playedMoveStr,
                        playedScore: activeTurn.playedScore,
                        shareUrl: selectedCuratedId
                          ? `https://zeroberry.jezng.com/#game=${encodeURIComponent(selectedCuratedId)}&ply=${activeTurn.ply}`
                          : undefined,
                      }
                    : undefined
                }
              />
            </div>
          </div>
        )}
      </main>

      <footer className="border-t border-[#e5e5e2] dark:border-slate-800/80 bg-[#f8f8f7] dark:bg-slate-950/60 py-2.5 px-4">
        <div className="max-w-[1340px] mx-auto flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#676767] dark:text-slate-500">
          <span>
            Zeroberry {manifest?.version ?? "v1.1"} ({manifest?.lexicon ?? "NWL23"}) ·{" "}
            {backend.startsWith("python-")
              ? `Local native Python server (${formatBackendLabel(backend)})`
              : "100% client-side WASM + ONNX Runtime Web"}
          </span>
          <span>
            Zeroberry code &amp; weights: MIT · MAGPIE-linked WASM build: GPL-3.0
          </span>
        </div>
      </footer>
    </div>
  );
}
