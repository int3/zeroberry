import React, { useMemo, useState } from "react";
import {
  Activity,
  Brain,
  Check,
  Copy,
  Cpu,
  Crosshair,
  Eye,
  EyeOff,
  Flame,
  HelpCircle,
  RotateCcw,
  Search,
  Sparkles,
  Square,
  Zap,
} from "lucide-react";
import {
  ALPHABET_SIZE,
  countsToRackString,
  formatBackendLabel,
  isGpuBackend,
  LETTER_CHARS,
  TILE_SCORES,
  type CandidateAttribution,
  type CandidateMoveEval,
  type GameObservation,
  type PositionEval,
  type PredictedRackTile,
  type RackBeliefResult,
  type SearchProgress,
  type WebManifest,
} from "../engine/types";
import { buildUniformPredictedRack } from "../engine/beliefDp";
import type { BoardOverlayMode } from "./Board";

interface BrainPanelProps {
  evalData: PositionEval | null;
  obs: GameObservation | null;
  manifest: WebManifest | null;
  loading?: boolean;
  overlayMode: BoardOverlayMode;
  onOverlayModeChange: (mode: BoardOverlayMode) => void;
  selectedAttnTile: number;
  onSelectAttnTile: (tile: number) => void;
  /** Optional toggle to hide/show default pre-move ghost tiles so overlays are unobstructed */
  showGhostMove?: boolean;
  onToggleGhostMove?: () => void;
  hoveredMove: CandidateMoveEval | null;
  onHoverMove: (mv: CandidateMoveEval | null) => void;
  onSelectMove?: (mv: CandidateMoveEval) => void;
  playedMoveIdx?: number | null;
  moverLabel?: string;
  attributionLoading?: boolean;
  attributions?: Record<number, CandidateAttribution> | null;
  beliefLoading?: boolean;
  beliefData?: RackBeliefResult | null;
  /** Optional real opponent rack counts [27] (shown in Analyzer mode or endgame/game-over) */
  realOppRackCounts?: number[] | null;
  /** On-demand CRN + Belief + PEG + exact bag 0/1/2 search controls */
  searchBusy?: boolean;
  searchProgress?: SearchProgress | null;
  onRunSearch?: (tier: "fast" | "full") => void;
  onCancelSearch?: () => void;
  onResetSearch?: () => void;
  /** Optional context used by the one-click "Copy" plain-text summary button */
  exportContext?: {
    gameTitle?: string;
    ply?: number;
    playerName?: string;
    rack?: string;
    playedMoveStr?: string;
    playedScore?: number;
    shareUrl?: string;
  };
}

function formatModeLabel(evalData: PositionEval): string {
  const ss = evalData.searchSummary;
  if (!ss) return "Instant (1-Pass)";
  const tier = ss.tier === "full" ? "Full Search" : "Quick Search";
  const modeMap: Record<string, string> = {
    exact_bag0: "Exact Bag=0",
    depth_bag0: "Endgame Search",
    exact_bag1: "Exact Bag=1",
    exact_bag2: "Exact Bag=2",
    late_peg: "Late PEG",
    midgame_crn: "CRN Search",
    early_exit: "Early Exit",
  };
  const parts: string[] = [modeMap[ss.mode] ?? ss.mode];
  if (ss.worldsEvaluated > 0) {
    parts.push(`${ss.worldsEvaluated.toLocaleString()} worlds`);
  }
  if (ss.usedBelief) {
    parts.push("Belief v2");
  }
  return `${tier} (${parts.join(", ")})`;
}

function formatAnalysisText(
  evalData: PositionEval,
  obs: GameObservation | null,
  manifest: WebManifest | null,
  playedMoveIdx: number | null | undefined,
  ctx?: BrainPanelProps["exportContext"]
): string {
  const ver = manifest?.version ?? "v1.2";
  const lines: string[] = [];
  lines.push(`Zeroberry ${ver} — ${formatModeLabel(evalData)}`);

  const headerBits: string[] = [];
  if (ctx?.gameTitle) headerBits.push(ctx.gameTitle);
  if (ctx?.ply != null) {
    headerBits.push(ctx.playerName ? `Ply ${ctx.ply} (${ctx.playerName})` : `Ply ${ctx.ply}`);
  } else if (ctx?.playerName) {
    headerBits.push(ctx.playerName);
  }
  if (headerBits.length > 0) lines.push(headerBits.join(" · "));

  const stateBits: string[] = [];
  const rackStr = ctx?.rack || (obs ? countsToRackString(obs.myRack) : "");
  if (rackStr) stateBits.push(`Rack: ${rackStr}`);
  if (obs) {
    stateBits.push(`Bag: ${obs.bagSize}`);
    const diff = obs.myScore - obs.oppScore;
    const diffStr = diff >= 0 ? `+${diff}` : `${diff}`;
    stateBits.push(`Score: ${obs.myScore}-${obs.oppScore} (${diffStr})`);
  }
  if (ctx?.playedMoveStr) {
    const sc = ctx.playedScore != null ? ` (+${ctx.playedScore})` : "";
    stateBits.push(`Played: ${ctx.playedMoveStr}${sc}`);
  }
  if (stateBits.length > 0) lines.push(stateBits.join(" · "));

  const rows: CandidateMoveEval[] = evalData.candidates.slice(0, 8);
  if (
    evalData.playedMove &&
    !rows.some((c) => c.moveIdx === evalData.playedMove!.moveIdx)
  ) {
    rows.push(evalData.playedMove);
  }

  if (rows.length > 0) {
    lines.push("");
    const padR = (s: string, w: number) => (s.length >= w ? s : s + " ".repeat(w - s.length));
    const padL = (s: string, w: number) => (s.length >= w ? s : " ".repeat(w - s.length) + s);
    const moveW = Math.max(14, ...rows.map((c) => c.moveStr.length));
    const leaveW = Math.max(5, ...rows.map((c) => (c.leaveStr || "-").length));
    const showWorlds = rows.some((c) => (c.searchWorlds ?? 0) > 0);
    const worldsHdr = showWorlds ? `  ${padL("Worlds", 6)}` : "";
    // 2-space indent renders as a monospace code block on Hacker News and stays clean in plain text
    lines.push(
      `  ${padL("#", 2)}  ${padR("Move", moveW)}  ${padL("Pts", 4)}  ${padL("Win%", 6)}  ${padL("Spread", 7)}  ${padR("Leave", leaveW)}${worldsHdr}  Note`
    );
    rows.forEach((c, idx) => {
      const rankNum = c.searchRank ?? c.asRank ?? idx + 1;
      const wpStr = `${(c.wp * 100).toFixed(1)}%`;
      const spStr = `${c.spread >= 0 ? "+" : ""}${c.spread.toFixed(1)}`;
      const ptsStr = `+${c.score}`;
      const lvStr = c.leaveStr || "-";
      const worldsCol = showWorlds
        ? `  ${padL(c.searchWorlds && c.searchWorlds > 0 ? String(c.searchWorlds) : "-", 6)}`
        : "";
      const tags: string[] = [];
      if (idx === 0) tags.push(c.isExactSolve ? "Exact" : "Best");
      if (playedMoveIdx != null && c.moveIdx === playedMoveIdx) tags.push("Played");
      lines.push(
        `  ${padL(String(rankNum), 2)}  ${padR(c.moveStr, moveW)}  ${padL(ptsStr, 4)}  ${padL(wpStr, 6)}  ${padL(spStr, 7)}  ${padR(lvStr, leaveW)}${worldsCol}  ${tags.join(", ")}`.trimEnd()
      );
    });
  }

  if (ctx?.shareUrl) {
    lines.push("");
    lines.push(ctx.shareUrl);
  }
  return lines.join("\n");
}

/** Exact hypergeometric probability that opponent holds >= 1 copy of letter L */
function hypergeomAtLeastOne(totalUnseen: number, copiesOfL: number, oppRackSize: number): number {
  if (copiesOfL <= 0 || oppRackSize <= 0 || totalUnseen <= 0) return 0;
  if (oppRackSize >= totalUnseen) return 1;
  if (totalUnseen - copiesOfL < oppRackSize) return 1;
  let pZero = 1.0;
  for (let i = 0; i < oppRackSize; i++) {
    pZero *= (totalUnseen - copiesOfL - i) / (totalUnseen - i);
  }
  return Math.max(0, Math.min(1, 1 - pZero));
}

function dangerBadge(oppScore: number): { cls: string; label: string } {
  if (oppScore >= 38) {
    return {
      cls: "bg-[#ef402c]/12 text-[#bf2a1a] border-[#ef402c]/35 dark:bg-rose-500/20 dark:text-rose-300 dark:border-rose-500/40",
      label: "High",
    };
  }
  if (oppScore >= 29) {
    return {
      cls: "bg-[#f7a224]/15 text-[#945904] border-[#d2820c]/35 dark:bg-amber-500/20 dark:text-amber-300 dark:border-amber-500/40",
      label: "Med",
    };
  }
  return {
    cls: "bg-[#0e9972]/10 text-[#0e9972] border-[#0e9972]/30 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/35",
    label: "Low",
  };
}

export const BrainPanel: React.FC<BrainPanelProps> = ({
  evalData,
  obs,
  manifest,
  loading = false,
  overlayMode,
  onOverlayModeChange,
  selectedAttnTile,
  onSelectAttnTile,
  showGhostMove = true,
  onToggleGhostMove,
  hoveredMove,
  onHoverMove,
  onSelectMove,
  playedMoveIdx = null,
  moverLabel,
  attributionLoading = false,
  attributions = null,
  beliefLoading = false,
  beliefData = null,
  realOppRackCounts = null,
  searchBusy = false,
  searchProgress = null,
  onRunSearch,
  onCancelSearch,
  onResetSearch,
  exportContext,
}) => {
  const [showOverlayHelp, setShowOverlayHelp] = useState(false);
  const [copiedText, setCopiedText] = useState(false);

  const handleCopyText = () => {
    if (!evalData) return;
    const text = formatAnalysisText(evalData, obs, manifest, playedMoveIdx, exportContext);
    navigator.clipboard.writeText(text).then(() => {
      setCopiedText(true);
      window.setTimeout(() => setCopiedText(false), 1600);
    }).catch(() => {
      // Fallback for non-HTTPS clipboard contexts
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      setCopiedText(true);
      window.setTimeout(() => setCopiedText(false), 1600);
    });
  };
  const hasRackBelief = Boolean(manifest?.capabilities.rack_belief && beliefData);

  const beliefBars = useMemo(() => {
    if (!obs) return [];
    const totalUnseen = obs.unseenCounts.reduce((a, b) => a + b, 0);
    const items: {
      idx: number;
      ch: string;
      unseen: number;
      prob: number;
      uniformProb: number;
      keepProb: number;
    }[] = [];
    for (let i = 0; i < ALPHABET_SIZE; i++) {
      const unseen = obs.unseenCounts[i] ?? 0;
      const uniformProb = hasRackBelief
        ? beliefData!.uniformHoldProbs[i] ?? hypergeomAtLeastOne(totalUnseen, unseen, obs.oppRackSize)
        : hypergeomAtLeastOne(totalUnseen, unseen, obs.oppRackSize);
      const prob = hasRackBelief ? beliefData!.holdProbs[i] ?? uniformProb : uniformProb;
      const keepProb = hasRackBelief ? beliefData!.keepProbs[i] ?? 0 : 0;
      items.push({ idx: i, ch: LETTER_CHARS[i], unseen, prob, uniformProb, keepProb });
    }
    return items;
  }, [obs, hasRackBelief, beliefData]);

  // Estimated opponent rack: always N = obs.oppRackSize tiles (N < 7 in endgame),
  // sorted descending by exact per-copy confidence P(R_t >= copyIndex).
  const predictedRackTiles = useMemo<PredictedRackTile[]>(() => {
    if (!obs) return [];
    if (hasRackBelief && beliefData?.predictedRack) {
      return beliefData.predictedRack;
    }
    return buildUniformPredictedRack(obs.unseenCounts, obs.oppRackSize);
  }, [obs, hasRackBelief, beliefData]);

  // Real opponent rack tiles + multiset overlap count against predictedRackTiles
  const { realOppTiles, matchedPredCount } = useMemo(() => {
    if (!realOppRackCounts) {
      return {
        realOppTiles: null as { tile: number; ch: string; matched: boolean }[] | null,
        matchedPredCount: 0,
      };
    }
    // Count predicted rack copies so each real tile copy matches at most once
    const predRem = new Array<number>(ALPHABET_SIZE).fill(0);
    for (const pt of predictedRackTiles) {
      predRem[pt.tile]++;
    }
    const tiles: { tile: number; ch: string; matched: boolean }[] = [];
    let hits = 0;
    // Standard rack display order: A..Z then blanks '?'
    const order = [
      ...Array.from({ length: ALPHABET_SIZE - 1 }, (_, i) => i + 1),
      0,
    ];
    for (const t of order) {
      const cnt = realOppRackCounts[t] ?? 0;
      for (let c = 0; c < cnt; c++) {
        const isHit = predRem[t] > 0;
        if (isHit) {
          predRem[t]--;
          hits++;
        }
        tiles.push({ tile: t, ch: LETTER_CHARS[t], matched: isHit });
      }
    }
    return { realOppTiles: tiles, matchedPredCount: hits };
  }, [realOppRackCounts, predictedRackTiles]);

  const overlayButtons: {
    id: BoardOverlayMode;
    label: string;
    icon: React.ReactNode;
    description: string;
  }[] = [
    {
      id: "off",
      label: "Off",
      icon: <Eye className="w-3 h-3" />,
      description: "Hide board heatmaps and attention overlays.",
    },
    {
      id: "opp_reply",
      label: "Opp Threat",
      icon: <Flame className="w-3 h-3" />,
      description:
        "Spatial auxiliary head predicting where the opponent is most likely to place tiles on their next reply.",
    },
    {
      id: "opp_reply_win",
      label: "Threat (Win)",
      icon: <Flame className="w-3 h-3" />,
      description:
        "Win-conditioned opponent threat map: squares where the opponent's next-turn reply correlates with them winning the game.",
    },
    {
      id: "my_placed",
      label: "Our Targets",
      icon: <Crosshair className="w-3 h-3" />,
      description:
        "Spatial auxiliary head predicting which empty squares Zeroberry expects the mover to target this turn.",
    },
    {
      id: "tile_attn",
      label: "Tile Attn",
      icon: <Sparkles className="w-3 h-3" />,
      description:
        "Last-layer Transformer attention from a specific tile-type token (e.g. S, ?, X) to the 225 board squares—shows which hooks/lanes the network associates with that letter.",
    },
  ];
  const activeOverlayMeta = overlayButtons.find((b) => b.id === overlayMode);

  return (
    <div className="bg-[#f8f8f7] dark:bg-slate-900/80 border border-[#dededb] dark:border-slate-800 rounded-xl p-3.5 flex flex-col gap-3 shadow-sm dark:shadow-xl">
      {/* Header */}
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-[#0155bf]/10 border border-[#0155bf]/25 dark:bg-indigo-500/20 dark:border-indigo-400/30 flex items-center justify-center">
            <Brain className="w-4 h-4 text-[#0155bf] dark:text-indigo-300" />
          </div>
          <div>
            <div className="flex items-center gap-1.5 flex-wrap">
              <h2 className="text-sm font-bold text-[#282828] dark:text-slate-100 leading-tight">
                Zeroberry&apos;s Brain
              </h2>
              {evalData && (
                evalData.searchSummary ? (
                  <span
                    className={`text-[9px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded border ${
                      evalData.searchSummary.tier === "full"
                        ? "bg-[#0e9972]/12 text-[#0b7a5a] border-[#0e9972]/35 dark:bg-emerald-500/20 dark:text-emerald-200 dark:border-emerald-400/40"
                        : "bg-[#0155bf]/10 text-[#0155bf] border-[#0155bf]/30 dark:bg-sky-500/20 dark:text-sky-200 dark:border-sky-400/40"
                    }`}
                  >
                    {evalData.searchSummary.tier === "full"
                      ? (evalData.searchSummary.ensembleSize ?? 1) >= 3 ||
                        evalData.searchSummary.mode === "exact_bag0" ||
                        evalData.searchSummary.mode === "depth_bag0"
                        ? `Full Search · ${manifest?.version ?? "v1.1"}`
                        : "Full Search (AS-a)"
                      : "Quick Search"}
                  </span>
                ) : evalData.exactSolve?.isExact ? (
                  <span className="text-[9px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded border bg-[#f7a224]/15 text-[#945904] border-[#d2820c]/35 dark:bg-amber-500/20 dark:text-amber-300 dark:border-amber-400/40">
                    Exact Endgame
                  </span>
                ) : null
              )}
            </div>
            <p className="text-[11px] text-[#676767] dark:text-slate-400 leading-tight">
              {moverLabel
                ? `Evaluating for ${moverLabel}`
                : `Q (1.78M) → AS (${manifest?.models.as ? (manifest.models.as.num_parameters / 1e6).toFixed(2) : "7.15"}M)`}
            </p>
          </div>
        </div>

        {evalData && (
          <div className="flex items-center gap-1.5 text-[10px] font-mono">
            <span
              className={`px-1.5 py-0.5 rounded border inline-flex items-center gap-1 ${
                isGpuBackend(evalData.backend)
                  ? "bg-[#0e9972]/10 text-[#0e9972] border-[#0e9972]/30 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/35"
                  : "bg-[#0155bf]/10 text-[#0155bf] border-[#0155bf]/25 dark:bg-sky-500/15 dark:text-sky-300 dark:border-sky-500/35"
              }`}
            >
              <Cpu className="w-2.5 h-2.5" />
              {formatBackendLabel(evalData.backend)}
            </span>
            <span
              className="px-1.5 py-0.5 rounded bg-[#f3f3f2] text-[#504945] border border-[#dcdcd8] dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700"
              title={`Q: ${evalData.qLatencyMs.toFixed(0)}ms, AS: ${evalData.asLatencyMs.toFixed(0)}ms, ${evalData.numLegalMoves} legal moves`}
            >
              {evalData.latencyMs.toFixed(0)} ms
            </span>
          </div>
        )}
      </div>

      {/* Exact / Depth-Limited bag==0 Endgame Solve Banner */}
      {evalData?.exactSolve && (
        <div className="rounded-lg bg-[#f7a224]/12 border border-[#d2820c]/35 dark:bg-amber-500/10 dark:border-amber-400/35 px-3 py-2 text-xs">
          <div className="flex items-center justify-between gap-2 mb-1">
            <span className="inline-flex items-center gap-1 font-bold text-[#945904] dark:text-amber-300">
              <Zap className="w-3.5 h-3.5" />
              {evalData.exactSolve.isExact
                ? `EXACT ENDGAME SOLVE (bag = 0, depth ${evalData.exactSolve.depth})`
                : `ENDGAME SOLVER (bag = 0, depth ${evalData.exactSolve.depth})`}
            </span>
            <span className="font-mono font-bold text-[#282828] dark:text-amber-200">
              {evalData.exactSolve.isExact ? "Final " : "Est "}
              {evalData.exactSolve.finalSpread >= 0 ? "+" : ""}
              {evalData.exactSolve.finalSpread} pts
            </span>
          </div>
          <div className="text-[11px] font-mono text-[#504945] dark:text-amber-100/90 break-words">
            PV: {evalData.exactSolve.pv}
          </div>
        </div>
      )}

      {/* Q -> AS Shift Callout */}
      {evalData?.qOverriddenByAs && evalData.bestMove && !evalData.exactSolve && (
        <div className="rounded-lg bg-[#0155bf]/8 border border-[#0155bf]/25 dark:bg-violet-500/10 dark:border-violet-400/30 px-2.5 py-1.5 text-[11px] text-[#282828] dark:text-violet-200 flex items-center gap-2">
          <Activity className="w-3.5 h-3.5 text-[#0155bf] dark:text-violet-300 shrink-0" />
          <span>
            <strong>Q → AS Rerank:</strong> Post-move cross-check vision promoted{" "}
            <span className="font-mono font-bold text-[#0155bf] dark:text-white">
              {evalData.bestMove.moveStr}
            </span>{" "}
            from Q #{evalData.bestMove.qRank} to #1!
          </span>
        </div>
      )}

      {/* Board Overlay Toggles */}
      <div className="space-y-1.5 relative">
        <div className="flex items-center justify-between gap-2">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#676767] dark:text-slate-400">
            Board Interpretability Overlay
          </div>
          <div
            className="relative"
            onMouseEnter={() => setShowOverlayHelp(true)}
            onMouseLeave={() => setShowOverlayHelp(false)}
          >
            <button
              type="button"
              onClick={() => setShowOverlayHelp((v) => !v)}
              aria-label="Explain board interpretability overlays"
              className="inline-flex items-center gap-1 text-[10px] text-[#676767] hover:text-[#0155bf] dark:text-slate-400 dark:hover:text-indigo-300 transition-colors cursor-pointer"
            >
              <HelpCircle className="w-3.5 h-3.5" />
              <span>What are these?</span>
            </button>

            {showOverlayHelp && (
              <div className="absolute right-0 top-5 z-40 w-72 sm:w-80 rounded-xl bg-white dark:bg-slate-950/95 border border-[#d6d6d2] dark:border-slate-700 p-3 shadow-xl dark:shadow-2xl text-[11px] space-y-2 backdrop-blur-md">
                <div className="font-bold text-[#282828] dark:text-slate-100 text-xs">
                  Zeroberry-Q Interpretability Overlays
                </div>
                <div className="space-y-1.5 text-[#504945] dark:text-slate-300 leading-snug">
                  <div>
                    <span className="font-semibold text-[#bf2a1a] dark:text-rose-300">
                      Opp Threat:
                    </span>{" "}
                    Predicted probability the opponent places a tile on each square next turn
                    (trained directly from self-play replies).
                  </div>
                  <div>
                    <span className="font-semibold text-[#945904] dark:text-amber-300">
                      Threat (Win):
                    </span>{" "}
                    Same opponent-reply heatmap conditioned on games the opponent goes on to win
                    (highlights game-deciding hot spots).
                  </div>
                  <div>
                    <span className="font-semibold text-[#0e9972] dark:text-teal-300">
                      Our Targets:
                    </span>{" "}
                    Empty squares the trunk expects the current mover to target on this turn.
                  </div>
                  <div>
                    <span className="font-semibold text-[#0155bf] dark:text-violet-300">
                      Tile Attn:
                    </span>{" "}
                    Final-layer Transformer attention from any chosen letter token (e.g.{" "}
                    <span className="font-mono text-[#0155bf] dark:text-violet-200">S</span>,{" "}
                    <span className="font-mono text-[#0155bf] dark:text-violet-200">?</span>,{" "}
                    <span className="font-mono text-[#0155bf] dark:text-violet-200">X</span>) to all
                    225 board squares.
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1">
          {overlayButtons.map((btn) => {
            const active = overlayMode === btn.id;
            return (
              <button
                key={btn.id}
                type="button"
                title={btn.description}
                onClick={() => onOverlayModeChange(btn.id)}
                className={`px-2 py-1 rounded-md text-[11px] font-medium inline-flex items-center gap-1 border transition-colors cursor-pointer ${
                  active
                    ? "bg-[#0155bf] text-white border-[#0155bf] dark:bg-indigo-500/25 dark:text-indigo-100 dark:border-indigo-400/60"
                    : "bg-white text-[#504945] border-[#d8d8d5] hover:text-[#282828] hover:bg-[#f3f3f2] dark:bg-slate-800/70 dark:text-slate-400 dark:border-slate-700/70 dark:hover:text-slate-200 dark:hover:bg-slate-800"
                }`}
              >
                {btn.icon}
                {btn.label}
              </button>
            );
          })}

          {onToggleGhostMove && (
            <button
              type="button"
              onClick={onToggleGhostMove}
              title={
                showGhostMove
                  ? "Hide default pre-move preview tiles so board overlays are unobstructed"
                  : "Show pre-move preview tiles on the board"
              }
              className={`ml-auto px-2 py-1 rounded-md text-[11px] font-medium inline-flex items-center gap-1 border transition-colors cursor-pointer ${
                !showGhostMove
                  ? "bg-[#0e9972]/12 text-[#0e9972] border-[#0e9972]/35 dark:bg-emerald-500/20 dark:text-emerald-200 dark:border-emerald-400/50"
                  : "bg-white text-[#676767] border-[#d8d8d5] hover:text-[#282828] hover:bg-[#f3f3f2] dark:bg-slate-800/70 dark:text-slate-400 dark:border-slate-700/70 dark:hover:text-slate-200"
              }`}
            >
              {showGhostMove ? <EyeOff className="w-3 h-3" /> : <Eye className="w-3 h-3" />}
              {showGhostMove ? "Hide Pre-Move" : "Show Pre-Move"}
            </button>
          )}
        </div>

        {overlayMode !== "off" && activeOverlayMeta && (
          <p className="text-[10px] text-[#676767] dark:text-slate-400 leading-snug">
            {activeOverlayMeta.description}
          </p>
        )}

        {/* Tile Attention Letter Picker */}
        {overlayMode === "tile_attn" && (
          <div className="pt-1">
            <div className="text-[10px] text-[#676767] dark:text-slate-400 mb-1">
              Attending to board squares for tile:{" "}
              <span className="font-mono font-bold text-[#0155bf] dark:text-violet-300">
                {LETTER_CHARS[selectedAttnTile]}
              </span>{" "}
              (or click any tile in Unseen Pool)
            </div>
            <div className="flex flex-wrap gap-1">
              {LETTER_CHARS.map((ch, idx) => (
                <button
                  key={ch}
                  type="button"
                  onClick={() => onSelectAttnTile(idx)}
                  className={`w-6 h-6 rounded text-[11px] font-bold font-mono border cursor-pointer transition-colors ${
                    selectedAttnTile === idx
                      ? "bg-[#0155bf] text-white border-[#0155bf] dark:bg-violet-500 dark:border-violet-300"
                      : "bg-white text-[#282828] border-[#d8d8d5] hover:border-[#0155bf]/50 dark:bg-slate-800/80 dark:text-slate-300 dark:border-slate-700 dark:hover:border-violet-400/50"
                  }`}
                >
                  {ch}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Top Candidate Moves Table */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between gap-2 flex-wrap text-[10px] font-semibold uppercase tracking-wider text-[#676767] dark:text-slate-400">
          <div className="flex items-center gap-2">
            <span>Top Candidates</span>
            {evalData && (
              <span className="font-mono font-normal normal-case tracking-normal text-[#807c78] dark:text-slate-500">
                ({evalData.numLegalMoves} legal)
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5 normal-case tracking-normal">
            {attributionLoading && !searchBusy && (
              <span className="text-[#0e9972] dark:text-teal-300/80 animate-pulse text-[10px]">
                splitting…
              </span>
            )}
            {evalData && evalData.candidates.length > 0 && !searchBusy && (
              <button
                type="button"
                onClick={handleCopyText}
                className={`px-2 py-0.5 rounded-md border text-[10px] font-semibold inline-flex items-center gap-1 cursor-pointer transition-colors ${
                  copiedText
                    ? "bg-[#0e9972]/15 text-[#0b7a5a] border-[#0e9972]/40 dark:bg-emerald-500/20 dark:text-emerald-200 dark:border-emerald-400/40"
                    : "bg-white dark:bg-slate-900 text-[#504945] dark:text-slate-300 border-[#d6d5d0] dark:border-slate-700 hover:bg-[#f3f3f2] dark:hover:bg-slate-800"
                }`}
                title="Copy plain-text analysis table (formatted for Hacker News, Discord, Reddit)"
              >
                {copiedText ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                {copiedText ? "Copied" : "Copy"}
              </button>
            )}
            {onRunSearch && evalData && !obs?.gameOver && evalData.numLegalMoves > 1 && (
              searchBusy ? (
                <button
                  type="button"
                  onClick={onCancelSearch}
                  className="px-2 py-0.5 rounded-md bg-[#ef402c]/12 hover:bg-[#ef402c]/20 text-[#bf2a1a] border border-[#ef402c]/35 dark:bg-rose-500/20 dark:hover:bg-rose-500/30 dark:text-rose-200 dark:border-rose-400/40 text-[10px] font-semibold inline-flex items-center gap-1 cursor-pointer"
                  title="Cancel in-progress search"
                >
                  <Square className="w-2.5 h-2.5 fill-current" />
                  Cancel
                </button>
              ) : (
                <div className="inline-flex items-center rounded-md border border-[#d6d5d0] dark:border-slate-700 overflow-hidden bg-white dark:bg-slate-900">
                  <button
                    type="button"
                    onClick={() => onRunSearch("fast")}
                    className="px-2 py-0.5 text-[10px] font-semibold text-[#0155bf] hover:bg-[#0155bf]/8 dark:text-indigo-200 dark:hover:bg-indigo-500/20 inline-flex items-center gap-1 cursor-pointer transition-colors"
                    title="Quick preview CRN + Belief v2 search on AS-a (~2-6s on WebGPU)"
                  >
                    <Search className="w-3 h-3" />
                    {evalData.searchSummary?.tier === "fast" ? "Re-search" : "Search"}
                  </button>
                  <button
                    type="button"
                    onClick={() => onRunSearch("full")}
                    className="px-2 py-0.5 text-[10px] font-semibold border-l border-[#d6d5d0] dark:border-slate-700 bg-[#0e9972]/10 text-[#0b7a5a] hover:bg-[#0e9972]/20 dark:bg-emerald-500/15 dark:text-emerald-200 dark:hover:bg-emerald-500/25 inline-flex items-center gap-1 cursor-pointer transition-colors"
                    title="Run literal Full Zeroberry v1.1 (R8-Champ-Z4a): AS-a/b/c ensemble + 2× TTA + CachedVLeaf-10L + 4L160 rollout AS + Belief v2 (1,024 particles) + adaptive halving + Late PEG v2 (all-legal bag ≤ 7) + exact bag ≤ 2"
                  >
                    <Zap className="w-3 h-3" />
                    {evalData.searchSummary?.tier === "full" ? "Re-run Full" : "Full Search"}
                  </button>
                  {evalData.searchSummary && onResetSearch && (
                    <button
                      type="button"
                      onClick={onResetSearch}
                      className="px-1.5 py-0.5 text-[10px] border-l border-[#d6d5d0] dark:border-slate-700 text-[#676767] hover:bg-[#f3f3f2] dark:text-slate-400 dark:hover:bg-slate-800 inline-flex items-center cursor-pointer"
                      title="Revert to Instant (Single-Pass Q → AS-a) evaluation"
                    >
                      <RotateCcw className="w-2.5 h-2.5" />
                    </button>
                  )}
                </div>
              )
            )}
          </div>
        </div>

        {/* Live Search Progress Bar */}
        {searchBusy && searchProgress && (
          <div className="rounded-lg bg-[#0155bf]/6 dark:bg-indigo-500/12 border border-[#0155bf]/25 dark:border-indigo-400/30 px-2.5 py-1.5 space-y-1">
            <div className="flex items-center justify-between gap-2 text-[10px] font-mono text-[#0155bf] dark:text-indigo-200">
              <span className="truncate font-semibold">{searchProgress.stage}</span>
              <span className="shrink-0">
                {searchProgress.total > 1
                  ? `${searchProgress.done}/${searchProgress.total} · `
                  : ""}
                {(searchProgress.elapsedMs / 1000).toFixed(1)}s
              </span>
            </div>
            {searchProgress.detail && (
              <div className="text-[10px] font-mono text-[#504945] dark:text-slate-300 truncate">
                {searchProgress.detail}
              </div>
            )}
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

        {/* Completed Search Summary Banner */}
        {!searchBusy && evalData?.searchSummary && (
          <div className="rounded-lg bg-[#0e9972]/8 dark:bg-emerald-500/10 border border-[#0e9972]/25 dark:border-emerald-400/30 px-2.5 py-1.5 flex items-center justify-between gap-2 flex-wrap text-[10px]">
            <div className="flex items-center gap-1.5 flex-wrap font-mono text-[#0b7a5a] dark:text-emerald-200">
              <span className="font-sans font-bold uppercase tracking-wider text-[9px] px-1.5 py-0.5 rounded bg-[#0e9972]/15 dark:bg-emerald-500/25">
                {evalData.searchSummary.mode === "exact_bag0"
                  ? "Exact Bag=0"
                  : evalData.searchSummary.mode === "depth_bag0"
                    ? `Endgame Bag=0 (d=${evalData.exactSolve?.depth ?? "?"})`
                    : evalData.searchSummary.mode === "exact_bag1"
                      ? "Exact Bag=1"
                      : evalData.searchSummary.mode === "exact_bag2"
                        ? "Exact Bag=2"
                        : evalData.searchSummary.mode === "late_peg"
                          ? evalData.searchSummary.tier === "full"
                            ? (evalData.searchSummary.ensembleSize ?? 1) >= 3
                              ? "Late PEG v2 (Full v1.1)"
                              : "Late PEG v2 (AS-a)"
                            : "Late PEG (Quick)"
                          : evalData.searchSummary.mode === "early_exit"
                            ? "Early Exit"
                            : evalData.searchSummary.tier === "full"
                              ? (evalData.searchSummary.ensembleSize ?? 1) >= 3
                                ? "CRN Search (Full v1.1)"
                                : "CRN Search (AS-a)"
                              : "CRN Search (Quick)"}
              </span>
              {(evalData.searchSummary.ensembleSize ?? 1) > 1 && (
                <span>ens{evalData.searchSummary.ensembleSize}</span>
              )}
              {evalData.searchSummary.usedTta && <span>· 2×TTA</span>}
              {evalData.searchSummary.usedCachedVLeaf && <span>· CachedVLeaf</span>}
              {evalData.searchSummary.usedRolloutAs && <span>· 4L160</span>}
              {evalData.searchSummary.scoredAllLegal && <span>· all-legal</span>}
              {evalData.searchSummary.adaptiveHalved && <span>· adaptive</span>}
              {evalData.searchSummary.finalistWorlds > 0 && (
                <span>
                  · {evalData.searchSummary.finalistWorlds}w
                  {evalData.searchSummary.usedSpreadMode ? " spread" : " WP"}
                </span>
              )}
              {evalData.searchSummary.usedBelief && <span>· Belief v2</span>}
              <span>· {(evalData.searchSummary.latencyMs / 1000).toFixed(2)}s</span>
            </div>
            {evalData.searchSummary.flippedFromAs && evalData.bestMove && (
              <span className="font-mono font-bold text-[#945904] dark:text-amber-300">
                Flipped: {evalData.searchSummary.asTop1MoveStr} → {evalData.bestMove.moveStr}
              </span>
            )}
          </div>
        )}

        {loading && (
          <div className="py-6 text-center text-xs text-[#676767] dark:text-slate-400 animate-pulse">
            Thinking with Zeroberry-Q → Zeroberry-AS…
          </div>
        )}

        {!loading && evalData && evalData.candidates.length > 0 && (
          <>
            <div className="overflow-x-auto rounded-lg border border-[#dededb] dark:border-slate-800 bg-white dark:bg-slate-950/60">
              <table className="w-full text-left text-[11px]">
                <thead>
                  <tr className="border-b border-[#e5e5e2] dark:border-slate-800 text-[10px] uppercase tracking-wider text-[#676767] dark:text-slate-500 bg-[#f8f8f7] dark:bg-transparent">
                    <th className="py-1.5 pl-2 pr-1">Move</th>
                    <th className="py-1.5 px-1 text-right">Pts</th>
                    <th
                      className="py-1.5 px-1 text-right"
                      title="Future Equity = Predicted Spread - (Lead + Score)"
                    >
                      Eq Δ
                    </th>
                    <th
                      className="py-1.5 px-1 text-right text-[#0e9972] dark:text-teal-400/90"
                      title="Implied Leave Value: Zeroberry-AS spread on unchanged pre-move board with this leave minus empty-leave baseline"
                    >
                      Lv Val
                    </th>
                    <th
                      className="py-1.5 px-1 text-right text-[#0155bf] dark:text-sky-400/90"
                      title="Implied Board Impact: Zeroberry-AS spread change from placing these tiles on the board (0 for exchange/pass)"
                    >
                      Brd Δ
                    </th>
                    <th className="py-1.5 px-1 text-right">Win %</th>
                    <th
                      className="py-1.5 px-1 text-right"
                      title="Predicted opponent next-turn score"
                    >
                      Danger
                    </th>
                    <th className="py-1.5 pl-1 pr-2 text-right">Leave</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#ecece9] dark:divide-slate-800/60">
                  {evalData.candidates.map((c) => {
                    const isPlayed = playedMoveIdx != null && c.moveIdx === playedMoveIdx;
                    const isHovered = hoveredMove?.moveIdx === c.moveIdx;
                    const danger = dangerBadge(c.oppReplyScore);
                    const isSearched = Boolean(evalData.searchSummary);
                    const displayRank = isSearched && c.searchRank ? c.searchRank : c.asRank;
                    const flippedFromAs = isSearched && c.searchRank === 1 && c.asRank > 1;
                    const shifted = !isSearched && c.asRank === 1 && c.qRank > 1;
                    const attr = attributions?.[c.moveIdx];
                    return (
                      <tr
                        key={c.moveIdx}
                        onMouseEnter={() => onHoverMove(c)}
                        onMouseLeave={() => onHoverMove(null)}
                        onClick={() => onSelectMove?.(c)}
                        className={`transition-colors cursor-pointer ${
                          isHovered
                            ? "bg-[#0155bf]/10 dark:bg-indigo-500/20"
                            : isPlayed
                              ? "bg-[#0155bf]/6 dark:bg-sky-500/12"
                              : "hover:bg-[#f3f3f2] dark:hover:bg-slate-800/60"
                        }`}
                      >
                        <td className="py-1.5 pl-2 pr-1 font-mono font-semibold text-[#282828] dark:text-slate-100 whitespace-nowrap">
                          <div className="flex items-center gap-1">
                            <span className="text-[10px] text-[#676767] dark:text-slate-500 w-3">
                              {displayRank}.
                            </span>
                            <span>{c.moveStr}</span>
                            {c.isExactSolve && (
                              <span className="text-[9px] px-1 py-0.2 rounded bg-[#f7a224]/15 text-[#945904] border border-[#d2820c]/35 dark:bg-amber-500/20 dark:text-amber-300 dark:border-amber-500/40 font-sans font-bold">
                                EXACT
                              </span>
                            )}
                            {flippedFromAs && !c.isExactSolve && (
                              <span
                                className="text-[9px] px-1 py-0.2 rounded bg-[#0e9972]/15 text-[#0b7a5a] border border-[#0e9972]/35 dark:bg-emerald-500/20 dark:text-emerald-200 dark:border-emerald-400/40 font-sans font-bold"
                                title={`Single-pass Zeroberry-AS ranked this #${c.asRank}; CRN search promoted it to #1`}
                              >
                                AS#{c.asRank}→1
                              </span>
                            )}
                            {shifted && !c.isExactSolve && (
                              <span
                                className="text-[9px] px-1 py-0.2 rounded bg-[#0155bf]/10 text-[#0155bf] border border-[#0155bf]/25 dark:bg-violet-500/20 dark:text-violet-200 dark:border-violet-400/40 font-sans font-bold"
                                title={`Zeroberry-Q ranked this #${c.qRank}, Zeroberry-AS promoted it to #1`}
                              >
                                Q#{c.qRank}→1
                              </span>
                            )}
                            {isPlayed && (
                              <span className="text-[9px] px-1 py-0.2 rounded bg-[#0155bf]/12 text-[#0155bf] border border-[#0155bf]/30 dark:bg-sky-500/25 dark:text-sky-200 dark:border-sky-400/40 font-sans font-bold">
                                PLAYED
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="py-1.5 px-1 text-right font-mono text-[#282828] dark:text-slate-200 whitespace-nowrap">
                          +{c.score}
                        </td>
                        <td
                          className={`py-1.5 px-1 text-right font-mono whitespace-nowrap ${
                            c.deltaSpread >= 2
                              ? "text-[#0e9972] dark:text-emerald-300"
                              : c.deltaSpread <= -2
                                ? "text-[#bf2a1a] dark:text-rose-300"
                                : "text-[#676767] dark:text-slate-400"
                          }`}
                          title={
                            c.searchUnit === "spread" && c.searchWorlds
                              ? `CRN spread (${c.searchWorlds}w${c.searchSe ? `, ±${c.searchSe.toFixed(1)} pts SE vs anchor` : ", anchor"})`
                              : "Future Equity = Predicted Spread - (Lead + Score)"
                          }
                        >
                          {c.deltaSpread >= 0 ? "+" : ""}
                          {c.deltaSpread.toFixed(1)}
                        </td>
                        <td
                          className={`py-1.5 px-1 text-right font-mono whitespace-nowrap ${
                            !attr
                              ? "text-[#969696] dark:text-slate-600"
                              : attr.leaveVal >= 3
                                ? "text-[#0e9972] dark:text-teal-300"
                                : attr.leaveVal <= -3
                                  ? "text-[#bf2a1a] dark:text-rose-300"
                                  : "text-[#504945] dark:text-slate-300"
                          }`}
                        >
                          {attr
                            ? `${attr.leaveVal >= 0 ? "+" : ""}${attr.leaveVal.toFixed(1)}`
                            : "…"}
                        </td>
                        <td
                          className={`py-1.5 px-1 text-right font-mono whitespace-nowrap ${
                            !attr
                              ? "text-[#969696] dark:text-slate-600"
                              : attr.boardVal >= 3
                                ? "text-[#0155bf] dark:text-sky-300"
                                : attr.boardVal <= -3
                                  ? "text-[#945904] dark:text-amber-300"
                                  : "text-[#676767] dark:text-slate-400"
                          }`}
                        >
                          {attr
                            ? `${attr.boardVal >= 0 ? "+" : ""}${attr.boardVal.toFixed(1)}`
                            : "…"}
                        </td>
                        <td className="py-1.5 px-1 text-right font-mono font-bold text-[#282828] dark:text-slate-100 whitespace-nowrap">
                          {(c.wp * 100).toFixed(1)}%
                        </td>
                        <td className="py-1.5 px-1 text-right font-mono whitespace-nowrap">
                          <span
                            className={`px-1 py-0.5 rounded border text-[10px] ${danger.cls}`}
                            title={`Predicted opponent immediate reply: ${c.oppReplyScore.toFixed(1)} pts (${danger.label} danger)`}
                          >
                            {c.oppReplyScore.toFixed(0)}p
                          </span>
                        </td>
                        <td className="py-1.5 pl-1 pr-2 text-right font-mono text-[10px] text-[#676767] dark:text-slate-400 whitespace-nowrap">
                          {c.leaveStr || "—"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            {(() => {
              const firstAttr = attributions ? Object.values(attributions)[0] : null;
              return (
                <p className="text-[10px] text-[#676767] dark:text-slate-500 leading-snug">
                  Counterfactual Zeroberry-AS split:{" "}
                  <span className="font-mono text-[#282828] dark:text-slate-300">
                    Eq Δ = Tempo (
                    {firstAttr
                      ? `${firstAttr.tempoBase >= 0 ? "+" : ""}${firstAttr.tempoBase.toFixed(1)}`
                      : "…"}
                    ) + Lv Val + Brd Δ
                  </span>
                  . <strong className="text-[#0e9972] dark:text-teal-300/90">Lv Val</strong> is
                  emergent leave quality vs. empty leave;{" "}
                  <strong className="text-[#0155bf] dark:text-sky-300/90">Brd Δ</strong> is the
                  board geometry/risk change.
                </p>
              );
            })()}
          </>
        )}

        {!loading && (!evalData || evalData.candidates.length === 0) && (
          <div className="py-4 text-center text-xs text-[#676767] dark:text-slate-500 rounded-lg border border-[#dededb] dark:border-slate-800/80 bg-white dark:bg-slate-950/40">
            No active evaluation for this position.
          </div>
        )}
      </div>

      {/* Opponent Rack Belief Panel */}
      <div className="space-y-1.5 pt-1 border-t border-[#e5e5e2] dark:border-slate-800/80">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-[#676767] dark:text-slate-400">
            Opponent Rack Belief · P(opp holds L)
          </span>
          <div className="flex items-center gap-1.5">
            {beliefLoading && (
              <span className="text-[9px] font-mono text-[#0155bf] dark:text-indigo-300 animate-pulse">
                Inferring…
              </span>
            )}
            <span
              className={`text-[9px] px-1.5 py-0.5 rounded border ${
                hasRackBelief
                  ? "bg-[#0e9972]/10 text-[#0e9972] border-[#0e9972]/30 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/35"
                  : "bg-[#f3f3f2] text-[#676767] border-[#dcdcd8] dark:bg-slate-800 dark:text-slate-400 dark:border-slate-700"
              }`}
            >
              {hasRackBelief
                ? `Belief v2 · k=${beliefData!.kKeep} kept`
                : obs && obs.bagSize === 0
                  ? "Bag Empty · Exact Rack"
                  : "Unseen Uniform Prior"}
            </span>
          </div>
        </div>

        {/* Estimated vs. Real Opponent Rack Tiles (N = obs.oppRackSize) */}
        {obs && (
          <div
            className={`grid gap-2 ${
              realOppTiles ? "grid-cols-1 sm:grid-cols-2" : "grid-cols-1"
            }`}
          >
            {/* Estimated Opponent Rack */}
            <div className="bg-white dark:bg-slate-950/60 border border-[#dededb] dark:border-slate-800/80 rounded-lg px-2.5 py-2 space-y-1.5">
              <div className="flex items-center justify-between text-[10px]">
                <span className="font-semibold text-[#504945] dark:text-slate-300">
                  Estimated Rack ({predictedRackTiles.length})
                </span>
                <span className="text-[9px] text-[#676767] dark:text-slate-500">
                  lighter = less certain
                </span>
              </div>
              {predictedRackTiles.length > 0 ? (
                <div className="flex items-start gap-1 flex-wrap">
                  {predictedRackTiles.map((pt, idx) => {
                    const pct = Math.round(pt.prob * 100);
                    const isBlank = pt.tile === 0;
                    const pts = TILE_SCORES[pt.tile] ?? 0;
                    const opacity =
                      pt.prob >= 0.95 ? 1 : Math.max(0.28, Math.min(0.96, 0.22 + 0.78 * pt.prob));
                    const uncertain = pt.prob < 0.5;
                    const activeAttn =
                      overlayMode === "tile_attn" && selectedAttnTile === pt.tile;

                    return (
                      <button
                        key={`${pt.tile}-${pt.copyIndex}-${idx}`}
                        type="button"
                        onClick={() => {
                          onSelectAttnTile(pt.tile);
                          onOverlayModeChange("tile_attn");
                        }}
                        title={`${pt.ch}${pt.copyIndex > 1 ? ` (#${pt.copyIndex})` : ""}: ${pct}% confidence (uniform ${Math.round(pt.uniformProb * 100)}%). Click for Tile Attention.`}
                        className="flex flex-col items-center gap-0.5 group cursor-pointer"
                      >
                        <span
                          style={{ opacity }}
                          className={`relative w-7 h-7 rounded-md flex items-center justify-center font-mono font-extrabold text-xs select-none transition-transform group-hover:scale-105 ${
                            isBlank
                              ? "tile-blank text-[#0147a0] dark:text-indigo-950"
                              : "tile-ivory text-[#282828] dark:text-slate-900"
                          } ${
                            activeAttn
                              ? "ring-2 ring-[#0155bf] dark:ring-violet-400"
                              : uncertain
                                ? "outline outline-1 outline-dashed outline-[#969696]/70 dark:outline-slate-500/70"
                                : ""
                          }`}
                        >
                          {pt.ch}
                          {!isBlank && (
                            <span className="absolute bottom-[1px] right-[2.5px] text-[7px] font-bold opacity-75 leading-none">
                              {pts}
                            </span>
                          )}
                        </span>
                        <span className="text-[8px] font-mono text-[#676767] dark:text-slate-400 leading-none">
                          {pct}%
                        </span>
                      </button>
                    );
                  })}
                </div>
              ) : (
                <div className="text-[10px] text-[#676767] dark:text-slate-500 italic py-1">
                  Empty rack (0 tiles)
                </div>
              )}
            </div>

            {/* Real Opponent Rack (Analyzer mode, or bag == 0 / game over in Play mode) */}
            {realOppTiles && (
              <div className="bg-white dark:bg-slate-950/60 border border-[#dededb] dark:border-slate-800/80 rounded-lg px-2.5 py-2 space-y-1.5">
                <div className="flex items-center justify-between text-[10px]">
                  <span className="font-semibold text-[#504945] dark:text-slate-300">
                    Actual Rack ({realOppTiles.length})
                  </span>
                  {realOppTiles.length > 0 && (
                    <span
                      className={`text-[9px] font-mono px-1.5 py-0.5 rounded ${
                        matchedPredCount === realOppTiles.length
                          ? "bg-[#0e9972]/12 text-[#0b7a5a] dark:bg-emerald-500/15 dark:text-emerald-300"
                          : "bg-[#f3f3f2] text-[#676767] dark:bg-slate-800 dark:text-slate-400"
                      }`}
                    >
                      {obs.bagSize === 0
                        ? "Exact"
                        : `${matchedPredCount}/${realOppTiles.length} matched`}
                    </span>
                  )}
                </div>
                {realOppTiles.length > 0 ? (
                  <div className="flex items-start gap-1 flex-wrap">
                    {realOppTiles.map((rt, idx) => {
                      const isBlank = rt.tile === 0;
                      const pts = TILE_SCORES[rt.tile] ?? 0;
                      return (
                        <button
                          key={`real-${rt.tile}-${idx}`}
                          type="button"
                          onClick={() => {
                            onSelectAttnTile(rt.tile);
                            onOverlayModeChange("tile_attn");
                          }}
                          title={`Actual tile: ${rt.ch}${rt.matched ? " (in Zeroberry's estimated rack)" : ""}. Click for Tile Attention.`}
                          className="flex flex-col items-center gap-0.5 group cursor-pointer"
                        >
                          <span
                            className={`relative w-7 h-7 rounded-md flex items-center justify-center font-mono font-extrabold text-xs select-none transition-transform group-hover:scale-105 ${
                              isBlank
                                ? "tile-blank text-[#0147a0] dark:text-indigo-950"
                                : "tile-ivory text-[#282828] dark:text-slate-900"
                            } ${
                              rt.matched
                                ? "ring-2 ring-[#0e9972]/85 dark:ring-emerald-400/80"
                                : "opacity-85"
                            }`}
                          >
                            {rt.ch}
                            {!isBlank && (
                              <span className="absolute bottom-[1px] right-[2.5px] text-[7px] font-bold opacity-75 leading-none">
                                {pts}
                              </span>
                            )}
                          </span>
                          <span
                            className={`text-[8px] font-mono leading-none ${
                              rt.matched
                                ? "text-[#0e9972] dark:text-emerald-400 font-bold"
                                : "text-transparent"
                            }`}
                          >
                            ●
                          </span>
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <div className="text-[10px] text-[#676767] dark:text-slate-500 italic py-1">
                    Empty rack (0 tiles)
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        <div className="grid grid-cols-9 gap-1 bg-white dark:bg-slate-950/60 p-2 rounded-lg border border-[#dededb] dark:border-slate-800/80">
          {beliefBars.map((item) => {
            const pct = Math.round(item.prob * 100);
            const unifPct = Math.round(item.uniformProb * 100);
            const keptPct = Math.round(item.keepProb * 100);
            const deltaPct = pct - unifPct;
            const showDelta = hasRackBelief && item.unseen > 0 && Math.abs(deltaPct) >= 3;
            const activeAttn = overlayMode === "tile_attn" && selectedAttnTile === item.idx;

            const barCls = !hasRackBelief
              ? "bg-[#0155bf]/75 dark:bg-indigo-400/75"
              : deltaPct >= 3
                ? "bg-[#0e9972] dark:bg-emerald-400"
                : deltaPct <= -3
                  ? "bg-[#ef402c]/80 dark:bg-rose-400/85"
                  : "bg-[#0155bf]/75 dark:bg-indigo-400/80";

            const tooltip = hasRackBelief
              ? `${item.ch}: ${pct}% holds (${deltaPct >= 0 ? "+" : ""}${deltaPct}% vs uniform, ${keptPct}% kept, ${item.unseen} unseen). Click for Tile Attention.`
              : `${item.ch}: ${pct}% chance opponent holds (${item.unseen} unseen). Click to view Tile Attention Map.`;

            return (
              <button
                key={item.idx}
                type="button"
                onClick={() => {
                  onSelectAttnTile(item.idx);
                  onOverlayModeChange("tile_attn");
                }}
                title={tooltip}
                className={`flex flex-col items-center p-1 rounded border transition-colors cursor-pointer ${
                  activeAttn
                    ? "bg-[#0155bf]/10 border-[#0155bf]/50 dark:bg-violet-500/20 dark:border-violet-400/60"
                    : item.unseen === 0
                      ? "bg-[#f8f8f7] border-[#ecece9] dark:bg-slate-900/30 dark:border-slate-800/40 opacity-35"
                      : "bg-[#f8f8f7] border-[#e2e2df] hover:border-[#0155bf]/40 dark:bg-slate-900/80 dark:border-slate-800 dark:hover:border-slate-600"
                }`}
              >
                <div className="w-full h-7 bg-[#ecece9] dark:bg-slate-800/80 rounded-sm overflow-hidden flex items-end">
                  <div
                    className={`w-full transition-all duration-200 ${barCls}`}
                    style={{ height: `${pct}%` }}
                  />
                </div>
                <span className="text-[10px] font-mono font-bold text-[#282828] dark:text-slate-200 mt-0.5 leading-none">
                  {item.ch}
                </span>
                <span className="text-[8px] font-mono leading-tight whitespace-nowrap text-[#676767] dark:text-slate-500">
                  {pct}%
                  {showDelta && (
                    <span
                      className={`ml-0.5 font-semibold ${
                        deltaPct > 0
                          ? "text-[#0e9972] dark:text-emerald-300"
                          : "text-[#bf2a1a] dark:text-rose-300"
                      }`}
                    >
                      {deltaPct > 0 ? `+${deltaPct}` : deltaPct}
                    </span>
                  )}
                </span>
              </button>
            );
          })}
        </div>

        {hasRackBelief && beliefData ? (
          <div className="space-y-1">
            {beliefData.topLeaves.length > 0 && (
              <div className="flex items-center gap-1.5 flex-wrap text-[10px]">
                <span className="text-[#676767] dark:text-slate-400 font-medium">
                  Likely kept ({beliefData.kKeep}):
                </span>
                {beliefData.topLeaves.map((lf) => (
                  <span
                    key={lf.rackStr}
                    className="px-1.5 py-0.5 rounded bg-white dark:bg-slate-950/70 border border-[#dededb] dark:border-slate-800 font-mono text-[#282828] dark:text-slate-200"
                  >
                    <span className="font-bold tracking-wider">{lf.rackStr}</span>{" "}
                    <span className="text-[#676767] dark:text-slate-400">
                      {(lf.prob * 100).toFixed(1)}%
                    </span>
                  </span>
                ))}
              </div>
            )}
            <p className="text-[10px] text-[#676767] dark:text-slate-500">
              After opp&apos;s <span className="font-mono font-semibold">{beliefData.lastOppMoveStr}</span>
              {" · "}
              ±delta vs. uniform prior{" · "}
              <span className="font-mono opacity-80">
                {Math.round(beliefData.latencyMs)}ms
                {beliefData.usedCounterfactualQ ? " · CF-Q" : ""}
              </span>
            </p>
          </div>
        ) : (
          <p className="text-[10px] text-[#676767] dark:text-slate-500 italic">
            {obs && obs.bagSize === 0
              ? "Bag is empty — all unseen tiles are deterministically on the opponent's rack."
              : manifest?.capabilities.rack_belief
                ? "Uniform unseen baseline (no kept leave from opponent's last turn yet). Click any tile above to inspect its board attention map."
                : "Uniform unseen baseline — Zeroberry-Belief v2 learned posterior plugs in here. Click any tile above to inspect its board attention map."}
          </p>
        )}
      </div>
    </div>
  );
};
