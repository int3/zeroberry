import React, { useRef, useState } from "react";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  FileText,
  Link2,
  Square,
  Trophy,
  Upload,
  Zap,
} from "lucide-react";
import { annotationMeta } from "../analyzer/classify";
import { CURATED_GAMES, type CuratedGame } from "../data/games";
import { formatBackendLabel, type AnalyzedTurn, type GameAnalysisReport } from "../engine/types";

export interface FullGameSearchProgress {
  donePlies: number;
  totalPlies: number;
  currentPly: number;
  startedAtMs: number;
  turnStage?: string;
  turnDetail?: string;
}

function formatDurationShort(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}m${rem.toString().padStart(2, "0")}s`;
}

interface GameAnalyzerPanelProps {
  selectedCuratedId: string | null;
  onSelectCurated: (game: CuratedGame) => void;
  onAnalyzeCustomGcg: (gcgText: string) => void;
  analyzing: boolean;
  progress: { done: number; total: number } | null;
  report: GameAnalysisReport | null;
  streamingTurns: AnalyzedTurn[];
  selectedPly: number; // 0 = start, 1..N = turn ply
  onSelectPly: (ply: number) => void;
  viewAfterMove: boolean;
  onToggleViewAfterMove: (v: boolean) => void;
  onCopyLink: () => Promise<boolean>;
  canShareLink: boolean;
  error: string | null;
  fullGameSearchBusy?: boolean;
  fullGameProgress?: FullGameSearchProgress | null;
  fullSearchedCount?: number;
  fullSearchTotal?: number;
  searchBusy?: boolean;
  onRunFullGameSearch?: () => void;
  onCancelFullGameSearch?: () => void;
}

export const GameAnalyzerPanel: React.FC<GameAnalyzerPanelProps> = ({
  selectedCuratedId,
  onSelectCurated,
  onAnalyzeCustomGcg,
  analyzing,
  progress,
  report,
  streamingTurns,
  selectedPly,
  onSelectPly,
  viewAfterMove,
  onToggleViewAfterMove,
  onCopyLink,
  canShareLink,
  error,
  fullGameSearchBusy = false,
  fullGameProgress = null,
  fullSearchedCount = 0,
  fullSearchTotal,
  searchBusy = false,
  onRunFullGameSearch,
  onCancelFullGameSearch,
}) => {
  const [showPaste, setShowPaste] = useState(false);
  const [pasteText, setPasteText] = useState("");
  const [copied, setCopied] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const turns = report?.turns ?? streamingTurns;
  const maxPly = turns.length;

  const selectedCurated = CURATED_GAMES.find((g) => g.id === selectedCuratedId) ?? null;

  return (
    <div className="space-y-3">
      {/* Game Selector Card */}
      <div className="bg-[#f8f8f7] dark:bg-slate-900/80 border border-[#dededb] dark:border-slate-800 rounded-xl p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-1.5 text-xs font-bold text-[#282828] dark:text-slate-100">
            <Trophy className="w-4 h-4 text-[#d2820c] dark:text-amber-400" />
            Championship NWL23 Games
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={!canShareLink}
              onClick={() => {
                void onCopyLink().then((ok) => {
                  if (!ok) return;
                  setCopied(true);
                  window.setTimeout(() => setCopied(false), 1800);
                });
              }}
              title={
                canShareLink
                  ? "Copy shareable deep link to this game & ply"
                  : "Game is too large to encode in a URL"
              }
              className={`px-2.5 py-1 rounded-md text-[11px] font-medium inline-flex items-center gap-1 border cursor-pointer disabled:opacity-40 transition-colors ${
                copied
                  ? "bg-[#0e9972]/12 text-[#0e9972] border-[#0e9972]/35 dark:bg-emerald-500/20 dark:text-emerald-200 dark:border-emerald-400/50"
                  : "bg-white hover:bg-[#f3f3f2] text-[#282828] border-[#d8d8d5] dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-200 dark:border-slate-700"
              }`}
            >
              {copied ? <Check className="w-3 h-3" /> : <Link2 className="w-3 h-3" />}
              {copied ? "Copied" : "Share"}
            </button>
            <button
              type="button"
              onClick={() => setShowPaste((v) => !v)}
              className="px-2.5 py-1 rounded-md bg-white hover:bg-[#f3f3f2] text-[#282828] border-[#d8d8d5] dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-200 text-[11px] font-medium inline-flex items-center gap-1 border dark:border-slate-700 cursor-pointer"
            >
              <FileText className="w-3 h-3" />
              Paste .gcg
            </button>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="px-2.5 py-1 rounded-md bg-white hover:bg-[#f3f3f2] text-[#282828] border-[#d8d8d5] dark:bg-slate-800 dark:hover:bg-slate-700 dark:text-slate-200 text-[11px] font-medium inline-flex items-center gap-1 border dark:border-slate-700 cursor-pointer"
            >
              <Upload className="w-3 h-3" />
              Upload .gcg
            </button>
            <input
              ref={fileRef}
              type="file"
              accept=".gcg,.txt"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (!file) return;
                file.text().then((txt) => onAnalyzeCustomGcg(txt));
                e.target.value = "";
              }}
            />
          </div>
        </div>

        <select
          value={selectedCuratedId ?? ""}
          onChange={(e) => {
            const g = CURATED_GAMES.find((x) => x.id === e.target.value);
            if (g) onSelectCurated(g);
          }}
          className="w-full rounded-lg bg-white dark:bg-slate-950 border border-[#d6d6d2] dark:border-slate-700 px-2.5 py-2 text-xs text-[#282828] dark:text-slate-100 focus:outline-none focus:border-[#0155bf] dark:focus:border-indigo-400"
        >
          <option value="" disabled>
            Select a curated North American championship game…
          </option>
          {CURATED_GAMES.map((g) => (
            <option key={g.id} value={g.id}>
              {g.title} ({g.finalScore[0]}–{g.finalScore[1]}) · {g.year}
            </option>
          ))}
        </select>

        {selectedCurated && (
          <div className="rounded-lg bg-white dark:bg-slate-950/60 border border-[#e5e5e2] dark:border-slate-800/80 px-2.5 py-2 text-[11px] space-y-1">
            <div className="text-[#504945] dark:text-slate-300">{selectedCurated.summary}</div>
            <div className="flex flex-wrap gap-1 pt-0.5">
              {selectedCurated.highlights.map((h) => (
                <span
                  key={h}
                  className="px-1.5 py-0.5 rounded bg-[#0155bf]/8 text-[#0155bf] border border-[#0155bf]/20 dark:bg-indigo-500/15 dark:text-indigo-200 dark:border-indigo-500/25 font-mono text-[10px]"
                >
                  {h}
                </span>
              ))}
            </div>
          </div>
        )}

        {showPaste && (
          <div className="space-y-2 pt-1">
            <textarea
              value={pasteText}
              onChange={(e) => setPasteText(e.target.value)}
              rows={5}
              placeholder="Paste raw .gcg transcript here (#player1 ..., >Player: RACK POS WORD +SCORE CUM)..."
              className="w-full rounded-lg bg-white dark:bg-slate-950 border border-[#d6d6d2] dark:border-slate-700 p-2 font-mono text-[11px] text-[#282828] dark:text-slate-200 focus:outline-none focus:border-[#0155bf] dark:focus:border-indigo-400"
            />
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowPaste(false)}
                className="px-2.5 py-1 rounded-md bg-[#f3f3f2] text-[#504945] dark:bg-slate-800 dark:text-slate-300 text-xs cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={!pasteText.trim()}
                onClick={() => {
                  onAnalyzeCustomGcg(pasteText);
                  setShowPaste(false);
                }}
                className="px-3 py-1 rounded-md bg-[#0155bf] hover:bg-[#0147a0] dark:bg-indigo-600 dark:hover:bg-indigo-500 disabled:opacity-40 text-white text-xs font-semibold cursor-pointer"
              >
                Analyze .gcg
              </button>
            </div>
          </div>
        )}

        {/* Analysis progress bar */}
        {analyzing && progress && (
          <div className="space-y-1">
            <div className="flex justify-between text-[11px] text-[#0155bf] dark:text-indigo-300">
              <span>Analyzing game with Zeroberry…</span>
              <span className="font-mono">
                {progress.done} / {progress.total} turns
              </span>
            </div>
            <div className="w-full h-1.5 bg-[#e5e5e2] dark:bg-slate-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-[#0155bf] to-[#0e9972] dark:from-indigo-500 dark:to-emerald-400 transition-all duration-150"
                style={{
                  width: `${progress.total > 0 ? (progress.done / progress.total) * 100 : 0}%`,
                }}
              />
            </div>
          </div>
        )}

        {/* Full-Game Full Search (v1.1) opt-in control & progress */}
        {!analyzing && report && onRunFullGameSearch && (
          fullGameSearchBusy && fullGameProgress ? (
            <div className="rounded-lg bg-[#0e9972]/8 dark:bg-emerald-500/10 border border-[#0e9972]/30 dark:border-emerald-400/30 px-2.5 py-2 space-y-1.5">
              <div className="flex items-center justify-between gap-2 text-[11px] font-mono text-[#0b7a5a] dark:text-emerald-200">
                <span className="truncate font-semibold">
                  Full-Game v1.1 · Ply {fullGameProgress.currentPly}/{report.turns.length} ({fullGameProgress.donePlies}/{fullGameProgress.totalPlies} done)
                </span>
                <div className="flex items-center gap-2 shrink-0">
                  {(() => {
                    const elapsedSec = (Date.now() - fullGameProgress.startedAtMs) / 1000;
                    const etaStr =
                      fullGameProgress.donePlies > 0 && fullGameProgress.donePlies < fullGameProgress.totalPlies
                        ? ` · ~${formatDurationShort(
                            (elapsedSec / fullGameProgress.donePlies) *
                              (fullGameProgress.totalPlies - fullGameProgress.donePlies)
                          )} left`
                        : "";
                    return (
                      <span className="text-[10px]">
                        {formatDurationShort(elapsedSec)}
                        {etaStr}
                      </span>
                    );
                  })()}
                  {onCancelFullGameSearch && (
                    <button
                      type="button"
                      onClick={onCancelFullGameSearch}
                      className="px-1.5 py-0.5 rounded bg-[#ef402c]/12 text-[#bf2a1a] border border-[#ef402c]/35 dark:bg-rose-500/20 dark:text-rose-200 dark:border-rose-400/40 text-[10px] font-sans font-semibold inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Square className="w-2.5 h-2.5 fill-current" />
                      Cancel
                    </button>
                  )}
                </div>
              </div>
              {fullGameProgress.turnStage && (
                <div className="text-[10px] font-mono text-[#504945] dark:text-slate-300 truncate">
                  {fullGameProgress.turnStage}
                  {fullGameProgress.turnDetail ? ` · ${fullGameProgress.turnDetail}` : ""}
                </div>
              )}
              <div className="w-full h-1.5 bg-[#dededb] dark:bg-slate-800 rounded-full overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-[#0155bf] to-[#0e9972] dark:from-indigo-400 dark:to-emerald-400 transition-all duration-200"
                  style={{
                    width: `${
                      fullGameProgress.totalPlies > 0
                        ? Math.max(3, (fullGameProgress.donePlies / fullGameProgress.totalPlies) * 100)
                        : 3
                    }%`,
                  }}
                />
              </div>
            </div>
          ) : (
            <div className="flex items-center justify-between gap-2 flex-wrap pt-0.5">
              <span className="text-[11px] text-[#676767] dark:text-slate-400 font-mono">
                {fullSearchedCount > 0
                  ? `Full v1.1 searched: ${fullSearchedCount}/${fullSearchTotal ?? report.turns.length} turns`
                  : `${report.turns.length} turns analyzed`}
              </span>
              <button
                type="button"
                disabled={searchBusy || fullSearchedCount >= (fullSearchTotal ?? report.turns.length)}
                onClick={onRunFullGameSearch}
                title="Run literal Full Zeroberry v1.1 search on every turn in this game (streams ply-by-ply; can take ~20–35 min in WebGPU, cancellable anytime)"
                className="px-2.5 py-1 rounded-md bg-[#0e9972]/10 hover:bg-[#0e9972]/20 text-[#0b7a5a] border border-[#0e9972]/35 dark:bg-emerald-500/15 dark:hover:bg-emerald-500/25 dark:text-emerald-200 dark:border-emerald-400/35 disabled:opacity-40 text-[11px] font-semibold inline-flex items-center gap-1 cursor-pointer transition-colors"
              >
                <Zap className="w-3 h-3" />
                {fullSearchedCount >= (fullSearchTotal ?? report.turns.length)
                  ? "Full-Game v1.1 Complete"
                  : fullSearchedCount > 0
                    ? "Resume Full-Game Search (v1.1)"
                    : "Analyze Full Game (v1.1)"}
              </button>
            </div>
          )
        )}

        {error && (
          <div className="rounded-lg bg-[#ef402c]/10 border border-[#ef402c]/35 dark:bg-rose-500/15 dark:border-rose-500/40 px-2.5 py-2 text-xs text-[#bf2a1a] dark:text-rose-200">
            {error}
          </div>
        )}
      </div>

      {/* Player Accuracy Summary Cards (fixed-height slot to prevent layout shift during streaming) */}
      <div className="grid grid-cols-2 gap-2 min-h-[100px]">
        {report
          ? report.playerStats.map((ps) => (
              <div
                key={ps.playerIndex}
                className="bg-[#f8f8f7] dark:bg-slate-900/80 border border-[#dededb] dark:border-slate-800 rounded-xl p-2.5 space-y-1.5"
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-bold text-[#282828] dark:text-slate-100 truncate">
                    {ps.name}
                  </span>
                  <span className="text-sm font-mono font-extrabold text-[#282828] dark:text-white">
                    {ps.finalScore}
                  </span>
                </div>
                <div className="flex items-baseline justify-between">
                  <span className="text-lg font-extrabold text-[#0e9972] dark:text-emerald-300 font-mono">
                    {ps.accuracyPct.toFixed(1)}%
                  </span>
                  <span className="text-[10px] text-[#676767] dark:text-slate-400 font-mono">
                    -{ps.avgWpLossPct.toFixed(2)}% WP/mv
                  </span>
                </div>
                <div className="flex flex-wrap gap-1 text-[10px] font-mono">
                  {(["!!", "!", "?!", "?", "??"] as const).map((sym) => {
                    const cnt = ps.counts[sym];
                    const meta = annotationMeta(sym);
                    return (
                      <span
                        key={sym}
                        className={`px-1.5 py-0.5 rounded border ${
                          cnt > 0
                            ? meta.badgeClass
                            : "bg-white text-[#969696] border-[#e7e7e4] dark:bg-slate-950/50 dark:text-slate-600 dark:border-slate-800/60"
                        }`}
                        title={meta.label}
                      >
                        {sym} {cnt}
                      </span>
                    );
                  })}
                </div>
              </div>
            ))
          : [0, 1].map((idx) => (
              <div
                key={idx}
                className="bg-[#f8f8f7] dark:bg-slate-900/50 border border-[#e5e5e2] dark:border-slate-800/70 rounded-xl p-2.5 flex flex-col justify-between"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#676767] dark:text-slate-500">
                    {selectedCurated?.players[idx] ?? `Player ${idx + 1}`}
                  </span>
                  <span className="text-sm font-mono text-[#969696] dark:text-slate-600">—</span>
                </div>
                <div className="text-[11px] text-[#676767] dark:text-slate-500">
                  {analyzing ? "Computing accuracy…" : "Ready to analyze"}
                </div>
              </div>
            ))}
      </div>

      {/* Annotated Move List */}
      <div className="bg-[#f8f8f7] dark:bg-slate-900/80 border border-[#dededb] dark:border-slate-800 rounded-xl p-3 flex flex-col gap-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => onSelectPly(0)}
              disabled={selectedPly <= 0}
              className="p-1 rounded bg-white hover:bg-[#f3f3f2] border border-[#dcdcd8] dark:border-transparent dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-35 text-[#282828] dark:text-slate-200 cursor-pointer"
              title="Start (Home)"
            >
              <ChevronsLeft className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onSelectPly(Math.max(0, selectedPly - 1))}
              disabled={selectedPly <= 0}
              className="p-1 rounded bg-white hover:bg-[#f3f3f2] border border-[#dcdcd8] dark:border-transparent dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-35 text-[#282828] dark:text-slate-200 cursor-pointer"
              title="Previous turn (←)"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <span className="text-[11px] font-mono text-[#504945] dark:text-slate-300 px-1.5">
              Ply {selectedPly}/{maxPly}
            </span>
            <button
              type="button"
              onClick={() => onSelectPly(Math.min(maxPly, selectedPly + 1))}
              disabled={selectedPly >= maxPly}
              className="p-1 rounded bg-white hover:bg-[#f3f3f2] border border-[#dcdcd8] dark:border-transparent dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-35 text-[#282828] dark:text-slate-200 cursor-pointer"
              title="Next turn (→)"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onSelectPly(maxPly)}
              disabled={selectedPly >= maxPly}
              className="p-1 rounded bg-white hover:bg-[#f3f3f2] border border-[#dcdcd8] dark:border-transparent dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-35 text-[#282828] dark:text-slate-200 cursor-pointer"
              title="End (End)"
            >
              <ChevronsRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="flex items-center gap-1 bg-[#f3f3f2] dark:bg-slate-950/70 p-0.5 rounded-md border border-[#dededb] dark:border-slate-800 text-[10px]">
            <button
              type="button"
              onClick={() => onToggleViewAfterMove(false)}
              className={`px-1.5 py-0.5 rounded cursor-pointer ${
                !viewAfterMove
                  ? "bg-[#0155bf] text-white dark:bg-indigo-500/30 dark:text-indigo-100 font-semibold"
                  : "text-[#676767] dark:text-slate-400"
              }`}
            >
              Pre-Move
            </button>
            <button
              type="button"
              onClick={() => onToggleViewAfterMove(true)}
              className={`px-1.5 py-0.5 rounded cursor-pointer ${
                viewAfterMove
                  ? "bg-[#0155bf] text-white dark:bg-indigo-500/30 dark:text-indigo-100 font-semibold"
                  : "text-[#676767] dark:text-slate-400"
              }`}
            >
              Post-Move
            </button>
          </div>
        </div>

        <div className="h-[280px] overflow-y-auto divide-y divide-[#ecece9] dark:divide-slate-800/60 rounded-lg border border-[#dededb] dark:border-slate-800 bg-white dark:bg-slate-950/60">
          {turns.map((t) => {
            const active = selectedPly === t.ply;
            const meta = annotationMeta(t.annotation);
            return (
              <button
                key={t.ply}
                type="button"
                onClick={() => onSelectPly(t.ply)}
                className={`w-full px-2.5 py-1.5 text-left flex items-center justify-between gap-2 text-xs transition-colors cursor-pointer ${
                  active
                    ? "bg-[#0155bf]/10 dark:bg-indigo-500/25"
                    : "hover:bg-[#f3f3f2] dark:hover:bg-slate-800/60"
                }`}
              >
                <div className="flex items-center gap-2 min-w-0">
                  <span className="font-mono text-[10px] text-[#676767] dark:text-slate-500 w-5 shrink-0">
                    {t.ply}.
                  </span>
                  <span
                    className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                      t.playerIndex === 0
                        ? "bg-[#0e9972] dark:bg-emerald-400"
                        : "bg-[#ef402c] dark:bg-rose-400"
                    }`}
                  />
                  <span className="font-mono text-[10px] text-[#676767] dark:text-slate-400 w-14 shrink-0 truncate">
                    {t.rack}
                  </span>
                  <span className="font-mono font-semibold text-[#282828] dark:text-slate-100 truncate">
                    {t.playedMoveStr}
                  </span>
                  {meta.short && (
                    <span
                      className={`px-1 py-0.2 rounded border text-[10px] font-bold shrink-0 ${meta.badgeClass}`}
                    >
                      {meta.short}
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-2 shrink-0 font-mono text-[11px]">
                  <span className="text-[#282828] dark:text-slate-300">+{t.playedScore}</span>
                  <span className="text-[#676767] dark:text-slate-500 w-14 text-right">
                    {t.cumScore0After}–{t.cumScore1After}
                  </span>
                </div>
              </button>
            );
          })}
          {turns.length === 0 && !analyzing && (
            <div className="py-6 text-center text-xs text-[#676767] dark:text-slate-500">
              Select a championship game or paste a .gcg file to run full-game review.
            </div>
          )}
        </div>

        {report && (
          <div className="text-[10px] text-[#676767] dark:text-slate-500 flex justify-between font-mono">
            <span>
              Analyzed {report.turns.length} turns in {(report.totalLatencyMs / 1000).toFixed(2)}s
            </span>
            <span>Backend: {formatBackendLabel(report.backend)}</span>
          </div>
        )}
      </div>
    </div>
  );
};
