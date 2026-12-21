import type {
  AnalyzedTurn,
  CandidateMoveEval,
  ExactSolveInfo,
  MoveAnnotation,
  PlayerReviewStats,
} from "../engine/types";

/**
 * Exact match to zeroberry/models/qnet.py `compute_rank_score_from_wp`.
 * Normal regime (`|2*wp - 1| <= satThresh`): pure expected win probability `wp`.
 * Blowout regime (`|2*wp - 1| > satThresh`): tie-breaks saturated blowouts by spread.
 */
export function computeRankScore(
  wp: number,
  spreadPts: number,
  saturationThreshold = 0.94
): number {
  const spNorm = spreadPts / 100.0;
  const spSig = 1.0 / (1.0 + Math.exp(-spNorm));
  const hiThresh = 0.5 * (1.0 + saturationThreshold); // 0.97
  const loThresh = 0.5 * (1.0 - saturationThreshold); // 0.03

  if (wp > hiThresh) {
    return hiThresh + (1.0 - hiThresh) * wp + 0.02 * spSig;
  }
  if (wp < loThresh) {
    return loThresh * wp + 0.02 * (spSig - 1.0);
  }
  return wp;
}

function exactSpreadToWp(finalSpread: number): number {
  return finalSpread > 0 ? 1.0 : finalSpread < 0 ? 0.0 : 0.5;
}

/**
 * Classify a played move using Zeroberry's Strong evaluation (Lichess-style):
 *   - `!!` Brilliant: ΔWP <= 0.5% AND beats raw max-score Greedy by >= 4.0% WP
 *   - `!`  Best:      ΔWP <= 0.5% when alternatives have meaningful WP spread
 *   - ``   Good:      0.5% < ΔWP <= 2.0%
 *   - `?!` Inaccuracy: 2.0% < ΔWP <= 5.0%
 *   - `?`  Mistake:   5.0% < ΔWP <= 10.0%
 *   - `??` Blunder:   ΔWP > 10.0%
 *
 * Always compares moves on the SAME scale: either both via exact bag==0 endgame solve
 * (when completed for both best and played moves) or both via Zeroberry-AS modelWp/modelSpread.
 */
export function classifyMove(params: {
  bestMove: CandidateMoveEval | null;
  playedMove: CandidateMoveEval | null;
  greedyMove: CandidateMoveEval | null;
  candidates: CandidateMoveEval[];
  exactSolve?: ExactSolveInfo | null;
  isPhony?: boolean;
  isUnrated?: boolean;
  useSearchWp?: boolean;
}): { annotation: MoveAnnotation; wpLoss: number; spreadLoss: number } {
  const { bestMove, playedMove, greedyMove, candidates, exactSolve, isPhony, isUnrated, useSearchWp } = params;
  if (isPhony) {
    return { annotation: "phony", wpLoss: 0, spreadLoss: 0 };
  }
  if (isUnrated || !playedMove || !bestMove) {
    return { annotation: "unrated", wpLoss: 0, spreadLoss: 0 };
  }

  const getWp = (c: CandidateMoveEval): number => (useSearchWp ? c.wp : c.modelWp);
  const getSpread = (c: CandidateMoveEval): number => (useSearchWp ? c.spread : c.modelSpread);

  // Sort top-K candidates on a consistent scale (either searched WP or AS modelWp).
  const topModelWps = candidates
    .slice(0, Math.min(8, candidates.length))
    .map(getWp)
    .sort((a, b) => b - a);
  const topModelWp = topModelWps[0] ?? getWp(bestMove);
  const secondModelWp = topModelWps.length > 1 ? topModelWps[1] : topModelWp;
  const fourthModelWp =
    topModelWps.length > 3
      ? topModelWps[3]
      : topModelWps[topModelWps.length - 1] ?? topModelWp;
  const hasMeaningfulSpread =
    topModelWp - secondModelWp >= 0.01 || topModelWp - fourthModelWp >= 0.025;

  let wpLoss: number;
  let spreadLoss: number;

  if (exactSolve?.isExact && playedMove.moveIdx === exactSolve.moveIdx) {
    // Player found the exact optimal bag==0 move
    wpLoss = 0;
    spreadLoss = 0;
  } else if (
    exactSolve?.isExact &&
    exactSolve.actualValid &&
    exactSolve.actualFinalSpread != null
  ) {
    // Apples-to-apples exact endgame comparison for both best and played moves
    const bestExactWp = exactSpreadToWp(exactSolve.finalSpread);
    const playedExactWp = exactSpreadToWp(exactSolve.actualFinalSpread);
    wpLoss = Math.max(0, bestExactWp - playedExactWp);
    spreadLoss = Math.max(0, exactSolve.finalSpread - exactSolve.actualFinalSpread);
  } else {
    // Apples-to-apples comparison (searched WP when searched, otherwise AS modelWp)
    wpLoss = Math.max(0, getWp(bestMove) - getWp(playedMove));
    spreadLoss = Math.max(0, getSpread(bestMove) - getSpread(playedMove));
  }

  if (wpLoss <= 0.005) {
    const greedyModelWp = greedyMove ? getWp(greedyMove) : getWp(playedMove);
    const beatsGreedyBy = getWp(playedMove) - greedyModelWp;
    if (beatsGreedyBy >= 0.04 && playedMove.moveIdx !== greedyMove?.moveIdx) {
      return { annotation: "!!", wpLoss, spreadLoss };
    }
    if (hasMeaningfulSpread) {
      return { annotation: "!", wpLoss, spreadLoss };
    }
    return { annotation: "", wpLoss, spreadLoss };
  }
  if (wpLoss <= 0.02) {
    return { annotation: "", wpLoss, spreadLoss };
  }
  if (wpLoss <= 0.05) {
    return { annotation: "?!", wpLoss, spreadLoss };
  }
  if (wpLoss <= 0.1) {
    return { annotation: "?", wpLoss, spreadLoss };
  }
  return { annotation: "??", wpLoss, spreadLoss };
}

/**
 * Compute per-player accuracy summary over analyzed turns.
 * Smooth exponential accuracy curve: 0% avg WP loss -> 100%, 2% -> 90.5%, 5% -> 77.9%, 10% -> 60.7%.
 */
export function computePlayerStats(
  turns: AnalyzedTurn[],
  playerIndex: 0 | 1,
  name: string,
  finalScore: number
): PlayerReviewStats {
  const counts: Record<Exclude<MoveAnnotation, "phony" | "unrated">, number> = {
    "!!": 0,
    "!": 0,
    "": 0,
    "?!": 0,
    "?": 0,
    "??": 0,
  };
  let sumLoss = 0;
  let ratedTurns = 0;

  for (const t of turns) {
    if (t.playerIndex !== playerIndex) continue;
    if (t.annotation === "phony" || t.annotation === "unrated") continue;
    counts[t.annotation]++;
    sumLoss += t.wpLoss;
    ratedTurns++;
  }

  const avgLoss = ratedTurns > 0 ? sumLoss / ratedTurns : 0;
  const accuracyPct =
    ratedTurns > 0 ? Math.max(0, Math.min(100, 100 * Math.exp(-5.0 * avgLoss))) : 100;

  return {
    playerIndex,
    name,
    finalScore,
    turns: ratedTurns,
    accuracyPct: Number(accuracyPct.toFixed(1)),
    avgWpLossPct: Number((avgLoss * 100).toFixed(2)),
    counts,
  };
}

export function annotationMeta(ann: MoveAnnotation): {
  label: string;
  short: string;
  colorClass: string;
  badgeClass: string;
} {
  switch (ann) {
    case "!!":
      return {
        label: "Brilliant",
        short: "!!",
        colorClass: "text-[#0155bf] dark:text-cyan-300",
        badgeClass:
          "bg-[#0155bf]/10 text-[#0155bf] border-[#0155bf]/30 dark:bg-cyan-500/20 dark:text-cyan-200 dark:border-cyan-400/40",
      };
    case "!":
      return {
        label: "Best",
        short: "!",
        colorClass: "text-[#0e9972] dark:text-emerald-300",
        badgeClass:
          "bg-[#0e9972]/10 text-[#0e9972] border-[#0e9972]/30 dark:bg-emerald-500/20 dark:text-emerald-200 dark:border-emerald-400/40",
      };
    case "?!":
      return {
        label: "Inaccuracy",
        short: "?!",
        colorClass: "text-[#945904] dark:text-amber-300",
        badgeClass:
          "bg-[#f7a224]/15 text-[#945904] border-[#d2820c]/35 dark:bg-amber-500/20 dark:text-amber-200 dark:border-amber-400/40",
      };
    case "?":
      return {
        label: "Mistake",
        short: "?",
        colorClass: "text-[#c2410c] dark:text-orange-300",
        badgeClass:
          "bg-orange-500/12 text-[#b44309] border-orange-500/35 dark:bg-orange-500/20 dark:text-orange-200 dark:border-orange-400/40",
      };
    case "??":
      return {
        label: "Blunder",
        short: "??",
        colorClass: "text-[#bf2a1a] dark:text-rose-300",
        badgeClass:
          "bg-[#ef402c]/12 text-[#bf2a1a] border-[#ef402c]/35 dark:bg-rose-500/20 dark:text-rose-200 dark:border-rose-400/40",
      };
    case "phony":
      return {
        label: "Phony",
        short: "✕",
        colorClass: "text-fuchsia-700 dark:text-fuchsia-300",
        badgeClass:
          "bg-fuchsia-500/12 text-fuchsia-700 border-fuchsia-500/30 dark:bg-fuchsia-500/20 dark:text-fuchsia-200 dark:border-fuchsia-400/40",
      };
    case "unrated":
      return {
        label: "Unrated",
        short: "—",
        colorClass: "text-[#676767] dark:text-slate-400",
        badgeClass:
          "bg-[#f3f3f2] text-[#676767] border-[#d4d4d1] dark:bg-slate-800/70 dark:text-slate-400 dark:border-slate-700/60",
      };
    default:
      return {
        label: "Good",
        short: "",
        colorClass: "text-[#504945] dark:text-slate-300",
        badgeClass:
          "bg-[#f3f3f2] text-[#504945] border-[#d4d4d1] dark:bg-slate-700/40 dark:text-slate-300 dark:border-slate-600/40",
      };
  }
}

