export interface TocItem {
  id: string;
  label: string;
  children?: TocItem[];
  dividerBefore?: boolean;
}

export interface ReportMeta {
  slug: "v1-self-play" | "fast-search";
  number: string;
  title: string;
  pageTitle: string;
  subtitle: string;
  description: string;
  summary: string;
  kicker: string;
  date: string;
  isoDate: string;
  topics: string;
  ogImage: string;
  ogImageAlt: string;
  published: boolean;
  hasKaTeX: boolean;
  hasDiagramInspector?: boolean;
  footerLeft: string;
  footerRight: string;
  toc: TocItem[];
}

export const SITE_URL = "https://zeroberry.jezng.com";

export const REPORTS: ReportMeta[] = [
  {
    slug: "v1-self-play",
    number: "01",
    title: "Zeroberry: A Zero-Prior Neural Engine for Crossword Board Games",
    pageTitle: "Zeroberry — A Zero-Prior Neural Engine for Crossword Board Games",
    subtitle: "What I learned building an AlphaZero-style self-play AI",
    description:
      "How Zeroberry beat Macondo's BestBot + infer from pure self-play using two-stage after-state Transformers, Common Random Numbers distillation, learned rack belief, and Empirical-Bayes shrinkage.",
    summary:
      "Two-stage after-state Transformers, Common Random Numbers distillation, learned opponent rack belief, and split-half Empirical-Bayes shrinkage—beating Macondo's BestBot + infer from pure self-play.",
    kicker: "Technical Report",
    date: "December 2026",
    isoDate: "2026-12-20",
    topics: "Architecture, Self-Play & Search",
    ogImage: "/reports/v1-self-play/og-card.png",
    ogImageAlt:
      "Zeroberry Technical Report 01: A Zero-Prior Neural Engine for Crossword Board Games — 51.6% vs BestBot + infer from pure self-play.",
    published: true,
    hasKaTeX: true,
    hasDiagramInspector: true,
    footerLeft: "Zeroberry · Technical Report",
    footerRight: "Strictly zero-prior self-play",
    toc: [
      { id: "intro", label: "Introduction" },
      {
        id: "architecture",
        label: "Two-Stage Architecture",
        children: [
          { id: "board-tokens", label: "Board as 253 Tokens" },
          { id: "stage1-q", label: "Stage 1: Zeroberry-Q" },
          { id: "stage2-as", label: "Stage 2: Zeroberry-AS" },
          { id: "decision", label: "From Win % to Full Play" },
        ],
      },
      {
        id: "variance-reduction",
        label: "Breaking the Variance Wall",
        children: [
          { id: "ladder-plateau", label: "Dense Supervision" },
          { id: "ladder-crn", label: "Common Random Numbers" },
        ],
      },
      {
        id: "flywheel-calibration",
        label: "Flywheel, Calibration & Horizon",
        children: [
          { id: "ladder-as-flywheel", label: "After-States & Flywheel" },
          { id: "ladder-calibration", label: "Outcome Calibration" },
          { id: "ladder-horizon", label: "The 2-Ply Teacher Ceiling" },
        ],
      },
      {
        id: "search-and-belief",
        label: "Search, Belief & Shrinkage",
        children: [
          { id: "search-exact-eg", label: "Lookahead & Exact Endgames" },
          { id: "search-rack-belief", label: "Learned Rack Belief" },
          { id: "search-calibration", label: "Empirical-Bayes Shrinkage" },
        ],
      },
      { id: "future-work", label: "What Comes Next", dividerBefore: true },
      { id: "appendix-belief-dp", label: "Appendix: Rack-Belief DP" },
    ],
  },
  {
    slug: "fast-search",
    number: "02",
    title: "Making Neural Search Fast on Consumer Hardware",
    pageTitle: "Making Neural Search Fast on Consumer Hardware — Zeroberry",
    subtitle:
      "Cutting Zeroberry's median move time from 87 seconds to 5.7 seconds on a $599 Apple M4 Mac Mini—without giving up playing strength",
    description:
      "How we sped up Zeroberry's neural search 15.2x median (87.3s to 5.7s) on a $599 Apple M4 Mac Mini using learned screening surrogates, asymmetric distillation, GPU + ANE co-scheduling, and exact branch-and-bound.",
    summary:
      "Learned screening surrogates, asymmetric rollout distillation, Apple Silicon GPU and Neural Engine co-scheduling, exact branch-and-bound pruning, and hardware-deterministic endgame budgets.",
    kicker: "Technical Report · Draft",
    date: "December 2026",
    isoDate: "2026-12-21",
    topics: "Systems, Inference & Profiling",
    ogImage: "/reports/og-reports.png",
    ogImageAlt:
      "Zeroberry Technical Report 02: Making Neural Search Fast on Consumer Hardware — 87.3s to 5.7s median on a base Apple M4 Mac Mini.",
    published: false,
    hasKaTeX: true,
    hasDiagramInspector: false,
    footerLeft: "Zeroberry · Technical Report (Draft)",
    footerRight: "Strictly zero-prior self-play",
    toc: [
      { id: "intro", label: "Introduction" },
      {
        id: "algorithmic-cuts",
        label: "Eliminating 70% of FLOPs",
        children: [
          { id: "cached-vleaf", label: "Learned Screening Surrogate" },
          { id: "asymmetric-distill", label: "Asymmetric Distillation" },
        ],
      },
      { id: "mps-bottlenecks", label: "Apple Silicon GPU Cliffs" },
      {
        id: "heterogeneous-ane",
        label: "Putting the Whole SoC to Work",
        children: [
          { id: "ane-layout", label: "ANE-Native Transformers" },
          { id: "gil-overlap", label: "Escaping the GIL & Pipelining" },
        ],
      },
      {
        id: "exact-and-discipline",
        label: "Exact Solvers & Proxy Traps",
        children: [
          { id: "bnb-det", label: "Branch-and-Bound & Determinism" },
          { id: "proxy-traps", label: "When Proxy Wins Invert" },
        ],
      },
      { id: "next", label: "What Comes Next", dividerBefore: true },
    ],
  },
];

export function getPublishedReports(): ReportMeta[] {
  return REPORTS.filter((r) => r.published);
}

export function getVisibleReports(): ReportMeta[] {
  return REPORTS.filter((r) => import.meta.env.DEV || r.published);
}
