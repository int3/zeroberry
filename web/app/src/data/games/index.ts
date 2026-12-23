import g00 from "./00_schoenbrun_richards_2013_trigo.gcg?raw";
import g01 from "./01_richards_peltier_56313.gcg?raw";
import g02 from "./02_johnson_richards_55430.gcg?raw";
import g03 from "./03_meller_krafchick_62035.gcg?raw";
import g04 from "./04_anderson_krafchick_55268.gcg?raw";
import g05 from "./05_sokol_meller_48356.gcg?raw";
import g06 from "./06_sokol_smylie_49174.gcg?raw";
import g08 from "./08_bassett_bouchard_weinstein_19440.gcg?raw";
import g09 from "./09_smylie_sherman_44068.gcg?raw";
import g10 from "./10_walton_sokol_48349.gcg?raw";

export interface CuratedGame {
  id: string;
  title: string;
  players: [string, string];
  finalScore: [number, number];
  event: string;
  year: number;
  summary: string;
  highlights: string[];
  gcg: string;
}

export const CURATED_GAMES: CuratedGame[] = [
  {
    id: "schoenbrun-richards-2013-trigo",
    title: "Ben Schoenbrun vs. Nigel Richards (TRIGO)",
    players: ["Ben Schoenbrun", "Nigel Richards"],
    finalScore: [375, 424],
    event: "2013 National Scrabble Championship, Rd 16",
    year: 2013,
    summary:
      "One of Scrabble's most famous pre-endgame plays: at ply 22 (bag 6), Nigel Richards passes up 75-point bingos to play quiet 15B TRIGO (+9), setting up an 82-point THrEAPER out-bingo.",
    highlights: ["VINTAGE +84", "FLYBOATS +48", "15B TRIGO +9", "THrEAPER +82"],
    gcg: g00,
  },
  {
    id: "johnson-richards-55430",
    title: "Mike Johnson vs. Nigel Richards (ALLETEN)",
    players: ["Mike Johnson", "Nigel Richards"],
    finalScore: [412, 495],
    event: "Word Cup 2025, Round 11 (NWL23)",
    year: 2025,
    summary:
      "Nigel Richards pairs a bold 10K Q(U)IZ (+42) and double-blank MaCA(B)REr (+98) with a clinical ply 22 pre-endgame exchange (-EELLT from ALLETEN at bag 7).",
    highlights: ["10K Q(U)IZ +42", "MaCA(B)REr +98", "ALLETEN -EELLT", "ENTAILE(D) +77"],
    gcg: g02,
  },
  {
    id: "richards-peltier-56313",
    title: "Nigel Peltier vs. Nigel Richards",
    players: ["Nigel Peltier", "Nigel Richards"],
    finalScore: [457, 417],
    event: "North American Expert Match (NWL23)",
    year: 2024,
    summary:
      "Five-time North American Champion Nigel Richards battles Nigel Peltier through a double-blank ECOZONES (+98) and a 70-point ANOINTED endgame out-play.",
    highlights: ["DAUNDER +71", "CLEANEST +84", "ECOZONES +98", "ANOINTED +70"],
    gcg: g01,
  },
  {
    id: "meller-krafchick-62035",
    title: "Mack Meller vs. Joey Krafchick",
    players: ["Mack Meller", "Joey Krafchick"],
    finalScore: [458, 404],
    event: "North American Championship Circuit (NWL23)",
    year: 2025,
    summary:
      "Two-time North American Champion Mack Meller opens vertically with H7 JEFE in a crisp four-bingo shootout capped by HOAXERS (+94).",
    highlights: ["NIMBLEST +86", "ARGONAUT +72", "CODERIVE +82", "HOAXERS +94"],
    gcg: g03,
  },
  {
    id: "anderson-krafchick-55268",
    title: "Joey Krafchick vs. Will Anderson",
    players: ["Joey Krafchick", "Will Anderson"],
    finalScore: [397, 524],
    event: "Broadcast Championship Match (NWL23)",
    year: 2024,
    summary:
      "2017 North American Champion Will Anderson unleashes a 140-point triple-triple ADENINES down the O-column to break open a sharp midgame.",
    highlights: ["CORVINAS +90", "ADENINES +140", "RATAFEE +81"],
    gcg: g04,
  },
  {
    id: "sokol-meller-48356",
    title: "Joshua Sokol vs. Mack Meller",
    players: ["Joshua Sokol", "Mack Meller"],
    finalScore: [461, 355],
    event: "Champions Clash (NWL23-Verified)",
    year: 2023,
    summary:
      "Head-to-head between modern North American Champions Joshua Sokol and Mack Meller, featuring ITEMIZER (+94) and precision late-game board control.",
    highlights: ["MOHERIES +76", "BEAVAILS +90", "ITEMIZER +94", "INDENTOR +80"],
    gcg: g05,
  },
  {
    id: "sokol-smylie-49174",
    title: "Joshua Sokol vs. Jackson Smylie",
    players: ["Joshua Sokol", "Jackson Smylie"],
    finalScore: [506, 394],
    event: "North American Championship Series (NWL23)",
    year: 2023,
    summary:
      "A 900-combined-point NWL23 slugfest with six high-scoring strikes including a 105-point JEEZLY and expert turn-by-turn annotations.",
    highlights: ["PRERIOT +72", "VAMPIEST +78", "JEEZLY +105"],
    gcg: g06,
  },
  {
    id: "bassett-bouchard-weinstein-19440",
    title: "Conrad Bassett-Bouchard vs. Ian Weinstein",
    players: ["Conrad Bassett-Bouchard", "Ian Weinstein"],
    finalScore: [434, 415],
    event: "2014 North American Championship, Rd 26",
    year: 2014,
    summary:
      "Key late-round victory during Conrad Bassett-Bouchard's championship run, hanging on by 19 points despite Ian Weinstein's 72-point endgame SMELLIER.",
    highlights: ["STENCIL +78", "PORRIDGE +77", "OUTSLEET +83", "SMELLIER +72"],
    gcg: g08,
  },
  {
    id: "smylie-sherman-44068",
    title: "Jackson Smylie vs. Joel Sherman",
    players: ["Jackson Smylie", "Joel Sherman"],
    finalScore: [366, 372],
    event: "Broadcast Expert Match (NWL23-Verified)",
    year: 2022,
    summary:
      "A razor-thin 6-point tactical endgame decided by precise tile management between World Champion Joel Sherman and Jackson Smylie.",
    highlights: ["NOTARIZE +84", "TENTORIA +77"],
    gcg: g09,
  },
  {
    id: "walton-sokol-48349",
    title: "Noah Walton vs. Joshua Sokol",
    players: ["Noah Walton", "Joshua Sokol"],
    finalScore: [418, 312],
    event: "North American Expert Match (NWL23-Verified)",
    year: 2023,
    summary:
      "Four clean bingos and relentless defense as Noah Walton neutralizes Joshua Sokol's counterplay with EXCITER (+80) and GODLINESS (+69).",
    highlights: ["FRAULEIN +67", "EXCITER +80", "CATENOID +65", "GODLINESS +69"],
    gcg: g10,
  },
];
