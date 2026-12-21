/*
 * zeroberry_wasm.c — Single-threaded Emscripten WASM wrapper over MAGPIE.
 *
 * Strictly zero-prior: loads only NWL23.kwg + English letter distribution +
 * standard15 board layout (no KLV, no WMP, no PAT).
 *
 * Exposes flat C ABI (all int32 arrays matching zeroberry_q.onnx / zeroberry_as.onnx)
 * for the browser Web Worker and Node verification harness:
 *   - Init from in-memory NWL23.kwg bytes
 *   - Game lifecycle (new seeded game, custom board/rack setup, play move, undo/seek)
 *   - Pre-move observation extraction & all-legal-moves generation (with blank-exchange fix)
 *   - Deterministic post-move after-state extraction for K candidates
 *   - Exact pure-rules bag==0 endgame solver (MAGPIE endgame_solve_inline) + PV string
 *   - Native MAGPIE GCG parser, NWL23 validator, metadata JSON exporter, and ply seeker
 */

#include "def/board_defs.h"
#include "def/config_defs.h"
#include "def/equity_defs.h"
#include "def/game_defs.h"
#include "def/game_history_defs.h"
#include "def/letter_distribution_defs.h"
#include "def/move_defs.h"
#include "def/players_data_defs.h"
#include "def/rack_defs.h"
#include "ent/bag.h"
#include "ent/board.h"
#include "ent/board_layout.h"
#include "ent/endgame_results.h"
#include "ent/equity.h"
#include "ent/game.h"
#include "ent/game_history.h"
#include "ent/letter_distribution.h"
#include "ent/move.h"
#include "ent/player.h"
#include "ent/players_data.h"
#include "ent/rack.h"
#include "ent/thread_control.h"
#include "ent/transposition_table.h"
#include "ent/validated_move.h"
#include "impl/endgame.h"
#include "impl/gameplay.h"
#include "impl/gcg.h"
#include "impl/move_gen.h"
#include "str/move_string.h"
#include "str/rack_string.h"
#include "util/fileproxy.h"
#include "util/io_util.h"
#include "util/string_util.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  ZB_BOARD_DIM = 15,
  ZB_BOARD_SQUARES = 225,
  ZB_ALPHABET_SIZE = 27, /* 0 = blank, 1..26 = A..Z */
  ZB_RACK_SIZE = 7,
  ZB_MOVE_MAX_TILES = 15,
  ZB_NUM_SCALARS = 10,
  ZB_DEFAULT_MOVE_CAP = 2048,
  ZB_MAX_MOVE_CAP = 1 << 18,
  ZB_MAX_PLAY_HISTORY = 256,
  ZB_SEARCH_MAX_SLOTS = 64,
};

typedef enum ZBMoveType {
  ZB_MOVE_TILE_PLACEMENT = 0,
  ZB_MOVE_EXCHANGE = 1,
  ZB_MOVE_PASS = 2,
} ZBMoveType;

/* Embedded MAGPIE data files (standard15.txt & english.csv) so JS only fetches NWL23.kwg */
static const char EMBEDDED_STANDARD15_TXT[] =
    "7, 7\n"
    "=  '   =   '  =\n"
    " -   \"   \"   - \n"
    "  -   ' '   -  \n"
    "'  -   '   -  '\n"
    "    -     -    \n"
    " \"   \"   \"   \" \n"
    "  '   ' '   '  \n"
    "=  '   -   '  =\n"
    "  '   ' '   '  \n"
    " \"   \"   \"   \" \n"
    "    -     -    \n"
    "'  -   '   -  '\n"
    "  -   ' '   -  \n"
    " -   \"   \"   - \n"
    "=  '   =   '  =";

static const char EMBEDDED_ENGLISH_CSV[] =
    "?,?,2,0,0,\xef\xbc\x9f,\xef\xbc\x9f\n"
    "A,a,9,1,1,\xef\xbc\xa1,\xef\xbd\x81\n"
    "B,b,2,3,0,\xef\xbc\xa2,\xef\xbd\x82\n"
    "C,c,2,3,0,\xef\xbc\xa3,\xef\xbd\x83\n"
    "D,d,4,2,0,\xef\xbc\xa4,\xef\xbd\x84\n"
    "E,e,12,1,1,\xef\xbc\xa5,\xef\xbd\x85\n"
    "F,f,2,4,0,\xef\xbc\xa6,\xef\xbd\x86\n"
    "G,g,3,2,0,\xef\xbc\xa7,\xef\xbd\x87\n"
    "H,h,2,4,0,\xef\xbc\xa8,\xef\xbd\x88\n"
    "I,i,9,1,1,\xef\xbc\xa9,\xef\xbd\x89\n"
    "J,j,1,8,0,\xef\xbc\xaa,\xef\xbd\x8a\n"
    "K,k,1,5,0,\xef\xbc\xab,\xef\xbd\x8b\n"
    "L,l,4,1,0,\xef\xbc\xac,\xef\xbd\x8c\n"
    "M,m,2,3,0,\xef\xbc\xad,\xef\xbd\x8d\n"
    "N,n,6,1,0,\xef\xbc\xae,\xef\xbd\x8e\n"
    "O,o,8,1,1,\xef\xbc\xaf,\xef\xbd\x8f\n"
    "P,p,2,3,0,\xef\xbc\xb0,\xef\xbd\x90\n"
    "Q,q,1,10,0,\xef\xbc\xb1,\xef\xbd\x91\n"
    "R,r,6,1,0,\xef\xbc\xb2,\xef\xbd\x92\n"
    "S,s,4,1,0,\xef\xbc\xb3,\xef\xbd\x93\n"
    "T,t,6,1,0,\xef\xbc\xb4,\xef\xbd\x94\n"
    "U,u,4,1,1,\xef\xbc\xb5,\xef\xbd\x95\n"
    "V,v,2,4,0,\xef\xbc\xb6,\xef\xbd\x96\n"
    "W,w,2,4,0,\xef\xbc\xb7,\xef\xbd\x97\n"
    "X,x,1,8,0,\xef\xbc\xb8,\xef\xbd\x98\n"
    "Y,y,2,4,0,\xef\xbc\xb9,\xef\xbd\x99\n"
    "Z,z,1,10,0,\xef\xbc\xba,\xef\xbd\x9a\n";

static const uint8_t STANDARD_TILE_COUNTS[ZB_ALPHABET_SIZE] = {
    2, 9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2,
    6, 8, 2, 1, 6, 4,  6, 4, 2, 2, 1, 2, 1};

typedef struct ZBCfMoveStore {
  int count;
  int cap;
  int32_t *env_idx;
  int32_t *local_idx;
  int32_t *move_type;
  int32_t *row;
  int32_t *col;
  int32_t *dir;
  int32_t *tiles_length;
  int32_t *tiles_played;
  int32_t *tiles;         /* [cap * 15] */
  int32_t *tile_is_blank; /* [cap * 15] */
  int32_t *score;
  int32_t *leave_counts;  /* [cap * 27] */
  int32_t *is_bingo;
} ZBCfMoveStore;

typedef struct ZBState {
  bool initialized;
  LetterDistribution *ld;
  BoardLayout *board_layout;
  PlayersData *players_data;
  int ld_size;
  uint64_t cross_set_mask;

  Game *game;
  Game *scratch_game;
  Game *prev_play_game;
  int prev_play_turn_number;
  bool has_prev_play;
  MoveList *ml;
  MoveList *cf_ml;
  ZBCfMoveStore cf_store;
  int turn_number;
  bool last_gen_valid;

  /* Undo / seek replay log for live Play mode */
  uint64_t initial_seed;
  int initial_starting_player;
  bool has_seeded_origin;
  Move played_moves[ZB_MAX_PLAY_HISTORY];
  int num_played_moves;

  /* Exact bag==0 endgame solver (4 MiB TT, single-threaded) */
  EndgameCtx *eg_ctx;
  EndgameResults *eg_res;
  ThreadControl *eg_tc;
  TranspositionTable *eg_tt;

  /* Loaded GCG history for Game Analyzer */
  GameHistory *gcg_history;
  char *gcg_meta_json;

  /* Lazily allocated CRN / exact bag 1-2 search pool */
  Game *search_games[ZB_SEARCH_MAX_SLOTS];
  MoveList *search_mls[ZB_SEARCH_MAX_SLOTS];
  int search_turns[ZB_SEARCH_MAX_SLOTS];
  bool search_pool_ready;
  int search_active_slots;
  ZBCfMoveStore search_store;

  char last_error[1024];
} ZBState;

static ZBState g_zb;

static void set_error(const char *msg) {
  snprintf(g_zb.last_error, sizeof(g_zb.last_error), "%s",
           msg ? msg : "unknown error");
}

static void set_error_from_stack(ErrorStack *err) {
  char *msg = error_stack_get_string_and_reset(err);
  set_error(msg);
  free(msg);
}

static int32_t equity_points_int(Equity eq) {
  if (!equity_is_convertible(eq)) {
    return 0;
  }
  return (int32_t)(eq / EQUITY_RESOLUTION);
}

static uint8_t map_move_type(game_event_t ev) {
  switch (ev) {
  case GAME_EVENT_TILE_PLACEMENT_MOVE:
    return (uint8_t)ZB_MOVE_TILE_PLACEMENT;
  case GAME_EVENT_EXCHANGE:
    return (uint8_t)ZB_MOVE_EXCHANGE;
  case GAME_EVENT_PASS:
  default:
    return (uint8_t)ZB_MOVE_PASS;
  }
}

/* Exact leave calculation with blank-exchange fix matching csrc/magpie_rl.c */
static void compute_leave_for_move(const Move *m, const Rack *cur_rack,
                                   Rack *leave) {
  rack_copy(leave, cur_rack);
  const game_event_t ev = move_get_type(m);
  const int tlen = move_get_tiles_length(m);
  if (ev == GAME_EVENT_TILE_PLACEMENT_MOVE) {
    for (int k = 0; k < tlen; k++) {
      MachineLetter letter = move_get_tile(m, k);
      if (letter == PLAYED_THROUGH_MARKER) {
        continue;
      }
      if (get_is_blanked(letter)) {
        letter = BLANK_MACHINE_LETTER;
      }
      rack_take_letter(leave, letter);
    }
  } else if (ev == GAME_EVENT_EXCHANGE) {
    for (int k = 0; k < tlen; k++) {
      rack_take_letter(leave, move_get_tile(m, k));
    }
  }
}

/* Placed-tile canonical key extraction for exact move matching (matches csrc/magpie_rl.c) */
static int extract_placed_tiles(const Board *board, const Move *m,
                                uint32_t out_keys[ZB_RACK_SIZE]) {
  const int r0 = move_get_row_start(m);
  const int c0 = move_get_col_start(m);
  const int d = move_get_dir(m);
  const int tlen = move_get_tiles_length(m);
  int n = 0;
  for (int k = 0; k < tlen; k++) {
    const MachineLetter ml = move_get_tile(m, k);
    if (ml == PLAYED_THROUGH_MARKER) {
      continue;
    }
    const int r = r0 + (d ? k : 0);
    const int c = c0 + (d ? 0 : k);
    if (r < 0 || r >= ZB_BOARD_DIM || c < 0 || c >= ZB_BOARD_DIM) {
      return -1;
    }
    if (board_get_letter(board, r, c) != ALPHABET_EMPTY_SQUARE_MARKER) {
      return -1;
    }
    if (n >= ZB_RACK_SIZE) {
      return -1;
    }
    const uint32_t sq = (uint32_t)(r * ZB_BOARD_DIM + c);
    out_keys[n++] = (sq << 8) | (uint32_t)ml;
  }
  /* Insertion sort ascending so direction-invariant single-tile plays match */
  for (int i = 1; i < n; i++) {
    uint32_t key = out_keys[i];
    int j = i - 1;
    while (j >= 0 && out_keys[j] > key) {
      out_keys[j + 1] = out_keys[j];
      j--;
    }
    out_keys[j + 1] = key;
  }
  return n;
}

static int match_move_in_list(const Board *board, const MoveList *ml,
                              const Move *target) {
  const int count = move_list_get_count(ml);
  const game_event_t ttype = move_get_type(target);
  if (ttype == GAME_EVENT_PASS) {
    for (int i = 0; i < count; i++) {
      if (move_get_type(move_list_get_move(ml, i)) == GAME_EVENT_PASS) {
        return i;
      }
    }
    return -1;
  }
  if (ttype == GAME_EVENT_EXCHANGE) {
    int want_cnt[ZB_ALPHABET_SIZE];
    memset(want_cnt, 0, sizeof(want_cnt));
    const int tlen = move_get_tiles_played(target);
    for (int k = 0; k < tlen; k++) {
      const int ml_val = (int)move_get_tile(target, k);
      if (ml_val >= 0 && ml_val < ZB_ALPHABET_SIZE) {
        want_cnt[ml_val]++;
      }
    }
    int got_cnt[ZB_ALPHABET_SIZE];
    for (int i = 0; i < count; i++) {
      const Move *cand = move_list_get_move(ml, i);
      if (move_get_type(cand) != GAME_EVENT_EXCHANGE ||
          move_get_tiles_played(cand) != tlen) {
        continue;
      }
      memset(got_cnt, 0, sizeof(got_cnt));
      for (int k = 0; k < tlen; k++) {
        const int ml_val = (int)move_get_tile(cand, k);
        if (ml_val >= 0 && ml_val < ZB_ALPHABET_SIZE) {
          got_cnt[ml_val]++;
        }
      }
      if (memcmp(want_cnt, got_cnt, sizeof(want_cnt)) == 0) {
        return i;
      }
    }
    return -1;
  }
  if (ttype != GAME_EVENT_TILE_PLACEMENT_MOVE) {
    return -1;
  }
  uint32_t want[ZB_RACK_SIZE];
  const int n_want = extract_placed_tiles(board, target, want);
  if (n_want <= 0) {
    return -1;
  }
  uint32_t got[ZB_RACK_SIZE];
  for (int i = 0; i < count; i++) {
    const Move *cand = move_list_get_move(ml, i);
    if (move_get_type(cand) != GAME_EVENT_TILE_PLACEMENT_MOVE) {
      continue;
    }
    if (move_get_tiles_played(cand) != n_want) {
      continue;
    }
    const int n_got = extract_placed_tiles(board, cand, got);
    if (n_got == n_want &&
        memcmp(want, got, (size_t)n_want * sizeof(uint32_t)) == 0) {
      return i;
    }
  }
  return -1;
}

static void sb_append_json_escaped(StringBuilder *sb, const char *s) {
  string_builder_add_char(sb, '"');
  if (s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
      unsigned char c = *p;
      if (c == '"') {
        string_builder_add_string(sb, "\\\"");
      } else if (c == '\\') {
        string_builder_add_string(sb, "\\\\");
      } else if (c == '\n') {
        string_builder_add_string(sb, "\\n");
      } else if (c == '\r') {
        string_builder_add_string(sb, "\\r");
      } else if (c == '\t') {
        string_builder_add_string(sb, "\\t");
      } else if (c < 0x20) {
        string_builder_add_formatted_string(sb, "\\u%04x", (unsigned)c);
      } else {
        string_builder_add_char(sb, (char)c);
      }
    }
  }
  string_builder_add_char(sb, '"');
}

/* ---------------- Public C ABI ---------------- */

const char *zb_get_last_error(void) { return g_zb.last_error; }

static void cf_store_free(ZBCfMoveStore *s) {
  free(s->env_idx);
  free(s->local_idx);
  free(s->move_type);
  free(s->row);
  free(s->col);
  free(s->dir);
  free(s->tiles_length);
  free(s->tiles_played);
  free(s->tiles);
  free(s->tile_is_blank);
  free(s->score);
  free(s->leave_counts);
  free(s->is_bingo);
  memset(s, 0, sizeof(*s));
}

static bool cf_store_ensure(ZBCfMoveStore *s, int need) {
  if (need <= s->cap) {
    return true;
  }
  int next = s->cap > 0 ? s->cap : 2048;
  while (next < need) {
    if (next > (ZB_MAX_MOVE_CAP / 2)) {
      next = need;
      break;
    }
    next *= 2;
  }
  int32_t *p_env = (int32_t *)realloc(s->env_idx, (size_t)next * sizeof(int32_t));
  int32_t *p_loc = (int32_t *)realloc(s->local_idx, (size_t)next * sizeof(int32_t));
  int32_t *p_mt = (int32_t *)realloc(s->move_type, (size_t)next * sizeof(int32_t));
  int32_t *p_r = (int32_t *)realloc(s->row, (size_t)next * sizeof(int32_t));
  int32_t *p_c = (int32_t *)realloc(s->col, (size_t)next * sizeof(int32_t));
  int32_t *p_d = (int32_t *)realloc(s->dir, (size_t)next * sizeof(int32_t));
  int32_t *p_tl = (int32_t *)realloc(s->tiles_length, (size_t)next * sizeof(int32_t));
  int32_t *p_tp = (int32_t *)realloc(s->tiles_played, (size_t)next * sizeof(int32_t));
  int32_t *p_t = (int32_t *)realloc(s->tiles, (size_t)next * ZB_MOVE_MAX_TILES * sizeof(int32_t));
  int32_t *p_b = (int32_t *)realloc(s->tile_is_blank, (size_t)next * ZB_MOVE_MAX_TILES * sizeof(int32_t));
  int32_t *p_sc = (int32_t *)realloc(s->score, (size_t)next * sizeof(int32_t));
  int32_t *p_lv = (int32_t *)realloc(s->leave_counts, (size_t)next * ZB_ALPHABET_SIZE * sizeof(int32_t));
  int32_t *p_bg = (int32_t *)realloc(s->is_bingo, (size_t)next * sizeof(int32_t));
  if (p_env) s->env_idx = p_env;
  if (p_loc) s->local_idx = p_loc;
  if (p_mt) s->move_type = p_mt;
  if (p_r) s->row = p_r;
  if (p_c) s->col = p_c;
  if (p_d) s->dir = p_d;
  if (p_tl) s->tiles_length = p_tl;
  if (p_tp) s->tiles_played = p_tp;
  if (p_t) s->tiles = p_t;
  if (p_b) s->tile_is_blank = p_b;
  if (p_sc) s->score = p_sc;
  if (p_lv) s->leave_counts = p_lv;
  if (p_bg) s->is_bingo = p_bg;
  if (!p_env || !p_loc || !p_mt || !p_r || !p_c || !p_d || !p_tl || !p_tp || !p_t || !p_b || !p_sc || !p_lv || !p_bg) {
    return false;
  }
  s->cap = next;
  return true;
}

void zb_destroy(void) {
  cf_store_free(&g_zb.search_store);
  for (int s = 0; s < ZB_SEARCH_MAX_SLOTS; s++) {
    if (g_zb.search_mls[s]) {
      move_list_destroy(g_zb.search_mls[s]);
      g_zb.search_mls[s] = NULL;
    }
    if (g_zb.search_games[s]) {
      game_destroy(g_zb.search_games[s]);
      g_zb.search_games[s] = NULL;
    }
  }
  g_zb.search_pool_ready = false;
  g_zb.search_active_slots = 0;
  cf_store_free(&g_zb.cf_store);
  if (g_zb.cf_ml) {
    move_list_destroy(g_zb.cf_ml);
    g_zb.cf_ml = NULL;
  }
  if (g_zb.prev_play_game) {
    game_destroy(g_zb.prev_play_game);
    g_zb.prev_play_game = NULL;
  }
  g_zb.has_prev_play = false;
  if (g_zb.gcg_meta_json) {
    free(g_zb.gcg_meta_json);
    g_zb.gcg_meta_json = NULL;
  }
  if (g_zb.gcg_history) {
    game_history_destroy(g_zb.gcg_history);
    g_zb.gcg_history = NULL;
  }
  if (g_zb.eg_ctx) {
    endgame_ctx_destroy(g_zb.eg_ctx);
    g_zb.eg_ctx = NULL;
  }
  if (g_zb.eg_res) {
    endgame_results_destroy(g_zb.eg_res);
    g_zb.eg_res = NULL;
  }
  if (g_zb.eg_tc) {
    thread_control_destroy(g_zb.eg_tc);
    g_zb.eg_tc = NULL;
  }
  if (g_zb.eg_tt) {
    transposition_table_destroy(g_zb.eg_tt);
    g_zb.eg_tt = NULL;
  }
  if (g_zb.ml) {
    move_list_destroy(g_zb.ml);
    g_zb.ml = NULL;
  }
  if (g_zb.scratch_game) {
    game_destroy(g_zb.scratch_game);
    g_zb.scratch_game = NULL;
  }
  if (g_zb.game) {
    game_destroy(g_zb.game);
    g_zb.game = NULL;
  }
  if (g_zb.players_data) {
    players_data_destroy(g_zb.players_data);
    g_zb.players_data = NULL;
  }
  if (g_zb.board_layout) {
    board_layout_destroy(g_zb.board_layout);
    g_zb.board_layout = NULL;
  }
  if (g_zb.ld) {
    ld_destroy(g_zb.ld);
    g_zb.ld = NULL;
  }
  g_zb.initialized = false;
  g_zb.last_gen_valid = false;
}

int zb_init(const uint8_t *kwg_bytes, int kwg_len) {
  if (!kwg_bytes || kwg_len <= 0) {
    set_error("kwg_bytes must be non-null and kwg_len > 0");
    return -1;
  }
  if (g_zb.initialized) {
    zb_destroy();
  }
  memset(&g_zb, 0, sizeof(g_zb));
  log_set_level(LOG_FATAL);

  precache_file_data("/data/layouts/standard15.txt", EMBEDDED_STANDARD15_TXT,
                     (int)sizeof(EMBEDDED_STANDARD15_TXT) - 1);
  precache_file_data("/data/letterdistributions/english.csv",
                     EMBEDDED_ENGLISH_CSV,
                     (int)sizeof(EMBEDDED_ENGLISH_CSV) - 1);
  precache_file_data("/data/lexica/NWL23.kwg", (const char *)kwg_bytes,
                     kwg_len);

  ErrorStack *err = error_stack_create();

  g_zb.ld = ld_create("/data", "english", err);
  if (!error_stack_is_empty(err) || !g_zb.ld) {
    set_error_from_stack(err);
    goto fail;
  }
  g_zb.ld_size = ld_get_size(g_zb.ld);
  if (g_zb.ld_size != ZB_ALPHABET_SIZE) {
    set_error("unexpected English alphabet size");
    goto fail;
  }
  g_zb.cross_set_mask = ((uint64_t)1ULL << g_zb.ld_size) - 1ULL;

  g_zb.board_layout = board_layout_create_default("/data", err);
  if (!error_stack_is_empty(err) || !g_zb.board_layout) {
    set_error_from_stack(err);
    goto fail;
  }

  /* Zero-prior: no WMP, no KLV, no PAT, no PEG adjust, no pool shift */
  g_zb.players_data = players_data_create(false);
  if (!g_zb.players_data) {
    set_error("failed to create PlayersData");
    goto fail;
  }
  for (int p = 0; p < 2; p++) {
    players_data_set_pat_candidates_disabled(g_zb.players_data, p, true);
    players_data_set_pat_rollout_disabled(g_zb.players_data, p, true);
    players_data_set_pool_shift_weight(g_zb.players_data, p, 0);
    players_data_set_use_when_available(g_zb.players_data,
                                        PLAYERS_DATA_TYPE_PAT, p, false);
    players_data_set_use_when_available(g_zb.players_data,
                                        PLAYERS_DATA_TYPE_PEG_ADJUST, p, false);
    players_data_set_use_when_available(g_zb.players_data,
                                        PLAYERS_DATA_TYPE_WMP, p, false);
    players_data_set_use_when_available(g_zb.players_data,
                                        PLAYERS_DATA_TYPE_RIT, p, false);
  }

  players_data_set(g_zb.players_data, PLAYERS_DATA_TYPE_KWG, "/data", "NWL23",
                   "NWL23", false, err);
  if (!error_stack_is_empty(err)) {
    set_error_from_stack(err);
    goto fail;
  }

  GameArgs args = {
      .players_data = g_zb.players_data,
      .board_layout = g_zb.board_layout,
      .ld = g_zb.ld,
      .game_variant = GAME_VARIANT_CLASSIC,
      .bingo_bonus = DEFAULT_BINGO_BONUS,
      .seed = 1,
  };
  g_zb.game = game_create(&args);
  g_zb.scratch_game = game_create(&args);
  g_zb.prev_play_game = game_create(&args);
  if (!g_zb.game || !g_zb.scratch_game || !g_zb.prev_play_game) {
    set_error("failed to allocate Game");
    goto fail;
  }
  game_set_backup_mode(g_zb.game, BACKUP_MODE_OFF);
  game_set_backup_mode(g_zb.scratch_game, BACKUP_MODE_OFF);
  game_set_backup_mode(g_zb.prev_play_game, BACKUP_MODE_OFF);

  g_zb.ml = move_list_create(ZB_DEFAULT_MOVE_CAP);
  g_zb.cf_ml = move_list_create(ZB_DEFAULT_MOVE_CAP);
  if (!g_zb.ml || !g_zb.cf_ml) {
    set_error("failed to allocate MoveList");
    goto fail;
  }

  /* Single-threaded exact bag==0 endgame solver (4 MiB TT) */
  g_zb.eg_ctx = NULL;
  g_zb.eg_res = endgame_results_create();
  g_zb.eg_tc = thread_control_create();
  g_zb.eg_tt = transposition_table_create_with_threads(0.0, 18, 1);

  error_stack_destroy(err);
  g_zb.initialized = true;
  return 0;

fail:
  error_stack_destroy(err);
  zb_destroy();
  return -1;
}

int zb_new_game(uint32_t seed_lo, uint32_t seed_hi, int starting_player) {
  if (!g_zb.initialized || (starting_player != 0 && starting_player != 1)) {
    set_error("invalid state or starting_player");
    return -1;
  }
  const uint64_t seed = ((uint64_t)seed_hi << 32) | (uint64_t)seed_lo;
  game_reset(g_zb.game);
  game_seed(g_zb.game, seed);
  game_set_starting_player_index(g_zb.game, starting_player);
  draw_starting_racks(g_zb.game);
  g_zb.turn_number = 0;
  g_zb.last_gen_valid = false;
  g_zb.has_prev_play = false;
  g_zb.initial_seed = seed;
  g_zb.initial_starting_player = starting_player;
  g_zb.has_seeded_origin = true;
  g_zb.num_played_moves = 0;
  move_list_reset(g_zb.ml);
  return 0;
}

int zb_set_custom_state(const int32_t *board_tiles,
                        const int32_t *board_is_blank,
                        const int32_t *rack0_counts,
                        const int32_t *rack1_counts, int32_t score0,
                        int32_t score1, int32_t player_on_turn,
                        int32_t consec_zero, int32_t turn_number,
                        uint32_t seed_lo) {
  if (!g_zb.initialized || !board_tiles || !board_is_blank || !rack0_counts ||
      !rack1_counts || (player_on_turn != 0 && player_on_turn != 1)) {
    set_error("invalid arguments to zb_set_custom_state");
    return -1;
  }

  game_reset(g_zb.game);
  game_seed(g_zb.game, (uint64_t)(seed_lo ? seed_lo : 1u));
  game_set_starting_player_index(g_zb.game, player_on_turn);

  Board *board = game_get_board(g_zb.game);
  Bag *bag = game_get_bag(g_zb.game);
  int used[ZB_ALPHABET_SIZE];
  memset(used, 0, sizeof(used));

  int tiles_on_board = 0;
  for (int sq = 0; sq < ZB_BOARD_SQUARES; sq++) {
    const int t = board_tiles[sq];
    if (t == 0) {
      continue;
    }
    if (t < 1 || t >= ZB_ALPHABET_SIZE) {
      set_error("invalid board tile value");
      return -1;
    }
    MachineLetter ml = (MachineLetter)t;
    if (board_is_blank[sq]) {
      ml = get_blanked_machine_letter(ml);
      used[0]++;
    } else {
      used[t]++;
    }
    board_set_letter(board, sq / ZB_BOARD_DIM, sq % ZB_BOARD_DIM, ml);
    tiles_on_board++;
  }
  if (tiles_on_board > 0) {
    board_increment_tiles_played(board, tiles_on_board);
  }

  /* Set player racks and validate tile totals against standard English bag */
  const int32_t *racks_in[2] = {rack0_counts, rack1_counts};
  for (int p = 0; p < 2; p++) {
    Rack *rk = player_get_rack(game_get_player(g_zb.game, p));
    rack_set_dist_size_and_reset(rk, ZB_ALPHABET_SIZE);
    for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
      int cnt = racks_in[p][ml];
      if (cnt < 0) {
        set_error("negative rack count");
        return -1;
      }
      for (int c = 0; c < cnt; c++) {
        rack_add_letter(rk, (MachineLetter)ml);
        used[ml]++;
      }
    }
  }

  for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
    if (used[ml] > (int)STANDARD_TILE_COUNTS[ml]) {
      set_error("tile counts exceed standard 100-tile distribution");
      return -1;
    }
  }

  /* Remove all board + rack tiles from bag */
  for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
    for (int c = 0; c < used[ml]; c++) {
      if (!bag_draw_letter(bag, (MachineLetter)ml, 0)) {
        set_error("bag draw mismatch in zb_set_custom_state");
        return -1;
      }
    }
  }

  player_set_score(game_get_player(g_zb.game, 0), int_to_equity(score0));
  player_set_score(game_get_player(g_zb.game, 1), int_to_equity(score1));
  game_set_consecutive_scoreless_turns(g_zb.game, consec_zero);
  game_gen_all_cross_sets(g_zb.game);
  board_update_all_anchors(board);

  g_zb.turn_number = turn_number;
  g_zb.last_gen_valid = false;
  g_zb.has_prev_play = false;
  g_zb.has_seeded_origin = false;
  g_zb.num_played_moves = 0;
  move_list_reset(g_zb.ml);
  return 0;
}

int zb_get_obs(int32_t *board_tiles, int32_t *board_is_blank,
               int32_t *cross_sets, int32_t *cross_scores, int32_t *anchors,
               int32_t *my_rack, int32_t *unseen_counts, int32_t *scalars) {
  if (!g_zb.initialized) {
    set_error("engine not initialized");
    return -1;
  }
  const Game *game = g_zb.game;
  const Board *board = game_get_board(game);
  const uint64_t cs_mask = g_zb.cross_set_mask;

  for (int r = 0; r < ZB_BOARD_DIM; r++) {
    for (int c = 0; c < ZB_BOARD_DIM; c++) {
      const int sq_idx = r * ZB_BOARD_DIM + c;
      const MachineLetter raw = board_get_letter(board, r, c);
      const bool occupied = (raw != ALPHABET_EMPTY_SQUARE_MARKER);
      if (board_tiles) {
        board_tiles[sq_idx] =
            occupied ? (int32_t)get_unblanked_machine_letter(raw) : 0;
      }
      if (board_is_blank) {
        board_is_blank[sq_idx] = (occupied && get_is_blanked(raw)) ? 1 : 0;
      }
      if (cross_sets || cross_scores || anchors) {
        for (int d = 0; d < 2; d++) {
          const int d_idx = sq_idx * 2 + d;
          if (cross_sets) {
            cross_sets[d_idx] =
                occupied ? 0
                         : (int32_t)(board_get_cross_set(board, r, c, d, 0) &
                                     cs_mask);
          }
          if (cross_scores) {
            cross_scores[d_idx] =
                occupied
                    ? 0
                    : equity_points_int(board_get_cross_score(board, r, c, d, 0));
          }
          if (anchors) {
            anchors[d_idx] = board_get_anchor(board, r, c, d) ? 1 : 0;
          }
        }
      }
    }
  }

  const int cur_idx = game_get_player_on_turn_index(game);
  const int opp_idx = 1 - cur_idx;
  const Player *cur_p = game_get_player(game, cur_idx);
  const Player *opp_p = game_get_player(game, opp_idx);
  const Rack *cur_rack = player_get_rack(cur_p);
  const Rack *opp_rack = player_get_rack(opp_p);
  const Bag *bag = game_get_bag(game);

  if (my_rack) {
    for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
      my_rack[ml] = (int32_t)rack_get_letter(cur_rack, ml);
    }
  }
  if (unseen_counts) {
    int tmp[MAX_ALPHABET_SIZE];
    memset(tmp, 0, sizeof(tmp));
    bag_increment_unseen_count(bag, tmp);
    rack_increment_unseen_count(opp_rack, tmp);
    for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
      unseen_counts[ml] = (int32_t)tmp[ml];
    }
  }
  if (scalars) {
    scalars[0] = equity_points_int(player_get_score(cur_p));
    scalars[1] = equity_points_int(player_get_score(opp_p));
    scalars[2] = (int32_t)bag_get_letters(bag);
    scalars[3] = (int32_t)rack_get_total_letters(opp_rack);
    scalars[4] = (int32_t)game_get_consecutive_scoreless_turns(game);
    scalars[5] = (int32_t)g_zb.turn_number;
    scalars[6] = (int32_t)cur_idx;
    scalars[7] = (int32_t)game_get_starting_player_index(game);
    scalars[8] = game_over(game) ? 1 : 0;
    scalars[9] = (int32_t)game_get_game_end_reason(game);
  }
  return 0;
}

int zb_get_scores(int32_t *out_s0, int32_t *out_s1) {
  if (!g_zb.initialized) {
    return -1;
  }
  if (out_s0) {
    *out_s0 = equity_points_int(player_get_score(game_get_player(g_zb.game, 0)));
  }
  if (out_s1) {
    *out_s1 = equity_points_int(player_get_score(game_get_player(g_zb.game, 1)));
  }
  return 0;
}

int zb_get_racks(int32_t *out_r0, int32_t *out_r1) {
  if (!g_zb.initialized) {
    return -1;
  }
  const Rack *r0 = player_get_rack(game_get_player(g_zb.game, 0));
  const Rack *r1 = player_get_rack(game_get_player(g_zb.game, 1));
  for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
    if (out_r0) {
      out_r0[ml] = (int32_t)rack_get_letter(r0, ml);
    }
    if (out_r1) {
      out_r1[ml] = (int32_t)rack_get_letter(r1, ml);
    }
  }
  return 0;
}

int zb_gen_moves(void) {
  if (!g_zb.initialized) {
    set_error("engine not initialized");
    return -1;
  }
  if (game_over(g_zb.game)) {
    move_list_reset(g_zb.ml);
    g_zb.last_gen_valid = false;
    return 0;
  }

  const bool empty_board =
      (board_get_tiles_played(game_get_board(g_zb.game)) == 0);

  for (;;) {
    move_list_reset(g_zb.ml);
    MoveGenArgs args = {0};
    args.game = g_zb.game;
    args.move_list = g_zb.ml;
    args.move_record_type = MOVE_RECORD_ALL;
    args.move_sort_type = MOVE_SORT_SCORE;
    args.target_equity = EQUITY_MAX_VALUE;
    args.disable_pat = true;
    generate_moves(&args);

    const int count = move_list_get_count(g_zb.ml);
    const int cap = move_list_get_capacity(g_zb.ml);
    /* On an empty board we also mirror horizontal plays to vertical, so need 2x headroom */
    const int needed = empty_board ? (count * 2 + 16) : (count + 1);
    if (needed <= cap) {
      break;
    }
    if (cap >= ZB_MAX_MOVE_CAP) {
      set_error("move list exceeded ZB_MAX_MOVE_CAP");
      g_zb.last_gen_valid = false;
      return -1;
    }
    int next_cap = cap * 2;
    while (next_cap < needed && next_cap < ZB_MAX_MOVE_CAP) {
      next_cap *= 2;
    }
    if (next_cap > ZB_MAX_MOVE_CAP) {
      next_cap = ZB_MAX_MOVE_CAP;
    }
    move_list_resize(g_zb.ml, next_cap);
  }

  /* MAGPIE omits vertical opening moves on an empty board by symmetry; add exact
   * vertical mirrors so human vertical first-turn plays and GCG openings match. */
  if (empty_board) {
    const int orig_count = move_list_get_count(g_zb.ml);
    /* Snapshot originals first since move_list_add_move heapifies the array */
    Move *mirrors = (Move *)malloc((size_t)orig_count * sizeof(Move));
    if (mirrors) {
      int n_mir = 0;
      for (int i = 0; i < orig_count; i++) {
        const Move *m = move_list_get_move(g_zb.ml, i);
        if (move_get_type(m) == GAME_EVENT_TILE_PLACEMENT_MOVE &&
            move_get_dir(m) == BOARD_HORIZONTAL_DIRECTION &&
            move_get_tiles_played(m) >= 2) {
          Move vm;
          move_copy(&vm, m);
          const uint8_t r0 = vm.row_start;
          vm.row_start = vm.col_start;
          vm.col_start = r0;
          vm.dir = BOARD_VERTICAL_DIRECTION;
          mirrors[n_mir++] = vm;
        }
      }
      for (int i = 0; i < n_mir; i++) {
        move_list_add_move(g_zb.ml, &mirrors[i]);
      }
      free(mirrors);
    }
  }

  g_zb.last_gen_valid = true;
  return move_list_get_count(g_zb.ml);
}

int zb_copy_moves(int32_t *move_type, int32_t *row, int32_t *col, int32_t *dir,
                  int32_t *tiles_length, int32_t *tiles_played, int32_t *tiles,
                  int32_t *tile_is_blank, int32_t *score, int32_t *leave_counts,
                  int32_t *is_bingo) {
  if (!g_zb.initialized || !g_zb.last_gen_valid) {
    set_error("moves not generated");
    return -1;
  }
  const int count = move_list_get_count(g_zb.ml);
  const int cur_idx = game_get_player_on_turn_index(g_zb.game);
  const Rack *cur_rack = player_get_rack(game_get_player(g_zb.game, cur_idx));

  Rack leave_rack;
  for (int i = 0; i < count; i++) {
    const Move *m = move_list_get_move(g_zb.ml, i);
    const uint8_t mtype = map_move_type(move_get_type(m));
    const int tlen = move_get_tiles_length(m);
    const int tplayed = move_get_tiles_played(m);

    if (move_type) {
      move_type[i] = (int32_t)mtype;
    }
    if (row) {
      row[i] = (mtype == ZB_MOVE_TILE_PLACEMENT) ? (int32_t)move_get_row_start(m) : 0;
    }
    if (col) {
      col[i] = (mtype == ZB_MOVE_TILE_PLACEMENT) ? (int32_t)move_get_col_start(m) : 0;
    }
    if (dir) {
      dir[i] = (mtype == ZB_MOVE_TILE_PLACEMENT) ? (int32_t)move_get_dir(m) : 0;
    }
    if (tiles_length) {
      tiles_length[i] = (int32_t)tlen;
    }
    if (tiles_played) {
      tiles_played[i] = (int32_t)tplayed;
    }
    if (score) {
      score[i] = equity_points_int(move_get_score(m));
    }
    if (is_bingo) {
      is_bingo[i] =
          (mtype == ZB_MOVE_TILE_PLACEMENT && tplayed == ZB_RACK_SIZE) ? 1 : 0;
    }

    if (tiles || tile_is_blank) {
      int32_t *t_dst = tiles ? (tiles + (size_t)i * ZB_MOVE_MAX_TILES) : NULL;
      int32_t *b_dst =
          tile_is_blank ? (tile_is_blank + (size_t)i * ZB_MOVE_MAX_TILES) : NULL;
      if (t_dst) {
        memset(t_dst, 0, ZB_MOVE_MAX_TILES * sizeof(int32_t));
      }
      if (b_dst) {
        memset(b_dst, 0, ZB_MOVE_MAX_TILES * sizeof(int32_t));
      }
      const int copy_len = (tlen < ZB_MOVE_MAX_TILES) ? tlen : ZB_MOVE_MAX_TILES;
      if (mtype == ZB_MOVE_TILE_PLACEMENT) {
        for (int k = 0; k < copy_len; k++) {
          const MachineLetter raw = move_get_tile(m, k);
          if (raw == PLAYED_THROUGH_MARKER) {
            if (t_dst) {
              t_dst[k] = 0;
            }
            if (b_dst) {
              b_dst[k] = 0;
            }
          } else {
            const bool is_bl = get_is_blanked(raw);
            if (t_dst) {
              t_dst[k] = (int32_t)get_unblanked_machine_letter(raw);
            }
            if (b_dst) {
              b_dst[k] = is_bl ? 1 : 0;
            }
          }
        }
      } else if (mtype == ZB_MOVE_EXCHANGE) {
        for (int k = 0; k < copy_len; k++) {
          const MachineLetter raw = move_get_tile(m, k);
          if (t_dst) {
            t_dst[k] = (int32_t)raw;
          }
          if (b_dst) {
            b_dst[k] = (raw == BLANK_MACHINE_LETTER) ? 1 : 0;
          }
        }
      }
    }

    if (leave_counts) {
      compute_leave_for_move(m, cur_rack, &leave_rack);
      int32_t *l_dst = leave_counts + (size_t)i * ZB_ALPHABET_SIZE;
      for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
        l_dst[ml] = (int32_t)rack_get_letter(&leave_rack, ml);
      }
    }
  }
  return count;
}

int zb_format_move(int move_idx, char *out_buf, int out_buf_len) {
  if (!g_zb.initialized || !g_zb.last_gen_valid || !out_buf || out_buf_len <= 0) {
    return -1;
  }
  if (move_idx < 0 || move_idx >= move_list_get_count(g_zb.ml)) {
    return -1;
  }
  const Move *m = move_list_get_move(g_zb.ml, move_idx);
  move_get_string(m, game_get_board(g_zb.game), g_zb.ld, false, out_buf,
                  (size_t)out_buf_len);
  return 0;
}

int zb_play_move_idx(int move_idx) {
  if (!g_zb.initialized || !g_zb.last_gen_valid || game_over(g_zb.game)) {
    set_error("cannot play move: game over or move list invalid");
    return -1;
  }
  if (move_idx < 0 || move_idx >= move_list_get_count(g_zb.ml)) {
    set_error("invalid move_idx");
    return -1;
  }
  const Move *m = move_list_get_move(g_zb.ml, move_idx);
  game_copy(g_zb.prev_play_game, g_zb.game);
  g_zb.prev_play_turn_number = g_zb.turn_number;
  g_zb.has_prev_play = true;
  if (g_zb.has_seeded_origin && g_zb.num_played_moves < ZB_MAX_PLAY_HISTORY) {
    move_copy(&g_zb.played_moves[g_zb.num_played_moves], m);
    g_zb.num_played_moves++;
  }
  Rack leave;
  rack_set_dist_size_and_reset(&leave, ZB_ALPHABET_SIZE);
  play_move(m, g_zb.game, &leave);
  g_zb.turn_number++;
  g_zb.last_gen_valid = false;
  return 0;
}

int zb_seek_play_ply(int target_ply) {
  if (!g_zb.initialized || !g_zb.has_seeded_origin) {
    set_error("no seeded game history available to seek");
    return -1;
  }
  if (target_ply < 0 || target_ply > g_zb.num_played_moves) {
    set_error("target_ply out of range");
    return -1;
  }
  game_reset(g_zb.game);
  game_seed(g_zb.game, g_zb.initial_seed);
  game_set_starting_player_index(g_zb.game, g_zb.initial_starting_player);
  draw_starting_racks(g_zb.game);
  g_zb.turn_number = 0;
  g_zb.last_gen_valid = false;
  g_zb.has_prev_play = false;

  Rack leave;
  for (int i = 0; i < target_ply; i++) {
    if (i == target_ply - 1) {
      game_copy(g_zb.prev_play_game, g_zb.game);
      g_zb.prev_play_turn_number = g_zb.turn_number;
      g_zb.has_prev_play = true;
    }
    rack_set_dist_size_and_reset(&leave, ZB_ALPHABET_SIZE);
    play_move(&g_zb.played_moves[i], g_zb.game, &leave);
    g_zb.turn_number++;
  }
  /* Truncate history when undoing for interactive Play mode */
  g_zb.num_played_moves = target_ply;
  return 0;
}

int zb_find_human_placement(int num_placed, const int32_t *rows,
                            const int32_t *cols, const int32_t *letters,
                            const int32_t *is_blanks) {
  if (!g_zb.initialized || !g_zb.last_gen_valid || num_placed <= 0 ||
      num_placed > ZB_RACK_SIZE || !rows || !cols || !letters || !is_blanks) {
    return -1;
  }
  uint32_t want[ZB_RACK_SIZE];
  for (int i = 0; i < num_placed; i++) {
    if (rows[i] < 0 || rows[i] >= ZB_BOARD_DIM || cols[i] < 0 ||
        cols[i] >= ZB_BOARD_DIM || letters[i] < 1 ||
        letters[i] >= ZB_ALPHABET_SIZE) {
      return -1;
    }
    MachineLetter ml = (MachineLetter)letters[i];
    if (is_blanks[i]) {
      ml = get_blanked_machine_letter(ml);
    }
    const uint32_t sq = (uint32_t)(rows[i] * ZB_BOARD_DIM + cols[i]);
    want[i] = (sq << 8) | (uint32_t)ml;
  }
  for (int i = 1; i < num_placed; i++) {
    uint32_t key = want[i];
    int j = i - 1;
    while (j >= 0 && want[j] > key) {
      want[j + 1] = want[j];
      j--;
    }
    want[j + 1] = key;
  }

  const Board *board = game_get_board(g_zb.game);
  const int count = move_list_get_count(g_zb.ml);
  uint32_t got[ZB_RACK_SIZE];
  for (int i = 0; i < count; i++) {
    const Move *cand = move_list_get_move(g_zb.ml, i);
    if (move_get_type(cand) != GAME_EVENT_TILE_PLACEMENT_MOVE ||
        move_get_tiles_played(cand) != num_placed) {
      continue;
    }
    const int n_got = extract_placed_tiles(board, cand, got);
    if (n_got == num_placed &&
        memcmp(want, got, (size_t)num_placed * sizeof(uint32_t)) == 0) {
      return i;
    }
  }
  return -1;
}

int zb_find_human_exchange(const int32_t *exch_counts) {
  if (!g_zb.initialized || !g_zb.last_gen_valid || !exch_counts) {
    return -1;
  }
  int total = 0;
  for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
    if (exch_counts[ml] < 0) {
      return -1;
    }
    total += exch_counts[ml];
  }
  if (total <= 0) {
    return -1;
  }
  int got_cnt[ZB_ALPHABET_SIZE];
  const int count = move_list_get_count(g_zb.ml);
  for (int i = 0; i < count; i++) {
    const Move *cand = move_list_get_move(g_zb.ml, i);
    if (move_get_type(cand) != GAME_EVENT_EXCHANGE ||
        move_get_tiles_played(cand) != total) {
      continue;
    }
    memset(got_cnt, 0, sizeof(got_cnt));
    for (int k = 0; k < total; k++) {
      const int ml = (int)move_get_tile(cand, k);
      if (ml >= 0 && ml < ZB_ALPHABET_SIZE) {
        got_cnt[ml]++;
      }
    }
    bool match = true;
    for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
      if (got_cnt[ml] != exch_counts[ml]) {
        match = false;
        break;
      }
    }
    if (match) {
      return i;
    }
  }
  return -1;
}

int zb_find_pass_move(void) {
  if (!g_zb.initialized || !g_zb.last_gen_valid) {
    return -1;
  }
  const int count = move_list_get_count(g_zb.ml);
  for (int i = 0; i < count; i++) {
    if (move_get_type(move_list_get_move(g_zb.ml, i)) == GAME_EVENT_PASS) {
      return i;
    }
  }
  return -1;
}

/*
 * Extract exact post-move after-states for K candidate move indices from g_zb.ml.
 * Outputs match zeroberry_as.onnx inputs verbatim (all int32).
 */
int zb_extract_afterstates(
    int k, const int32_t *move_indices, int32_t *out_board_tiles,
    int32_t *out_board_is_blank, int32_t *out_cross_sets,
    int32_t *out_cross_scores, int32_t *out_anchors, int32_t *out_newly_placed,
    int32_t *out_leave_counts, int32_t *out_unseen_counts,
    int32_t *out_pre_scalars, int32_t *out_move_type, int32_t *out_move_score,
    int32_t *out_tiles_played, int32_t *out_is_bingo) {
  if (!g_zb.initialized || !g_zb.last_gen_valid || k <= 0 || !move_indices) {
    set_error("invalid state or args in zb_extract_afterstates");
    return -1;
  }

  const int ml_count = move_list_get_count(g_zb.ml);
  const Game *src_game = g_zb.game;
  const Board *src_board = game_get_board(src_game);
  const uint64_t cs_mask = g_zb.cross_set_mask;

  const int cur_idx = game_get_player_on_turn_index(src_game);
  const int opp_idx = 1 - cur_idx;
  const Player *cur_p = game_get_player(src_game, cur_idx);
  const Player *opp_p = game_get_player(src_game, opp_idx);
  const Rack *cur_rack = player_get_rack(cur_p);
  const Rack *opp_rack = player_get_rack(opp_p);
  const Bag *bag = game_get_bag(src_game);

  /* Snapshot pre-move board, rack, unseen, and scalars once */
  MachineLetter pre_letters[ZB_BOARD_SQUARES];
  int pre_tiles_on_board = 0;
  for (int r = 0; r < ZB_BOARD_DIM; r++) {
    for (int c = 0; c < ZB_BOARD_DIM; c++) {
      MachineLetter raw = board_get_letter(src_board, r, c);
      pre_letters[r * ZB_BOARD_DIM + c] = raw;
      if (raw != ALPHABET_EMPTY_SQUARE_MARKER) {
        pre_tiles_on_board++;
      }
    }
  }

  int pre_unseen[MAX_ALPHABET_SIZE];
  memset(pre_unseen, 0, sizeof(pre_unseen));
  bag_increment_unseen_count(bag, pre_unseen);
  rack_increment_unseen_count(opp_rack, pre_unseen);

  int32_t pre_sc[6];
  pre_sc[0] = equity_points_int(player_get_score(cur_p));
  pre_sc[1] = equity_points_int(player_get_score(opp_p));
  pre_sc[2] = (int32_t)bag_get_letters(bag);
  pre_sc[3] = (int32_t)rack_get_total_letters(opp_rack);
  pre_sc[4] = (int32_t)game_get_consecutive_scoreless_turns(src_game);
  pre_sc[5] = (int32_t)g_zb.turn_number;

  Game *scratch = g_zb.scratch_game;
  Rack leave_rack;

  for (int item = 0; item < k; item++) {
    const int m_idx = move_indices[item];
    if (m_idx < 0 || m_idx >= ml_count) {
      set_error("move index out of range in zb_extract_afterstates");
      return -1;
    }
    const Move *m = move_list_get_move(g_zb.ml, m_idx);
    const uint8_t mtype = map_move_type(move_get_type(m));
    const int tlen = move_get_tiles_length(m);
    const int tplayed = move_get_tiles_played(m);

    game_reset(scratch);
    Board *sb = game_get_board(scratch);
    int tiles_on_board = pre_tiles_on_board;
    for (int sq = 0; sq < ZB_BOARD_SQUARES; sq++) {
      if (pre_letters[sq] != ALPHABET_EMPTY_SQUARE_MARKER) {
        board_set_letter(sb, sq / ZB_BOARD_DIM, sq % ZB_BOARD_DIM,
                         pre_letters[sq]);
      }
    }

    int32_t *dst_np = out_newly_placed + (size_t)item * ZB_BOARD_SQUARES;
    memset(dst_np, 0, ZB_BOARD_SQUARES * sizeof(int32_t));

    if (mtype == ZB_MOVE_TILE_PLACEMENT) {
      const int r0 = move_get_row_start(m);
      const int c0 = move_get_col_start(m);
      const int d = move_get_dir(m);
      for (int j = 0; j < tlen; j++) {
        const MachineLetter ml = move_get_tile(m, j);
        if (ml == PLAYED_THROUGH_MARKER) {
          continue;
        }
        const int r = r0 + (d ? j : 0);
        const int c = c0 + (d ? 0 : j);
        board_set_letter(sb, r, c, ml);
        tiles_on_board++;
        dst_np[r * ZB_BOARD_DIM + c] = 1;
      }
    }

    if (tiles_on_board > 0) {
      board_increment_tiles_played(sb, tiles_on_board);
    }
    game_gen_all_cross_sets(scratch);
    board_update_all_anchors(sb);

    const size_t sq_base = (size_t)item * ZB_BOARD_SQUARES;
    const size_t dir_base = sq_base * 2u;
    int32_t *dst_bt = out_board_tiles + sq_base;
    int32_t *dst_bb = out_board_is_blank + sq_base;
    int32_t *dst_cs = out_cross_sets + dir_base;
    int32_t *dst_csc = out_cross_scores + dir_base;
    int32_t *dst_anc = out_anchors + dir_base;

    for (int r = 0; r < ZB_BOARD_DIM; r++) {
      for (int c = 0; c < ZB_BOARD_DIM; c++) {
        const size_t sq_idx = (size_t)(r * ZB_BOARD_DIM + c);
        const MachineLetter raw = board_get_letter(sb, r, c);
        const bool occupied = (raw != ALPHABET_EMPTY_SQUARE_MARKER);
        dst_bt[sq_idx] =
            occupied ? (int32_t)get_unblanked_machine_letter(raw) : 0;
        dst_bb[sq_idx] = (occupied && get_is_blanked(raw)) ? 1 : 0;
        for (int dir_i = 0; dir_i < 2; dir_i++) {
          const size_t d_idx = sq_idx * 2u + (size_t)dir_i;
          if (occupied) {
            dst_cs[d_idx] = 0;
            dst_csc[d_idx] = 0;
          } else {
            dst_cs[d_idx] =
                (int32_t)(board_get_cross_set(sb, r, c, dir_i, 0) & cs_mask);
            dst_csc[d_idx] =
                equity_points_int(board_get_cross_score(sb, r, c, dir_i, 0));
          }
          dst_anc[d_idx] = board_get_anchor(sb, r, c, dir_i) ? 1 : 0;
        }
      }
    }

    compute_leave_for_move(m, cur_rack, &leave_rack);
    int32_t *dst_lv = out_leave_counts + (size_t)item * ZB_ALPHABET_SIZE;
    int32_t *dst_un = out_unseen_counts + (size_t)item * ZB_ALPHABET_SIZE;
    for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
      const int lv_c = (int)rack_get_letter(&leave_rack, ml);
      dst_lv[ml] = (int32_t)lv_c;
      int un_c = pre_unseen[ml];
      if (mtype == ZB_MOVE_EXCHANGE) {
        /* Returned tiles (my_rack - leave) go back into bag -> unseen pool increases */
        const int returned = (int)rack_get_letter(cur_rack, ml) - lv_c;
        un_c += returned;
      }
      dst_un[ml] = (int32_t)(un_c > 0 ? un_c : 0);
    }

    int32_t *dst_sc = out_pre_scalars + (size_t)item * 6u;
    memcpy(dst_sc, pre_sc, 6 * sizeof(int32_t));
    out_move_type[item] = (int32_t)mtype;
    out_move_score[item] = equity_points_int(move_get_score(m));
    out_tiles_played[item] = (int32_t)tplayed;
    out_is_bingo[item] =
        (mtype == ZB_MOVE_TILE_PLACEMENT && tplayed == ZB_RACK_SIZE) ? 1 : 0;
  }

  return 0;
}

/*
 * Pure-rules exact bag==0 endgame solver via MAGPIE endgame_solve_inline.
 * Returns 1 if a best move was found, 0 if skipped (e.g. bag > 0 or game over),
 * -1 on error. Sets *out_is_exact = 1 iff search finished to exact completion.
 * If actual_move_idx >= 0, also computes the exact spread delta for that move
 * (setting *out_actual_valid = 1 and *out_actual_spread_delta).
 */
int zb_solve_endgame(int plies, double soft_time_sec, double hard_time_sec,
                     int first_win, int actual_move_idx,
                     int32_t *out_best_move_idx, int32_t *out_spread_delta,
                     int32_t *out_depth, int32_t *out_is_exact,
                     int32_t *out_actual_valid,
                     int32_t *out_actual_spread_delta, char *out_pv_buf,
                     int out_pv_buf_len) {
  if (!g_zb.initialized || !out_best_move_idx || !out_spread_delta ||
      !out_depth || !out_is_exact) {
    set_error("invalid args to zb_solve_endgame");
    return -1;
  }
  *out_best_move_idx = -1;
  *out_spread_delta = 0;
  *out_depth = -1;
  *out_is_exact = 0;
  if (out_actual_valid) {
    *out_actual_valid = 0;
  }
  if (out_actual_spread_delta) {
    *out_actual_spread_delta = 0;
  }
  if (out_pv_buf && out_pv_buf_len > 0) {
    out_pv_buf[0] = '\0';
  }

  Game *g = g_zb.game;
  if (game_over(g) || bag_get_letters(game_get_bag(g)) != 0) {
    return 0;
  }
  if (!g_zb.last_gen_valid || move_list_get_count(g_zb.ml) <= 0) {
    if (zb_gen_moves() <= 0) {
      return 0;
    }
  }

  transposition_table_reset(g_zb.eg_tt);
  endgame_results_reset(g_zb.eg_res);
  thread_control_set_status(g_zb.eg_tc, THREAD_CONTROL_STATUS_STARTED);

  int eff_plies = plies;
  if (eff_plies <= 0) {
    const int n0 = rack_get_total_letters(player_get_rack(game_get_player(g, 0)));
    const int n1 = rack_get_total_letters(player_get_rack(game_get_player(g, 1)));
    eff_plies = n0 + n1 + 5;
    if (eff_plies > 24) {
      eff_plies = 24;
    }
  }

  const Move *actual_mv = NULL;
  if (actual_move_idx >= 0 && actual_move_idx < move_list_get_count(g_zb.ml)) {
    actual_mv = move_list_get_move(g_zb.ml, actual_move_idx);
  }

  EndgameArgs ea;
  endgame_args_fill(
      g_zb.eg_tc, g, /*tt_fraction_of_mem=*/0.0, eff_plies,
      DEFAULT_INITIAL_SMALL_MOVE_ARENA_SIZE, /*num_threads=*/1,
      /*use_heuristics=*/true, /*num_top_moves=*/1, NULL, NULL, NULL, NULL,
      NULL, NULL, DUAL_LEXICON_MODE_IGNORANT, /*forced_pass_bypass=*/true,
      /*incremental_movegen=*/true, /*disable_best_reply_shortcuts=*/false,
      /*enable_pv_display=*/false,
      soft_time_sec > 0.0 ? soft_time_sec : 0.0,
      hard_time_sec > 0.0 ? hard_time_sec : 0.0,
      /*seed=*/0x5EED1234ULL, /*skip_word_pruning=*/false, g_zb.eg_tt,
      /*max_workers=*/0, /*first_win=*/first_win != 0,
      /*first_win_fallback_moves=*/0, /*use_initial_window=*/false, 0, 0, 0,
      actual_mv, &ea);
  ea.static_leaf_playouts = false;

  endgame_solve_inline(&g_zb.eg_ctx, &ea, g_zb.eg_res);

  const int depth = endgame_results_get_depth(g_zb.eg_res, ENDGAME_RESULT_BEST);
  if (depth < 1) {
    return 0;
  }
  const PVLine *pv =
      endgame_results_get_pvline(g_zb.eg_res, ENDGAME_RESULT_BEST);
  if (!pv || pv->num_moves <= 0) {
    return 0;
  }

  Move best_mv;
  memset(&best_mv, 0, sizeof(best_mv));
  small_move_to_move(&best_mv, &pv->moves[0], game_get_board(g));
  const int matched = match_move_in_list(game_get_board(g), g_zb.ml, &best_mv);
  if (matched < 0) {
    set_error("endgame best move not found in legal move list");
    return -1;
  }

  const bool finished =
      (endgame_results_get_status(g_zb.eg_res) == ENDGAME_RESULT_STATUS_FINISHED);
  const bool exact = finished && (depth >= eff_plies);
  *out_best_move_idx = matched;
  *out_spread_delta =
      endgame_results_get_value(g_zb.eg_res, ENDGAME_RESULT_BEST);
  *out_depth = depth;
  *out_is_exact = exact ? 1 : 0;

  if (out_actual_valid && out_actual_spread_delta && actual_mv && exact &&
      endgame_results_get_actual_move_found(g_zb.eg_res)) {
    *out_actual_valid = 1;
    *out_actual_spread_delta =
        endgame_results_get_value(g_zb.eg_res, ENDGAME_RESULT_ACTUAL);
  }

  /* Format Principal Variation line by replaying PV on scratch_game */
  if (out_pv_buf && out_pv_buf_len > 1) {
    game_copy(g_zb.scratch_game, g);
    StringBuilder *pv_sb = string_builder_create();
    Rack tmp_leave;
    for (int i = 0; i < pv->num_moves; i++) {
      Move step_mv;
      memset(&step_mv, 0, sizeof(step_mv));
      small_move_to_move(&step_mv, &pv->moves[i],
                         game_get_board(g_zb.scratch_game));
      if (i > 0) {
        string_builder_add_string(pv_sb, " | ");
      }
      string_builder_add_move(pv_sb, game_get_board(g_zb.scratch_game), &step_mv,
                              g_zb.ld, true);
      rack_set_dist_size_and_reset(&tmp_leave, ZB_ALPHABET_SIZE);
      if (!game_over(g_zb.scratch_game)) {
        play_move(&step_mv, g_zb.scratch_game, &tmp_leave);
      }
    }
    char *pv_str = string_builder_dump_and_destroy(pv_sb, NULL);
    snprintf(out_pv_buf, (size_t)out_pv_buf_len, "%s", pv_str);
    free(pv_str);
  }

  return 1;
}

/* ---------------- Native MAGPIE GCG Parser & Replay ---------------- */

static const char *event_type_name(game_event_t t) {
  switch (t) {
  case GAME_EVENT_TILE_PLACEMENT_MOVE:
    return "play";
  case GAME_EVENT_EXCHANGE:
    return "exchange";
  case GAME_EVENT_PASS:
    return "pass";
  case GAME_EVENT_PHONY_TILES_RETURNED:
    return "phony_returned";
  case GAME_EVENT_CHALLENGE_BONUS:
    return "challenge_bonus";
  case GAME_EVENT_END_RACK_POINTS:
    return "end_rack_points";
  case GAME_EVENT_END_RACK_PENALTY:
    return "end_rack_penalty";
  case GAME_EVENT_TIME_PENALTY:
    return "time_penalty";
  default:
    return "unknown";
  }
}

int zb_gcg_load(const char *gcg_text) {
  if (!g_zb.initialized || !gcg_text || gcg_text[0] == '\0') {
    set_error("invalid state or empty GCG text");
    return -1;
  }

  if (g_zb.gcg_meta_json) {
    free(g_zb.gcg_meta_json);
    g_zb.gcg_meta_json = NULL;
  }
  if (g_zb.gcg_history) {
    game_history_destroy(g_zb.gcg_history);
    g_zb.gcg_history = NULL;
  }

  GameHistory *gh = game_history_create();
  ErrorStack *err = error_stack_create();
  GCGParser *parser = gcg_parser_create(gcg_text, gh, "NWL23", err);
  if (!error_stack_is_empty(err) || !parser) {
    set_error_from_stack(err);
    goto fail;
  }

  parse_gcg_settings(parser, err);
  if (!error_stack_is_empty(err)) {
    set_error_from_stack(err);
    goto fail;
  }

  /* Validate into scratch_game so a bad GCG never corrupts g_zb.game or last_gen_valid */
  game_reset(g_zb.scratch_game);
  parse_gcg_events(parser, g_zb.scratch_game, err);
  if (!error_stack_is_empty(err)) {
    set_error_from_stack(err);
    goto fail;
  }

  gcg_parser_destroy(parser);
  parser = NULL;

  /* Build metadata + event list JSON */
  StringBuilder *sb = string_builder_create();
  string_builder_add_string(sb, "{");
  string_builder_add_string(sb, "\"player0Name\":");
  sb_append_json_escaped(sb, game_history_player_get_name(gh, 0));
  string_builder_add_string(sb, ",\"player0Nick\":");
  sb_append_json_escaped(sb, game_history_player_get_nickname(gh, 0));
  string_builder_add_string(sb, ",\"player1Name\":");
  sb_append_json_escaped(sb, game_history_player_get_name(gh, 1));
  string_builder_add_string(sb, ",\"player1Nick\":");
  sb_append_json_escaped(sb, game_history_player_get_nickname(gh, 1));
  string_builder_add_string(sb, ",\"title\":");
  sb_append_json_escaped(sb, game_history_get_title(gh));
  string_builder_add_string(sb, ",\"description\":");
  sb_append_json_escaped(sb, game_history_get_description(gh));
  string_builder_add_string(sb, ",\"lexicon\":");
  sb_append_json_escaped(sb, game_history_get_lexicon_name(gh));

  const int n_events = game_history_get_num_events(gh);
  string_builder_add_formatted_string(sb, ",\"numEvents\":%d,\"events\":[",
                                      n_events);

  StringBuilder *rk_sb = string_builder_create();
  for (int i = 0; i < n_events; i++) {
    const GameEvent *ev = game_history_get_event(gh, i);
    const game_event_t etype = game_event_get_type(ev);
    const int pidx = game_event_get_player_index(ev);
    const int32_t mv_score = equity_points_int(game_event_get_move_score(ev));
    const int32_t cum_score =
        equity_points_int(game_event_get_cumulative_score(ev));
    const int32_t sc_adj =
        equity_points_int(game_event_get_score_adjustment(ev));
    const char *cgp_mv = game_event_get_cgp_move_string(ev);
    const char *note = game_event_get_note(ev);

    string_builder_clear(rk_sb);
    const Rack *rk = game_event_get_const_rack(ev);
    if (rk && rack_get_dist_size(rk) > 0) {
      string_builder_add_rack(rk_sb, rk, g_zb.ld, false);
    }

    if (i > 0) {
      string_builder_add_char(sb, ',');
    }
    string_builder_add_formatted_string(
        sb, "{\"index\":%d,\"type\":\"%s\",\"playerIndex\":%d,\"rack\":", i,
        event_type_name(etype), pidx);
    sb_append_json_escaped(sb, string_builder_peek(rk_sb));
    string_builder_add_string(sb, ",\"cgpMove\":");
    sb_append_json_escaped(sb, cgp_mv ? cgp_mv : "");
    string_builder_add_formatted_string(
        sb, ",\"score\":%d,\"cumScore\":%d,\"scoreAdj\":%d,\"note\":", mv_score,
        cum_score, sc_adj);
    sb_append_json_escaped(sb, note ? note : "");
    string_builder_add_char(sb, '}');
  }
  string_builder_destroy(rk_sb);
  string_builder_add_string(sb, "]}");

  g_zb.gcg_meta_json = string_builder_dump_and_destroy(sb, NULL);
  g_zb.gcg_history = gh;
  g_zb.has_seeded_origin = false;
  g_zb.last_gen_valid = false;
  error_stack_destroy(err);
  return n_events;

fail:
  if (parser) {
    gcg_parser_destroy(parser);
  }
  if (gh) {
    game_history_destroy(gh);
  }
  error_stack_destroy(err);
  return -1;
}

const char *zb_gcg_get_meta_json(void) {
  return g_zb.gcg_meta_json ? g_zb.gcg_meta_json : "{}";
}

/*
 * Seek g_zb.game to the exact position BEFORE `event_index` (0..num_events).
 * Ensures both players' racks are drawn from the bag at ply 0 so bag_size=86
 * and opp_rack_size=7 match training distribution cleanly.
 */
int zb_gcg_seek(int event_index) {
  if (!g_zb.initialized || !g_zb.gcg_history) {
    set_error("no GCG loaded");
    return -1;
  }
  const int n_events = game_history_get_num_events(g_zb.gcg_history);
  if (event_index < 0 || event_index > n_events) {
    set_error("event_index out of range");
    return -1;
  }

  ErrorStack *err = error_stack_create();
  game_play_n_events(g_zb.gcg_history, g_zb.game, event_index, false, err);
  if (!error_stack_is_empty(err)) {
    set_error_from_stack(err);
    error_stack_destroy(err);
    return -1;
  }
  error_stack_destroy(err);

  /* MAGPIE's game_play_n_events leaves the off-turn player's rack empty (in the
   * bag) whenever bag > 0. Populate opp_rack from opp's next recorded rack (or
   * draw_to_full_rack if none) so bag_size, opp_rack_size, and unseen_counts
   * (= bag + opp_rack, invariant to which tiles are in opp_rack) match the exact
   * live game distribution on every ply (not only ply 0). */
  if (!game_over(g_zb.game)) {
    const int cur_p = game_get_player_on_turn_index(g_zb.game);
    const int opp_p = 1 - cur_p;
    const int opp_draw_idx = game_get_player_draw_index(g_zb.game, opp_p);
    Rack *opp_rack = player_get_rack(game_get_player(g_zb.game, opp_p));
    Bag *bag = game_get_bag(g_zb.game);
    if (rack_is_empty(opp_rack) && bag_get_letters(bag) > 0) {
      const Rack *opp_next = NULL;
      for (int i = event_index; i < n_events; i++) {
        const GameEvent *ev = game_history_get_event(g_zb.gcg_history, i);
        const game_event_t et = game_event_get_type(ev);
        if (game_event_get_player_index(ev) == opp_p &&
            (et == GAME_EVENT_TILE_PLACEMENT_MOVE || et == GAME_EVENT_EXCHANGE ||
             et == GAME_EVENT_PASS || et == GAME_EVENT_END_RACK_PENALTY)) {
          const Rack *cand = game_event_get_const_rack(ev);
          if (cand && !rack_is_empty(cand)) {
            opp_next = cand;
            break;
          }
        }
      }
      if (opp_next) {
        for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
          int cnt = (int)rack_get_letter(opp_next, ml);
          for (int c = 0; c < cnt; c++) {
            if (bag_draw_letter(bag, (MachineLetter)ml, opp_draw_idx)) {
              rack_add_letter(opp_rack, (MachineLetter)ml);
            }
          }
        }
      }
      /* Ensure full rack (up to min(7, bag + current)) if no future event or partial */
      if (rack_get_total_letters(opp_rack) < ZB_RACK_SIZE &&
          bag_get_letters(bag) > 0) {
        draw_to_full_rack(g_zb.game, opp_p);
      }
    }
  }

  /* Count player turns elapsed before event_index */
  int turns = 0;
  for (int i = 0; i < event_index; i++) {
    const game_event_t et =
        game_event_get_type(game_history_get_event(g_zb.gcg_history, i));
    if (et == GAME_EVENT_TILE_PLACEMENT_MOVE || et == GAME_EVENT_EXCHANGE ||
        et == GAME_EVENT_PASS) {
      turns++;
    }
  }
  g_zb.turn_number = turns;
  g_zb.last_gen_valid = false;
  move_list_reset(g_zb.ml);
  return 0;
}

/*
 * After zb_gcg_seek(event_index) and zb_gen_moves(), find the move_idx in g_zb.ml
 * matching event `event_index`. Returns >=0 if found, -1 if not found (e.g., phony
 * or non-move event).
 */
int zb_gcg_match_event_move(int event_index) {
  if (!g_zb.initialized || !g_zb.gcg_history || !g_zb.last_gen_valid) {
    return -1;
  }
  const int n_events = game_history_get_num_events(g_zb.gcg_history);
  if (event_index < 0 || event_index >= n_events) {
    return -1;
  }
  const GameEvent *ev = game_history_get_event(g_zb.gcg_history, event_index);
  const game_event_t et = game_event_get_type(ev);
  if (et != GAME_EVENT_TILE_PLACEMENT_MOVE && et != GAME_EVENT_EXCHANGE &&
      et != GAME_EVENT_PASS) {
    return -1;
  }
  const ValidatedMoves *vms = game_event_get_vms(ev);
  if (!vms || validated_moves_get_number_of_moves(vms) <= 0) {
    return -1;
  }
  const Move *target = validated_moves_get_move(vms, 0);
  return match_move_in_list(game_get_board(g_zb.game), g_zb.ml, target);
}

/*
 * Strictly public 27-tile counterfactual movegen on the pre-opponent-move board
 * matching zeroberry/models/belief.py::compute_counterfactual_27 &
 * csrc/magpie_rl.c::mrl_vec_fork_set_mover_rack_csr.
 *
 * When use_prev_play == 1, uses g_zb.prev_play_game (Play mode snapshot right
 * before the opponent's move). When use_prev_play == 0, uses g_zb.game (which
 * the caller has already sought to the pre-opponent-move GCG event).
 *
 * Returns total CSR moves T >= 0 stored in g_zb.cf_store (copy via
 * zb_belief_cf_copy_moves), or -1 on error.
 */
int zb_belief_cf_run(
    int use_prev_play, const int32_t *placed_counts, const int32_t *unseen_after,
    int actual_score, int actual_tiles_played, int actual_row, int actual_col,
    int actual_dir, int actual_tlen, const int32_t *actual_tiles,
    const int32_t *actual_tib, float *out_cf4, int32_t *out_active_c,
    int32_t *out_num_active, int32_t *out_board_bt, int32_t *out_board_bb,
    int32_t *out_board_cs, int32_t *out_board_csc, int32_t *out_board_anc,
    int32_t *out_obs_rack, int32_t *out_obs_unseen, int32_t *out_obs_scalars,
    int32_t *out_move_offsets, int32_t *out_matched_local) {
  if (!g_zb.initialized || !placed_counts || !unseen_after || !out_cf4 ||
      !out_active_c || !out_num_active || !out_move_offsets ||
      !out_matched_local) {
    set_error("invalid args to zb_belief_cf_run");
    return -1;
  }
  memset(out_cf4, 0, ZB_ALPHABET_SIZE * 4 * sizeof(float));
  *out_num_active = 0;
  out_move_offsets[0] = 0;
  g_zb.cf_store.count = 0;

  if (actual_tiles_played <= 0 || actual_tiles_played >= ZB_RACK_SIZE) {
    return 0;
  }

  const Game *src_game = use_prev_play ? g_zb.prev_play_game : g_zb.game;
  const int src_turn =
      use_prev_play ? g_zb.prev_play_turn_number : g_zb.turn_number;
  if (use_prev_play && !g_zb.has_prev_play) {
    return 0;
  }
  if (!src_game || game_over(src_game)) {
    return 0;
  }

  /* Extract shared pre-move board arrays once for Observer-Q */
  const Board *src_board = game_get_board(src_game);
  const bool empty_board = (board_get_tiles_played(src_board) == 0);
  const uint64_t cs_mask = g_zb.cross_set_mask;
  for (int r = 0; r < ZB_BOARD_DIM; r++) {
    for (int c = 0; c < ZB_BOARD_DIM; c++) {
      const int sq_idx = r * ZB_BOARD_DIM + c;
      const MachineLetter raw = board_get_letter(src_board, r, c);
      const bool occ = (raw != ALPHABET_EMPTY_SQUARE_MARKER);
      if (out_board_bt) {
        out_board_bt[sq_idx] =
            occ ? (int32_t)get_unblanked_machine_letter(raw) : 0;
      }
      if (out_board_bb) {
        out_board_bb[sq_idx] = (occ && get_is_blanked(raw)) ? 1 : 0;
      }
      if (out_board_cs || out_board_csc || out_board_anc) {
        for (int d = 0; d < 2; d++) {
          const int d_idx = sq_idx * 2 + d;
          if (out_board_cs) {
            out_board_cs[d_idx] =
                occ ? 0
                    : (int32_t)(board_get_cross_set(src_board, r, c, d, 0) &
                                cs_mask);
          }
          if (out_board_csc) {
            out_board_csc[d_idx] =
                occ ? 0
                    : equity_points_int(
                          board_get_cross_score(src_board, r, c, d, 0));
          }
          if (out_board_anc) {
            out_board_anc[d_idx] =
                board_get_anchor(src_board, r, c, d) ? 1 : 0;
          }
        }
      }
    }
  }

  /* Canonical target coordinates for empty-board vertical opening plays:
   * raw MAGPIE generate_moves only emits horizontal openings on empty board. */
  const int match_row = (empty_board && actual_dir == 1) ? actual_col : actual_row;
  const int match_col = (empty_board && actual_dir == 1) ? actual_row : actual_col;
  const int match_dir = (empty_board && actual_dir == 1) ? 0 : actual_dir;

  int num_active = 0;
  Rack leave_rack;
  for (int c_tile = 0; c_tile < ZB_ALPHABET_SIZE; c_tile++) {
    if (unseen_after[c_tile] <= 0) {
      continue;
    }

    game_copy(g_zb.scratch_game, src_game);
    const int cur_idx = game_get_player_on_turn_index(g_zb.scratch_game);
    const int opp_idx = 1 - cur_idx;
    const int cur_draw_idx = game_get_player_draw_index(g_zb.scratch_game, cur_idx);
    Bag *bag = game_get_bag(g_zb.scratch_game);
    Player *cur_p = game_get_player(g_zb.scratch_game, cur_idx);
    const Player *opp_p = game_get_player(g_zb.scratch_game, opp_idx);
    Rack *cur_rack = player_get_rack(cur_p);
    const Rack *opp_rack = player_get_rack(opp_p);

    /* Erase hidden mover rack & pull strictly public hypothetical rack placed + e_c */
    return_rack_to_bag(g_zb.scratch_game, cur_idx);
    bool pull_ok = true;
    int total_pulled = 0;
    for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
      int cnt = placed_counts[ml] + (ml == c_tile ? 1 : 0);
      total_pulled += cnt;
      if (total_pulled > ZB_RACK_SIZE) {
        pull_ok = false;
        break;
      }
      for (int k = 0; k < cnt; k++) {
        if (!bag_draw_letter(bag, (MachineLetter)ml, cur_draw_idx)) {
          pull_ok = false;
          break;
        }
        rack_add_letter(cur_rack, (MachineLetter)ml);
      }
      if (!pull_ok) {
        break;
      }
    }
    if (!pull_ok) {
      continue;
    }

    /* Generate all legal moves (raw MAGPIE, no vertical empty-board mirror, matching C training) */
    for (;;) {
      move_list_reset(g_zb.cf_ml);
      MoveGenArgs args = {0};
      args.game = g_zb.scratch_game;
      args.move_list = g_zb.cf_ml;
      args.move_record_type = MOVE_RECORD_ALL;
      args.move_sort_type = MOVE_SORT_SCORE;
      args.target_equity = EQUITY_MAX_VALUE;
      args.disable_pat = true;
      generate_moves(&args);

      const int count = move_list_get_count(g_zb.cf_ml);
      const int cap = move_list_get_capacity(g_zb.cf_ml);
      if (count + 1 <= cap) {
        break;
      }
      if (cap >= ZB_MAX_MOVE_CAP) {
        break;
      }
      int next_cap = cap * 2;
      if (next_cap > ZB_MAX_MOVE_CAP) {
        next_cap = ZB_MAX_MOVE_CAP;
      }
      move_list_resize(g_zb.cf_ml, next_cap);
    }

    const int n_moves = move_list_get_count(g_zb.cf_ml);
    const int b_idx = num_active;
    out_active_c[b_idx] = c_tile;

    /* Per-env rack / unseen / scalars for Observer-Q */
    if (out_obs_rack) {
      int32_t *rdst = out_obs_rack + (size_t)b_idx * ZB_ALPHABET_SIZE;
      for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
        rdst[ml] = (int32_t)rack_get_letter(cur_rack, ml);
      }
    }
    if (out_obs_unseen) {
      int tmp[MAX_ALPHABET_SIZE];
      memset(tmp, 0, sizeof(tmp));
      bag_increment_unseen_count(bag, tmp);
      rack_increment_unseen_count(opp_rack, tmp);
      int32_t *udst = out_obs_unseen + (size_t)b_idx * ZB_ALPHABET_SIZE;
      for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
        udst[ml] = (int32_t)tmp[ml];
      }
    }
    if (out_obs_scalars) {
      int32_t *sdst = out_obs_scalars + (size_t)b_idx * 6;
      sdst[0] = equity_points_int(player_get_score(cur_p));
      sdst[1] = equity_points_int(player_get_score(opp_p));
      sdst[2] = (int32_t)bag_get_letters(bag);
      sdst[3] = (int32_t)rack_get_total_letters(opp_rack);
      sdst[4] = (int32_t)game_get_consecutive_scoreless_turns(g_zb.scratch_game);
      sdst[5] = (int32_t)src_turn;
    }

    if (!cf_store_ensure(&g_zb.cf_store, g_zb.cf_store.count + n_moves)) {
      set_error("OOM in zb_belief_cf_run");
      return -1;
    }

    int max_sc = -1000000;
    int max_tp = 0;
    int n_higher = 0;
    bool has_place = false;
    int matched_loc = -1;

    for (int i = 0; i < n_moves; i++) {
      const Move *m = move_list_get_move(g_zb.cf_ml, i);
      const uint8_t mtype = map_move_type(move_get_type(m));
      const int tlen = move_get_tiles_length(m);
      const int tplayed = move_get_tiles_played(m);
      const int m_row = (mtype == ZB_MOVE_TILE_PLACEMENT) ? (int)move_get_row_start(m) : 0;
      const int m_col = (mtype == ZB_MOVE_TILE_PLACEMENT) ? (int)move_get_col_start(m) : 0;
      const int m_dir = (mtype == ZB_MOVE_TILE_PLACEMENT) ? (int)move_get_dir(m) : 0;
      const int m_sc = equity_points_int(move_get_score(m));

      if (mtype == ZB_MOVE_TILE_PLACEMENT) {
        has_place = true;
        if (m_sc > max_sc) max_sc = m_sc;
        if (tplayed > max_tp) max_tp = tplayed;
        if (m_sc > actual_score) n_higher++;
      }

      const int dst_i = g_zb.cf_store.count++;
      g_zb.cf_store.env_idx[dst_i] = b_idx;
      g_zb.cf_store.move_type[dst_i] = (int32_t)mtype;
      g_zb.cf_store.row[dst_i] = (int32_t)m_row;
      g_zb.cf_store.col[dst_i] = (int32_t)m_col;
      g_zb.cf_store.dir[dst_i] = (int32_t)m_dir;
      g_zb.cf_store.tiles_length[dst_i] = (int32_t)tlen;
      g_zb.cf_store.tiles_played[dst_i] = (int32_t)tplayed;
      g_zb.cf_store.score[dst_i] = (int32_t)m_sc;
      g_zb.cf_store.is_bingo[dst_i] =
          (mtype == ZB_MOVE_TILE_PLACEMENT && tplayed == ZB_RACK_SIZE) ? 1 : 0;

      int32_t *t_dst = g_zb.cf_store.tiles + (size_t)dst_i * ZB_MOVE_MAX_TILES;
      int32_t *b_dst = g_zb.cf_store.tile_is_blank + (size_t)dst_i * ZB_MOVE_MAX_TILES;
      memset(t_dst, 0, ZB_MOVE_MAX_TILES * sizeof(int32_t));
      memset(b_dst, 0, ZB_MOVE_MAX_TILES * sizeof(int32_t));
      const int copy_len = (tlen < ZB_MOVE_MAX_TILES) ? tlen : ZB_MOVE_MAX_TILES;
      if (mtype == ZB_MOVE_TILE_PLACEMENT) {
        for (int k = 0; k < copy_len; k++) {
          const MachineLetter raw = move_get_tile(m, k);
          if (raw != PLAYED_THROUGH_MARKER) {
            t_dst[k] = (int32_t)get_unblanked_machine_letter(raw);
            b_dst[k] = get_is_blanked(raw) ? 1 : 0;
          }
        }
        if (matched_loc < 0 && actual_tiles && actual_tib && m_row == match_row &&
            m_col == match_col && m_dir == match_dir && tlen == actual_tlen) {
          bool same = true;
          for (int k = 0; k < copy_len; k++) {
            if (t_dst[k] != actual_tiles[k] || b_dst[k] != actual_tib[k]) {
              same = false;
              break;
            }
          }
          if (same) {
            matched_loc = i;
          }
        }
      } else if (mtype == ZB_MOVE_EXCHANGE) {
        for (int k = 0; k < copy_len; k++) {
          const MachineLetter raw = move_get_tile(m, k);
          t_dst[k] = (int32_t)raw;
          b_dst[k] = (raw == BLANK_MACHINE_LETTER) ? 1 : 0;
        }
      }

      compute_leave_for_move(m, cur_rack, &leave_rack);
      int32_t *l_dst = g_zb.cf_store.leave_counts + (size_t)dst_i * ZB_ALPHABET_SIZE;
      for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
        l_dst[ml] = (int32_t)rack_get_letter(&leave_rack, ml);
      }
    }

    if (has_place) {
      float f0 = (float)(max_sc - actual_score) / 50.0f;
      if (f0 < -1.0f) f0 = -1.0f;
      if (f0 > 3.0f) f0 = 3.0f;
      float f1 = (float)(max_tp - actual_tiles_played) / 7.0f;
      if (f1 < 0.0f) f1 = 0.0f;
      if (f1 > 1.0f) f1 = 1.0f;
      float f2 = log1pf((float)n_higher) / 5.0f;
      float f3 = (actual_tiles_played == 6 && max_tp == 7) ? 1.0f : 0.0f;
      out_cf4[c_tile * 4 + 0] = f0;
      out_cf4[c_tile * 4 + 1] = f1;
      out_cf4[c_tile * 4 + 2] = f2;
      out_cf4[c_tile * 4 + 3] = f3;
    }

    out_matched_local[b_idx] = matched_loc;
    num_active++;
    out_move_offsets[num_active] = g_zb.cf_store.count;
  }

  *out_num_active = num_active;
  return g_zb.cf_store.count;
}

int zb_belief_cf_copy_moves(
    int32_t *env_idx, int32_t *move_type, int32_t *row, int32_t *col,
    int32_t *dir, int32_t *tiles_length, int32_t *tiles_played, int32_t *tiles,
    int32_t *tile_is_blank, int32_t *score, int32_t *leave_counts,
    int32_t *is_bingo) {
  if (!g_zb.initialized) {
    return -1;
  }
  const int n = g_zb.cf_store.count;
  if (n <= 0) {
    return 0;
  }
  const size_t sz = (size_t)n;
  if (env_idx) memcpy(env_idx, g_zb.cf_store.env_idx, sz * sizeof(int32_t));
  if (move_type) memcpy(move_type, g_zb.cf_store.move_type, sz * sizeof(int32_t));
  if (row) memcpy(row, g_zb.cf_store.row, sz * sizeof(int32_t));
  if (col) memcpy(col, g_zb.cf_store.col, sz * sizeof(int32_t));
  if (dir) memcpy(dir, g_zb.cf_store.dir, sz * sizeof(int32_t));
  if (tiles_length) memcpy(tiles_length, g_zb.cf_store.tiles_length, sz * sizeof(int32_t));
  if (tiles_played) memcpy(tiles_played, g_zb.cf_store.tiles_played, sz * sizeof(int32_t));
  if (tiles) memcpy(tiles, g_zb.cf_store.tiles, sz * ZB_MOVE_MAX_TILES * sizeof(int32_t));
  if (tile_is_blank) memcpy(tile_is_blank, g_zb.cf_store.tile_is_blank, sz * ZB_MOVE_MAX_TILES * sizeof(int32_t));
  if (score) memcpy(score, g_zb.cf_store.score, sz * sizeof(int32_t));
  if (leave_counts) memcpy(leave_counts, g_zb.cf_store.leave_counts, sz * ZB_ALPHABET_SIZE * sizeof(int32_t));
  if (is_bingo) memcpy(is_bingo, g_zb.cf_store.is_bingo, sz * sizeof(int32_t));
  return n;
}

/* ---------------- Batched CRN & Exact Bag 1/2 Search Pool ---------------- */

static bool ensure_search_pool(void) {
  if (g_zb.search_pool_ready) {
    return true;
  }
  GameArgs args = {
      .players_data = g_zb.players_data,
      .board_layout = g_zb.board_layout,
      .ld = g_zb.ld,
      .game_variant = GAME_VARIANT_CLASSIC,
      .bingo_bonus = DEFAULT_BINGO_BONUS,
      .seed = 1,
  };
  for (int s = 0; s < ZB_SEARCH_MAX_SLOTS; s++) {
    g_zb.search_games[s] = game_create(&args);
    g_zb.search_mls[s] = move_list_create(1024);
    if (!g_zb.search_games[s] || !g_zb.search_mls[s]) {
      for (int j = 0; j <= s; j++) {
        if (g_zb.search_mls[j]) {
          move_list_destroy(g_zb.search_mls[j]);
          g_zb.search_mls[j] = NULL;
        }
        if (g_zb.search_games[j]) {
          game_destroy(g_zb.search_games[j]);
          g_zb.search_games[j] = NULL;
        }
      }
      set_error("OOM creating search pool");
      return false;
    }
    game_set_backup_mode(g_zb.search_games[s], BACKUP_MODE_OFF);
    g_zb.search_turns[s] = 0;
  }
  g_zb.search_pool_ready = true;
  return true;
}

static void gen_moves_into_ml(Game *g, MoveList *ml) {
  for (;;) {
    move_list_reset(ml);
    MoveGenArgs args = {0};
    args.game = g;
    args.move_list = ml;
    args.move_record_type = MOVE_RECORD_ALL;
    args.move_sort_type = MOVE_SORT_SCORE;
    args.target_equity = EQUITY_MAX_VALUE;
    args.disable_pat = true;
    generate_moves(&args);

    const int count = move_list_get_count(ml);
    const int cap = move_list_get_capacity(ml);
    if (count + 1 <= cap || cap >= ZB_MAX_MOVE_CAP) {
      break;
    }
    int next_cap = cap * 2;
    if (next_cap > ZB_MAX_MOVE_CAP) {
      next_cap = ZB_MAX_MOVE_CAP;
    }
    move_list_resize(ml, next_cap);
  }
}

static bool append_slot_moves_to_store(int slot) {
  const Game *g = g_zb.search_games[slot];
  const MoveList *ml = g_zb.search_mls[slot];
  const int n_moves = move_list_get_count(ml);
  if (n_moves <= 0) {
    return true;
  }
  if (!cf_store_ensure(&g_zb.search_store, g_zb.search_store.count + n_moves)) {
    set_error("OOM in search move store");
    return false;
  }
  const int cur_idx = game_get_player_on_turn_index(g);
  const Rack *cur_rack = player_get_rack(game_get_player(g, cur_idx));
  Rack leave_rack;

  for (int i = 0; i < n_moves; i++) {
    const Move *m = move_list_get_move(ml, i);
    const uint8_t mtype = map_move_type(move_get_type(m));
    const int tlen = move_get_tiles_length(m);
    const int tplayed = move_get_tiles_played(m);

    const int dst_i = g_zb.search_store.count++;
    g_zb.search_store.env_idx[dst_i] = slot;
    g_zb.search_store.local_idx[dst_i] = i;
    g_zb.search_store.move_type[dst_i] = (int32_t)mtype;
    g_zb.search_store.row[dst_i] =
        (mtype == ZB_MOVE_TILE_PLACEMENT) ? (int32_t)move_get_row_start(m) : 0;
    g_zb.search_store.col[dst_i] =
        (mtype == ZB_MOVE_TILE_PLACEMENT) ? (int32_t)move_get_col_start(m) : 0;
    g_zb.search_store.dir[dst_i] =
        (mtype == ZB_MOVE_TILE_PLACEMENT) ? (int32_t)move_get_dir(m) : 0;
    g_zb.search_store.tiles_length[dst_i] = (int32_t)tlen;
    g_zb.search_store.tiles_played[dst_i] = (int32_t)tplayed;
    g_zb.search_store.score[dst_i] = equity_points_int(move_get_score(m));
    g_zb.search_store.is_bingo[dst_i] =
        (mtype == ZB_MOVE_TILE_PLACEMENT && tplayed == ZB_RACK_SIZE) ? 1 : 0;

    int32_t *t_dst =
        g_zb.search_store.tiles + (size_t)dst_i * ZB_MOVE_MAX_TILES;
    int32_t *b_dst =
        g_zb.search_store.tile_is_blank + (size_t)dst_i * ZB_MOVE_MAX_TILES;
    memset(t_dst, 0, ZB_MOVE_MAX_TILES * sizeof(int32_t));
    memset(b_dst, 0, ZB_MOVE_MAX_TILES * sizeof(int32_t));
    const int copy_len = (tlen < ZB_MOVE_MAX_TILES) ? tlen : ZB_MOVE_MAX_TILES;
    if (mtype == ZB_MOVE_TILE_PLACEMENT) {
      for (int k = 0; k < copy_len; k++) {
        const MachineLetter raw = move_get_tile(m, k);
        if (raw != PLAYED_THROUGH_MARKER) {
          t_dst[k] = (int32_t)get_unblanked_machine_letter(raw);
          b_dst[k] = get_is_blanked(raw) ? 1 : 0;
        }
      }
    } else if (mtype == ZB_MOVE_EXCHANGE) {
      for (int k = 0; k < copy_len; k++) {
        const MachineLetter raw = move_get_tile(m, k);
        t_dst[k] = (int32_t)raw;
        b_dst[k] = (raw == BLANK_MACHINE_LETTER) ? 1 : 0;
      }
    }

    compute_leave_for_move(m, cur_rack, &leave_rack);
    int32_t *l_dst =
        g_zb.search_store.leave_counts + (size_t)dst_i * ZB_ALPHABET_SIZE;
    for (int ml_i = 0; ml_i < ZB_ALPHABET_SIZE; ml_i++) {
      l_dst[ml_i] = (int32_t)rack_get_letter(&leave_rack, ml_i);
    }
  }
  return true;
}

static void record_slot_status(int s, int32_t *out_game_over, int32_t *out_s0,
                               int32_t *out_s1) {
  const Game *g = g_zb.search_games[s];
  if (out_game_over) {
    out_game_over[s] = game_over(g) ? 1 : 0;
  }
  if (out_s0) {
    out_s0[s] = equity_points_int(player_get_score(game_get_player(g, 0)));
  }
  if (out_s1) {
    out_s1[s] = equity_points_int(player_get_score(game_get_player(g, 1)));
  }
}

/*
 * Fork `n` (1..ZB_SEARCH_MAX_SLOTS) strictly-public CRN worlds from g_zb.game +
 * g_zb.ml. Optionally conditions opponent's hidden rack on inferred
 * `opp_leaves` [n * 27] (and optional `opp_exch` [n * 27]) from Belief v2.
 * Plays candidate move `cand_move_idx[s]` and generates moves for live slots.
 * Returns total CSR moves in g_zb.search_store, or -1 on error.
 */
int zb_search_fork_crn(int n, const int32_t *cand_move_idx,
                       const uint32_t *seed_lo, const uint32_t *seed_hi,
                       const uint8_t *opp_leaves, const uint8_t *opp_exch,
                       int32_t *out_game_over, int32_t *out_s0,
                       int32_t *out_s1) {
  if (!g_zb.initialized || !g_zb.last_gen_valid || n <= 0 ||
      n > ZB_SEARCH_MAX_SLOTS || !cand_move_idx || !seed_lo || !seed_hi) {
    set_error("invalid args to zb_search_fork_crn");
    return -1;
  }
  if (!ensure_search_pool()) {
    return -1;
  }
  const int ml_count = move_list_get_count(g_zb.ml);
  g_zb.search_store.count = 0;
  g_zb.search_active_slots = n;

  Rack tmp_leave;
  for (int s = 0; s < n; s++) {
    const int cm = cand_move_idx[s];
    if (cm < 0 || cm >= ml_count) {
      set_error("cand_move_idx out of range in zb_search_fork_crn");
      return -1;
    }
    Game *dst = g_zb.search_games[s];
    game_copy(dst, g_zb.game);
    g_zb.search_turns[s] = g_zb.turn_number;
    move_list_reset(g_zb.search_mls[s]);

    const int cur_idx = game_get_player_on_turn_index(dst);
    const int opp_idx = 1 - cur_idx;
    const int opp_draw_idx = game_get_player_draw_index(dst, opp_idx);
    Bag *bag = game_get_bag(dst);
    Rack *opp_rack = player_get_rack(game_get_player(dst, opp_idx));
    const uint64_t seed =
        ((uint64_t)seed_hi[s] << 32) | (uint64_t)seed_lo[s];

    /* Strictly public CRN: erase hidden opponent rack first */
    return_rack_to_bag(dst, opp_idx);

    if (opp_leaves) {
      const uint8_t *lv = opp_leaves + (size_t)s * ZB_ALPHABET_SIZE;
      int total_lv = 0;
      for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
        const uint8_t cnt = lv[ml];
        total_lv += (int)cnt;
        if (total_lv > ZB_RACK_SIZE) {
          set_error("opp_leaves exceeds rack size in zb_search_fork_crn");
          return -1;
        }
        for (uint8_t k = 0; k < cnt; k++) {
          if (!bag_draw_letter(bag, (MachineLetter)ml, opp_draw_idx)) {
            set_error("opp_leaves tile not in unseen bag in zb_search_fork_crn");
            return -1;
          }
          rack_add_letter(opp_rack, (MachineLetter)ml);
        }
      }

      bool has_exch = false;
      Rack pulled_ex;
      if (opp_exch) {
        const uint8_t *ex = opp_exch + (size_t)s * ZB_ALPHABET_SIZE;
        rack_set_dist_size_and_reset(&pulled_ex, ZB_ALPHABET_SIZE);
        for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
          const uint8_t cnt = ex[ml];
          for (uint8_t k = 0; k < cnt; k++) {
            if (!bag_draw_letter(bag, (MachineLetter)ml, opp_draw_idx)) {
              set_error("opp_exch tile not in unseen bag in zb_search_fork_crn");
              return -1;
            }
            rack_add_letter(&pulled_ex, (MachineLetter)ml);
            has_exch = true;
          }
        }
      }

      bag_seed(bag, seed);
      draw_to_full_rack(dst, opp_idx);

      if (has_exch) {
        for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
          const uint16_t back_cnt = rack_get_letter(&pulled_ex, ml);
          for (uint16_t k = 0; k < back_cnt; k++) {
            bag_add_letter(bag, (MachineLetter)ml, opp_draw_idx);
          }
        }
        bag_seed(bag, seed ^ 0x9e3779b97f4a7c15ULL);
      }
    } else {
      bag_seed(bag, seed);
      draw_to_full_rack(dst, opp_idx);
    }

    const Move *m = move_list_get_move(g_zb.ml, cm);
    rack_set_dist_size_and_reset(&tmp_leave, ZB_ALPHABET_SIZE);
    play_move(m, dst, &tmp_leave);
    g_zb.search_turns[s]++;
    record_slot_status(s, out_game_over, out_s0, out_s1);

    if (!game_over(dst)) {
      gen_moves_into_ml(dst, g_zb.search_mls[s]);
      if (!append_slot_moves_to_store(s)) {
        return -1;
      }
    }
  }
  return g_zb.search_store.count;
}

/* Exact pure-rules bag==1 fork matching csrc/magpie_rl.c::vec_fork_bag1_item */
int zb_search_fork_bag1(int n, const int32_t *cand_move_idx,
                        const uint8_t *bag_tiles, int32_t *out_game_over,
                        int32_t *out_s0, int32_t *out_s1) {
  if (!g_zb.initialized || !g_zb.last_gen_valid || n <= 0 ||
      n > ZB_SEARCH_MAX_SLOTS || !cand_move_idx || !bag_tiles) {
    set_error("invalid args to zb_search_fork_bag1");
    return -1;
  }
  if (!ensure_search_pool()) {
    return -1;
  }
  const int ml_count = move_list_get_count(g_zb.ml);
  g_zb.search_store.count = 0;
  g_zb.search_active_slots = n;

  Rack tmp_leave;
  for (int s = 0; s < n; s++) {
    const int cm = cand_move_idx[s];
    if (cm < 0 || cm >= ml_count) {
      set_error("cand_move_idx out of range in zb_search_fork_bag1");
      return -1;
    }
    Game *dst = g_zb.search_games[s];
    game_copy(dst, g_zb.game);
    g_zb.search_turns[s] = g_zb.turn_number;
    move_list_reset(g_zb.search_mls[s]);

    const int cur_idx = game_get_player_on_turn_index(dst);
    const int opp_idx = 1 - cur_idx;
    const int cur_draw_idx = game_get_player_draw_index(dst, cur_idx);
    Bag *bag = game_get_bag(dst);

    return_rack_to_bag(dst, opp_idx);
    const MachineLetter bt = (MachineLetter)bag_tiles[s];
    if (bt >= ZB_ALPHABET_SIZE || !bag_draw_letter(bag, bt, cur_draw_idx)) {
      set_error("bag_tile not in unseen pool in zb_search_fork_bag1");
      return -1;
    }
    draw_to_full_rack(dst, opp_idx);
    bag_add_letter(bag, bt, cur_draw_idx);

    const Move *m = move_list_get_move(g_zb.ml, cm);
    rack_set_dist_size_and_reset(&tmp_leave, ZB_ALPHABET_SIZE);
    play_move(m, dst, &tmp_leave);
    g_zb.search_turns[s]++;
    record_slot_status(s, out_game_over, out_s0, out_s1);

    if (!game_over(dst)) {
      gen_moves_into_ml(dst, g_zb.search_mls[s]);
      if (!append_slot_moves_to_store(s)) {
        return -1;
      }
    }
  }
  return g_zb.search_store.count;
}

/* Exact pure-rules bag==2 fork matching csrc/magpie_rl.c::vec_fork_bag2_item */
int zb_search_fork_bag2(int n, const int32_t *cand_move_idx,
                        const uint8_t *bag_t0, const uint8_t *bag_t1,
                        int32_t *out_game_over, int32_t *out_s0,
                        int32_t *out_s1) {
  if (!g_zb.initialized || !g_zb.last_gen_valid || n <= 0 ||
      n > ZB_SEARCH_MAX_SLOTS || !cand_move_idx || !bag_t0 || !bag_t1) {
    set_error("invalid args to zb_search_fork_bag2");
    return -1;
  }
  if (!ensure_search_pool()) {
    return -1;
  }
  const int ml_count = move_list_get_count(g_zb.ml);
  g_zb.search_store.count = 0;
  g_zb.search_active_slots = n;

  Rack tmp_leave;
  for (int s = 0; s < n; s++) {
    const int cm = cand_move_idx[s];
    if (cm < 0 || cm >= ml_count) {
      set_error("cand_move_idx out of range in zb_search_fork_bag2");
      return -1;
    }
    Game *dst = g_zb.search_games[s];
    game_copy(dst, g_zb.game);
    g_zb.search_turns[s] = g_zb.turn_number;
    move_list_reset(g_zb.search_mls[s]);

    const int cur_idx = game_get_player_on_turn_index(dst);
    const int opp_idx = 1 - cur_idx;
    const int cur_draw_idx = game_get_player_draw_index(dst, cur_idx);
    Bag *bag = game_get_bag(dst);

    return_rack_to_bag(dst, opp_idx);
    const uint8_t t0 = bag_t0[s];
    const uint8_t t1 = bag_t1[s];
    if (t0 >= ZB_ALPHABET_SIZE || t1 >= ZB_ALPHABET_SIZE ||
        !bag_draw_letter(bag, (MachineLetter)t0, cur_draw_idx) ||
        !bag_draw_letter(bag, (MachineLetter)t1, cur_draw_idx)) {
      set_error("bag pair not in unseen pool in zb_search_fork_bag2");
      return -1;
    }
    draw_to_full_rack(dst, opp_idx);
    if (bag_get_letters(bag) != 0) {
      set_error("unexpected bag remainder in zb_search_fork_bag2");
      return -1;
    }
    MachineLetter ordered[2];
    if (cur_draw_idx == 0) {
      ordered[0] = (MachineLetter)t1;
      ordered[1] = (MachineLetter)t0;
    } else {
      ordered[0] = (MachineLetter)t0;
      ordered[1] = (MachineLetter)t1;
    }
    bag_set_to_tiles(bag, ordered, 2);

    const Move *m = move_list_get_move(g_zb.ml, cm);
    rack_set_dist_size_and_reset(&tmp_leave, ZB_ALPHABET_SIZE);
    play_move(m, dst, &tmp_leave);
    g_zb.search_turns[s]++;
    record_slot_status(s, out_game_over, out_s0, out_s1);

    if (!game_over(dst)) {
      gen_moves_into_ml(dst, g_zb.search_mls[s]);
      if (!append_slot_moves_to_store(s)) {
        return -1;
      }
    }
  }
  return g_zb.search_store.count;
}

int zb_search_step_batch(int n, const int32_t *active_mask,
                         const int32_t *move_indices, int32_t *out_game_over,
                         int32_t *out_s0, int32_t *out_s1) {
  if (!g_zb.initialized || !g_zb.search_pool_ready || n <= 0 ||
      n > g_zb.search_active_slots || !active_mask || !move_indices) {
    set_error("invalid args to zb_search_step_batch");
    return -1;
  }
  g_zb.search_store.count = 0;
  Rack tmp_leave;
  for (int s = 0; s < n; s++) {
    Game *dst = g_zb.search_games[s];
    if (!active_mask[s] || game_over(dst)) {
      record_slot_status(s, out_game_over, out_s0, out_s1);
      continue;
    }
    const int mi = move_indices[s];
    const MoveList *ml = g_zb.search_mls[s];
    if (mi < 0 || mi >= move_list_get_count(ml)) {
      set_error("move index out of range in zb_search_step_batch");
      return -1;
    }
    const Move *m = move_list_get_move(ml, mi);
    rack_set_dist_size_and_reset(&tmp_leave, ZB_ALPHABET_SIZE);
    play_move(m, dst, &tmp_leave);
    g_zb.search_turns[s]++;
    record_slot_status(s, out_game_over, out_s0, out_s1);

    if (!game_over(dst)) {
      gen_moves_into_ml(dst, g_zb.search_mls[s]);
      if (!append_slot_moves_to_store(s)) {
        return -1;
      }
    } else {
      move_list_reset(g_zb.search_mls[s]);
    }
  }
  return g_zb.search_store.count;
}

int zb_search_read_obs(int k, const int32_t *slot_indices, int32_t *out_bt,
                       int32_t *out_bb, int32_t *out_cs, int32_t *out_csc,
                       int32_t *out_anc, int32_t *out_rack,
                       int32_t *out_unseen, int32_t *out_scalars6,
                       int32_t *out_player_on_turn, int32_t *out_bag_size) {
  if (!g_zb.initialized || !g_zb.search_pool_ready || k <= 0 ||
      !slot_indices) {
    set_error("invalid args to zb_search_read_obs");
    return -1;
  }
  const uint64_t cs_mask = g_zb.cross_set_mask;
  for (int item = 0; item < k; item++) {
    const int s = slot_indices[item];
    if (s < 0 || s >= g_zb.search_active_slots) {
      set_error("slot index out of range in zb_search_read_obs");
      return -1;
    }
    const Game *g = g_zb.search_games[s];
    const Board *board = game_get_board(g);
    const int cur_idx = game_get_player_on_turn_index(g);
    const int opp_idx = 1 - cur_idx;
    const Player *cur_p = game_get_player(g, cur_idx);
    const Player *opp_p = game_get_player(g, opp_idx);
    const Rack *cur_rack = player_get_rack(cur_p);
    const Rack *opp_rack = player_get_rack(opp_p);
    const Bag *bag = game_get_bag(g);

    const size_t sq_base = (size_t)item * ZB_BOARD_SQUARES;
    const size_t dir_base = sq_base * 2u;
    for (int r = 0; r < ZB_BOARD_DIM; r++) {
      for (int c = 0; c < ZB_BOARD_DIM; c++) {
        const size_t sq = sq_base + (size_t)(r * ZB_BOARD_DIM + c);
        const MachineLetter raw = board_get_letter(board, r, c);
        const bool occ = (raw != ALPHABET_EMPTY_SQUARE_MARKER);
        if (out_bt) {
          out_bt[sq] = occ ? (int32_t)get_unblanked_machine_letter(raw) : 0;
        }
        if (out_bb) {
          out_bb[sq] = (occ && get_is_blanked(raw)) ? 1 : 0;
        }
        for (int d = 0; d < 2; d++) {
          const size_t di = dir_base + (size_t)(r * ZB_BOARD_DIM + c) * 2u + (size_t)d;
          if (out_cs) {
            out_cs[di] =
                occ ? 0
                    : (int32_t)(board_get_cross_set(board, r, c, d, 0) &
                                cs_mask);
          }
          if (out_csc) {
            out_csc[di] =
                occ ? 0
                    : equity_points_int(
                          board_get_cross_score(board, r, c, d, 0));
          }
          if (out_anc) {
            out_anc[di] = board_get_anchor(board, r, c, d) ? 1 : 0;
          }
        }
      }
    }

    if (out_rack) {
      int32_t *rdst = out_rack + (size_t)item * ZB_ALPHABET_SIZE;
      for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
        rdst[ml] = (int32_t)rack_get_letter(cur_rack, ml);
      }
    }
    if (out_unseen) {
      int tmp[MAX_ALPHABET_SIZE];
      memset(tmp, 0, sizeof(tmp));
      bag_increment_unseen_count(bag, tmp);
      rack_increment_unseen_count(opp_rack, tmp);
      int32_t *udst = out_unseen + (size_t)item * ZB_ALPHABET_SIZE;
      for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
        udst[ml] = (int32_t)tmp[ml];
      }
    }
    const int bag_sz = (int)bag_get_letters(bag);
    if (out_scalars6) {
      int32_t *sdst = out_scalars6 + (size_t)item * 6u;
      sdst[0] = equity_points_int(player_get_score(cur_p));
      sdst[1] = equity_points_int(player_get_score(opp_p));
      sdst[2] = (int32_t)bag_sz;
      sdst[3] = (int32_t)rack_get_total_letters(opp_rack);
      sdst[4] = (int32_t)game_get_consecutive_scoreless_turns(g);
      sdst[5] = (int32_t)g_zb.search_turns[s];
    }
    if (out_player_on_turn) {
      out_player_on_turn[item] = (int32_t)cur_idx;
    }
    if (out_bag_size) {
      out_bag_size[item] = (int32_t)bag_sz;
    }
  }
  return 0;
}

int zb_search_copy_moves(int32_t *env_idx, int32_t *local_idx,
                         int32_t *move_type, int32_t *row, int32_t *col,
                         int32_t *dir, int32_t *tiles_length,
                         int32_t *tiles_played, int32_t *tiles,
                         int32_t *tile_is_blank, int32_t *score,
                         int32_t *leave_counts, int32_t *is_bingo) {
  if (!g_zb.initialized) {
    return -1;
  }
  const int n = g_zb.search_store.count;
  if (n <= 0) {
    return 0;
  }
  const size_t sz = (size_t)n;
  if (env_idx) memcpy(env_idx, g_zb.search_store.env_idx, sz * sizeof(int32_t));
  if (local_idx) memcpy(local_idx, g_zb.search_store.local_idx, sz * sizeof(int32_t));
  if (move_type) memcpy(move_type, g_zb.search_store.move_type, sz * sizeof(int32_t));
  if (row) memcpy(row, g_zb.search_store.row, sz * sizeof(int32_t));
  if (col) memcpy(col, g_zb.search_store.col, sz * sizeof(int32_t));
  if (dir) memcpy(dir, g_zb.search_store.dir, sz * sizeof(int32_t));
  if (tiles_length) memcpy(tiles_length, g_zb.search_store.tiles_length, sz * sizeof(int32_t));
  if (tiles_played) memcpy(tiles_played, g_zb.search_store.tiles_played, sz * sizeof(int32_t));
  if (tiles) memcpy(tiles, g_zb.search_store.tiles, sz * ZB_MOVE_MAX_TILES * sizeof(int32_t));
  if (tile_is_blank) memcpy(tile_is_blank, g_zb.search_store.tile_is_blank, sz * ZB_MOVE_MAX_TILES * sizeof(int32_t));
  if (score) memcpy(score, g_zb.search_store.score, sz * sizeof(int32_t));
  if (leave_counts) memcpy(leave_counts, g_zb.search_store.leave_counts, sz * ZB_ALPHABET_SIZE * sizeof(int32_t));
  if (is_bingo) memcpy(is_bingo, g_zb.search_store.is_bingo, sz * sizeof(int32_t));
  return n;
}

int zb_search_extract_afterstates(
    int k, const int32_t *slot_indices, const int32_t *move_indices,
    int32_t *out_board_tiles, int32_t *out_board_is_blank,
    int32_t *out_cross_sets, int32_t *out_cross_scores, int32_t *out_anchors,
    int32_t *out_newly_placed, int32_t *out_leave_counts,
    int32_t *out_unseen_counts, int32_t *out_pre_scalars,
    int32_t *out_move_type, int32_t *out_move_score, int32_t *out_tiles_played,
    int32_t *out_is_bingo) {
  if (!g_zb.initialized || !g_zb.search_pool_ready || k <= 0 ||
      !slot_indices || !move_indices) {
    set_error("invalid args to zb_search_extract_afterstates");
    return -1;
  }
  const uint64_t cs_mask = g_zb.cross_set_mask;
  Game *scratch = g_zb.scratch_game;
  Rack leave_rack;

  for (int item = 0; item < k; item++) {
    const int s = slot_indices[item];
    if (s < 0 || s >= g_zb.search_active_slots) {
      set_error("slot index out of range in zb_search_extract_afterstates");
      return -1;
    }
    const Game *src_game = g_zb.search_games[s];
    const MoveList *src_ml = g_zb.search_mls[s];
    const int m_idx = move_indices[item];
    if (m_idx < 0 || m_idx >= move_list_get_count(src_ml)) {
      set_error("move index out of range in zb_search_extract_afterstates");
      return -1;
    }

    const Board *src_board = game_get_board(src_game);
    const int cur_idx = game_get_player_on_turn_index(src_game);
    const int opp_idx = 1 - cur_idx;
    const Player *cur_p = game_get_player(src_game, cur_idx);
    const Player *opp_p = game_get_player(src_game, opp_idx);
    const Rack *cur_rack = player_get_rack(cur_p);
    const Rack *opp_rack = player_get_rack(opp_p);
    const Bag *bag = game_get_bag(src_game);

    const Move *m = move_list_get_move(src_ml, m_idx);
    const uint8_t mtype = map_move_type(move_get_type(m));
    const int tlen = move_get_tiles_length(m);
    const int tplayed = move_get_tiles_played(m);

    game_reset(scratch);
    Board *sb = game_get_board(scratch);
    int tiles_on_board = 0;
    for (int r = 0; r < ZB_BOARD_DIM; r++) {
      for (int c = 0; c < ZB_BOARD_DIM; c++) {
        const MachineLetter raw = board_get_letter(src_board, r, c);
        if (raw != ALPHABET_EMPTY_SQUARE_MARKER) {
          board_set_letter(sb, r, c, raw);
          tiles_on_board++;
        }
      }
    }

    int32_t *dst_np = out_newly_placed + (size_t)item * ZB_BOARD_SQUARES;
    memset(dst_np, 0, ZB_BOARD_SQUARES * sizeof(int32_t));
    if (mtype == ZB_MOVE_TILE_PLACEMENT) {
      const int r0 = move_get_row_start(m);
      const int c0 = move_get_col_start(m);
      const int d = move_get_dir(m);
      for (int j = 0; j < tlen; j++) {
        const MachineLetter ml = move_get_tile(m, j);
        if (ml == PLAYED_THROUGH_MARKER) {
          continue;
        }
        const int r = r0 + (d ? j : 0);
        const int c = c0 + (d ? 0 : j);
        board_set_letter(sb, r, c, ml);
        tiles_on_board++;
        dst_np[r * ZB_BOARD_DIM + c] = 1;
      }
    }
    if (tiles_on_board > 0) {
      board_increment_tiles_played(sb, tiles_on_board);
    }
    game_gen_all_cross_sets(scratch);
    board_update_all_anchors(sb);

    const size_t sq_base = (size_t)item * ZB_BOARD_SQUARES;
    const size_t dir_base = sq_base * 2u;
    int32_t *dst_bt = out_board_tiles + sq_base;
    int32_t *dst_bb = out_board_is_blank + sq_base;
    int32_t *dst_cs = out_cross_sets + dir_base;
    int32_t *dst_csc = out_cross_scores + dir_base;
    int32_t *dst_anc = out_anchors + dir_base;

    for (int r = 0; r < ZB_BOARD_DIM; r++) {
      for (int c = 0; c < ZB_BOARD_DIM; c++) {
        const int sq = r * ZB_BOARD_DIM + c;
        const MachineLetter raw = board_get_letter(sb, r, c);
        const bool occ = (raw != ALPHABET_EMPTY_SQUARE_MARKER);
        dst_bt[sq] = occ ? (int32_t)get_unblanked_machine_letter(raw) : 0;
        dst_bb[sq] = (occ && get_is_blanked(raw)) ? 1 : 0;
        for (int d = 0; d < 2; d++) {
          const int di = sq * 2 + d;
          dst_cs[di] =
              occ ? 0
                  : (int32_t)(board_get_cross_set(sb, r, c, d, 0) & cs_mask);
          dst_csc[di] =
              occ ? 0
                  : equity_points_int(board_get_cross_score(sb, r, c, d, 0));
          dst_anc[di] = board_get_anchor(sb, r, c, d) ? 1 : 0;
        }
      }
    }

    int pre_unseen[MAX_ALPHABET_SIZE];
    memset(pre_unseen, 0, sizeof(pre_unseen));
    bag_increment_unseen_count(bag, pre_unseen);
    rack_increment_unseen_count(opp_rack, pre_unseen);

    compute_leave_for_move(m, cur_rack, &leave_rack);
    int32_t *dst_lv = out_leave_counts + (size_t)item * ZB_ALPHABET_SIZE;
    int32_t *dst_un = out_unseen_counts + (size_t)item * ZB_ALPHABET_SIZE;
    for (int ml = 0; ml < ZB_ALPHABET_SIZE; ml++) {
      const int lv_c = (int)rack_get_letter(&leave_rack, ml);
      dst_lv[ml] = (int32_t)lv_c;
      int un_c = pre_unseen[ml];
      if (mtype == ZB_MOVE_EXCHANGE) {
        const int returned = (int)rack_get_letter(cur_rack, ml) - lv_c;
        un_c += returned;
      }
      dst_un[ml] = (int32_t)(un_c > 0 ? un_c : 0);
    }

    int32_t *dst_sc = out_pre_scalars + (size_t)item * 6u;
    dst_sc[0] = equity_points_int(player_get_score(cur_p));
    dst_sc[1] = equity_points_int(player_get_score(opp_p));
    dst_sc[2] = (int32_t)bag_get_letters(bag);
    dst_sc[3] = (int32_t)rack_get_total_letters(opp_rack);
    dst_sc[4] = (int32_t)game_get_consecutive_scoreless_turns(src_game);
    dst_sc[5] = (int32_t)g_zb.search_turns[s];

    out_move_type[item] = (int32_t)mtype;
    out_move_score[item] = equity_points_int(move_get_score(m));
    out_tiles_played[item] = (int32_t)tplayed;
    out_is_bingo[item] =
        (mtype == ZB_MOVE_TILE_PLACEMENT && tplayed == ZB_RACK_SIZE) ? 1 : 0;
  }
  return 0;
}

int zb_search_solve_endgame_slot(int slot_idx, int plies, double soft_time_sec,
                                 double hard_time_sec, int first_win,
                                 int32_t *out_best_move_idx,
                                 int32_t *out_spread_delta, int32_t *out_depth,
                                 int32_t *out_is_exact) {
  if (!g_zb.initialized || !g_zb.search_pool_ready || slot_idx < 0 ||
      slot_idx >= g_zb.search_active_slots || !out_best_move_idx ||
      !out_spread_delta || !out_depth || !out_is_exact) {
    set_error("invalid args to zb_search_solve_endgame_slot");
    return -1;
  }
  *out_best_move_idx = -1;
  *out_spread_delta = 0;
  *out_depth = -1;
  *out_is_exact = 0;

  Game *g = g_zb.search_games[slot_idx];
  MoveList *ml = g_zb.search_mls[slot_idx];
  if (game_over(g) || bag_get_letters(game_get_bag(g)) != 0 ||
      move_list_get_count(ml) <= 0) {
    return 0;
  }

  transposition_table_reset(g_zb.eg_tt);
  endgame_results_reset(g_zb.eg_res);
  thread_control_set_status(g_zb.eg_tc, THREAD_CONTROL_STATUS_STARTED);

  int eff_plies = plies;
  if (eff_plies <= 0) {
    const int n0 = rack_get_total_letters(player_get_rack(game_get_player(g, 0)));
    const int n1 = rack_get_total_letters(player_get_rack(game_get_player(g, 1)));
    eff_plies = n0 + n1 + 5;
    if (eff_plies > 24) {
      eff_plies = 24;
    }
  }

  EndgameArgs ea;
  endgame_args_fill(
      g_zb.eg_tc, g, /*tt_fraction_of_mem=*/0.0, eff_plies,
      DEFAULT_INITIAL_SMALL_MOVE_ARENA_SIZE, /*num_threads=*/1,
      /*use_heuristics=*/true, /*num_top_moves=*/1, NULL, NULL, NULL, NULL,
      NULL, NULL, DUAL_LEXICON_MODE_IGNORANT, /*forced_pass_bypass=*/true,
      /*incremental_movegen=*/true, /*disable_best_reply_shortcuts=*/false,
      /*enable_pv_display=*/false,
      soft_time_sec > 0.0 ? soft_time_sec : 0.0,
      hard_time_sec > 0.0 ? hard_time_sec : 0.0,
      /*seed=*/0x5EED1234ULL, /*skip_word_pruning=*/false, g_zb.eg_tt,
      /*max_workers=*/0, /*first_win=*/first_win != 0,
      /*first_win_fallback_moves=*/0, /*use_initial_window=*/false, 0, 0, 0,
      NULL, &ea);
  ea.static_leaf_playouts = false;

  endgame_solve_inline(&g_zb.eg_ctx, &ea, g_zb.eg_res);

  const int depth = endgame_results_get_depth(g_zb.eg_res, ENDGAME_RESULT_BEST);
  if (depth < 1) {
    return 0;
  }
  const PVLine *pv =
      endgame_results_get_pvline(g_zb.eg_res, ENDGAME_RESULT_BEST);
  if (!pv || pv->num_moves <= 0) {
    return 0;
  }
  Move best_mv;
  memset(&best_mv, 0, sizeof(best_mv));
  small_move_to_move(&best_mv, &pv->moves[0], game_get_board(g));
  const int matched = match_move_in_list(game_get_board(g), ml, &best_mv);
  if (matched < 0) {
    return 0;
  }
  const bool finished =
      (endgame_results_get_status(g_zb.eg_res) == ENDGAME_RESULT_STATUS_FINISHED);
  const bool exact = finished && (depth >= eff_plies);
  *out_best_move_idx = matched;
  *out_spread_delta =
      endgame_results_get_value(g_zb.eg_res, ENDGAME_RESULT_BEST);
  *out_depth = depth;
  *out_is_exact = exact ? 1 : 0;
  return 1;
}
