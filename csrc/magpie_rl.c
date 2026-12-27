/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (c) 2026 Jez Ng
 *
 * Thin C adapter bridging Zeroberry to MAGPIE (GPL-3.0). See csrc/LICENSE.
 */
#include "magpie_rl.h"

#include "def/board_defs.h"
#include "def/config_defs.h"
#include "def/equity_defs.h"
#include "def/game_defs.h"
#include "def/game_history_defs.h"
#include "def/letter_distribution_defs.h"
#include "def/move_defs.h"
#include "def/players_data_defs.h"
#include "def/rack_defs.h"
#include "compat/ctime.h"
#include "ent/bag.h"
#include "ent/board.h"
#include "ent/board_layout.h"
#include "ent/bonus_square.h"
#include "ent/endgame_results.h"
#include "ent/equity.h"
#include "ent/game.h"
#include "ent/klv.h"
#include "ent/letter_distribution.h"
#include "ent/move.h"
#include "ent/player.h"
#include "ent/players_data.h"
#include "ent/rack.h"
#include "ent/thread_control.h"
#include "ent/transposition_table.h"
#include "ent/xoshiro.h"
#include "impl/cgp.h"
#include "impl/endgame.h"
#include "impl/gameplay.h"
#include "impl/move_gen.h"
#include "str/move_string.h"
#include "util/io_util.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

_Static_assert((int)BOARD_DIM == (int)MRL_BOARD_DIM, "BOARD_DIM mismatch");
_Static_assert((int)RACK_SIZE == (int)MRL_RACK_SIZE, "RACK_SIZE mismatch");
_Static_assert((int)MAX_ALPHABET_SIZE >= (int)MRL_ALPHABET_SIZE, "MAX_ALPHABET_SIZE too small");
_Static_assert((int)MOVE_MAX_TILES == (int)MRL_MOVE_MAX_TILES, "MOVE_MAX_TILES mismatch");
_Static_assert((int)GAME_END_REASON_NONE == (int)MRL_END_NONE, "END_NONE mismatch");
_Static_assert((int)GAME_END_REASON_STANDARD == (int)MRL_END_STANDARD, "END_STANDARD mismatch");
_Static_assert((int)GAME_END_REASON_CONSECUTIVE_ZEROS == (int)MRL_END_CONSECUTIVE_ZEROS,
               "END_CONSECUTIVE_ZEROS mismatch");

enum {
  MRL_DEFAULT_MOVE_CAPACITY = 2048,
  MRL_MAX_MOVE_CAPACITY = 1 << 20,
  /* Guard well below MAGPIE's MAX_THREADS (512) TLS MoveGen slot ceiling */
  MRL_MAX_GLOBAL_WORKERS = 384,
};

static _Atomic int g_active_worker_threads = 0;

static bool reserve_worker_threads(int n) {
  if (n <= 0) {
    return true;
  }
  int cur = atomic_load_explicit(&g_active_worker_threads, memory_order_relaxed);
  for (;;) {
    if (cur + n > MRL_MAX_GLOBAL_WORKERS) {
      return false;
    }
    if (atomic_compare_exchange_weak_explicit(
            &g_active_worker_threads, &cur, cur + n, memory_order_acq_rel,
            memory_order_relaxed)) {
      return true;
    }
  }
}

static void release_worker_threads(int n) {
  if (n > 0) {
    atomic_fetch_sub_explicit(&g_active_worker_threads, n, memory_order_release);
  }
}

struct MRLContext {
  LetterDistribution *ld;
  BoardLayout *board_layout;
  PlayersData *players_data;
  int ld_size;
  uint64_t cross_set_mask;
  int use_wmp;
  int use_rit;
};

struct MRLGame {
  const MRLContext *ctx;
  Game *game;
  MoveList *ml;
  int turn_number;
  int last_gen_valid;
  Rack last_kept_leave[2];
  Rack last_exchanged[2];
  uint8_t has_kept_leave[2];
  uint8_t last_was_exchange[2];
};

static void clear_leave_tracking(MRLGame *g) {
  const int ld_size = g->ctx->ld_size;
  for (int p = 0; p < 2; p++) {
    rack_set_dist_size_and_reset(&g->last_kept_leave[p], ld_size);
    rack_set_dist_size_and_reset(&g->last_exchanged[p], ld_size);
    g->has_kept_leave[p] = 0;
    g->last_was_exchange[p] = 0;
  }
}

static void play_move_tracked(MRLGame *g, const Move *m) {
  const int mover = game_get_player_on_turn_index(g->game);
  const int ld_size = g->ctx->ld_size;
  rack_set_dist_size_and_reset(&g->last_exchanged[mover], ld_size);
  if (move_get_type(m) == GAME_EVENT_EXCHANGE) {
    const int n_ex = move_get_tiles_played(m);
    for (int i = 0; i < n_ex; i++) {
      rack_add_letter(&g->last_exchanged[mover], move_get_tile(m, i));
    }
    g->last_was_exchange[mover] = 1;
  } else {
    g->last_was_exchange[mover] = 0;
  }
  rack_set_dist_size_and_reset(&g->last_kept_leave[mover], ld_size);
  play_move(m, g->game, &g->last_kept_leave[mover]);
  g->has_kept_leave[mover] = 1;
  g->turn_number++;
}

/* ---------------- Internal helpers ---------------- */

static void write_err(char *err_buf, int err_buf_len, const char *msg) {
  if (err_buf && err_buf_len > 0) {
    snprintf(err_buf, (size_t)err_buf_len, "%s", msg ? msg : "unknown error");
  }
}

static void write_error_stack(char *err_buf, int err_buf_len,
                              ErrorStack *error_stack) {
  char *msg = error_stack_get_string_and_reset(error_stack);
  write_err(err_buf, err_buf_len, msg);
  free(msg);
}

static uint8_t map_move_type(game_event_t ev) {
  switch (ev) {
  case GAME_EVENT_TILE_PLACEMENT_MOVE:
    return (uint8_t)MRL_MOVE_TILE_PLACEMENT;
  case GAME_EVENT_EXCHANGE:
    return (uint8_t)MRL_MOVE_EXCHANGE;
  case GAME_EVENT_PASS:
    return (uint8_t)MRL_MOVE_PASS;
  default:
    return (uint8_t)MRL_MOVE_PASS;
  }
}

static int32_t equity_points_int(Equity eq) {
  if (!equity_is_convertible(eq)) {
    return 0;
  }
  return (int32_t)(eq / EQUITY_RESOLUTION);
}

static float equity_points_float(Equity eq) {
  if (!equity_is_convertible(eq)) {
    return -INFINITY;
  }
  return (float)((double)eq / (double)EQUITY_RESOLUTION);
}

static void init_game_internal(MRLGame *g, const MRLContext *ctx,
                               int initial_move_capacity) {
  if (initial_move_capacity < 64) {
    initial_move_capacity = MRL_DEFAULT_MOVE_CAPACITY;
  }
  g->ctx = ctx;
  GameArgs args = {
      .players_data = ctx->players_data,
      .board_layout = ctx->board_layout,
      .ld = ctx->ld,
      .game_variant = GAME_VARIANT_CLASSIC,
      .bingo_bonus = DEFAULT_BINGO_BONUS,
      .seed = 0,
  };
  g->game = game_create(&args);
  game_set_backup_mode(g->game, BACKUP_MODE_OFF);
  g->ml = move_list_create(initial_move_capacity);
  g->turn_number = 0;
  g->last_gen_valid = 0;
  clear_leave_tracking(g);
}

static void destroy_game_internal(MRLGame *g) {
  if (g->ml) {
    move_list_destroy(g->ml);
    g->ml = NULL;
  }
  if (g->game) {
    game_destroy(g->game);
    g->game = NULL;
  }
}

static int reset_paired_internal(MRLGame *g, uint64_t seed,
                                 int starting_player) {
  if (starting_player != 0 && starting_player != 1) {
    return MRL_ERR_INVALID_ARG;
  }
  game_reset(g->game);
  game_seed(g->game, seed);
  game_set_starting_player_index(g->game, starting_player);
  draw_starting_racks(g->game);
  g->turn_number = 0;
  g->last_gen_valid = 0;
  clear_leave_tracking(g);
  move_list_reset(g->ml);
  return MRL_OK;
}

static void extract_obs_at(const MRLGame *g, const MRLObsBuffers *obs,
                           size_t batch_idx) {
  if (!obs) {
    return;
  }
  const Game *game = g->game;
  const Board *board = game_get_board(game);
  const int ld_size = g->ctx->ld_size;
  const uint64_t cs_mask = g->ctx->cross_set_mask;

  const size_t sq_base = batch_idx * (size_t)MRL_BOARD_SQUARES;
  const size_t dir_base = sq_base * 2u;

  uint8_t *b_tiles = obs->board_tiles ? (obs->board_tiles + sq_base) : NULL;
  uint8_t *b_blank =
      obs->board_is_blank ? (obs->board_is_blank + sq_base) : NULL;
  uint64_t *c_sets = obs->cross_sets ? (obs->cross_sets + dir_base) : NULL;
  int32_t *c_scores = obs->cross_scores ? (obs->cross_scores + dir_base) : NULL;
  uint8_t *anchors = obs->anchors ? (obs->anchors + dir_base) : NULL;

  for (int r = 0; r < MRL_BOARD_DIM; r++) {
    for (int c = 0; c < MRL_BOARD_DIM; c++) {
      const size_t sq_idx = (size_t)(r * MRL_BOARD_DIM + c);
      const MachineLetter raw = board_get_letter(board, r, c);
      const bool occupied = (raw != ALPHABET_EMPTY_SQUARE_MARKER);
      if (b_tiles) {
        b_tiles[sq_idx] =
            occupied ? (uint8_t)get_unblanked_machine_letter(raw) : 0u;
      }
      if (b_blank) {
        b_blank[sq_idx] = (occupied && get_is_blanked(raw)) ? 1u : 0u;
      }
      if (c_sets || c_scores || anchors) {
        for (int d = 0; d < 2; d++) {
          const size_t d_idx = sq_idx * 2u + (size_t)d;
          if (c_sets) {
            c_sets[d_idx] =
                occupied ? 0ULL
                         : (board_get_cross_set(board, r, c, d, 0) & cs_mask);
          }
          if (c_scores) {
            c_scores[d_idx] =
                occupied
                    ? 0
                    : equity_points_int(board_get_cross_score(board, r, c, d, 0));
          }
          if (anchors) {
            anchors[d_idx] = board_get_anchor(board, r, c, d) ? 1u : 0u;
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

  if (obs->my_rack) {
    uint8_t *dst = obs->my_rack + batch_idx * (size_t)MRL_ALPHABET_SIZE;
    for (int ml = 0; ml < MRL_ALPHABET_SIZE; ml++) {
      dst[ml] = (ml < ld_size) ? (uint8_t)rack_get_letter(cur_rack, ml) : 0u;
    }
  }

  if (obs->unseen_counts) {
    int tmp[MAX_ALPHABET_SIZE];
    memset(tmp, 0, sizeof(tmp));
    bag_increment_unseen_count(bag, tmp);
    rack_increment_unseen_count(opp_rack, tmp);
    uint8_t *dst = obs->unseen_counts + batch_idx * (size_t)MRL_ALPHABET_SIZE;
    for (int ml = 0; ml < MRL_ALPHABET_SIZE; ml++) {
      dst[ml] = (ml < ld_size) ? (uint8_t)tmp[ml] : 0u;
    }
  }

  if (obs->scalars) {
    int32_t *sc = obs->scalars + batch_idx * (size_t)MRL_NUM_SCALARS;
    sc[MRL_SCALAR_MY_SCORE] = equity_points_int(player_get_score(cur_p));
    sc[MRL_SCALAR_OPP_SCORE] = equity_points_int(player_get_score(opp_p));
    sc[MRL_SCALAR_BAG_SIZE] = (int32_t)bag_get_letters(bag);
    sc[MRL_SCALAR_OPP_RACK_SIZE] = (int32_t)rack_get_total_letters(opp_rack);
    sc[MRL_SCALAR_CONSECUTIVE_SCORELESS] =
        (int32_t)game_get_consecutive_scoreless_turns(game);
    sc[MRL_SCALAR_TURN_NUMBER] = (int32_t)g->turn_number;
    sc[MRL_SCALAR_PLAYER_ON_TURN] = (int32_t)cur_idx;
    sc[MRL_SCALAR_STARTING_PLAYER] =
        (int32_t)game_get_starting_player_index(game);
    sc[MRL_SCALAR_GAME_OVER] = game_over(game) ? 1 : 0;
    sc[MRL_SCALAR_END_REASON] = (int32_t)game_get_game_end_reason(game);
  }
}

static int gen_all_moves_internal(MRLGame *g, bool sort_by_equity,
                                  bool sort_moves) {
  if (game_over(g->game)) {
    move_list_reset(g->ml);
    g->last_gen_valid = 0;
    return MRL_OK;
  }

  for (;;) {
    move_list_reset(g->ml);
    MoveGenArgs args = {0};
    args.game = g->game;
    args.move_list = g->ml;
    args.move_record_type = MOVE_RECORD_ALL;
    args.move_sort_type = sort_by_equity ? MOVE_SORT_EQUITY : MOVE_SORT_SCORE;
    args.target_equity = EQUITY_MAX_VALUE;
    args.disable_pat = true;
    generate_moves(&args);

    const int count = move_list_get_count(g->ml);
    const int cap = move_list_get_capacity(g->ml);
    if (count < cap) {
      break;
    }
    if (cap >= MRL_MAX_MOVE_CAPACITY) {
      g->last_gen_valid = 0;
      return MRL_ERR_INTERNAL;
    }
    int next_cap = cap * 2;
    if (next_cap > MRL_MAX_MOVE_CAPACITY) {
      next_cap = MRL_MAX_MOVE_CAPACITY;
    }
    move_list_resize(g->ml, next_cap);
  }

  if (sort_moves) {
    move_list_sort_moves(g->ml);
  }
  g->last_gen_valid = 1;
  return MRL_OK;
}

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

static void copy_moves_to_offset(const MRLGame *g, const MRLMoveBuffers *bufs,
                                 size_t base, int32_t *out_move_env_idx,
                                 int32_t env_id) {
  const int count = move_list_get_count(g->ml);
  if (out_move_env_idx) {
    for (int i = 0; i < count; i++) {
      out_move_env_idx[base + (size_t)i] = env_id;
    }
  }
  if (!bufs) {
    return;
  }

  const int ld_size = g->ctx->ld_size;
  const int cur_idx = game_get_player_on_turn_index(g->game);
  const Player *cur_p = game_get_player(g->game, cur_idx);
  const Rack *cur_rack = player_get_rack(cur_p);
  const KLV *klv = bufs->klv_leave_value ? player_get_klv(cur_p) : NULL;

  Rack leave_rack;
  for (int i = 0; i < count; i++) {
    const Move *m = move_list_get_move(g->ml, i);
    const size_t idx = base + (size_t)i;
    const game_event_t ev = move_get_type(m);
    const uint8_t mtype = map_move_type(ev);
    const uint8_t tlen = (uint8_t)move_get_tiles_length(m);
    const uint8_t tplayed = (uint8_t)move_get_tiles_played(m);

    if (bufs->move_type) {
      bufs->move_type[idx] = mtype;
    }
    if (bufs->row) {
      bufs->row[idx] = (mtype == MRL_MOVE_TILE_PLACEMENT)
                           ? (uint8_t)move_get_row_start(m)
                           : 0u;
    }
    if (bufs->col) {
      bufs->col[idx] = (mtype == MRL_MOVE_TILE_PLACEMENT)
                           ? (uint8_t)move_get_col_start(m)
                           : 0u;
    }
    if (bufs->dir) {
      bufs->dir[idx] = (mtype == MRL_MOVE_TILE_PLACEMENT)
                           ? (uint8_t)move_get_dir(m)
                           : 0u;
    }
    if (bufs->tiles_length) {
      bufs->tiles_length[idx] = tlen;
    }
    if (bufs->tiles_played) {
      bufs->tiles_played[idx] = tplayed;
    }
    if (bufs->score) {
      bufs->score[idx] = equity_points_int(move_get_score(m));
    }
    if (bufs->is_bingo) {
      bufs->is_bingo[idx] =
          (mtype == MRL_MOVE_TILE_PLACEMENT && tplayed == MRL_RACK_SIZE) ? 1u
                                                                         : 0u;
    }
    if (bufs->tiles || bufs->tile_is_blank) {
      uint8_t *t_dst =
          bufs->tiles ? (bufs->tiles + idx * (size_t)MRL_MOVE_MAX_TILES) : NULL;
      uint8_t *b_dst =
          bufs->tile_is_blank
              ? (bufs->tile_is_blank + idx * (size_t)MRL_MOVE_MAX_TILES)
              : NULL;
      if (t_dst) {
        memset(t_dst, 0, MRL_MOVE_MAX_TILES);
      }
      if (b_dst) {
        memset(b_dst, 0, MRL_MOVE_MAX_TILES);
      }
      const int copy_len =
          (tlen < MRL_MOVE_MAX_TILES) ? (int)tlen : MRL_MOVE_MAX_TILES;
      if (mtype == MRL_MOVE_TILE_PLACEMENT) {
        for (int k = 0; k < copy_len; k++) {
          const MachineLetter raw = move_get_tile(m, k);
          if (raw == PLAYED_THROUGH_MARKER) {
            if (t_dst) {
              t_dst[k] = 0u;
            }
            if (b_dst) {
              b_dst[k] = 0u;
            }
          } else {
            const bool is_bl = get_is_blanked(raw);
            if (t_dst) {
              t_dst[k] = (uint8_t)get_unblanked_machine_letter(raw);
            }
            if (b_dst) {
              b_dst[k] = is_bl ? 1u : 0u;
            }
          }
        }
      } else if (mtype == MRL_MOVE_EXCHANGE) {
        for (int k = 0; k < copy_len; k++) {
          const MachineLetter raw = move_get_tile(m, k);
          if (t_dst) {
            t_dst[k] = (uint8_t)raw;
          }
          if (b_dst) {
            b_dst[k] = (raw == BLANK_MACHINE_LETTER) ? 1u : 0u;
          }
        }
      }
    }

    if (bufs->leave_counts || bufs->klv_leave_value) {
      compute_leave_for_move(m, cur_rack, &leave_rack);
      if (bufs->leave_counts) {
        uint8_t *l_dst =
            bufs->leave_counts + idx * (size_t)MRL_ALPHABET_SIZE;
        for (int ml = 0; ml < MRL_ALPHABET_SIZE; ml++) {
          l_dst[ml] =
              (ml < ld_size) ? (uint8_t)rack_get_letter(&leave_rack, ml) : 0u;
        }
      }
      if (bufs->klv_leave_value) {
        if (mtype == MRL_MOVE_PASS) {
          bufs->klv_leave_value[idx] = 0.0f;
        } else {
          const Equity lv = klv_get_leave_value(klv, &leave_rack);
          bufs->klv_leave_value[idx] = equity_points_float(lv);
        }
      }
    }

    if (bufs->static_equity) {
      bufs->static_equity[idx] =
          (mtype == MRL_MOVE_PASS) ? -INFINITY
                                   : equity_points_float(move_get_equity(m));
    }
  }
}

static int copy_moves_at(const MRLGame *g, const MRLMoveBuffers *bufs,
                         size_t batch_idx, int max_moves, int *out_count) {
  if (game_over(g->game) || !g->last_gen_valid) {
    if (out_count) {
      *out_count = 0;
    }
    return MRL_OK;
  }
  const int count = move_list_get_count(g->ml);
  if (out_count) {
    *out_count = count;
  }
  if (!bufs) {
    return MRL_OK;
  }
  if (count > max_moves) {
    return MRL_ERR_CAPACITY;
  }

  copy_moves_to_offset(g, bufs, batch_idx * (size_t)max_moves, NULL, 0);
  return MRL_OK;
}

static int play_policy_internal(MRLGame *g, int32_t policy,
                                bool record_all_moves) {
  if (game_over(g->game)) {
    return MRL_ERR_GAME_OVER;
  }
  move_sort_t sort_type;
  if (policy == MRL_POLICY_GREEDY) {
    sort_type = MOVE_SORT_SCORE;
  } else if (policy == MRL_POLICY_HASTY) {
    sort_type = MOVE_SORT_EQUITY;
  } else {
    return MRL_ERR_INVALID_ARG;
  }

  if (record_all_moves) {
    int rc = gen_all_moves_internal(g, sort_type == MOVE_SORT_EQUITY, true);
    if (rc != MRL_OK) {
      return rc;
    }
    const Move *best = move_list_get_move(g->ml, 0);
    play_move_tracked(g, best);
    g->last_gen_valid = 0;
    return MRL_OK;
  }

  move_list_reset(g->ml);
  MoveGenArgs args = {0};
  args.game = g->game;
  args.move_list = g->ml;
  args.move_record_type = MOVE_RECORD_BEST;
  args.move_sort_type = sort_type;
  args.target_equity = EQUITY_MAX_VALUE;
  args.disable_pat = true;
  generate_moves(&args);

  if (move_list_get_count(g->ml) <= 0) {
    return MRL_ERR_INTERNAL;
  }
  const Move *best = move_list_get_move(g->ml, 0);
  play_move_tracked(g, best);
  g->last_gen_valid = 0;
  return MRL_OK;
}

static int play_move_idx_internal(MRLGame *g, int move_idx) {
  if (game_over(g->game)) {
    return MRL_ERR_GAME_OVER;
  }
  if (!g->last_gen_valid) {
    return MRL_ERR_INVALID_MOVE_IDX;
  }
  const int count = move_list_get_count(g->ml);
  if (move_idx < 0 || move_idx >= count) {
    return MRL_ERR_INVALID_MOVE_IDX;
  }
  const Move *m = move_list_get_move(g->ml, move_idx);
  play_move_tracked(g, m);
  g->last_gen_valid = 0;
  return MRL_OK;
}

/* ---------------- Context lifecycle ---------------- */

MRLContext *mrl_ctx_create(const char *data_dir, const char *lexicon,
                           int use_wmp, int use_rit, char *err_buf,
                           int err_buf_len) {
  if (!data_dir || data_dir[0] == '\0' || !lexicon || lexicon[0] == '\0') {
    write_err(err_buf, err_buf_len, "data_dir and lexicon must be non-empty");
    return NULL;
  }

  MRLContext *ctx = (MRLContext *)calloc(1, sizeof(MRLContext));
  if (!ctx) {
    write_err(err_buf, err_buf_len, "out of memory allocating MRLContext");
    return NULL;
  }
  ctx->use_wmp = use_wmp ? 1 : 0;
  ctx->use_rit = use_rit ? 1 : 0;

  ErrorStack *err = error_stack_create();

  ld_t ld_type = ld_get_type_from_lex_name(lexicon, err);
  if (!error_stack_is_empty(err)) {
    write_error_stack(err_buf, err_buf_len, err);
    goto fail;
  }
  char *ld_name = ld_get_default_name_from_type(ld_type, err);
  if (!error_stack_is_empty(err) || !ld_name) {
    free(ld_name);
    write_error_stack(err_buf, err_buf_len, err);
    goto fail;
  }
  ctx->ld = ld_create(data_dir, ld_name, err);
  free(ld_name);
  if (!error_stack_is_empty(err) || !ctx->ld) {
    write_error_stack(err_buf, err_buf_len, err);
    goto fail;
  }

  ctx->ld_size = ld_get_size(ctx->ld);
  if (ctx->ld_size != MRL_ALPHABET_SIZE) {
    char msg[128];
    snprintf(msg, sizeof(msg),
             "expected alphabet size %d (English), got %d for lexicon %s",
             MRL_ALPHABET_SIZE, ctx->ld_size, lexicon);
    write_err(err_buf, err_buf_len, msg);
    goto fail;
  }
  ctx->cross_set_mask = ((uint64_t)1ULL << ctx->ld_size) - 1ULL;

  ctx->board_layout = board_layout_create_default(data_dir, err);
  if (!error_stack_is_empty(err) || !ctx->board_layout) {
    write_error_stack(err_buf, err_buf_len, err);
    goto fail;
  }

  ctx->players_data = players_data_create(ctx->use_wmp != 0);
  if (!ctx->players_data) {
    write_err(err_buf, err_buf_len, "failed to create PlayersData");
    goto fail;
  }

  /* Explicitly keep PAT, pegadjust, and poolshift disabled for classic HastyBot */
  for (int p = 0; p < 2; p++) {
    players_data_set_pat_candidates_disabled(ctx->players_data, p, true);
    players_data_set_pat_rollout_disabled(ctx->players_data, p, true);
    players_data_set_pool_shift_weight(ctx->players_data, p, 0);
    players_data_set_use_when_available(ctx->players_data, PLAYERS_DATA_TYPE_PAT,
                                        p, false);
    players_data_set_use_when_available(ctx->players_data,
                                        PLAYERS_DATA_TYPE_PEG_ADJUST, p, false);
    players_data_set_use_when_available(ctx->players_data, PLAYERS_DATA_TYPE_WMP,
                                        p, ctx->use_wmp != 0);
    players_data_set_use_when_available(ctx->players_data, PLAYERS_DATA_TYPE_RIT,
                                        p, ctx->use_rit != 0);
  }

  players_data_set(ctx->players_data, PLAYERS_DATA_TYPE_KWG, data_dir, lexicon,
                   lexicon, false, err);
  if (!error_stack_is_empty(err)) {
    write_error_stack(err_buf, err_buf_len, err);
    goto fail;
  }

  players_data_set(ctx->players_data, PLAYERS_DATA_TYPE_KLV, data_dir, lexicon,
                   lexicon, false, err);
  if (!error_stack_is_empty(err)) {
    write_error_stack(err_buf, err_buf_len, err);
    goto fail;
  }

  if (ctx->use_wmp) {
    players_data_set(ctx->players_data, PLAYERS_DATA_TYPE_WMP, data_dir,
                     lexicon, lexicon, false, err);
    if (!error_stack_is_empty(err)) {
      write_error_stack(err_buf, err_buf_len, err);
      goto fail;
    }
  }

  if (ctx->use_rit) {
    players_data_set(ctx->players_data, PLAYERS_DATA_TYPE_RIT, data_dir,
                     lexicon, lexicon, true, err);
    if (!error_stack_is_empty(err)) {
      write_error_stack(err_buf, err_buf_len, err);
      goto fail;
    }
  }

  error_stack_destroy(err);
  return ctx;

fail:
  error_stack_destroy(err);
  mrl_ctx_destroy(ctx);
  return NULL;
}

void mrl_ctx_destroy(MRLContext *ctx) {
  if (!ctx) {
    return;
  }
  if (ctx->players_data) {
    players_data_destroy(ctx->players_data);
  }
  if (ctx->board_layout) {
    board_layout_destroy(ctx->board_layout);
  }
  if (ctx->ld) {
    ld_destroy(ctx->ld);
  }
  free(ctx);
}

int mrl_ctx_get_board_layout(const MRLContext *ctx, uint8_t *out_letter_mult,
                             uint8_t *out_word_mult, uint8_t *out_bonus_raw) {
  if (!ctx) {
    return MRL_ERR_INVALID_ARG;
  }
  for (int r = 0; r < MRL_BOARD_DIM; r++) {
    for (int c = 0; c < MRL_BOARD_DIM; c++) {
      const int idx = r * MRL_BOARD_DIM + c;
      const BonusSquare bs =
          board_layout_get_bonus_square(ctx->board_layout, r, c);
      if (out_letter_mult) {
        out_letter_mult[idx] = bonus_square_get_letter_multiplier(bs);
      }
      if (out_word_mult) {
        out_word_mult[idx] = bonus_square_get_word_multiplier(bs);
      }
      if (out_bonus_raw) {
        out_bonus_raw[idx] = bs.raw;
      }
    }
  }
  return MRL_OK;
}

int mrl_ctx_get_letter_dist(const MRLContext *ctx, uint8_t *out_counts,
                            int32_t *out_scores) {
  if (!ctx) {
    return MRL_ERR_INVALID_ARG;
  }
  for (int ml = 0; ml < MRL_ALPHABET_SIZE; ml++) {
    if (out_counts) {
      out_counts[ml] = (uint8_t)ld_get_dist(ctx->ld, (MachineLetter)ml);
    }
    if (out_scores) {
      out_scores[ml] =
          equity_points_int(ld_get_score(ctx->ld, (MachineLetter)ml));
    }
  }
  return MRL_OK;
}

int mrl_xoshiro_seeds(uint64_t master_seed, uint64_t *out_seeds,
                      int64_t count) {
  if (!out_seeds || count < 0) {
    return MRL_ERR_INVALID_ARG;
  }
  XoshiroPRNG *prng = prng_create(master_seed);
  for (int64_t i = 0; i < count; i++) {
    out_seeds[i] = prng_next(prng);
  }
  prng_destroy(prng);
  return MRL_OK;
}

/* ---------------- Single-game API ---------------- */

MRLGame *mrl_game_create(const MRLContext *ctx, int initial_move_capacity) {
  if (!ctx) {
    return NULL;
  }
  MRLGame *g = (MRLGame *)calloc(1, sizeof(MRLGame));
  if (!g) {
    return NULL;
  }
  init_game_internal(g, ctx, initial_move_capacity);
  return g;
}

void mrl_game_destroy(MRLGame *game) {
  if (!game) {
    return;
  }
  destroy_game_internal(game);
  free(game);
}

int mrl_game_reset_paired(MRLGame *game, uint64_t seed, int starting_player) {
  if (!game) {
    return MRL_ERR_INVALID_ARG;
  }
  return reset_paired_internal(game, seed, starting_player);
}

int mrl_game_get_obs(const MRLGame *game, const MRLObsBuffers *obs) {
  if (!game || !obs) {
    return MRL_ERR_INVALID_ARG;
  }
  extract_obs_at(game, obs, 0);
  return MRL_OK;
}

int mrl_game_gen_moves(MRLGame *game, const MRLMoveBuffers *bufs, int max_moves,
                       int sort_by_equity, int sort_moves, int *out_num_moves) {
  if (!game || max_moves < 0) {
    return MRL_ERR_INVALID_ARG;
  }
  int rc = gen_all_moves_internal(game, sort_by_equity != 0, sort_moves != 0);
  if (rc != MRL_OK) {
    if (out_num_moves) {
      *out_num_moves = 0;
    }
    return rc;
  }
  return copy_moves_at(game, bufs, 0, max_moves, out_num_moves);
}

int mrl_game_copy_moves(const MRLGame *game, const MRLMoveBuffers *bufs,
                        int max_moves, int *out_num_moves) {
  if (!game || !bufs || max_moves < 0) {
    return MRL_ERR_INVALID_ARG;
  }
  return copy_moves_at(game, bufs, 0, max_moves, out_num_moves);
}

int mrl_game_play_move_idx(MRLGame *game, int move_idx) {
  if (!game) {
    return MRL_ERR_INVALID_ARG;
  }
  return play_move_idx_internal(game, move_idx);
}

int mrl_game_play_greedy(MRLGame *game) {
  if (!game) {
    return MRL_ERR_INVALID_ARG;
  }
  return play_policy_internal(game, MRL_POLICY_GREEDY, false);
}

int mrl_game_play_hasty(MRLGame *game) {
  if (!game) {
    return MRL_ERR_INVALID_ARG;
  }
  return play_policy_internal(game, MRL_POLICY_HASTY, false);
}

int mrl_game_get_scores(const MRLGame *game, int32_t *out_score0,
                        int32_t *out_score1) {
  if (!game) {
    return MRL_ERR_INVALID_ARG;
  }
  if (out_score0) {
    *out_score0 =
        equity_points_int(player_get_score(game_get_player(game->game, 0)));
  }
  if (out_score1) {
    *out_score1 =
        equity_points_int(player_get_score(game_get_player(game->game, 1)));
  }
  return MRL_OK;
}

int mrl_game_get_rack(const MRLGame *game, int player_idx,
                      uint8_t *out_rack_counts) {
  if (!game || !out_rack_counts || (player_idx != 0 && player_idx != 1)) {
    return MRL_ERR_INVALID_ARG;
  }
  const Rack *r = player_get_rack(game_get_player(game->game, player_idx));
  for (int ml = 0; ml < MRL_ALPHABET_SIZE; ml++) {
    out_rack_counts[ml] = (uint8_t)rack_get_letter(r, (MachineLetter)ml);
  }
  return MRL_OK;
}

int mrl_game_get_move_list_capacity(const MRLGame *game) {
  if (!game || !game->ml) {
    return 0;
  }
  return move_list_get_capacity(game->ml);
}

int mrl_game_format_move(const MRLGame *game, int move_idx, char *out_buf,
                         int out_buf_len) {
  if (!game || !out_buf || out_buf_len <= 0) {
    return MRL_ERR_INVALID_ARG;
  }
  if (!game->last_gen_valid || move_idx < 0 ||
      move_idx >= move_list_get_count(game->ml)) {
    return MRL_ERR_INVALID_MOVE_IDX;
  }
  const Move *m = move_list_get_move(game->ml, move_idx);
  move_get_string(m, game_get_board(game->game), game->ctx->ld, true, out_buf,
                  (size_t)out_buf_len);
  return MRL_OK;
}

/* ---------------- Persistent pthread pool for MRLVecEnv ---------------- */

typedef void (*MRLTaskFn)(void *job_ctx, int item_idx);

typedef struct MRLThreadPool {
  int num_workers; /* background workers (total concurrency = num_workers + 1) */
  pthread_t *threads;
  pthread_mutex_t mu;
  pthread_cond_t work_cv;
  pthread_cond_t done_cv;
  uint64_t generation;
  int shutdown;
  int active_workers;
  MRLTaskFn task_fn;
  void *job_ctx;
  int total_items;
  _Atomic int next_item;
} MRLThreadPool;

static void pool_run_items(MRLThreadPool *pool, MRLTaskFn fn, void *job_ctx,
                           int total_items) {
  for (;;) {
    int idx = atomic_fetch_add_explicit(&pool->next_item, 1,
                                        memory_order_relaxed);
    if (idx >= total_items) {
      break;
    }
    fn(job_ctx, idx);
  }
}

static void *pool_worker_main(void *arg) {
  MRLThreadPool *pool = (MRLThreadPool *)arg;
  uint64_t my_gen = 0;

  pthread_mutex_lock(&pool->mu);
  for (;;) {
    while (!pool->shutdown && pool->generation == my_gen) {
      pthread_cond_wait(&pool->work_cv, &pool->mu);
    }
    if (pool->shutdown) {
      pthread_mutex_unlock(&pool->mu);
      return NULL;
    }
    my_gen = pool->generation;
    MRLTaskFn fn = pool->task_fn;
    void *jctx = pool->job_ctx;
    int total = pool->total_items;
    pthread_mutex_unlock(&pool->mu);

    pool_run_items(pool, fn, jctx, total);

    pthread_mutex_lock(&pool->mu);
    pool->active_workers--;
    if (pool->active_workers == 0) {
      pthread_cond_signal(&pool->done_cv);
    }
  }
}

static int pool_init(MRLThreadPool *pool, int num_threads) {
  memset(pool, 0, sizeof(*pool));
  int workers = (num_threads > 1) ? (num_threads - 1) : 0;
  if (workers == 0) {
    return MRL_OK;
  }
  if (!reserve_worker_threads(workers)) {
    return MRL_ERR_INTERNAL;
  }
  pool->num_workers = workers;
  pthread_mutex_init(&pool->mu, NULL);
  pthread_cond_init(&pool->work_cv, NULL);
  pthread_cond_init(&pool->done_cv, NULL);
  pool->threads = (pthread_t *)calloc((size_t)workers, sizeof(pthread_t));
  if (!pool->threads) {
    pthread_cond_destroy(&pool->done_cv);
    pthread_cond_destroy(&pool->work_cv);
    pthread_mutex_destroy(&pool->mu);
    pool->num_workers = 0;
    release_worker_threads(workers);
    return MRL_ERR_INTERNAL;
  }
  for (int i = 0; i < workers; i++) {
    if (pthread_create(&pool->threads[i], NULL, pool_worker_main, pool) != 0) {
      pthread_mutex_lock(&pool->mu);
      pool->shutdown = 1;
      pthread_cond_broadcast(&pool->work_cv);
      pthread_mutex_unlock(&pool->mu);
      for (int j = 0; j < i; j++) {
        pthread_join(pool->threads[j], NULL);
      }
      free(pool->threads);
      pool->threads = NULL;
      pool->num_workers = 0;
      pthread_cond_destroy(&pool->done_cv);
      pthread_cond_destroy(&pool->work_cv);
      pthread_mutex_destroy(&pool->mu);
      release_worker_threads(workers);
      return MRL_ERR_INTERNAL;
    }
  }
  return MRL_OK;
}

static void pool_destroy(MRLThreadPool *pool) {
  if (pool->num_workers == 0) {
    return;
  }
  const int workers = pool->num_workers;
  pthread_mutex_lock(&pool->mu);
  pool->shutdown = 1;
  pthread_cond_broadcast(&pool->work_cv);
  pthread_mutex_unlock(&pool->mu);

  for (int i = 0; i < workers; i++) {
    pthread_join(pool->threads[i], NULL);
  }
  free(pool->threads);
  pool->threads = NULL;
  pool->num_workers = 0;
  pthread_cond_destroy(&pool->done_cv);
  pthread_cond_destroy(&pool->work_cv);
  pthread_mutex_destroy(&pool->mu);
  release_worker_threads(workers);
}

static void pool_dispatch(MRLThreadPool *pool, MRLTaskFn fn, void *job_ctx,
                          int total_items) {
  if (total_items <= 0) {
    return;
  }
  if (pool->num_workers == 0 || total_items == 1) {
    for (int i = 0; i < total_items; i++) {
      fn(job_ctx, i);
    }
    return;
  }

  pthread_mutex_lock(&pool->mu);
  pool->task_fn = fn;
  pool->job_ctx = job_ctx;
  pool->total_items = total_items;
  atomic_store_explicit(&pool->next_item, 0, memory_order_relaxed);
  pool->active_workers = pool->num_workers;
  pool->generation++;
  pthread_cond_broadcast(&pool->work_cv);
  pthread_mutex_unlock(&pool->mu);

  /* Calling thread also participates as a worker */
  pool_run_items(pool, fn, job_ctx, total_items);

  pthread_mutex_lock(&pool->mu);
  while (pool->active_workers > 0) {
    pthread_cond_wait(&pool->done_cv, &pool->mu);
  }
  pthread_mutex_unlock(&pool->mu);
}

/* ---------------- C-batched MRLVecEnv ---------------- */

static _Atomic uint64_t g_next_vec_lock_id = 1;

typedef struct MRLEndgameSlot {
  _Atomic int in_use;
  EndgameCtx *ctx;
  EndgameResults *res;
  ThreadControl *tc;
  TranspositionTable *tt;
  TranspositionTable *tt_small;
} MRLEndgameSlot;

struct MRLVecEnv {
  const MRLContext *ctx;
  uint64_t lock_id;
  int batch_size;
  pid_t owner_pid;
  _Atomic int busy;
  MRLGame *games;
  MRLThreadPool pool;
  MRLEndgameSlot *eg_slots;
  int num_eg_slots;
};

static int vec_acquire(MRLVecEnv *vec) {
  if (!vec) {
    return MRL_ERR_INVALID_ARG;
  }
  if (getpid() != vec->owner_pid) {
    return MRL_ERR_INTERNAL;
  }
  int expected = 0;
  if (!atomic_compare_exchange_strong_explicit(&vec->busy, &expected, 1,
                                               memory_order_acquire,
                                               memory_order_relaxed)) {
    return MRL_ERR_INVALID_ARG;
  }
  return MRL_OK;
}

static void vec_release(MRLVecEnv *vec) {
  atomic_store_explicit(&vec->busy, 0, memory_order_release);
}

MRLVecEnv *mrl_vec_create(const MRLContext *ctx, int batch_size,
                          int num_threads, int initial_move_capacity) {
  if (!ctx || batch_size <= 0) {
    return NULL;
  }
  if (num_threads <= 0) {
    num_threads = 1;
  }
  if (num_threads > batch_size) {
    num_threads = batch_size;
  }
  /* Keep well under MAGPIE's MAX_THREADS (512) */
  if (num_threads > 64) {
    num_threads = 64;
  }

  MRLVecEnv *vec = (MRLVecEnv *)calloc(1, sizeof(MRLVecEnv));
  if (!vec) {
    return NULL;
  }
  vec->ctx = ctx;
  vec->lock_id =
      atomic_fetch_add_explicit(&g_next_vec_lock_id, 1, memory_order_relaxed);
  vec->batch_size = batch_size;
  vec->owner_pid = getpid();
  atomic_store(&vec->busy, 0);
  vec->games = (MRLGame *)calloc((size_t)batch_size, sizeof(MRLGame));
  if (!vec->games) {
    free(vec);
    return NULL;
  }
  for (int i = 0; i < batch_size; i++) {
    init_game_internal(&vec->games[i], ctx, initial_move_capacity);
  }
  if (pool_init(&vec->pool, num_threads) != MRL_OK) {
    for (int i = 0; i < batch_size; i++) {
      destroy_game_internal(&vec->games[i]);
    }
    free(vec->games);
    free(vec);
    return NULL;
  }
  return vec;
}

void mrl_vec_destroy(MRLVecEnv *vec) {
  if (!vec) {
    return;
  }
  if (getpid() == vec->owner_pid) {
    pool_destroy(&vec->pool);
  } else {
    free(vec->pool.threads);
    vec->pool.threads = NULL;
    vec->pool.num_workers = 0;
  }
  if (vec->eg_slots) {
    for (int i = 0; i < vec->num_eg_slots; i++) {
      if (vec->eg_slots[i].ctx) {
        endgame_ctx_destroy(vec->eg_slots[i].ctx);
      }
      if (vec->eg_slots[i].res) {
        endgame_results_destroy(vec->eg_slots[i].res);
      }
      if (vec->eg_slots[i].tc) {
        thread_control_destroy(vec->eg_slots[i].tc);
      }
      if (vec->eg_slots[i].tt) {
        transposition_table_destroy(vec->eg_slots[i].tt);
      }
      if (vec->eg_slots[i].tt_small) {
        transposition_table_destroy(vec->eg_slots[i].tt_small);
      }
    }
    free(vec->eg_slots);
    vec->eg_slots = NULL;
    vec->num_eg_slots = 0;
  }
  for (int i = 0; i < vec->batch_size; i++) {
    destroy_game_internal(&vec->games[i]);
  }
  free(vec->games);
  free(vec);
}

typedef struct VecResetJob {
  MRLVecEnv *vec;
  const uint64_t *seeds;
  const int32_t *starting_players;
  const uint8_t *env_mask;
  _Atomic int first_err;
} VecResetJob;

static void vec_reset_item(void *arg, int b) {
  VecResetJob *j = (VecResetJob *)arg;
  if (j->env_mask && !j->env_mask[b]) {
    return;
  }
  int rc = reset_paired_internal(&j->vec->games[b], j->seeds[b],
                                 j->starting_players[b]);
  if (rc != MRL_OK) {
    int expected = MRL_OK;
    atomic_compare_exchange_strong(&j->first_err, &expected, rc);
  }
}

int mrl_vec_reset_paired(MRLVecEnv *vec, const uint64_t *seeds,
                         const int32_t *starting_players,
                         const uint8_t *env_mask) {
  if (!vec || !seeds || !starting_players) {
    return MRL_ERR_INVALID_ARG;
  }
  int lock_rc = vec_acquire(vec);
  if (lock_rc != MRL_OK) {
    return lock_rc;
  }
  for (int b = 0; b < vec->batch_size; b++) {
    if (env_mask && !env_mask[b]) {
      continue;
    }
    if (starting_players[b] != 0 && starting_players[b] != 1) {
      vec_release(vec);
      return MRL_ERR_INVALID_ARG;
    }
  }
  VecResetJob job = {
      .vec = vec,
      .seeds = seeds,
      .starting_players = starting_players,
      .env_mask = env_mask,
      .first_err = MRL_OK,
  };
  pool_dispatch(&vec->pool, vec_reset_item, &job, vec->batch_size);
  vec_release(vec);
  return atomic_load(&job.first_err);
}

typedef struct VecPlayPolicyJob {
  MRLVecEnv *vec;
  int32_t policy;
  const uint8_t *env_mask;
  _Atomic int first_err;
} VecPlayPolicyJob;

static void vec_play_policy_item(void *arg, int b) {
  VecPlayPolicyJob *j = (VecPlayPolicyJob *)arg;
  if (j->env_mask && !j->env_mask[b]) {
    return;
  }
  MRLGame *g = &j->vec->games[b];
  if (game_over(g->game)) {
    return;
  }
  int rc = play_policy_internal(g, j->policy, false);
  if (rc != MRL_OK && rc != MRL_ERR_GAME_OVER) {
    int expected = MRL_OK;
    atomic_compare_exchange_strong(&j->first_err, &expected, rc);
  }
}

int mrl_vec_play_policy(MRLVecEnv *vec, int32_t policy,
                        const uint8_t *env_mask) {
  if (!vec || (policy != MRL_POLICY_GREEDY && policy != MRL_POLICY_HASTY)) {
    return MRL_ERR_INVALID_ARG;
  }
  int lock_rc = vec_acquire(vec);
  if (lock_rc != MRL_OK) {
    return lock_rc;
  }
  VecPlayPolicyJob job = {
      .vec = vec,
      .policy = policy,
      .env_mask = env_mask,
      .first_err = MRL_OK,
  };
  pool_dispatch(&vec->pool, vec_play_policy_item, &job, vec->batch_size);
  vec_release(vec);
  return atomic_load(&job.first_err);
}

typedef struct VecStepObsGenJob {
  MRLVecEnv *vec;
  const int32_t *move_indices;
  int32_t auto_reply_policy;
  const uint8_t *env_mask;
  const MRLObsBuffers *obs;
  const MRLMoveBuffers *moves;
  int max_moves;
  bool sort_by_equity;
  bool sort_moves;
  int32_t *out_num_moves;
  _Atomic int first_err;
  _Atomic int capacity_hit;
} VecStepObsGenJob;

static void vec_step_obs_gen_item(void *arg, int b) {
  VecStepObsGenJob *j = (VecStepObsGenJob *)arg;
  if (j->env_mask && !j->env_mask[b]) {
    return;
  }
  MRLGame *g = &j->vec->games[b];

  if (j->move_indices && j->move_indices[b] >= 0 && !game_over(g->game)) {
    int rc = play_move_idx_internal(g, j->move_indices[b]);
    if (rc != MRL_OK) {
      int expected = MRL_OK;
      atomic_compare_exchange_strong(&j->first_err, &expected, rc);
      if (j->out_num_moves) {
        j->out_num_moves[b] = 0;
      }
      return;
    }
    if (j->auto_reply_policy != MRL_POLICY_NONE && !game_over(g->game)) {
      rc = play_policy_internal(g, j->auto_reply_policy, false);
      if (rc != MRL_OK && rc != MRL_ERR_GAME_OVER) {
        int expected = MRL_OK;
        atomic_compare_exchange_strong(&j->first_err, &expected, rc);
        if (j->out_num_moves) {
          j->out_num_moves[b] = 0;
        }
        return;
      }
    }
  }

  if (j->obs) {
    extract_obs_at(g, j->obs, (size_t)b);
  }

  if (j->moves || j->out_num_moves) {
    if (game_over(g->game)) {
      move_list_reset(g->ml);
      g->last_gen_valid = 0;
      if (j->out_num_moves) {
        j->out_num_moves[b] = 0;
      }
      return;
    }
    int rc = gen_all_moves_internal(g, j->sort_by_equity, j->sort_moves);
    if (rc != MRL_OK) {
      int expected = MRL_OK;
      atomic_compare_exchange_strong(&j->first_err, &expected, rc);
      if (j->out_num_moves) {
        j->out_num_moves[b] = 0;
      }
      return;
    }
    int count = 0;
    rc = copy_moves_at(g, j->moves, (size_t)b, j->max_moves, &count);
    if (j->out_num_moves) {
      j->out_num_moves[b] = (int32_t)count;
    }
    if (rc == MRL_ERR_CAPACITY) {
      atomic_store_explicit(&j->capacity_hit, 1, memory_order_relaxed);
    } else if (rc != MRL_OK) {
      int expected = MRL_OK;
      atomic_compare_exchange_strong(&j->first_err, &expected, rc);
    }
  }
}

int mrl_vec_step_obs_gen(MRLVecEnv *vec, const int32_t *move_indices,
                         int32_t auto_reply_policy, const uint8_t *env_mask,
                         const MRLObsBuffers *obs, const MRLMoveBuffers *moves,
                         int max_moves, int sort_by_equity, int sort_moves,
                         int32_t *out_num_moves) {
  if (!vec || max_moves < 0) {
    return MRL_ERR_INVALID_ARG;
  }
  if (auto_reply_policy != MRL_POLICY_NONE &&
      auto_reply_policy != MRL_POLICY_GREEDY &&
      auto_reply_policy != MRL_POLICY_HASTY) {
    return MRL_ERR_INVALID_ARG;
  }
  int lock_rc = vec_acquire(vec);
  if (lock_rc != MRL_OK) {
    return lock_rc;
  }

  /* Atomically pre-validate all active move indices before mutating any env */
  if (move_indices) {
    for (int b = 0; b < vec->batch_size; b++) {
      if (env_mask && !env_mask[b]) {
        continue;
      }
      const int32_t idx = move_indices[b];
      if (idx < 0) {
        continue;
      }
      const MRLGame *g = &vec->games[b];
      if (game_over(g->game)) {
        continue;
      }
      if (!g->last_gen_valid || idx >= move_list_get_count(g->ml)) {
        vec_release(vec);
        return MRL_ERR_INVALID_MOVE_IDX;
      }
    }
  }

  VecStepObsGenJob job = {
      .vec = vec,
      .move_indices = move_indices,
      .auto_reply_policy = auto_reply_policy,
      .env_mask = env_mask,
      .obs = obs,
      .moves = moves,
      .max_moves = max_moves,
      .sort_by_equity = sort_by_equity != 0,
      .sort_moves = sort_moves != 0,
      .out_num_moves = out_num_moves,
      .first_err = MRL_OK,
      .capacity_hit = 0,
  };
  pool_dispatch(&vec->pool, vec_step_obs_gen_item, &job, vec->batch_size);
  vec_release(vec);

  int err = atomic_load(&job.first_err);
  if (err != MRL_OK) {
    return err;
  }
  if (atomic_load(&job.capacity_hit)) {
    return MRL_ERR_CAPACITY;
  }
  return MRL_OK;
}

typedef struct VecCopyMovesJob {
  MRLVecEnv *vec;
  const uint8_t *env_mask;
  const MRLMoveBuffers *moves;
  int max_moves;
  int32_t *out_num_moves;
  _Atomic int capacity_hit;
} VecCopyMovesJob;

static void vec_copy_moves_item(void *arg, int b) {
  VecCopyMovesJob *j = (VecCopyMovesJob *)arg;
  if (j->env_mask && !j->env_mask[b]) {
    return;
  }
  int count = 0;
  int rc = copy_moves_at(&j->vec->games[b], j->moves, (size_t)b, j->max_moves,
                         &count);
  if (j->out_num_moves) {
    j->out_num_moves[b] = (int32_t)count;
  }
  if (rc == MRL_ERR_CAPACITY) {
    atomic_store_explicit(&j->capacity_hit, 1, memory_order_relaxed);
  }
}

int mrl_vec_copy_moves(MRLVecEnv *vec, const uint8_t *env_mask,
                       const MRLMoveBuffers *moves, int max_moves,
                       int32_t *out_num_moves) {
  if (!vec || !moves || max_moves < 0) {
    return MRL_ERR_INVALID_ARG;
  }
  int lock_rc = vec_acquire(vec);
  if (lock_rc != MRL_OK) {
    return lock_rc;
  }
  VecCopyMovesJob job = {
      .vec = vec,
      .env_mask = env_mask,
      .moves = moves,
      .max_moves = max_moves,
      .out_num_moves = out_num_moves,
      .capacity_hit = 0,
  };
  pool_dispatch(&vec->pool, vec_copy_moves_item, &job, vec->batch_size);
  vec_release(vec);
  return atomic_load(&job.capacity_hit) ? MRL_ERR_CAPACITY : MRL_OK;
}

typedef struct VecStepObsGenCSRJob {
  MRLVecEnv *vec;
  const int32_t *move_indices;
  int32_t auto_reply_policy;
  const uint8_t *env_mask;
  const MRLObsBuffers *obs;
  bool sort_by_equity;
  bool sort_moves;
  _Atomic int first_err;
} VecStepObsGenCSRJob;

static void vec_step_obs_gen_csr_item(void *arg, int b) {
  VecStepObsGenCSRJob *j = (VecStepObsGenCSRJob *)arg;
  if (j->env_mask && !j->env_mask[b]) {
    return;
  }
  MRLGame *g = &j->vec->games[b];

  if (j->move_indices && j->move_indices[b] >= 0 && !game_over(g->game)) {
    int rc = play_move_idx_internal(g, j->move_indices[b]);
    if (rc != MRL_OK) {
      int expected = MRL_OK;
      atomic_compare_exchange_strong(&j->first_err, &expected, rc);
      return;
    }
    if (j->auto_reply_policy != MRL_POLICY_NONE && !game_over(g->game)) {
      rc = play_policy_internal(g, j->auto_reply_policy, false);
      if (rc != MRL_OK && rc != MRL_ERR_GAME_OVER) {
        int expected = MRL_OK;
        atomic_compare_exchange_strong(&j->first_err, &expected, rc);
        return;
      }
    }
  }

  if (j->obs) {
    extract_obs_at(g, j->obs, (size_t)b);
  }

  if (game_over(g->game)) {
    move_list_reset(g->ml);
    g->last_gen_valid = 0;
    return;
  }

  int rc = gen_all_moves_internal(g, j->sort_by_equity, j->sort_moves);
  if (rc != MRL_OK) {
    int expected = MRL_OK;
    atomic_compare_exchange_strong(&j->first_err, &expected, rc);
  }
}

typedef struct VecCopyMovesCSRJob {
  MRLVecEnv *vec;
  const MRLMoveBuffers *moves;
  const int32_t *move_offsets;
  int32_t *out_move_env_idx;
} VecCopyMovesCSRJob;

static void vec_copy_moves_csr_item(void *arg, int b) {
  VecCopyMovesCSRJob *j = (VecCopyMovesCSRJob *)arg;
  const int32_t start = j->move_offsets[b];
  const int32_t end = j->move_offsets[b + 1];
  if (end <= start) {
    return;
  }
  copy_moves_to_offset(&j->vec->games[b], j->moves, (size_t)start,
                       j->out_move_env_idx, (int32_t)b);
}

static int vec_pack_moves_csr_locked(MRLVecEnv *vec, const uint8_t *env_mask,
                                     const MRLMoveBuffers *moves,
                                     int max_total_moves,
                                     int32_t *out_move_offsets,
                                     int32_t *out_move_env_idx) {
  int64_t running = 0;
  out_move_offsets[0] = 0;
  for (int b = 0; b < vec->batch_size; b++) {
    int count = 0;
    if (!env_mask || env_mask[b]) {
      const MRLGame *g = &vec->games[b];
      if (!game_over(g->game) && g->last_gen_valid) {
        count = move_list_get_count(g->ml);
      }
    }
    running += (int64_t)count;
    if (running > (int64_t)INT32_MAX) {
      return MRL_ERR_INTERNAL;
    }
    out_move_offsets[b + 1] = (int32_t)running;
  }

  if ((moves || out_move_env_idx) && running > (int64_t)max_total_moves) {
    return MRL_ERR_CAPACITY;
  }

  if ((moves || out_move_env_idx) && running > 0) {
    VecCopyMovesCSRJob copy_job = {
        .vec = vec,
        .moves = moves,
        .move_offsets = out_move_offsets,
        .out_move_env_idx = out_move_env_idx,
    };
    pool_dispatch(&vec->pool, vec_copy_moves_csr_item, &copy_job,
                  vec->batch_size);
  }
  return MRL_OK;
}

int mrl_vec_step_obs_gen_csr(MRLVecEnv *vec, const int32_t *move_indices,
                             int32_t auto_reply_policy,
                             const uint8_t *env_mask,
                             const MRLObsBuffers *obs,
                             const MRLMoveBuffers *moves, int max_total_moves,
                             int sort_by_equity, int sort_moves,
                             int32_t *out_move_offsets,
                             int32_t *out_move_env_idx) {
  if (!vec || max_total_moves < 0 || !out_move_offsets) {
    return MRL_ERR_INVALID_ARG;
  }
  if (auto_reply_policy != MRL_POLICY_NONE &&
      auto_reply_policy != MRL_POLICY_GREEDY &&
      auto_reply_policy != MRL_POLICY_HASTY) {
    return MRL_ERR_INVALID_ARG;
  }
  int lock_rc = vec_acquire(vec);
  if (lock_rc != MRL_OK) {
    return lock_rc;
  }

  /* Atomically pre-validate all active move indices before mutating any env */
  if (move_indices) {
    for (int b = 0; b < vec->batch_size; b++) {
      if (env_mask && !env_mask[b]) {
        continue;
      }
      const int32_t idx = move_indices[b];
      if (idx < 0) {
        continue;
      }
      const MRLGame *g = &vec->games[b];
      if (game_over(g->game)) {
        continue;
      }
      if (!g->last_gen_valid || idx >= move_list_get_count(g->ml)) {
        vec_release(vec);
        return MRL_ERR_INVALID_MOVE_IDX;
      }
    }
  }

  VecStepObsGenCSRJob job = {
      .vec = vec,
      .move_indices = move_indices,
      .auto_reply_policy = auto_reply_policy,
      .env_mask = env_mask,
      .obs = obs,
      .sort_by_equity = sort_by_equity != 0,
      .sort_moves = sort_moves != 0,
      .first_err = MRL_OK,
  };
  pool_dispatch(&vec->pool, vec_step_obs_gen_csr_item, &job, vec->batch_size);

  int err = atomic_load(&job.first_err);
  if (err != MRL_OK) {
    vec_release(vec);
    return err;
  }

  int pack_rc = vec_pack_moves_csr_locked(vec, env_mask, moves, max_total_moves,
                                          out_move_offsets, out_move_env_idx);
  vec_release(vec);
  return pack_rc;
}

int mrl_vec_copy_moves_csr(MRLVecEnv *vec, const uint8_t *env_mask,
                           const MRLMoveBuffers *moves, int max_total_moves,
                           int32_t *out_move_offsets,
                           int32_t *out_move_env_idx) {
  if (!vec || !out_move_offsets || max_total_moves < 0) {
    return MRL_ERR_INVALID_ARG;
  }
  int lock_rc = vec_acquire(vec);
  if (lock_rc != MRL_OK) {
    return lock_rc;
  }
  int pack_rc = vec_pack_moves_csr_locked(vec, env_mask, moves, max_total_moves,
                                          out_move_offsets, out_move_env_idx);
  vec_release(vec);
  return pack_rc;
}

typedef struct VecForkCRNJob {
  MRLVecEnv *dst_vec;
  const MRLVecEnv *src_vec;
  const int32_t *src_env_idx;
  const int32_t *cand_move_idx;
  const uint64_t *world_seeds;
  const MRLObsBuffers *obs;
  bool sort_by_equity;
  bool sort_moves;
  bool preserve_opp_leave;
  _Atomic int first_err;
} VecForkCRNJob;

static void vec_fork_crn_item(void *arg, int s) {
  VecForkCRNJob *j = (VecForkCRNJob *)arg;
  const int32_t se = j->src_env_idx[s];
  MRLGame *dst = &j->dst_vec->games[s];
  if (se < 0) {
    move_list_reset(dst->ml);
    dst->last_gen_valid = 0;
    return;
  }

  const MRLGame *src = &j->src_vec->games[se];
  game_copy(dst->game, src->game);
  dst->turn_number = src->turn_number;
  dst->last_gen_valid = 0;
  for (int p = 0; p < 2; p++) {
    rack_copy(&dst->last_kept_leave[p], &src->last_kept_leave[p]);
    rack_copy(&dst->last_exchanged[p], &src->last_exchanged[p]);
    dst->has_kept_leave[p] = src->has_kept_leave[p];
    dst->last_was_exchange[p] = src->last_was_exchange[p];
  }
  move_list_reset(dst->ml);

  const int cur_idx = game_get_player_on_turn_index(dst->game);
  const int opp_idx = 1 - cur_idx;
  Bag *bag = game_get_bag(dst->game);
  const int orig_bag_letters = bag_get_letters(bag);

  bool used_leave_preserve = false;
  if (j->preserve_opp_leave && src->has_kept_leave[opp_idx] &&
      orig_bag_letters > 0) {
    Rack *opp_rack = player_get_rack(game_get_player(dst->game, opp_idx));
    const Rack *kept = &src->last_kept_leave[opp_idx];
    const uint16_t dist_size = rack_get_dist_size(opp_rack);
    bool leave_subset = true;
    for (int ml = 0; ml < dist_size; ml++) {
      if (rack_get_letter(opp_rack, ml) < rack_get_letter(kept, ml)) {
        leave_subset = false;
        break;
      }
    }
    if (leave_subset) {
      used_leave_preserve = true;
      const int opp_draw_idx = game_get_player_draw_index(dst->game, opp_idx);
      /* Return only opponent's random refill tiles (opp_rack - kept) to bag */
      for (int ml = 0; ml < dist_size; ml++) {
        const uint16_t cur_cnt = rack_get_letter(opp_rack, ml);
        const uint16_t keep_cnt = rack_get_letter(kept, ml);
        for (uint16_t k = keep_cnt; k < cur_cnt; k++) {
          rack_take_letter(opp_rack, (MachineLetter)ml);
          bag_add_letter(bag, (MachineLetter)ml, opp_draw_idx);
        }
      }
      if (src->last_was_exchange[opp_idx]) {
        /* Exclude tiles opponent just threw back from their own refill redraw,
         * matching MAGPIE's set_random_rack_after_exchange, then return them
         * and re-seed the bag for cur_idx's aligned CRN draws. */
        Rack pulled_ex;
        rack_set_dist_size_and_reset(&pulled_ex, (int)dist_size);
        const Rack *exch = &src->last_exchanged[opp_idx];
        for (int ml = 0; ml < dist_size; ml++) {
          const uint16_t ex_cnt = rack_get_letter(exch, ml);
          for (uint16_t k = 0; k < ex_cnt; k++) {
            if (bag_draw_letter(bag, (MachineLetter)ml, opp_draw_idx)) {
              rack_add_letter(&pulled_ex, (MachineLetter)ml);
            }
          }
        }
        bag_seed(bag, j->world_seeds[s]);
        draw_to_full_rack(dst->game, opp_idx);
        for (int ml = 0; ml < dist_size; ml++) {
          const uint16_t back_cnt = rack_get_letter(&pulled_ex, ml);
          for (uint16_t k = 0; k < back_cnt; k++) {
            bag_add_letter(bag, (MachineLetter)ml, opp_draw_idx);
          }
        }
        bag_seed(bag, j->world_seeds[s] ^ 0x9e3779b97f4a7c15ULL);
      } else {
        bag_seed(bag, j->world_seeds[s]);
        draw_to_full_rack(dst->game, opp_idx);
      }
    }
  }

  if (!used_leave_preserve) {
    /* Strictly public CRN resampling: return opponent's hidden rack to bag,
     * alphabetize + deterministically shuffle unseen pool with world_seeds[s],
     * and draw opponent's rack from opponent's side of the bag. Clear stale
     * leave tracking for opp_idx since their rack was just uniformly resampled. */
    dst->has_kept_leave[opp_idx] = 0;
    dst->last_was_exchange[opp_idx] = 0;
    return_rack_to_bag(dst->game, opp_idx);
    bag_seed(bag, j->world_seeds[s]);
    draw_to_full_rack(dst->game, opp_idx);
  }

  /* Play candidate move from src_vec's read-only move list; refills draw from
   * cur_idx's opposite side of the bag for aligned CRN draws across candidates. */
  const Move *m = move_list_get_move(src->ml, j->cand_move_idx[s]);
  play_move_tracked(dst, m);

  if (j->obs) {
    extract_obs_at(dst, j->obs, (size_t)s);
  }

  if (game_over(dst->game)) {
    move_list_reset(dst->ml);
    dst->last_gen_valid = 0;
    return;
  }

  int rc = gen_all_moves_internal(dst, j->sort_by_equity, j->sort_moves);
  if (rc != MRL_OK) {
    int expected = MRL_OK;
    atomic_compare_exchange_strong(&j->first_err, &expected, rc);
  }
}

int mrl_vec_fork_crn_csr(MRLVecEnv *dst_vec, MRLVecEnv *src_vec,
                         const int32_t *src_env_idx,
                         const int32_t *cand_move_idx,
                         const uint64_t *world_seeds,
                         const MRLObsBuffers *obs,
                         const MRLMoveBuffers *moves, int max_total_moves,
                         int sort_by_equity, int sort_moves,
                         int preserve_opp_leave,
                         int32_t *out_move_offsets,
                         int32_t *out_move_env_idx) {
  if (!dst_vec || !src_vec || dst_vec == src_vec ||
      dst_vec->ctx != src_vec->ctx || !src_env_idx || !cand_move_idx ||
      !world_seeds || !out_move_offsets || max_total_moves < 0) {
    return MRL_ERR_INVALID_ARG;
  }

  /* Acquire both VecEnv locks in canonical monotonic lock_id order to prevent
   * deadlock without undefined pointer relational comparison */
  MRLVecEnv *first_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? dst_vec : src_vec;
  MRLVecEnv *second_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? src_vec : dst_vec;
  int rc1 = vec_acquire(first_lock);
  if (rc1 != MRL_OK) {
    return rc1;
  }
  int rc2 = vec_acquire(second_lock);
  if (rc2 != MRL_OK) {
    vec_release(first_lock);
    return rc2;
  }

  uint8_t *active_mask =
      (uint8_t *)calloc((size_t)dst_vec->batch_size, sizeof(uint8_t));
  if (!active_mask) {
    vec_release(second_lock);
    vec_release(first_lock);
    return MRL_ERR_INTERNAL;
  }

  /* Atomically pre-validate all active slots before mutating any dst game */
  for (int s = 0; s < dst_vec->batch_size; s++) {
    const int32_t se = src_env_idx[s];
    if (se < 0) {
      active_mask[s] = 0;
      continue;
    }
    if (se >= src_vec->batch_size) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_ARG;
    }
    const MRLGame *src = &src_vec->games[se];
    if (game_over(src->game) || !src->last_gen_valid) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_MOVE_IDX;
    }
    const int32_t midx = cand_move_idx[s];
    if (midx < 0 || midx >= move_list_get_count(src->ml)) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_MOVE_IDX;
    }
    active_mask[s] = 1;
  }

  VecForkCRNJob job = {
      .dst_vec = dst_vec,
      .src_vec = src_vec,
      .src_env_idx = src_env_idx,
      .cand_move_idx = cand_move_idx,
      .world_seeds = world_seeds,
      .obs = obs,
      .sort_by_equity = sort_by_equity != 0,
      .sort_moves = sort_moves != 0,
      .preserve_opp_leave = preserve_opp_leave != 0,
      .first_err = MRL_OK,
  };
  pool_dispatch(&dst_vec->pool, vec_fork_crn_item, &job, dst_vec->batch_size);

  int err = atomic_load(&job.first_err);
  if (err != MRL_OK) {
    free(active_mask);
    vec_release(second_lock);
    vec_release(first_lock);
    return err;
  }

  int pack_rc = vec_pack_moves_csr_locked(dst_vec, active_mask, moves,
                                          max_total_moves, out_move_offsets,
                                          out_move_env_idx);
  free(active_mask);
  vec_release(second_lock);
  vec_release(first_lock);
  return pack_rc;
}

typedef struct VecForkBag1Job {
  MRLVecEnv *dst_vec;
  const MRLVecEnv *src_vec;
  const int32_t *src_env_idx;
  const int32_t *cand_move_idx;
  const uint8_t *bag_tile;
  const MRLObsBuffers *obs;
  bool sort_by_equity;
  bool sort_moves;
  _Atomic int first_err;
} VecForkBag1Job;

static void vec_fork_bag1_item(void *arg, int s) {
  VecForkBag1Job *j = (VecForkBag1Job *)arg;
  const int32_t se = j->src_env_idx[s];
  MRLGame *dst = &j->dst_vec->games[s];
  if (se < 0) {
    move_list_reset(dst->ml);
    dst->last_gen_valid = 0;
    return;
  }

  const MRLGame *src = &j->src_vec->games[se];
  game_copy(dst->game, src->game);
  dst->turn_number = src->turn_number;
  dst->last_gen_valid = 0;
  for (int p = 0; p < 2; p++) {
    rack_copy(&dst->last_kept_leave[p], &src->last_kept_leave[p]);
    rack_copy(&dst->last_exchanged[p], &src->last_exchanged[p]);
    dst->has_kept_leave[p] = 0;
    dst->last_was_exchange[p] = 0;
  }
  move_list_reset(dst->ml);

  const int cur_idx = game_get_player_on_turn_index(dst->game);
  const int opp_idx = 1 - cur_idx;
  const int cur_draw_idx = game_get_player_draw_index(dst->game, cur_idx);
  Bag *bag = game_get_bag(dst->game);

  /* Return opponent's rack to bag (now all 8 unseen tiles are in bag),
   * pull exact bag_tile[s], deal the other 7 tiles to opponent, then restore
   * bag_tile[s] as the sole tile remaining in the bag. */
  return_rack_to_bag(dst->game, opp_idx);
  const MachineLetter ml = (MachineLetter)j->bag_tile[s];
  if (!bag_draw_letter(bag, ml, cur_draw_idx)) {
    int expected = MRL_OK;
    atomic_compare_exchange_strong(&j->first_err, &expected, MRL_ERR_INVALID_ARG);
    return;
  }
  draw_to_full_rack(dst->game, opp_idx);
  bag_add_letter(bag, ml, cur_draw_idx);

  const Move *m = move_list_get_move(src->ml, j->cand_move_idx[s]);
  play_move_tracked(dst, m);

  if (j->obs) {
    extract_obs_at(dst, j->obs, (size_t)s);
  }
  if (game_over(dst->game)) {
    move_list_reset(dst->ml);
    dst->last_gen_valid = 0;
    return;
  }
  int rc = gen_all_moves_internal(dst, j->sort_by_equity, j->sort_moves);
  if (rc != MRL_OK) {
    int expected = MRL_OK;
    atomic_compare_exchange_strong(&j->first_err, &expected, rc);
  }
}

int mrl_vec_fork_bag1_exact_csr(MRLVecEnv *dst_vec, MRLVecEnv *src_vec,
                                const int32_t *src_env_idx,
                                const int32_t *cand_move_idx,
                                const uint8_t *bag_tile,
                                const MRLObsBuffers *obs,
                                const MRLMoveBuffers *moves,
                                int max_total_moves,
                                int sort_by_equity, int sort_moves,
                                int32_t *out_move_offsets,
                                int32_t *out_move_env_idx) {
  if (!dst_vec || !src_vec || dst_vec == src_vec ||
      dst_vec->ctx != src_vec->ctx || !src_env_idx || !cand_move_idx ||
      !bag_tile || !out_move_offsets || max_total_moves < 0) {
    return MRL_ERR_INVALID_ARG;
  }

  MRLVecEnv *first_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? dst_vec : src_vec;
  MRLVecEnv *second_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? src_vec : dst_vec;
  int rc1 = vec_acquire(first_lock);
  if (rc1 != MRL_OK) {
    return rc1;
  }
  int rc2 = vec_acquire(second_lock);
  if (rc2 != MRL_OK) {
    vec_release(first_lock);
    return rc2;
  }

  uint8_t *active_mask =
      (uint8_t *)calloc((size_t)dst_vec->batch_size, sizeof(uint8_t));
  if (!active_mask) {
    vec_release(second_lock);
    vec_release(first_lock);
    return MRL_ERR_INTERNAL;
  }

  for (int s = 0; s < dst_vec->batch_size; s++) {
    const int32_t se = src_env_idx[s];
    if (se < 0) {
      active_mask[s] = 0;
      continue;
    }
    if (se >= src_vec->batch_size) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_ARG;
    }
    const MRLGame *src = &src_vec->games[se];
    if (game_over(src->game) || !src->last_gen_valid ||
        bag_get_letters(game_get_bag(src->game)) != 1) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_ARG;
    }
    const int32_t midx = cand_move_idx[s];
    if (midx < 0 || midx >= move_list_get_count(src->ml)) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_MOVE_IDX;
    }
    active_mask[s] = 1;
  }

  VecForkBag1Job job = {
      .dst_vec = dst_vec,
      .src_vec = src_vec,
      .src_env_idx = src_env_idx,
      .cand_move_idx = cand_move_idx,
      .bag_tile = bag_tile,
      .obs = obs,
      .sort_by_equity = sort_by_equity != 0,
      .sort_moves = sort_moves != 0,
      .first_err = MRL_OK,
  };
  pool_dispatch(&dst_vec->pool, vec_fork_bag1_item, &job, dst_vec->batch_size);

  int err = atomic_load(&job.first_err);
  if (err != MRL_OK) {
    free(active_mask);
    vec_release(second_lock);
    vec_release(first_lock);
    return err;
  }

  int pack_rc = vec_pack_moves_csr_locked(dst_vec, active_mask, moves,
                                          max_total_moves, out_move_offsets,
                                          out_move_env_idx);
  free(active_mask);
  vec_release(second_lock);
  vec_release(first_lock);
  return pack_rc;
}

typedef struct VecForkBag2Job {
  MRLVecEnv *dst_vec;
  const MRLVecEnv *src_vec;
  const int32_t *src_env_idx;
  const int32_t *cand_move_idx;
  const uint8_t *bag_tile0;
  const uint8_t *bag_tile1;
  const MRLObsBuffers *obs;
  bool sort_by_equity;
  bool sort_moves;
  _Atomic int first_err;
} VecForkBag2Job;

static void vec_fork_bag2_item(void *arg, int s) {
  VecForkBag2Job *j = (VecForkBag2Job *)arg;
  const int32_t se = j->src_env_idx[s];
  MRLGame *dst = &j->dst_vec->games[s];
  if (se < 0) {
    move_list_reset(dst->ml);
    dst->last_gen_valid = 0;
    return;
  }

  const MRLGame *src = &j->src_vec->games[se];
  game_copy(dst->game, src->game);
  dst->turn_number = src->turn_number;
  dst->last_gen_valid = 0;
  for (int p = 0; p < 2; p++) {
    rack_reset(&dst->last_kept_leave[p]);
    rack_reset(&dst->last_exchanged[p]);
    dst->has_kept_leave[p] = 0;
    dst->last_was_exchange[p] = 0;
  }
  move_list_reset(dst->ml);

  const int cur_idx = game_get_player_on_turn_index(dst->game);
  const int opp_idx = 1 - cur_idx;
  const int cur_draw_idx = game_get_player_draw_index(dst->game, cur_idx);
  Bag *bag = game_get_bag(dst->game);

  /* Return opponent's rack to bag (all unseen tiles in bag, erasing hidden rack),
   * pull exact bag_tile0[s] & bag_tile1[s], deal remaining tiles to opponent,
   * then restore the exact 2-tile bag in deterministic draw order (no PRNG!). */
  return_rack_to_bag(dst->game, opp_idx);
  const uint8_t t0 = j->bag_tile0[s];
  const uint8_t t1 = j->bag_tile1[s];
  if (t0 >= MRL_ALPHABET_SIZE || t1 >= MRL_ALPHABET_SIZE ||
      !bag_draw_letter(bag, (MachineLetter)t0, cur_draw_idx) ||
      !bag_draw_letter(bag, (MachineLetter)t1, cur_draw_idx)) {
    int expected = MRL_OK;
    atomic_compare_exchange_strong(&j->first_err, &expected, MRL_ERR_INVALID_ARG);
    return;
  }
  draw_to_full_rack(dst->game, opp_idx);
  if (bag_get_letters(bag) != 0) {
    int expected = MRL_OK;
    atomic_compare_exchange_strong(&j->first_err, &expected, MRL_ERR_INVALID_ARG);
    return;
  }
  MachineLetter ordered[2];
  if (cur_draw_idx == 0) {
    /* player_draw_index == 0 draws from end_tile_index - 1 first */
    ordered[0] = (MachineLetter)t1;
    ordered[1] = (MachineLetter)t0;
  } else {
    /* player_draw_index == 1 draws from start_tile_index first */
    ordered[0] = (MachineLetter)t0;
    ordered[1] = (MachineLetter)t1;
  }
  bag_set_to_tiles(bag, ordered, 2);

  const Move *m = move_list_get_move(src->ml, j->cand_move_idx[s]);
  play_move_tracked(dst, m);

  if (j->obs) {
    extract_obs_at(dst, j->obs, (size_t)s);
  }
  if (game_over(dst->game)) {
    move_list_reset(dst->ml);
    dst->last_gen_valid = 0;
    return;
  }
  int rc = gen_all_moves_internal(dst, j->sort_by_equity, j->sort_moves);
  if (rc != MRL_OK) {
    int expected = MRL_OK;
    atomic_compare_exchange_strong(&j->first_err, &expected, rc);
  }
}

int mrl_vec_fork_bag2_exact_csr(MRLVecEnv *dst_vec, MRLVecEnv *src_vec,
                                const int32_t *src_env_idx,
                                const int32_t *cand_move_idx,
                                const uint8_t *bag_tile0,
                                const uint8_t *bag_tile1,
                                const MRLObsBuffers *obs,
                                const MRLMoveBuffers *moves,
                                int max_total_moves,
                                int sort_by_equity, int sort_moves,
                                int32_t *out_move_offsets,
                                int32_t *out_move_env_idx) {
  if (!dst_vec || !src_vec || dst_vec == src_vec ||
      dst_vec->ctx != src_vec->ctx || !src_env_idx || !cand_move_idx ||
      !bag_tile0 || !bag_tile1 || !out_move_offsets || max_total_moves < 0) {
    return MRL_ERR_INVALID_ARG;
  }

  MRLVecEnv *first_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? dst_vec : src_vec;
  MRLVecEnv *second_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? src_vec : dst_vec;
  int rc1 = vec_acquire(first_lock);
  if (rc1 != MRL_OK) {
    return rc1;
  }
  int rc2 = vec_acquire(second_lock);
  if (rc2 != MRL_OK) {
    vec_release(first_lock);
    return rc2;
  }

  uint8_t *active_mask =
      (uint8_t *)calloc((size_t)dst_vec->batch_size, sizeof(uint8_t));
  if (!active_mask) {
    vec_release(second_lock);
    vec_release(first_lock);
    return MRL_ERR_INTERNAL;
  }

  for (int s = 0; s < dst_vec->batch_size; s++) {
    const int32_t se = src_env_idx[s];
    if (se < 0) {
      active_mask[s] = 0;
      continue;
    }
    if (se >= src_vec->batch_size) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_ARG;
    }
    const MRLGame *src = &src_vec->games[se];
    if (game_over(src->game) || !src->last_gen_valid ||
        bag_get_letters(game_get_bag(src->game)) != 2) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_ARG;
    }
    const int32_t midx = cand_move_idx[s];
    if (midx < 0 || midx >= move_list_get_count(src->ml)) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_MOVE_IDX;
    }
    active_mask[s] = 1;
  }

  VecForkBag2Job job = {
      .dst_vec = dst_vec,
      .src_vec = src_vec,
      .src_env_idx = src_env_idx,
      .cand_move_idx = cand_move_idx,
      .bag_tile0 = bag_tile0,
      .bag_tile1 = bag_tile1,
      .obs = obs,
      .sort_by_equity = sort_by_equity != 0,
      .sort_moves = sort_moves != 0,
      .first_err = MRL_OK,
  };
  pool_dispatch(&dst_vec->pool, vec_fork_bag2_item, &job, dst_vec->batch_size);

  int err = atomic_load(&job.first_err);
  if (err != MRL_OK) {
    free(active_mask);
    vec_release(second_lock);
    vec_release(first_lock);
    return err;
  }

  int pack_rc = vec_pack_moves_csr_locked(dst_vec, active_mask, moves,
                                          max_total_moves, out_move_offsets,
                                          out_move_env_idx);
  free(active_mask);
  vec_release(second_lock);
  vec_release(first_lock);
  return pack_rc;
}

int mrl_vec_copy_slot(MRLVecEnv *dst_vec, int dst_idx, MRLVecEnv *src_vec,
                      int src_idx) {
  if (!dst_vec || !src_vec || dst_vec == src_vec ||
      dst_vec->ctx != src_vec->ctx || dst_idx < 0 ||
      dst_idx >= dst_vec->batch_size || src_idx < 0 ||
      src_idx >= src_vec->batch_size) {
    return MRL_ERR_INVALID_ARG;
  }
  MRLVecEnv *first_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? dst_vec : src_vec;
  MRLVecEnv *second_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? src_vec : dst_vec;
  int rc1 = vec_acquire(first_lock);
  if (rc1 != MRL_OK) {
    return rc1;
  }
  int rc2 = vec_acquire(second_lock);
  if (rc2 != MRL_OK) {
    vec_release(first_lock);
    return rc2;
  }
  const MRLGame *src = &src_vec->games[src_idx];
  MRLGame *dst = &dst_vec->games[dst_idx];
  game_copy(dst->game, src->game);
  dst->turn_number = src->turn_number;
  dst->last_gen_valid = 0;
  for (int p = 0; p < 2; p++) {
    rack_reset(&dst->last_kept_leave[p]);
    rack_reset(&dst->last_exchanged[p]);
    dst->has_kept_leave[p] = 0;
    dst->last_was_exchange[p] = 0;
  }
  move_list_reset(dst->ml);
  vec_release(second_lock);
  vec_release(first_lock);
  return MRL_OK;
}

typedef struct VecForkSetRackJob {
  MRLVecEnv *dst_vec;
  const MRLVecEnv *src_vec;
  const int32_t *src_env_idx;
  const uint8_t *target_racks;
  const MRLObsBuffers *obs;
  bool sort_by_equity;
  bool sort_moves;
  _Atomic int first_err;
} VecForkSetRackJob;

static void vec_fork_set_rack_item(void *arg, int s) {
  VecForkSetRackJob *j = (VecForkSetRackJob *)arg;
  const int32_t se = j->src_env_idx[s];
  MRLGame *dst = &j->dst_vec->games[s];
  if (se < 0) {
    move_list_reset(dst->ml);
    dst->last_gen_valid = 0;
    return;
  }

  const MRLGame *src = &j->src_vec->games[se];
  game_copy(dst->game, src->game);
  dst->turn_number = src->turn_number;
  dst->last_gen_valid = 0;
  for (int p = 0; p < 2; p++) {
    dst->has_kept_leave[p] = 0;
    dst->last_was_exchange[p] = 0;
  }
  move_list_reset(dst->ml);

  const int cur_idx = game_get_player_on_turn_index(dst->game);
  const int cur_draw_idx = game_get_player_draw_index(dst->game, cur_idx);
  Bag *bag = game_get_bag(dst->game);
  Rack *cur_rack = player_get_rack(game_get_player(dst->game, cur_idx));
  const uint16_t dist_size = rack_get_dist_size(cur_rack);

  /* Erase real hidden mover rack by returning all of it to the bag, then pull
   * the publicly-constructed hypothetical rack `target_racks[s * 27 ..]`. */
  return_rack_to_bag(dst->game, cur_idx);
  const uint8_t *want = j->target_racks + (size_t)s * (size_t)MRL_ALPHABET_SIZE;
  int total_pulled = 0;
  for (int ml = 0; ml < (int)dist_size && ml < MRL_ALPHABET_SIZE; ml++) {
    const uint8_t cnt = want[ml];
    total_pulled += (int)cnt;
    if (total_pulled > RACK_SIZE) {
      int expected = MRL_OK;
      atomic_compare_exchange_strong(&j->first_err, &expected, MRL_ERR_INVALID_ARG);
      return;
    }
    for (uint8_t k = 0; k < cnt; k++) {
      if (!bag_draw_letter(bag, (MachineLetter)ml, cur_draw_idx)) {
        int expected = MRL_OK;
        atomic_compare_exchange_strong(&j->first_err, &expected, MRL_ERR_INVALID_ARG);
        return;
      }
      rack_add_letter(cur_rack, (MachineLetter)ml);
    }
  }

  if (j->obs) {
    extract_obs_at(dst, j->obs, (size_t)s);
  }
  if (game_over(dst->game)) {
    move_list_reset(dst->ml);
    dst->last_gen_valid = 0;
    return;
  }
  int rc = gen_all_moves_internal(dst, j->sort_by_equity, j->sort_moves);
  if (rc != MRL_OK) {
    int expected = MRL_OK;
    atomic_compare_exchange_strong(&j->first_err, &expected, rc);
  }
}

int mrl_vec_fork_set_mover_rack_csr(MRLVecEnv *dst_vec, MRLVecEnv *src_vec,
                                    const int32_t *src_env_idx,
                                    const uint8_t *target_racks,
                                    const MRLObsBuffers *obs,
                                    const MRLMoveBuffers *moves,
                                    int max_total_moves,
                                    int sort_by_equity, int sort_moves,
                                    int32_t *out_move_offsets,
                                    int32_t *out_move_env_idx) {
  if (!dst_vec || !src_vec || dst_vec == src_vec ||
      dst_vec->ctx != src_vec->ctx || !src_env_idx || !target_racks ||
      !out_move_offsets || max_total_moves < 0) {
    return MRL_ERR_INVALID_ARG;
  }
  MRLVecEnv *first_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? dst_vec : src_vec;
  MRLVecEnv *second_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? src_vec : dst_vec;
  int rc1 = vec_acquire(first_lock);
  if (rc1 != MRL_OK) {
    return rc1;
  }
  int rc2 = vec_acquire(second_lock);
  if (rc2 != MRL_OK) {
    vec_release(first_lock);
    return rc2;
  }
  uint8_t *active_mask =
      (uint8_t *)calloc((size_t)dst_vec->batch_size, sizeof(uint8_t));
  if (!active_mask) {
    vec_release(second_lock);
    vec_release(first_lock);
    return MRL_ERR_INTERNAL;
  }
  for (int s = 0; s < dst_vec->batch_size; s++) {
    const int32_t se = src_env_idx[s];
    if (se < 0) {
      active_mask[s] = 0;
      continue;
    }
    if (se >= src_vec->batch_size || game_over(src_vec->games[se].game)) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_ARG;
    }
    active_mask[s] = 1;
  }
  VecForkSetRackJob job = {
      .dst_vec = dst_vec,
      .src_vec = src_vec,
      .src_env_idx = src_env_idx,
      .target_racks = target_racks,
      .obs = obs,
      .sort_by_equity = sort_by_equity != 0,
      .sort_moves = sort_moves != 0,
      .first_err = MRL_OK,
  };
  pool_dispatch(&dst_vec->pool, vec_fork_set_rack_item, &job, dst_vec->batch_size);
  int err = atomic_load(&job.first_err);
  if (err != MRL_OK) {
    free(active_mask);
    vec_release(second_lock);
    vec_release(first_lock);
    return err;
  }
  int pack_rc = vec_pack_moves_csr_locked(dst_vec, active_mask, moves,
                                          max_total_moves, out_move_offsets,
                                          out_move_env_idx);
  free(active_mask);
  vec_release(second_lock);
  vec_release(first_lock);
  return pack_rc;
}

typedef struct VecForkCRNOppLeaveJob {
  MRLVecEnv *dst_vec;
  const MRLVecEnv *src_vec;
  const int32_t *src_env_idx;
  const int32_t *cand_move_idx;
  const uint64_t *world_seeds;
  const uint8_t *opp_leaves;
  const uint8_t *opp_exchanged;
  const MRLObsBuffers *obs;
  bool sort_by_equity;
  bool sort_moves;
  _Atomic int first_err;
} VecForkCRNOppLeaveJob;

static void vec_fork_crn_opp_leave_item(void *arg, int s) {
  VecForkCRNOppLeaveJob *j = (VecForkCRNOppLeaveJob *)arg;
  const int32_t se = j->src_env_idx[s];
  MRLGame *dst = &j->dst_vec->games[s];
  if (se < 0) {
    move_list_reset(dst->ml);
    dst->last_gen_valid = 0;
    return;
  }
  const MRLGame *src = &j->src_vec->games[se];
  game_copy(dst->game, src->game);
  dst->turn_number = src->turn_number;
  dst->last_gen_valid = 0;
  for (int p = 0; p < 2; p++) {
    dst->has_kept_leave[p] = 0;
    dst->last_was_exchange[p] = 0;
  }
  move_list_reset(dst->ml);

  const int cur_idx = game_get_player_on_turn_index(dst->game);
  const int opp_idx = 1 - cur_idx;
  const int opp_draw_idx = game_get_player_draw_index(dst->game, opp_idx);
  Bag *bag = game_get_bag(dst->game);
  Rack *opp_rack = player_get_rack(game_get_player(dst->game, opp_idx));
  const uint16_t dist_size = rack_get_dist_size(opp_rack);

  /* Strictly public: return opponent's entire real hidden rack to bag first! */
  return_rack_to_bag(dst->game, opp_idx);

  /* Pull caller-supplied inferred opponent kept leave from public unseen bag */
  const uint8_t *lv = j->opp_leaves + (size_t)s * (size_t)MRL_ALPHABET_SIZE;
  int total_lv = 0;
  for (int ml = 0; ml < (int)dist_size && ml < MRL_ALPHABET_SIZE; ml++) {
    const uint8_t cnt = lv[ml];
    total_lv += (int)cnt;
    if (total_lv > RACK_SIZE) {
      int expected = MRL_OK;
      atomic_compare_exchange_strong(&j->first_err, &expected, MRL_ERR_INVALID_ARG);
      return;
    }
    for (uint8_t k = 0; k < cnt; k++) {
      if (!bag_draw_letter(bag, (MachineLetter)ml, opp_draw_idx)) {
        int expected = MRL_OK;
        atomic_compare_exchange_strong(&j->first_err, &expected, MRL_ERR_INVALID_ARG);
        return;
      }
      rack_add_letter(opp_rack, (MachineLetter)ml);
    }
  }

  /* Optional: if opponent exchanged, temporarily exclude hypothesized exchanged
   * tiles from opponent's own refill redraw, then return them and re-seed bag. */
  bool has_exch = false;
  Rack pulled_ex;
  if (j->opp_exchanged) {
    const uint8_t *ex = j->opp_exchanged + (size_t)s * (size_t)MRL_ALPHABET_SIZE;
    rack_set_dist_size_and_reset(&pulled_ex, (int)dist_size);
    for (int ml = 0; ml < (int)dist_size && ml < MRL_ALPHABET_SIZE; ml++) {
      const uint8_t cnt = ex[ml];
      for (uint8_t k = 0; k < cnt; k++) {
        if (!bag_draw_letter(bag, (MachineLetter)ml, opp_draw_idx)) {
          int expected = MRL_OK;
          atomic_compare_exchange_strong(&j->first_err, &expected, MRL_ERR_INVALID_ARG);
          return;
        }
        rack_add_letter(&pulled_ex, (MachineLetter)ml);
        has_exch = true;
      }
    }
  }

  bag_seed(bag, j->world_seeds[s]);
  draw_to_full_rack(dst->game, opp_idx);

  if (has_exch) {
    for (int ml = 0; ml < (int)dist_size; ml++) {
      const uint16_t back_cnt = rack_get_letter(&pulled_ex, ml);
      for (uint16_t k = 0; k < back_cnt; k++) {
        bag_add_letter(bag, (MachineLetter)ml, opp_draw_idx);
      }
    }
    bag_seed(bag, j->world_seeds[s] ^ 0x9e3779b97f4a7c15ULL);
  }

  const Move *m = move_list_get_move(src->ml, j->cand_move_idx[s]);
  play_move_tracked(dst, m);

  if (j->obs) {
    extract_obs_at(dst, j->obs, (size_t)s);
  }
  if (game_over(dst->game)) {
    move_list_reset(dst->ml);
    dst->last_gen_valid = 0;
    return;
  }
  int rc = gen_all_moves_internal(dst, j->sort_by_equity, j->sort_moves);
  if (rc != MRL_OK) {
    int expected = MRL_OK;
    atomic_compare_exchange_strong(&j->first_err, &expected, rc);
  }
}

int mrl_vec_fork_crn_opp_leave_csr(MRLVecEnv *dst_vec, MRLVecEnv *src_vec,
                                   const int32_t *src_env_idx,
                                   const int32_t *cand_move_idx,
                                   const uint64_t *world_seeds,
                                   const uint8_t *opp_leaves,
                                   const uint8_t *opp_exchanged,
                                   const MRLObsBuffers *obs,
                                   const MRLMoveBuffers *moves,
                                   int max_total_moves,
                                   int sort_by_equity, int sort_moves,
                                   int32_t *out_move_offsets,
                                   int32_t *out_move_env_idx) {
  if (!dst_vec || !src_vec || dst_vec == src_vec ||
      dst_vec->ctx != src_vec->ctx || !src_env_idx || !cand_move_idx ||
      !world_seeds || !opp_leaves || !out_move_offsets || max_total_moves < 0) {
    return MRL_ERR_INVALID_ARG;
  }
  MRLVecEnv *first_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? dst_vec : src_vec;
  MRLVecEnv *second_lock =
      (dst_vec->lock_id < src_vec->lock_id) ? src_vec : dst_vec;
  int rc1 = vec_acquire(first_lock);
  if (rc1 != MRL_OK) {
    return rc1;
  }
  int rc2 = vec_acquire(second_lock);
  if (rc2 != MRL_OK) {
    vec_release(first_lock);
    return rc2;
  }
  uint8_t *active_mask =
      (uint8_t *)calloc((size_t)dst_vec->batch_size, sizeof(uint8_t));
  if (!active_mask) {
    vec_release(second_lock);
    vec_release(first_lock);
    return MRL_ERR_INTERNAL;
  }
  for (int s = 0; s < dst_vec->batch_size; s++) {
    const int32_t se = src_env_idx[s];
    if (se < 0) {
      active_mask[s] = 0;
      continue;
    }
    if (se >= src_vec->batch_size) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_ARG;
    }
    const MRLGame *src = &src_vec->games[se];
    if (game_over(src->game) || !src->last_gen_valid) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_ARG;
    }
    const int32_t midx = cand_move_idx[s];
    if (midx < 0 || midx >= move_list_get_count(src->ml)) {
      free(active_mask);
      vec_release(second_lock);
      vec_release(first_lock);
      return MRL_ERR_INVALID_MOVE_IDX;
    }
    active_mask[s] = 1;
  }
  VecForkCRNOppLeaveJob job = {
      .dst_vec = dst_vec,
      .src_vec = src_vec,
      .src_env_idx = src_env_idx,
      .cand_move_idx = cand_move_idx,
      .world_seeds = world_seeds,
      .opp_leaves = opp_leaves,
      .opp_exchanged = opp_exchanged,
      .obs = obs,
      .sort_by_equity = sort_by_equity != 0,
      .sort_moves = sort_moves != 0,
      .first_err = MRL_OK,
  };
  pool_dispatch(&dst_vec->pool, vec_fork_crn_opp_leave_item, &job,
                dst_vec->batch_size);
  int err = atomic_load(&job.first_err);
  if (err != MRL_OK) {
    free(active_mask);
    vec_release(second_lock);
    vec_release(first_lock);
    return err;
  }
  int pack_rc = vec_pack_moves_csr_locked(dst_vec, active_mask, moves,
                                          max_total_moves, out_move_offsets,
                                          out_move_env_idx);
  free(active_mask);
  vec_release(second_lock);
  vec_release(first_lock);
  return pack_rc;
}

int mrl_vec_get_scores(const MRLVecEnv *vec, int32_t *out_score0,
                       int32_t *out_score1) {
  if (!vec) {
    return MRL_ERR_INVALID_ARG;
  }
  for (int b = 0; b < vec->batch_size; b++) {
    const Game *game = vec->games[b].game;
    if (out_score0) {
      out_score0[b] =
          equity_points_int(player_get_score(game_get_player(game, 0)));
    }
    if (out_score1) {
      out_score1[b] =
          equity_points_int(player_get_score(game_get_player(game, 1)));
    }
  }
  return MRL_OK;
}

int mrl_vec_get_opp_racks(const MRLVecEnv *vec, uint8_t *out_opp_racks) {
  if (!vec || !out_opp_racks) {
    return MRL_ERR_INVALID_ARG;
  }
  for (int b = 0; b < vec->batch_size; b++) {
    const Game *game = vec->games[b].game;
    const int cur = game_get_player_on_turn_index(game);
    const int opp = 1 - cur;
    const Rack *opp_rack = player_get_rack(game_get_player(game, opp));
    uint8_t *dst = out_opp_racks + (size_t)b * (size_t)MRL_ALPHABET_SIZE;
    for (int ml = 0; ml < MRL_ALPHABET_SIZE; ml++) {
      dst[ml] = (uint8_t)rack_get_letter(opp_rack, (MachineLetter)ml);
    }
  }
  return MRL_OK;
}

int mrl_vec_load_cgp(MRLVecEnv *vec, int slot, const char *cgp,
                     int turn_number) {
  if (!vec || !cgp || slot < 0 || slot >= vec->batch_size || turn_number < 0) {
    return MRL_ERR_INVALID_ARG;
  }
  int lock_rc = vec_acquire(vec);
  if (lock_rc != MRL_OK) {
    return lock_rc;
  }
  MRLGame *g = &vec->games[slot];
  ErrorStack *es = error_stack_create();
  if (!es) {
    vec_release(vec);
    return MRL_ERR_INTERNAL;
  }
  game_load_cgp(g->game, cgp, es);
  int rc = error_stack_is_empty(es) ? MRL_OK : MRL_ERR_INVALID_ARG;
  error_stack_destroy(es);
  g->last_gen_valid = 0;
  move_list_reset(g->ml);
  clear_leave_tracking(g);
  if (rc == MRL_OK) {
    g->turn_number = turn_number;
  }
  vec_release(vec);
  return rc;
}

/* -------- Pure-rules exact bag==0 endgame solver (zero-prior) -------- */

static int extract_placed_tiles(const Board *board, const Move *m,
                                uint32_t out_keys[RACK_SIZE]) {
  int n = 0;
  const int r0 = move_get_row_start(m);
  const int c0 = move_get_col_start(m);
  const int dir = move_get_dir(m);
  const int tlen = move_get_tiles_length(m);
  for (int k = 0; k < tlen; k++) {
    const int r = r0 + (dir ? k : 0);
    const int c = c0 + (dir ? 0 : k);
    if (board_get_letter(board, r, c) == 0) {
      const MachineLetter ml = move_get_tile(m, k);
      if (ml != 0 && n < RACK_SIZE) {
        /* Pack (r, c, ml) uniquely into uint32 */
        out_keys[n++] = (uint32_t)(((r * BOARD_DIM + c) << 8) | (uint8_t)ml);
      }
    }
  }
  /* Simple insertion sort so orientation / order differences never mismatch */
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
  if (ttype != GAME_EVENT_TILE_PLACEMENT_MOVE) {
    return -1;
  }
  uint32_t want[RACK_SIZE];
  const int n_want = extract_placed_tiles(board, target, want);
  if (n_want <= 0) {
    return -1;
  }
  uint32_t got[RACK_SIZE];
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

typedef struct VecEndgameJob {
  MRLVecEnv *vec;
  const uint8_t *env_mask;
  int32_t plies;
  double soft_time_limit_sec;
  double hard_time_limit_sec;
  int32_t first_win;
  uint64_t movegen_budget;
  int32_t first_win_fallback_moves;
  int32_t skip_word_pruning;
  int32_t use_initial_window;
  int32_t initial_alpha;
  int32_t initial_beta;
  int32_t small_tt;
  int32_t *out_best_move_idx;
  int32_t *out_spread_delta;
  int32_t *out_depth;
  int32_t *out_eff_plies;
  uint8_t *out_is_exact;
  uint64_t *out_movegens_spent;
  uint64_t *out_nodes_searched;
} VecEndgameJob;

static inline void mrl_tt_reset_single_thread(TranspositionTable *tt) {
  /* Single-threaded endgame slots run with threads=1 and max_workers=0, so
   * MAGPIE's worker_has_company() is always false and ABDADA tt->nproc stays
   * all-zero from creation; skip the 262,144 atomic_store loop while preserving
   * bit-identical TT clearing. */
  const uint64_t num_elems = (uint64_t)1 << tt->size_power_of_2;
  memset(tt->table, 0, sizeof(uint64_t) * 2 * num_elems);
  atomic_store_explicit(&tt->created, 0, memory_order_relaxed);
  atomic_store_explicit(&tt->hits, 0, memory_order_relaxed);
  atomic_store_explicit(&tt->lookups, 0, memory_order_relaxed);
  atomic_store_explicit(&tt->t2_collisions, 0, memory_order_relaxed);
}

static void vec_solve_endgame_item(void *arg, int b) {
  VecEndgameJob *j = (VecEndgameJob *)arg;
  j->out_best_move_idx[b] = -1;
  j->out_spread_delta[b] = 0;
  j->out_depth[b] = -1;
  if (j->out_eff_plies) {
    j->out_eff_plies[b] = -1;
  }
  if (j->out_is_exact) {
    j->out_is_exact[b] = 0;
  }
  if (j->out_movegens_spent) {
    j->out_movegens_spent[b] = 0;
  }
  if (j->out_nodes_searched) {
    j->out_nodes_searched[b] = 0;
  }

  if (j->env_mask && !j->env_mask[b]) {
    return;
  }
  MRLGame *gw = &j->vec->games[b];
  Game *g = gw->game;
  if (!g || game_get_game_end_reason(g) != GAME_END_REASON_NONE) {
    return;
  }
  if (bag_get_letters(game_get_bag(g)) != 0) {
    return;
  }
  const MoveList *ml = gw->ml;
  if (!gw->last_gen_valid || !ml || move_list_get_count(ml) <= 0) {
    return;
  }

  /* Acquire a thread-exclusive reusable solver slot */
  MRLEndgameSlot *slot = NULL;
  const int n_slots = j->vec->num_eg_slots;
  for (int attempt = 0; !slot; attempt++) {
    int idx = (b + attempt) % n_slots;
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &j->vec->eg_slots[idx].in_use, &expected, 1, memory_order_acquire,
            memory_order_relaxed)) {
      slot = &j->vec->eg_slots[idx];
    }
  }

  TranspositionTable *active_tt =
      (j->small_tt != 0 && slot->tt_small != NULL) ? slot->tt_small : slot->tt;
  mrl_tt_reset_single_thread(active_tt);
  endgame_results_reset(slot->res);
  thread_control_set_status(slot->tc, THREAD_CONTROL_STATUS_STARTED);

  int eff_plies = j->plies;
  if (eff_plies <= 0) {
    const int n0 = rack_get_total_letters(player_get_rack(game_get_player(g, 0)));
    const int n1 = rack_get_total_letters(player_get_rack(game_get_player(g, 1)));
    /* Account for forced passes / 6-scoreless-turn rule; IDS exits early once exact */
    eff_plies = n0 + n1 + 5;
    if (eff_plies > 24) {
      eff_plies = 24;
    }
  }
  if (j->out_eff_plies) {
    j->out_eff_plies[b] = eff_plies;
  }

  EndgameArgs ea;
  endgame_args_fill(
      slot->tc, g, /*tt_fraction_of_mem=*/0.0, eff_plies,
      DEFAULT_INITIAL_SMALL_MOVE_ARENA_SIZE, /*num_threads=*/1,
      /*use_heuristics=*/true, /*num_top_moves=*/1,
      /*per_ply_callback=*/NULL, /*per_ply_callback_data=*/NULL,
      /*before_search_callback=*/NULL, /*before_search_callback_data=*/NULL,
      /*per_root_move_callback=*/NULL, /*per_root_move_callback_data=*/NULL,
      DUAL_LEXICON_MODE_IGNORANT, /*forced_pass_bypass=*/true,
      /*incremental_movegen=*/true, /*disable_best_reply_shortcuts=*/false,
      /*enable_pv_display=*/false,
      j->soft_time_limit_sec > 0.0 ? j->soft_time_limit_sec : 0.0,
      j->hard_time_limit_sec > 0.0 ? j->hard_time_limit_sec : 0.0,
      /*seed=*/0x5EED1234ULL,
      /*skip_word_pruning=*/j->skip_word_pruning != 0, active_tt,
      /*max_workers=*/0,
      /*first_win=*/j->first_win != 0,
      /*first_win_fallback_moves=*/j->first_win_fallback_moves,
      /*use_initial_window=*/j->use_initial_window != 0,
      /*initial_alpha=*/j->initial_alpha, /*initial_beta=*/j->initial_beta,
      /*external_deadline_ns=*/0, /*actual_move=*/NULL, &ea);
  /* Strictly zero-prior: pure score + going-out end-of-game rules only */
  ea.static_leaf_playouts = false;

  if (j->movegen_budget > 0 || j->out_movegens_spent != NULL) {
    MovegenBudget budget;
    movegen_budget_init(&budget, j->movegen_budget);
    MovegenBudget *prev_budget = gen_set_movegen_budget(&budget);
    endgame_solve_inline(&slot->ctx, &ea, slot->res);
    (void)gen_set_movegen_budget(prev_budget);
    if (j->out_movegens_spent) {
      j->out_movegens_spent[b] = movegen_budget_get_spent(&budget);
    }
  } else {
    endgame_solve_inline(&slot->ctx, &ea, slot->res);
  }
  if (j->out_nodes_searched && slot->ctx != NULL) {
    j->out_nodes_searched[b] = endgame_ctx_get_nodes_searched(slot->ctx);
  }
  if (j->out_is_exact && slot->ctx != NULL) {
    j->out_is_exact[b] = endgame_ctx_get_is_exact(slot->ctx) ? 1 : 0;
  }

  const int depth = endgame_results_get_depth(slot->res, ENDGAME_RESULT_BEST);
  if (depth >= 1) {
    const PVLine *pv =
        endgame_results_get_pvline(slot->res, ENDGAME_RESULT_BEST);
    if (pv && pv->num_moves > 0) {
      Move best_mv;
      memset(&best_mv, 0, sizeof(best_mv));
      small_move_to_move(&best_mv, &pv->moves[0], game_get_board(g));
      const int matched = match_move_in_list(game_get_board(g), ml, &best_mv);
      if (matched >= 0) {
        j->out_best_move_idx[b] = matched;
        j->out_spread_delta[b] =
            endgame_results_get_value(slot->res, ENDGAME_RESULT_BEST);
        j->out_depth[b] = depth;
      }
    }
  }

  atomic_store_explicit(&slot->in_use, 0, memory_order_release);
}

int mrl_vec_solve_endgame_v2(
    MRLVecEnv *vec, const uint8_t *env_mask, int32_t plies,
    double soft_time_limit_sec, double hard_time_limit_sec, int32_t first_win,
    uint64_t movegen_budget, int32_t first_win_fallback_moves,
    int32_t skip_word_pruning, int32_t use_initial_window,
    int32_t initial_alpha, int32_t initial_beta, int32_t small_tt,
    int32_t *out_best_move_idx, int32_t *out_spread_delta, int32_t *out_depth,
    int32_t *out_eff_plies, uint8_t *out_is_exact,
    uint64_t *out_movegens_spent, uint64_t *out_nodes_searched) {
  if (!vec || !out_best_move_idx || !out_spread_delta || !out_depth) {
    return MRL_ERR_INVALID_ARG;
  }
  int lock_rc = vec_acquire(vec);
  if (lock_rc != MRL_OK) {
    return lock_rc;
  }

  /* Lazily allocate one solver slot per thread in the vec's pool */
  if (!vec->eg_slots) {
    const int n_slots = vec->pool.num_workers + 1;
    MRLEndgameSlot *slots =
        (MRLEndgameSlot *)calloc((size_t)n_slots, sizeof(MRLEndgameSlot));
    if (!slots) {
      vec_release(vec);
      return MRL_ERR_INTERNAL;
    }
    for (int i = 0; i < n_slots; i++) {
      atomic_init(&slots[i].in_use, 0);
      slots[i].ctx = NULL; /* lazily initialized by endgame_solve_inline */
      slots[i].res = endgame_results_create();
      slots[i].tc = thread_control_create();
      /* 2^18 entries * 16 bytes = 4 MiB fixed per slot (independent of host RAM) */
      slots[i].tt = transposition_table_create_with_threads(0.0, 18, 1);
      /* 2^14 entries * 16 bytes = 256 KiB L2-resident TT for small-budget solves */
      slots[i].tt_small = transposition_table_create_with_threads(0.0, 14, 1);
    }
    vec->eg_slots = slots;
    vec->num_eg_slots = n_slots;
  }

  VecEndgameJob job = {
      .vec = vec,
      .env_mask = env_mask,
      .plies = plies,
      .soft_time_limit_sec = soft_time_limit_sec,
      .hard_time_limit_sec = hard_time_limit_sec,
      .first_win = first_win,
      .movegen_budget = movegen_budget,
      .first_win_fallback_moves = first_win_fallback_moves,
      .skip_word_pruning = skip_word_pruning,
      .use_initial_window = use_initial_window,
      .initial_alpha = initial_alpha,
      .initial_beta = initial_beta,
      .small_tt = small_tt,
      .out_best_move_idx = out_best_move_idx,
      .out_spread_delta = out_spread_delta,
      .out_depth = out_depth,
      .out_eff_plies = out_eff_plies,
      .out_is_exact = out_is_exact,
      .out_movegens_spent = out_movegens_spent,
      .out_nodes_searched = out_nodes_searched,
  };
  pool_dispatch(&vec->pool, vec_solve_endgame_item, &job, vec->batch_size);

  vec_release(vec);
  return MRL_OK;
}

int mrl_vec_solve_endgame_ex(MRLVecEnv *vec, const uint8_t *env_mask,
                             int32_t plies, double soft_time_limit_sec,
                             double hard_time_limit_sec, int32_t first_win,
                             uint64_t movegen_budget,
                             int32_t *out_best_move_idx,
                             int32_t *out_spread_delta, int32_t *out_depth,
                             int32_t *out_eff_plies, uint8_t *out_is_exact,
                             uint64_t *out_movegens_spent,
                             uint64_t *out_nodes_searched) {
  return mrl_vec_solve_endgame_v2(
      vec, env_mask, plies, soft_time_limit_sec, hard_time_limit_sec, first_win,
      movegen_budget, /*first_win_fallback_moves=*/0, /*skip_word_pruning=*/0,
      /*use_initial_window=*/0, /*initial_alpha=*/0, /*initial_beta=*/0,
      /*small_tt=*/0, out_best_move_idx, out_spread_delta, out_depth,
      out_eff_plies, out_is_exact, out_movegens_spent, out_nodes_searched);
}

int mrl_vec_solve_endgame(MRLVecEnv *vec, const uint8_t *env_mask,
                          int32_t plies, double soft_time_limit_sec,
                          double hard_time_limit_sec, int32_t first_win,
                          int32_t *out_best_move_idx,
                          int32_t *out_spread_delta, int32_t *out_depth) {
  return mrl_vec_solve_endgame_ex(
      vec, env_mask, plies, soft_time_limit_sec, hard_time_limit_sec, first_win,
      /*movegen_budget=*/0, out_best_move_idx, out_spread_delta, out_depth,
      NULL, NULL, NULL, NULL);
}

/* ---------------- Pure-C multi-threaded paired match runner ---------------- */

typedef struct MatchShared {
  const MRLContext *ctx;
  int32_t policy0;
  int32_t policy1;
  const uint64_t *seeds;
  int64_t num_pairs;
  bool record_all_moves;
  int32_t *p0_scores; /* [2 * num_pairs], always allocated */
  int32_t *p1_scores; /* [2 * num_pairs], always allocated */
  _Atomic int64_t next_pair;
  _Atomic int64_t total_turns;
  _Atomic int first_err;
} MatchShared;

static void *match_worker_main(void *arg) {
  MatchShared *sh = (MatchShared *)arg;
  MRLGame g;
  init_game_internal(&g, sh->ctx,
                     sh->record_all_moves ? MRL_DEFAULT_MOVE_CAPACITY : 64);

  const int32_t policies[2] = {sh->policy0, sh->policy1};
  int64_t local_turns = 0;

  for (;;) {
    int64_t pair_idx =
        atomic_fetch_add_explicit(&sh->next_pair, 1, memory_order_relaxed);
    if (pair_idx >= sh->num_pairs) {
      break;
    }
    const uint64_t seed = sh->seeds[pair_idx];
    for (int start_p = 0; start_p < 2; start_p++) {
      reset_paired_internal(&g, seed, start_p);
      while (!game_over(g.game)) {
        const int cur = game_get_player_on_turn_index(g.game);
        int rc = play_policy_internal(&g, policies[cur], sh->record_all_moves);
        if (rc != MRL_OK) {
          int expected = MRL_OK;
          atomic_compare_exchange_strong(&sh->first_err, &expected, rc);
          goto cleanup;
        }
      }
      local_turns += g.turn_number;
      const int64_t game_idx = pair_idx * 2 + start_p;
      sh->p0_scores[game_idx] =
          equity_points_int(player_get_score(game_get_player(g.game, 0)));
      sh->p1_scores[game_idx] =
          equity_points_int(player_get_score(game_get_player(g.game, 1)));
    }
  }

cleanup:
  atomic_fetch_add_explicit(&sh->total_turns, local_turns,
                            memory_order_relaxed);
  destroy_game_internal(&g);
  return NULL;
}

int mrl_run_paired_match(const MRLContext *ctx, int32_t policy0,
                         int32_t policy1, const uint64_t *seeds,
                         int64_t num_pairs, int32_t num_threads,
                         int32_t record_all_moves, MRLMatchResult *out_result,
                         int32_t *out_p0_scores, int32_t *out_p1_scores) {
  if (!ctx || !seeds || num_pairs <= 0 || !out_result) {
    return MRL_ERR_INVALID_ARG;
  }
  if ((policy0 != MRL_POLICY_GREEDY && policy0 != MRL_POLICY_HASTY) ||
      (policy1 != MRL_POLICY_GREEDY && policy1 != MRL_POLICY_HASTY)) {
    return MRL_ERR_INVALID_ARG;
  }
  if (num_threads <= 0) {
    num_threads = 1;
  }
  if (num_threads > num_pairs) {
    num_threads = (int32_t)num_pairs;
  }
  if (num_threads > 64) {
    num_threads = 64;
  }

  const size_t total_games = (size_t)num_pairs * 2u;
  int32_t *p0_buf = out_p0_scores
                        ? out_p0_scores
                        : (int32_t *)malloc(total_games * sizeof(int32_t));
  int32_t *p1_buf = out_p1_scores
                        ? out_p1_scores
                        : (int32_t *)malloc(total_games * sizeof(int32_t));
  if (!p0_buf || !p1_buf) {
    if (!out_p0_scores) {
      free(p0_buf);
    }
    if (!out_p1_scores) {
      free(p1_buf);
    }
    return MRL_ERR_INTERNAL;
  }

  MatchShared shared = {
      .ctx = ctx,
      .policy0 = policy0,
      .policy1 = policy1,
      .seeds = seeds,
      .num_pairs = num_pairs,
      .record_all_moves = record_all_moves != 0,
      .p0_scores = p0_buf,
      .p1_scores = p1_buf,
      .next_pair = 0,
      .total_turns = 0,
      .first_err = MRL_OK,
  };

  if (num_threads == 1) {
    match_worker_main(&shared);
  } else {
    if (!reserve_worker_threads(num_threads)) {
      if (!out_p0_scores) {
        free(p0_buf);
      }
      if (!out_p1_scores) {
        free(p1_buf);
      }
      return MRL_ERR_INTERNAL;
    }
    pthread_t *threads =
        (pthread_t *)calloc((size_t)num_threads, sizeof(pthread_t));
    if (!threads) {
      release_worker_threads(num_threads);
      if (!out_p0_scores) {
        free(p0_buf);
      }
      if (!out_p1_scores) {
        free(p1_buf);
      }
      return MRL_ERR_INTERNAL;
    }
    int created = 0;
    for (int i = 0; i < num_threads; i++) {
      if (pthread_create(&threads[i], NULL, match_worker_main, &shared) != 0) {
        int expected = MRL_OK;
        atomic_compare_exchange_strong(&shared.first_err, &expected,
                                       MRL_ERR_INTERNAL);
        atomic_store(&shared.next_pair, num_pairs);
        break;
      }
      created++;
    }
    for (int i = 0; i < created; i++) {
      pthread_join(threads[i], NULL);
    }
    free(threads);
    release_worker_threads(num_threads);
  }

  int err = atomic_load(&shared.first_err);
  if (err != MRL_OK) {
    if (!out_p0_scores) {
      free(p0_buf);
    }
    if (!out_p1_scores) {
      free(p1_buf);
    }
    return err;
  }

  memset(out_result, 0, sizeof(*out_result));
  out_result->num_pairs = num_pairs;
  out_result->num_games = num_pairs * 2;
  out_result->total_turns = atomic_load(&shared.total_turns);

  /* Welford online mean & variance over pairs for exact paired SE */
  double wr_mean = 0.0;
  double wr_m2 = 0.0;
  double sp_mean = 0.0;
  double sp_m2 = 0.0;
  double sum_p0 = 0.0;
  double sum_p1 = 0.0;

  for (int64_t i = 0; i < num_pairs; i++) {
    const int32_t s0_a = p0_buf[2 * i];
    const int32_t s1_a = p1_buf[2 * i];
    const int32_t s0_b = p0_buf[2 * i + 1];
    const int32_t s1_b = p1_buf[2 * i + 1];

    sum_p0 += (double)s0_a + (double)s0_b;
    sum_p1 += (double)s1_a + (double)s1_b;

    double g0 = 0.5;
    if (s0_a > s1_a) {
      g0 = 1.0;
      out_result->p0_wins++;
    } else if (s0_a < s1_a) {
      g0 = 0.0;
      out_result->p0_losses++;
    } else {
      out_result->draws++;
    }

    double g1 = 0.5;
    if (s0_b > s1_b) {
      g1 = 1.0;
      out_result->p0_wins++;
    } else if (s0_b < s1_b) {
      g1 = 0.0;
      out_result->p0_losses++;
    } else {
      out_result->draws++;
    }

    const double pair_wr = 0.5 * (g0 + g1);
    if (pair_wr == 1.0) {
      out_result->pair_sweeps++;
    } else if (pair_wr == 0.5) {
      out_result->pair_splits++;
    } else if (pair_wr == 0.0) {
      out_result->pair_losses++;
    } else {
      out_result->pair_other++;
    }

    const double pair_sp = 0.5 * ((double)(s0_a - s1_a) + (double)(s0_b - s1_b));

    const double n = (double)(i + 1);
    const double d_wr = pair_wr - wr_mean;
    wr_mean += d_wr / n;
    wr_m2 += d_wr * (pair_wr - wr_mean);

    const double d_sp = pair_sp - sp_mean;
    sp_mean += d_sp / n;
    sp_m2 += d_sp * (pair_sp - sp_mean);
  }

  out_result->p0_win_rate = wr_mean;
  out_result->mean_spread = sp_mean;
  out_result->mean_p0_score = sum_p0 / (double)out_result->num_games;
  out_result->mean_p1_score = sum_p1 / (double)out_result->num_games;
  if (num_pairs > 1) {
    const double denom = (double)(num_pairs - 1);
    out_result->p0_win_rate_se = sqrt((wr_m2 / denom) / (double)num_pairs);
    out_result->mean_spread_se = sqrt((sp_m2 / denom) / (double)num_pairs);
  }

  if (!out_p0_scores) {
    free(p0_buf);
  }
  if (!out_p1_scores) {
    free(p1_buf);
  }
  return MRL_OK;
}

/* ---------------- Deterministic After-State Pool ---------------- */

struct MRLAfterstatePool {
  const MRLContext *ctx;
  int num_threads;
  pid_t owner_pid;
  _Atomic int busy;
  Game **scratch_games;
  MRLThreadPool pool;
};

MRLAfterstatePool *mrl_afterstate_pool_create(const MRLContext *ctx,
                                              int num_threads) {
  if (!ctx) {
    return NULL;
  }
  if (num_threads <= 0) {
    num_threads = 1;
  }
  if (num_threads > 64) {
    num_threads = 64;
  }

  MRLAfterstatePool *ap =
      (MRLAfterstatePool *)calloc(1, sizeof(MRLAfterstatePool));
  if (!ap) {
    return NULL;
  }
  ap->ctx = ctx;
  ap->num_threads = num_threads;
  ap->owner_pid = getpid();
  atomic_store(&ap->busy, 0);
  ap->scratch_games = (Game **)calloc((size_t)num_threads, sizeof(Game *));
  if (!ap->scratch_games) {
    free(ap);
    return NULL;
  }
  GameArgs args = {
      .players_data = ctx->players_data,
      .board_layout = ctx->board_layout,
      .ld = ctx->ld,
      .game_variant = GAME_VARIANT_CLASSIC,
      .bingo_bonus = DEFAULT_BINGO_BONUS,
      .seed = 0,
  };
  for (int i = 0; i < num_threads; i++) {
    ap->scratch_games[i] = game_create(&args);
    if (!ap->scratch_games[i]) {
      for (int j = 0; j < i; j++) {
        game_destroy(ap->scratch_games[j]);
      }
      free(ap->scratch_games);
      free(ap);
      return NULL;
    }
    game_set_backup_mode(ap->scratch_games[i], BACKUP_MODE_OFF);
  }
  if (pool_init(&ap->pool, num_threads) != MRL_OK) {
    for (int i = 0; i < num_threads; i++) {
      game_destroy(ap->scratch_games[i]);
    }
    free(ap->scratch_games);
    free(ap);
    return NULL;
  }
  return ap;
}

void mrl_afterstate_pool_destroy(MRLAfterstatePool *ap) {
  if (!ap) {
    return;
  }
  if (getpid() != ap->owner_pid) {
    /* Never join non-existent parent pthreads or alter global worker budget after fork(). */
    return;
  }
  pool_destroy(&ap->pool);
  if (ap->scratch_games) {
    for (int i = 0; i < ap->num_threads; i++) {
      if (ap->scratch_games[i]) {
        game_destroy(ap->scratch_games[i]);
      }
    }
    free(ap->scratch_games);
  }
  free(ap);
}

typedef struct AfterstateJob {
  MRLAfterstatePool *ap;
  int num_parents;
  int num_items;
  int num_chunks;
  const uint8_t *pre_board_tiles;
  const uint8_t *pre_board_is_blank;
  const int32_t *parent_idx;
  const uint8_t *move_type;
  const uint8_t *row;
  const uint8_t *col;
  const uint8_t *dir;
  const uint8_t *tiles_length;
  const uint8_t *tiles;
  const uint8_t *tile_is_blank;
  uint8_t *out_board_tiles;
  uint8_t *out_board_is_blank;
  uint32_t *out_cross_sets;
  int16_t *out_cross_scores;
  uint8_t *out_anchors;
  uint8_t *out_newly_placed;
  _Atomic int err_code;
} AfterstateJob;

static void afterstate_chunk_task(void *ctx_ptr, int chunk_idx) {
  AfterstateJob *j = (AfterstateJob *)ctx_ptr;
  Game *game = j->ap->scratch_games[chunk_idx];
  const uint64_t cs_mask = j->ap->ctx->cross_set_mask;
  const int ld_size = j->ap->ctx->ld_size;

  const int lo =
      (int)(((int64_t)chunk_idx * (int64_t)j->num_items) / j->num_chunks);
  const int hi =
      (int)(((int64_t)(chunk_idx + 1) * (int64_t)j->num_items) / j->num_chunks);

  for (int item = lo; item < hi; item++) {
    if (atomic_load_explicit(&j->err_code, memory_order_relaxed) != MRL_OK) {
      return;
    }
    const int p_idx = j->parent_idx[item];
    if (p_idx < 0 || p_idx >= j->num_parents) {
      atomic_store_explicit(&j->err_code, MRL_ERR_INVALID_ARG,
                            memory_order_relaxed);
      return;
    }

    game_reset(game);
    Board *board = game_get_board(game);

    const uint8_t *src_bt =
        j->pre_board_tiles + (size_t)p_idx * (size_t)MRL_BOARD_SQUARES;
    const uint8_t *src_bb =
        j->pre_board_is_blank + (size_t)p_idx * (size_t)MRL_BOARD_SQUARES;

    int tiles_on_board = 0;
    for (int sq = 0; sq < MRL_BOARD_SQUARES; sq++) {
      const uint8_t t = src_bt[sq];
      if (t != 0) {
        if ((int)t >= ld_size) {
          atomic_store_explicit(&j->err_code, MRL_ERR_INVALID_ARG,
                                memory_order_relaxed);
          return;
        }
        MachineLetter ml = (MachineLetter)t;
        if (src_bb[sq]) {
          ml = get_blanked_machine_letter(ml);
        }
        board_set_letter(board, sq / MRL_BOARD_DIM, sq % MRL_BOARD_DIM, ml);
        tiles_on_board++;
      }
    }

    uint8_t *dst_np =
        j->out_newly_placed
            ? (j->out_newly_placed + (size_t)item * (size_t)MRL_BOARD_SQUARES)
            : NULL;
    if (dst_np) {
      memset(dst_np, 0, MRL_BOARD_SQUARES);
    }

    if (j->move_type[item] == (uint8_t)MRL_MOVE_TILE_PLACEMENT) {
      const int r0 = (int)j->row[item];
      const int c0 = (int)j->col[item];
      const int d = (int)j->dir[item];
      const int tlen = (int)j->tiles_length[item];
      if ((d != 0 && d != 1) || tlen < 0 || tlen > MRL_MOVE_MAX_TILES) {
        atomic_store_explicit(&j->err_code, MRL_ERR_INVALID_ARG,
                              memory_order_relaxed);
        return;
      }
      const uint8_t *mt = j->tiles + (size_t)item * (size_t)MRL_MOVE_MAX_TILES;
      const uint8_t *mb =
          j->tile_is_blank + (size_t)item * (size_t)MRL_MOVE_MAX_TILES;
      for (int k = 0; k < tlen; k++) {
        const int r = r0 + (d ? k : 0);
        const int c = c0 + (d ? 0 : k);
        if (r < 0 || r >= MRL_BOARD_DIM || c < 0 || c >= MRL_BOARD_DIM) {
          atomic_store_explicit(&j->err_code, MRL_ERR_INVALID_ARG,
                                memory_order_relaxed);
          return;
        }
        const uint8_t t = mt[k];
        const bool already_occ =
            (board_get_letter(board, r, c) != ALPHABET_EMPTY_SQUARE_MARKER);
        if (t == 0) {
          if (!already_occ) {
            atomic_store_explicit(&j->err_code, MRL_ERR_INVALID_ARG,
                                  memory_order_relaxed);
            return;
          }
          continue; /* played-through existing board tile */
        }
        if (already_occ || (int)t >= ld_size) {
          atomic_store_explicit(&j->err_code, MRL_ERR_INVALID_ARG,
                                memory_order_relaxed);
          return;
        }
        MachineLetter ml = (MachineLetter)t;
        if (mb[k]) {
          ml = get_blanked_machine_letter(ml);
        }
        board_set_letter(board, r, c, ml);
        tiles_on_board++;
        if (dst_np) {
          dst_np[r * MRL_BOARD_DIM + c] = 1u;
        }
      }
    }

    if (tiles_on_board > 0) {
      board_increment_tiles_played(board, tiles_on_board);
    }
    game_gen_all_cross_sets(game);
    board_update_all_anchors(board);

    const size_t sq_base = (size_t)item * (size_t)MRL_BOARD_SQUARES;
    const size_t dir_base = sq_base * 2u;
    uint8_t *dst_bt = j->out_board_tiles + sq_base;
    uint8_t *dst_bb = j->out_board_is_blank + sq_base;
    uint32_t *dst_cs = j->out_cross_sets + dir_base;
    int16_t *dst_csc = j->out_cross_scores + dir_base;
    uint8_t *dst_anc = j->out_anchors + dir_base;

    for (int r = 0; r < MRL_BOARD_DIM; r++) {
      for (int c = 0; c < MRL_BOARD_DIM; c++) {
        const size_t sq_idx = (size_t)(r * MRL_BOARD_DIM + c);
        const MachineLetter raw = board_get_letter(board, r, c);
        const bool occupied = (raw != ALPHABET_EMPTY_SQUARE_MARKER);
        dst_bt[sq_idx] =
            occupied ? (uint8_t)get_unblanked_machine_letter(raw) : 0u;
        dst_bb[sq_idx] = (occupied && get_is_blanked(raw)) ? 1u : 0u;
        for (int dir_i = 0; dir_i < 2; dir_i++) {
          const size_t d_idx = sq_idx * 2u + (size_t)dir_i;
          if (occupied) {
            dst_cs[d_idx] = 0u;
            dst_csc[d_idx] = 0;
          } else {
            dst_cs[d_idx] =
                (uint32_t)(board_get_cross_set(board, r, c, dir_i, 0) &
                           cs_mask);
            int32_t sc_val =
                equity_points_int(board_get_cross_score(board, r, c, dir_i, 0));
            if (sc_val > 32767) {
              sc_val = 32767;
            } else if (sc_val < -32768) {
              sc_val = -32768;
            }
            dst_csc[d_idx] = (int16_t)sc_val;
          }
          dst_anc[d_idx] = board_get_anchor(board, r, c, dir_i) ? 1u : 0u;
        }
      }
    }
  }
}

int mrl_afterstate_pool_compute(
    MRLAfterstatePool *ap, int num_parents, const uint8_t *pre_board_tiles,
    const uint8_t *pre_board_is_blank, int num_items, const int32_t *parent_idx,
    const uint8_t *move_type, const uint8_t *row, const uint8_t *col,
    const uint8_t *dir, const uint8_t *tiles_length, const uint8_t *tiles,
    const uint8_t *tile_is_blank, uint8_t *out_board_tiles,
    uint8_t *out_board_is_blank, uint32_t *out_cross_sets,
    int16_t *out_cross_scores, uint8_t *out_anchors,
    uint8_t *out_newly_placed) {
  if (!ap || num_parents <= 0 || num_items < 0 || !pre_board_tiles ||
      !pre_board_is_blank) {
    return MRL_ERR_INVALID_ARG;
  }
  if (num_items == 0) {
    return MRL_OK;
  }
  if (!parent_idx || !move_type || !row || !col || !dir || !tiles_length ||
      !tiles || !tile_is_blank || !out_board_tiles || !out_board_is_blank ||
      !out_cross_sets || !out_cross_scores || !out_anchors) {
    return MRL_ERR_INVALID_ARG;
  }
  if (getpid() != ap->owner_pid) {
    return MRL_ERR_INTERNAL;
  }
  int expected = 0;
  if (!atomic_compare_exchange_strong_explicit(&ap->busy, &expected, 1,
                                               memory_order_acquire,
                                               memory_order_relaxed)) {
    return MRL_ERR_INVALID_ARG;
  }

  int num_chunks = ap->num_threads;
  if (num_chunks > num_items) {
    num_chunks = num_items;
  }

  AfterstateJob job = {
      .ap = ap,
      .num_parents = num_parents,
      .num_items = num_items,
      .num_chunks = num_chunks,
      .pre_board_tiles = pre_board_tiles,
      .pre_board_is_blank = pre_board_is_blank,
      .parent_idx = parent_idx,
      .move_type = move_type,
      .row = row,
      .col = col,
      .dir = dir,
      .tiles_length = tiles_length,
      .tiles = tiles,
      .tile_is_blank = tile_is_blank,
      .out_board_tiles = out_board_tiles,
      .out_board_is_blank = out_board_is_blank,
      .out_cross_sets = out_cross_sets,
      .out_cross_scores = out_cross_scores,
      .out_anchors = out_anchors,
      .out_newly_placed = out_newly_placed,
  };
  atomic_init(&job.err_code, MRL_OK);

  pool_dispatch(&ap->pool, afterstate_chunk_task, &job, num_chunks);
  int rc = atomic_load_explicit(&job.err_code, memory_order_relaxed);
  atomic_store_explicit(&ap->busy, 0, memory_order_release);
  return rc;
}
