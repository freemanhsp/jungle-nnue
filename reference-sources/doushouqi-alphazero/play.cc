// *******************************************************************
// Interactive CLI for Dou Shou Qi (Jungle Chess)
// Exercises the core game engine for integrity testing.
// *******************************************************************

#include "cpp/core/game.h"
#include "cpp/interface/core_extensions.h"
#include "cpp/interface/cstdio_interface.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static char const* const PIECE_NAME[17] =
{
  "White Rat",      "Black Rat",
  "White Cat",      "Black Cat",
  "White Wolf",     "Black Wolf",
  "White Dog",      "Black Dog",
  "White Panther",  "Black Panther",
  "White Tiger",    "Black Tiger",
  "White Lion",     "Black Lion",
  "White Elephant", "Black Elephant",
  "(none)"
};

static void print_moves(Game const &game)
{
  Move moves[MAX_MOVES];
  int const count = game.generate_moves(moves);
  printf("  Legal moves (%d):", count);
  for (int i = 0; i < count; ++i)
  {
    printf(" %d:", i);
    write_move(moves[i], stdout);
  }
  putchar('\n');
}

static void print_status(Game const &game)
{
  Position const &pos = game.position();
  printf("\n");
  draw_board(pos, stdout);
  printf("\n  Turn %d  |  %s to move\n",
         game.turn(),
         game.is_white_turn() ? "WHITE (uppercase)" : "BLACK (lowercase)");

  printf("  Captured:");
  bool any = false;
  for (uint32_t p = 0; p < 16; ++p)
  {
    if (pos.is_captured(p))
    {
      printf(" %c", PIECE_SYMBOL[p]);
      any = true;
    }
  }
  if (!any) printf(" (none)");
  putchar('\n');

  print_moves(game);
}

static void check_game_end(Game const &game)
{
  if (game.is_won())
    printf("  *** GAME OVER! %s wins! ***\n",
           game.is_white_turn() ? "BLACK" : "WHITE");
  else if (game.is_draw())
    printf("  *** DRAW! %s ***\n", game.draw_reason());
}

static void print_help()
{
  puts("");
  puts("  Commands:");
  puts("    <move>   - e.g. Rd6, Exb7 (piece + optional 'x' + file + rank)");
  puts("    moves    - list all legal moves");
  puts("    undo     - undo last move");
  puts("    random   - play a random move");
  puts("    perft N  - count leaf nodes at depth N");
  puts("    play     - auto-play random game to completion");
  puts("    reset    - restart to initial position");
  puts("    board    - redraw the board");
  puts("    help     - show this help");
  puts("    quit     - exit");
  puts("");
}

// Simple perft for engine integrity testing (uses raw Position, no draw tracking)
static uint64_t perft(Position &position, int depth)
{
  if (depth == 0) return 1;
  if (position.is_won()) return 1;

  Move moves[MAX_MOVES];
  int const count = position.generate_moves(moves);
  if (count == 0) return 1;

  uint64_t nodes = 0;
  for (int i = 0; i < count; ++i)
  {
    position.do_move(moves[i]);
    nodes += perft(position, depth - 1);
    position.undo_move(moves[i]);
  }
  return nodes;
}

// Simple xorshift for random move selection
static uint64_t rng_state = 0xdeadbeefcafe1234ull;
static uint64_t simple_rand()
{
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return rng_state;
}

// *******************************************************************
// JSON protocol mode (--json flag)
// Line-based JSON over stdin/stdout for subprocess communication.
// *******************************************************************

// Find the value position after "key": in a JSON string.
// Returns pointer to first non-whitespace char after the colon, or nullptr.
// Handles the case where a key name also appears as a value elsewhere.
static char const *find_json_value(char const *json, char const *key)
{
  char pattern[64];
  snprintf(pattern, sizeof(pattern), "\"%s\"", key);
  size_t plen = strlen(pattern);
  char const *p = json;

  while ((p = strstr(p, pattern)) != nullptr)
  {
    // Check that what follows "key" is whitespace then colon (i.e., it's a key, not a value)
    char const *after = p + plen;
    while (*after == ' ' || *after == '\t') ++after;
    if (*after == ':')
    {
      ++after;
      while (*after == ' ' || *after == '\t') ++after;
      return after;
    }
    // Not a key usage, skip past this match
    p += plen;
  }
  return nullptr;
}

static bool parse_json_string(char const *json, char const *key,
                              char *out, int max_len)
{
  char const *p = find_json_value(json, key);
  if (!p || *p != '"') return false;
  ++p; // skip opening quote
  int i = 0;
  while (*p && *p != '"' && i < max_len - 1)
    out[i++] = *p++;
  out[i] = '\0';
  return i > 0;
}

static int parse_json_int(char const *json, char const *key, int default_val)
{
  char const *p = find_json_value(json, key);
  if (!p) return default_val;
  return atoi(p);
}

static void emit_error(char const *msg, FILE *out)
{
  fprintf(out, "{\"type\":\"error\",\"message\":\"%s\"}\n", msg);
  fflush(out);
}

static void emit_state(Game const &game, FILE *out)
{
  Position const &pos = game.position();

  // Determine winner
  int winner = -1; // -1 = no winner
  if (game.is_won())
    winner = game.is_white_turn() ? 1 : 0; // side that just moved wins

  // Generate legal moves
  Move moves[MAX_MOVES];
  int const count = game.generate_moves(moves);
  bool terminal = game.is_won() || game.is_draw() || count == 0;

  fprintf(out, "{\"type\":\"state\",\"board\":[");
  for (int i = 0; i < 63; ++i)
  {
    fprintf(out, "%u", pos.board(static_cast<uint32_t>(i)));
    if (i < 62) fputc(',', out);
  }

  fprintf(out, "],\"turn\":%d", pos.is_white_turn() ? 0 : 1);
  fprintf(out, ",\"move_count\":%d", game.turn());
  fprintf(out, ",\"is_won\":%s", game.is_won() ? "true" : "false");
  if (winner >= 0)
    fprintf(out, ",\"winner\":%d", winner);
  else
    fprintf(out, ",\"winner\":null");
  fprintf(out, ",\"is_draw\":%s", game.is_draw() ? "true" : "false");
  if (game.is_draw())
    fprintf(out, ",\"draw_reason\":\"%s\"", game.draw_reason());
  else
    fprintf(out, ",\"draw_reason\":null");
  fprintf(out, ",\"is_terminal\":%s", terminal ? "true" : "false");

  fprintf(out, ",\"legal_moves\":[");
  for (int i = 0; i < count; ++i)
  {
    Move const &m = moves[i];
    fprintf(out, "{\"piece\":%u,\"from\":%u,\"to\":%u,\"enemy\":%u,\"notation\":\"",
            m.piece, m.from, m.to, m.enemy);
    fputc(PIECE_SYMBOL[m.piece], out);
    if (m.is_capture()) fputc('x', out);
    fwrite(LOCATION_LABEL[m.to], 1, 2, out);
    fprintf(out, "\"}");
    if (i < count - 1) fputc(',', out);
  }

  fprintf(out, "],\"captured\":[");
  bool first = true;
  for (uint32_t p = 0; p < 16; ++p)
  {
    if (pos.is_captured(p))
    {
      if (!first) fputc(',', out);
      fprintf(out, "%u", p);
      first = false;
    }
  }

  fprintf(out, "],\"half_moves_since_capture\":%d}\n",
          game.half_moves_since_capture());
  fflush(out);
}

static void emit_perft(FILE *out, int max_depth)
{
  if (max_depth < 1) max_depth = 1;
  if (max_depth > 10) max_depth = 10;

  Position pos;
  pos.initial();

  fprintf(out, "{\"type\":\"perft\",\"results\":[");
  for (int d = 1; d <= max_depth; ++d)
  {
    uint64_t nodes = perft(pos, d);
    fprintf(out, "{\"depth\":%d,\"nodes\":%" PRIu64 "}", d, nodes);
    if (d < max_depth) fputc(',', out);
  }
  fprintf(out, "]}\n");
  fflush(out);
}

static void json_loop(Game &game)
{
  char buf[4096];
  while (fgets(buf, sizeof(buf), stdin) != nullptr)
  {
    // Strip newline
    size_t len = strlen(buf);
    if (len > 0 && buf[len - 1] == '\n') buf[--len] = '\0';
    if (len == 0) continue;

    char cmd[32] = {};
    if (!parse_json_string(buf, "cmd", cmd, sizeof(cmd)))
    {
      emit_error("Missing cmd field", stdout);
      continue;
    }

    if (strcmp(cmd, "init") == 0 || strcmp(cmd, "reset") == 0)
    {
      game.initial();
      emit_state(game, stdout);
    }
    else if (strcmp(cmd, "state") == 0)
    {
      emit_state(game, stdout);
    }
    else if (strcmp(cmd, "move") == 0)
    {
      if (game.is_terminal())
      {
        emit_error("Game is already over", stdout);
        continue;
      }

      char move_str[16] = {};
      if (!parse_json_string(buf, "move", move_str, sizeof(move_str)))
      {
        emit_error("Missing move field", stdout);
        continue;
      }

      // Parse move notation: <piece>[x]<file><rank>
      char const *p = move_str;
      uint32_t piece = get_piece(static_cast<char>(*p));
      if (piece == NONE)
      {
        emit_error("Invalid piece symbol", stdout);
        continue;
      }
      ++p;
      if (*p == 'x' || *p == 'X') ++p;
      if (strlen(p) < 2)
      {
        emit_error("Invalid move format", stdout);
        continue;
      }
      uint32_t to = get_location(static_cast<char>(p[0]),
                                 static_cast<char>(p[1]));
      if (to > 62)
      {
        emit_error("Invalid destination square", stdout);
        continue;
      }

      Move move(piece, 0, to, NONE);
      if (!validate_move(game.position(), move))
      {
        emit_error("Illegal move", stdout);
        continue;
      }

      game.do_move(move);
      emit_state(game, stdout);
    }
    else if (strcmp(cmd, "undo") == 0)
    {
      if (game.history_size() == 0)
      {
        emit_error("Nothing to undo", stdout);
        continue;
      }
      game.undo_move();
      emit_state(game, stdout);
    }
    else if (strcmp(cmd, "perft") == 0)
    {
      int depth = parse_json_int(buf, "depth", 1);
      emit_perft(stdout, depth);
    }
    else if (strcmp(cmd, "quit") == 0)
    {
      break;
    }
    else
    {
      emit_error("Unknown command", stdout);
    }
  }
}

int main(int argc, char *argv[])
{
  Game game;
  game.initial();

  // Check for --json flag: enter protocol mode
  for (int i = 1; i < argc; ++i)
  {
    if (strcmp(argv[i], "--json") == 0)
    {
      json_loop(game);
      return 0;
    }
  }

  puts("============================================");
  puts("  Dou Shou Qi (Jungle Chess) - Interactive");
  puts("============================================");
  puts("  Type 'help' for commands.");
  print_status(game);

  char buf[256];
  while (true)
  {
    printf("\n%s> ", game.is_white_turn() ? "white" : "black");
    fflush(stdout);

    if (fgets(buf, sizeof(buf), stdin) == nullptr)
      break;

    size_t len = strlen(buf);
    if (len > 0 && buf[len - 1] == '\n') buf[--len] = '\0';
    if (len == 0) continue;

    if (strcmp(buf, "quit") == 0 || strcmp(buf, "q") == 0)
      break;

    if (strcmp(buf, "help") == 0 || strcmp(buf, "h") == 0)
    {
      print_help();
      continue;
    }

    if (strcmp(buf, "board") == 0 || strcmp(buf, "b") == 0)
    {
      print_status(game);
      continue;
    }

    if (strcmp(buf, "moves") == 0 || strcmp(buf, "m") == 0)
    {
      print_moves(game);
      continue;
    }

    if (strcmp(buf, "reset") == 0)
    {
      game.initial();
      puts("  Board reset.");
      print_status(game);
      continue;
    }

    if (strcmp(buf, "undo") == 0 || strcmp(buf, "u") == 0)
    {
      if (game.history_size() == 0)
      {
        puts("  Nothing to undo.");
        continue;
      }
      Move last = game.last_move();
      game.undo_move();
      printf("  Undone: ");
      write_move(last, stdout);
      putchar('\n');
      print_status(game);
      continue;
    }

    if (strcmp(buf, "random") == 0 || strcmp(buf, "r") == 0)
    {
      if (game.is_terminal())
      {
        puts("  Game is already over.");
        continue;
      }
      Move moves[MAX_MOVES];
      int const count = game.generate_moves(moves);
      int idx = static_cast<int>(simple_rand() % static_cast<uint64_t>(count));
      Move &move = moves[idx];
      printf("  Random move: ");
      write_move(move, stdout);
      putchar('\n');
      game.do_move(move);
      print_status(game);
      check_game_end(game);
      continue;
    }

    if (strcmp(buf, "play") == 0)
    {
      puts("  Auto-playing random game...");
      int move_count = 0;
      while (!game.is_terminal())
      {
        Move moves[MAX_MOVES];
        int const count = game.generate_moves(moves);
        if (count == 0) { puts("  Stalemate!"); break; }
        int idx = static_cast<int>(simple_rand() % static_cast<uint64_t>(count));
        Move &move = moves[idx];
        printf("  %3d. ", game.turn());
        write_move(move, stdout);
        if (move.is_capture())
          printf("  (captures %s)", PIECE_NAME[move.enemy]);
        putchar('\n');
        game.do_move(move);
        ++move_count;
      }
      print_status(game);
      if (game.is_won())
        printf("  *** GAME OVER after %d moves! %s wins! ***\n",
               move_count,
               game.is_white_turn() ? "BLACK" : "WHITE");
      else if (game.is_draw())
        printf("  *** DRAW after %d moves! %s ***\n",
               move_count, game.draw_reason());
      continue;
    }

    if (strncmp(buf, "perft", 5) == 0)
    {
      int depth = 1;
      if (len > 5) depth = atoi(buf + 6);
      if (depth < 1) depth = 1;
      if (depth > 10) depth = 10;
      printf("  perft(%d)...\n", depth);
      fflush(stdout);
      // Use raw Position for perft (no draw overhead)
      Position pos;
      pos.initial();
      for (int d = 1; d <= depth; ++d)
      {
        uint64_t nodes = perft(pos, d);
        printf("  depth %d: %" PRIu64 " nodes\n", d, nodes);
        fflush(stdout);
      }
      continue;
    }

    // Try to parse as a move: <piece>[x]<file><rank>
    {
      char const *p = buf;
      uint32_t piece = get_piece(static_cast<char>(*p));
      if (piece == NONE)
      {
        printf("  Unknown command or piece '%s'. Type 'help'.\n", buf);
        continue;
      }
      ++p;
      if (*p == 'x' || *p == 'X') ++p;
      if (strlen(p) < 2)
      {
        printf("  Invalid move format. Example: Rd6 or Exb7\n");
        continue;
      }
      uint32_t to = get_location(static_cast<char>(p[0]),
                                 static_cast<char>(p[1]));
      if (to > 62)
      {
        printf("  Invalid destination square '%c%c'.\n", p[0], p[1]);
        continue;
      }

      Move move(piece, 0, to, NONE);
      if (!validate_move(game.position(), move))
      {
        printf("  Illegal move: ");
        fputc(PIECE_SYMBOL[piece], stdout);
        printf("%c%c\n", p[0], p[1]);
        print_moves(game);
        continue;
      }

      printf("  ");
      write_move(move, stdout);
      if (move.is_capture())
        printf("  (captures %s)", PIECE_NAME[move.enemy]);
      putchar('\n');

      game.do_move(move);
      print_status(game);
      check_game_end(game);
    }
  }

  puts("\nGoodbye!");
  return 0;
}
