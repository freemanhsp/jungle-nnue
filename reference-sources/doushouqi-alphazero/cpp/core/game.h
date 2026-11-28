// *******************************************************************
// Dou Shou Qi — Game wrapper with draw detection
// *******************************************************************

#if !defined(__game_h__)
#define __game_h__

#include "position.h"
#include "zobrist.h"

#include <vector>
#include <unordered_map>

static int const NO_PROGRESS_LIMIT = 100; // half-moves without capture

class Game
{
public:
  explicit Game(void) : _half_moves_since_capture(0) { }

  void initial(void)
  {
    _position.initial();
    _half_moves_since_capture = 0;
    _history.clear();
    _key_history.clear();
    _capture_clock_history.clear();
    _key_counts.clear();
    // record initial position key
    uint64_t ck = composite_key();
    _key_history.push_back(ck);
    _key_counts[ck] = 1;
  }

  Position& position(void) { return _position; }
  Position const& position(void) const { return _position; }

  int generate_moves(Move moves[MAX_MOVES]) const
  {
    return _position.generate_moves(moves);
  }

  bool is_won(void) const { return _position.is_won(); }
  bool is_white_turn(void) const { return _position.is_white_turn(); }
  int turn(void) const { return _position.turn(); }
  uint64_t key(void) const { return _position.key(); }

  void do_move(Move const& move)
  {
    _history.push_back(move);
    _capture_clock_history.push_back(_half_moves_since_capture);

    _position.do_move(move);

    if (move.is_capture())
      _half_moves_since_capture = 0;
    else
      ++_half_moves_since_capture;

    uint64_t ck = composite_key();
    _key_history.push_back(ck);
    _key_counts[ck]++;
  }

  void undo_move(void)
  {
    uint64_t ck = _key_history.back();
    _key_counts[ck]--;
    if (_key_counts[ck] == 0)
      _key_counts.erase(ck);
    _key_history.pop_back();

    _half_moves_since_capture = _capture_clock_history.back();
    _capture_clock_history.pop_back();

    Move move = _history.back();
    _history.pop_back();
    _position.undo_move(move);
  }

  bool is_no_progress_draw(void) const
  {
    return _half_moves_since_capture >= NO_PROGRESS_LIMIT;
  }

  bool is_threefold_repetition(void) const
  {
    uint64_t ck = composite_key();
    auto it = _key_counts.find(ck);
    return it != _key_counts.end() && it->second >= 3;
  }

  bool is_draw(void) const
  {
    return is_no_progress_draw() || is_threefold_repetition();
  }

  bool is_terminal(void) const
  {
    if (is_won() || is_draw()) return true;
    Move moves[MAX_MOVES];
    return generate_moves(moves) == 0;
  }

  int history_size(void) const
  {
    return static_cast<int>(_history.size());
  }

  Move const& last_move(void) const
  {
    return _history.back();
  }

  char const* draw_reason(void) const
  {
    if (is_threefold_repetition()) return "Threefold repetition";
    if (is_no_progress_draw()) return "No progress (100 half-moves without capture)";
    return "";
  }

  int half_moves_since_capture(void) const
  {
    return _half_moves_since_capture;
  }

private:
  uint64_t composite_key(void) const
  {
    // Fold side-to-move into the Zobrist key since Position::key()
    // doesn't inherently include it. Use the turn-toggle constant.
    return _position.key() ^
           (_position.is_white_turn() ? 0ull : ZOBRIST[NONE][CAPTURED]);
  }

  Position _position;
  std::vector<Move> _history;
  std::vector<uint64_t> _key_history;
  std::vector<int> _capture_clock_history;
  int _half_moves_since_capture;
  std::unordered_map<uint64_t, int> _key_counts;

}; // Game

#endif
