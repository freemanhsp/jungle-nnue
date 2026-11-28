// Narrow test adapter: execute the unchanged KataGomo GameLogic::isLegal.
// Hashing, history and all other engine operations are outside this oracle.
#include "game/gamelogic.h"
#include <algorithm>
#include <iostream>

Board::Board() {
  x_size = 7; y_size = 9;
  std::fill(colors, colors + MAX_ARR_SIZE, C_WALL);
  for (int y = 0; y < 9; y++)
    for (int x = 0; x < 7; x++) colors[Location::getLocConst(x, y)] = C_EMPTY;
}
bool Board::isOnBoard(Loc loc) const {
  return loc >= 0 && loc < MAX_ARR_SIZE && colors[loc] != C_WALL;
}
int Location::getX(Loc loc, int width) { return loc % (width + 1) - 1; }
int Location::getY(Loc loc, int width) { return loc / (width + 1) - 1; }
Rules::Rules() : scoringRule(0), drawJudgeRule(0), loopRule(1), maxmoves(0), maxmovesNoCapture(0) {}
Rules::~Rules() = default;

int main() {
  int count;
  if (!(std::cin >> count)) return 1;
  Rules rules;
  for (int index = 0; index < count; index++) {
    Board board;
    int pieces[63];
    for (int square = 0; square < 63; square++) {
      if (!(std::cin >> pieces[square])) return 1;
      int piece = pieces[square];
      board.colors[Location::getLocConst(square % 7, square / 7)] =
        piece == 0 ? C_EMPTY : getPiece(piece > 0 ? P_BLACK : P_WHITE, std::abs(piece));
    }
    bool first = true;
    for (int source = 0; source < 63; source++)
      for (int target = 0; target < 63; target++) {
        if (pieces[source] * pieces[target] >= 0) continue;
        board.nextPla = pieces[source] > 0 ? P_BLACK : P_WHITE;
        board.stage = 1;
        board.midLocs[0] = Location::getLocConst(source % 7, source / 7);
        if (GameLogic::isLegal(board, rules, board.nextPla, Location::getLocConst(target % 7, target / 7))) {
          if (!first) std::cout << ' ';
          std::cout << source << ',' << target;
          first = false;
        }
      }
    std::cout << '\n';
  }
}
