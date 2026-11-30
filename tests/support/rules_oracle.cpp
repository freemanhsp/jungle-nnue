// Minimal board/history adapter. The scoring0 functions under test stay unchanged.
// NONE has no history features; this is not a full KataGomo engine.
#include "game/gamelogic.h"
#include "neuralnet/nninputs.h"
#include <algorithm>
#include <cassert>
#include <iomanip>
#include <iostream>

Board::Board() {
  x_size = 7; y_size = 9; stage = 0; movenum = 0; movenumslc = 0;
  std::fill(colors, colors + MAX_ARR_SIZE, C_WALL);
  for (int y = 0; y < 9; y++)
    for (int x = 0; x < 7; x++) colors[Location::getLocConst(x,y)] = C_EMPTY;
}
bool Board::isOnBoard(Loc loc) const {
  return loc >= 0 && loc < MAX_ARR_SIZE && colors[loc] != C_WALL;
}
bool Board::isLegal(Loc loc, Player pla, const Rules& rules) const {
  return GameLogic::isLegal(*this, rules, pla, loc);
}
int Location::getX(Loc loc, int width) { return loc % (width+1)-1; }
int Location::getY(Loc loc, int width) { return loc / (width+1)-1; }
Loc Location::getLoc(int x, int y, int width) { return (x+1)+(y+1)*(width+1); }
Rules::Rules():scoringRule(0),drawJudgeRule(0),loopRule(1),maxmoves(0),maxmovesNoCapture(0) {}
Rules::~Rules() = default;
BoardHistory::BoardHistory() = default;
BoardHistory::~BoardHistory() = default;
std::vector<Loc> BoardHistory::get73RuleHistory(const Board&, Player, int n) const {
  assert(rules.loopRule == Rules::LOOPRULE_NONE && n == 0);
  return {};
}
Color BoardHistory::checkRepeatEndWinner(const Board&) const { std::abort(); }

int main() {
  int count;
  if (!(std::cin >> count)) return 1;
  for (int index=0; index<count; index++) {
    Board board;
    BoardHistory history;
    int side;
    if (!(std::cin >> side >> board.movenum >> board.movenumslc
          >> history.rules.maxmoves >> history.rules.maxmovesNoCapture)) return 1;
    board.nextPla = side == 1 ? P_BLACK : P_WHITE;
    for (int s=0; s<63; s++) {
      int piece;
      if (!(std::cin >> piece)) return 1;
      board.colors[Location::getLocConst(s%7,s/7)] = piece == 0 ? C_EMPTY :
        getPiece(piece > 0 ? P_BLACK : P_WHITE, std::abs(piece));
    }
    std::cout << "{\"moves\":[";
    int moves = 0;
    for (int s=0; s<63; s++) {
      Loc source = Location::getLocConst(s%7,s/7);
      if (getPiecePla(board.colors[source]) != board.nextPla) continue;
      board.stage=1; board.midLocs[0]=source;
      for (int t=0; t<63; t++) {
        if (GameLogic::isLegal(board, history.rules, board.nextPla, Location::getLocConst(t%7,t/7))) {
          if (moves++) std::cout << ',';
          std::cout << '[' << s << ',' << t << ']';
        }
      }
    }
    board.stage=0;
    Color winner=GameLogic::checkWinnerAfterPlayed(board,history,getOpp(board.nextPla),Board::NULL_LOC);
    // Forced pass is the source's only option with no geometric move.
    if (winner == C_WALL && moves == 0) winner=getOpp(board.nextPla);
    int outcome = winner == C_WALL ? 2 : winner == C_EMPTY ? 0 : winner == C_BLACK ? 1 : -1;
    MiscNNInputParams params;
    params.resultsBeforeNN.inited=true;
    params.resultsBeforeNN.winner=C_WALL;
    params.resultsBeforeNN.myOnlyLoc=Board::NULL_LOC;
    float spatial[48*81], globals[64];
    NNInputs::fillRowV201(board,history,board.nextPla,params,9,9,false,spatial,globals);
    std::cout << "],\"winner\":" << outcome << ",\"globals\":[" << std::setprecision(17);
    bool first=true;
    for (int i : {8,9,10,11,12,13,14,15,16,17,18,19,20,21,23,24,25}) {
      if (!first) std::cout << ',';
      first=false; std::cout << globals[i];
    }
    std::cout << "]}" << std::endl;
  }
}
