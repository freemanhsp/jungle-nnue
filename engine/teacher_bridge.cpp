// Project bridge to the immutable MIT KataGomo source; no replacement rules/NN.
#include "game/boardhistory.h"
#include "game/gamelogic.h"
#include "neuralnet/nneval.h"
#ifdef USE_OPENCL_BACKEND
#include "neuralnet/opencltuner.h"
#endif
#include "search/search.h"
#include <chrono>
#include <iostream>

using nlohmann::json;
using Clock = std::chrono::steady_clock;

static Loc loc(int square) {
  if (square < 0 || square >= 63) throw StringError("square outside 0..62");
  return Location::getLocConst(square % 7, square / 7);
}
static int square(Loc value) {
  if (value == Board::PASS_LOC) return -1;
  return Location::getY(value, 7) * 7 + Location::getX(value, 7);
}
static Player player(int side) {
  if (side != 1 && side != -1) throw StringError("invalid side");
  return side == 1 ? P_BLACK : P_WHITE;
}
static Board restore(const json& state) {
  Board b; // Constructor contains standard pieces: overwrite every square.
  if (state.at("board").size() != 63) throw StringError("invalid board length");
  for (int s = 0; s < 63; s++) {
    int p = state.at("board").at(s).get<int>();
    if (p < -8 || p > 8) throw StringError("invalid piece");
    if (!b.setStone(loc(s), p == 0 ? C_EMPTY : getPiece(player(p > 0 ? 1 : -1), std::abs(p))))
      throw StringError("could not set piece");
  }
  b.pos_hash ^= Board::ZOBRIST_NEXTPLA_HASH[b.nextPla];
  b.nextPla = player(state.at("side").get<int>());
  b.pos_hash ^= Board::ZOBRIST_NEXTPLA_HASH[b.nextPla];
  b.movenum = state.at("ply").get<int>();
  b.movenumslc = state.at("no_capture").get<int>();
  if (b.movenum < 0 || b.movenum > 400 || b.movenumslc < 0 || b.movenumslc > b.movenum)
    throw StringError("unsupported counters");
  b.pos_hash ^= Board::ZOBRIST_MOVENUM_HASH[b.movenum];
  b.pos_hash ^= Board::ZOBRIST_MOVENUMSLC_HASH[b.movenumslc];
  b.checkConsistency();
  return b;
}
static Rules rules(const json& state) {
  const auto& r = state.at("rules");
  if (r.at("schema") != "jungle-scoring0-draw-none-v1") throw StringError("unsupported rules");
  Rules result(0, Rules::DRAWJUDGE_DRAW, Rules::LOOPRULE_NONE);
  result.maxmoves = r.at("max_plies").get<int>();
  result.maxmovesNoCapture = r.at("max_no_capture").get<int>();
  if (result.maxmoves != 400 || result.maxmovesNoCapture != 200)
    throw StringError("this bridge freezes 400/200 limits");
  return result;
}
static json state(const Board& b) {
  json pieces = json::array();
  for (int s = 0; s < 63; s++) {
    Color c = b.colors[loc(s)];
    pieces.push_back(c == C_EMPTY ? 0 : (getPiecePla(c) == P_BLACK ? 1 : -1) * getPieceType(c));
  }
  return {{"board", pieces}, {"side", b.nextPla == P_BLACK ? 1 : -1},
          {"ply", b.movenum}, {"no_capture", b.movenumslc}, {"stage", b.stage},
          {"selected_source", b.stage == 1 ? square(b.midLocs[0]) : -1}};
}
static void halfmove(Board& b, BoardHistory& h, Loc l) {
  if (h.isGameFinished || !h.isLegal(b, l, b.nextPla)) throw StringError("illegal half-move");
  h.makeBoardMoveAssumeLegal(b, l, b.nextPla);
  b.checkConsistency();
}
static json completeMove(Board& b, BoardHistory& h, const json& move) {
  if (move.size() != 2 || b.stage != 0) throw StringError("expected complete move");
  halfmove(b, h, loc(move.at(0).get<int>()));
  json selected = state(b);
  halfmove(b, h, loc(move.at(1).get<int>()));
  return {{"selected", selected}, {"completed", state(b)}};
}
static json geometricMoves(const Board& b, const BoardHistory& h) {
  json result = json::array();
  for (int s = 0; s < 63; s++) {
    if (!h.isLegal(b, loc(s), b.nextPla)) continue;
    Board chosen = b; BoardHistory hist = h;
    halfmove(chosen, hist, loc(s));
    for (int t = 0; t < 63; t++)
      if (hist.isLegal(chosen, loc(t), chosen.nextPla)) result.push_back({s, t});
  }
  return result;
}
static json probabilities(const NNOutput& out, Player side) {
  json white = {out.whiteWinProb, out.whiteLossProb, out.whiteNoResultProb};
  json relative = side == P_WHITE ? white : json({out.whiteLossProb, out.whiteWinProb, out.whiteNoResultProb});
  return {{"white_wld", white}, {"side_wld", relative}};
}
static json values(const ReportedSearchValues& v) {
  return {{"white_wld", {v.winValue, v.lossValue, v.noResultValue}},
          {"white_utility", v.utility}, {"visits", v.visits}};
}
static json stageSearch(Board& b, BoardHistory& h, NNEvaluator& nn, Logger& logger,
                        int visits, const std::string& seed) {
  SearchParams params; // Original deterministic defaults; bounded, one thread.
  params.maxVisits = visits; params.maxPlayouts = visits; params.maxTime = 30;
  params.nodeTableShardsPowerOfTwo = 8;
  Search search(params, &nn, &logger, seed);
  search.setPosition(b.nextPla, b, h);
  const auto start = Clock::now();
  Loc chosen = search.runWholeSearchAndGetMove(b.nextPla);
  json analysis = json::array();
  std::vector<AnalysisData> rows;
  search.getAnalysisData(rows, 1, false, 8, false);
  for (const auto& row : rows) {
    json pv = json::array();
    for (Loc l : row.pv) pv.push_back(square(l));
    analysis.push_back({{"square", square(row.move)}, {"pv_halfmoves", pv},
                        {"visits", row.numVisits}, {"white_winloss", row.winLossValue},
                        {"draw", row.noResultValue}});
  }
  return {{"stage", b.stage}, {"chosen_square", square(chosen)}, {"analysis", analysis},
          {"values", values(search.getRootValuesRequireSuccess())},
          {"seconds", std::chrono::duration<double>(Clock::now() - start).count()}};
}
static json inspect(const json& request, NNEvaluator* nn, Logger& logger) {
  const json& initial = request.at("initial");
  Board b = restore(initial); BoardHistory h(b, b.nextPla, rules(initial));
  json replay = json::array();
  for (const auto& m : request.at("moves")) replay.push_back(completeMove(b, h, m));
  Color winner = GameLogic::checkWinnerAfterPlayed(b, h, getOpp(b.nextPla), Board::NULL_LOC);
  json moves = winner == C_WALL ? geometricMoves(b, h) : json::array();
  if (winner == C_WALL && moves.empty()) winner = getOpp(b.nextPla);
  json outcome = winner == C_WALL ? json(nullptr) : json(winner == C_EMPTY ? 0 : winner == P_BLACK ? 1 : -1);
  MiscNNInputParams input; input.resultsBeforeNN.init(b, h, b.nextPla); input.symmetry = 0;
  float spatial[48*81], global[64];
  NNInputs::fillRowV201(b, h, b.nextPla, input, 9, 9, false, spatial, global);
  json common = json::array();
  for (int i : {8,9,10,11,12,13,14,15,16,17,18,19,20,21,23,24,25}) common.push_back(global[i]);
  json result = {{"id", request.at("id")}, {"state", state(b)}, {"replay", replay},
                 {"moves", moves}, {"winner", outcome}, {"common_globals", common},
                 {"global64", std::vector<float>(global,global+64)},
                 {"spatial48x9x9", std::vector<float>(spatial,spatial+48*81)},
                 {"history_halfmoves", h.moveHistory.size()},
                 {"precheck_winner", static_cast<int>(input.resultsBeforeNN.winner)}};
  if (nn != nullptr && outcome.is_null()) {
    nn->clearCache();
    uint64_t before = nn->numRowsProcessed();
    NNResultBuf buf; auto start = Clock::now();
    nn->evaluate(b, h, b.nextPla, input, buf, true);
    result["neural_system"] = probabilities(*buf.result, b.nextPla);
    result["neural_seconds"] = std::chrono::duration<double>(Clock::now()-start).count();
    int visits = request.at("visits").get<int>();
    if (visits < 1 || visits > 64) throw StringError("visits outside 1..64");
    json stages = json::array();
    json first = stageSearch(b,h,*nn,logger,visits,"teacher-1729-source");
    int source = first.at("chosen_square").get<int>();
    halfmove(b,h,loc(source)); stages.push_back(first);
    json second = stageSearch(b,h,*nn,logger,visits,"teacher-1729-target");
    int target = second.at("chosen_square").get<int>();
    halfmove(b,h,loc(target)); stages.push_back(second);
    result["search_stages"] = stages; result["chosen_move"] = {source,target};
    result["chosen_state"] = state(b); result["nn_rows"] = nn->numRowsProcessed()-before;
  }
  return result;
}
int main(int argc, char** argv) {
  try {
    Board::initHash();
#ifdef USE_OPENCL_BACKEND
    if (argc == 3 && std::string(argv[1]) == "--write-tuner") {
      OpenCLTuneParams::save(argv[2], OpenCLTuneParams()); return 0;
    }
#endif
    Logger logger(nullptr, false, true, false);
    std::unique_ptr<NNEvaluator> nn;
    if (argc == 5 && std::string(argv[1]) == "--gpu") {
      NeuralNet::globalInitialize();
      nn.reset(new NNEvaluator("dandelion31-v201", argv[2], "", &logger, 4, 4, 9, 9, false, false,
                              12, 8, false, argv[3], argv[4], false, enabled_t::False, enabled_t::False,
                              1, {0}, "teacher-1729", false, 0));
      nn->spawnServerThreads();
      bool supported; nn->getSupportedRules(Rules(0,0,1),supported);
      if (!supported || nn->getInternalModelName() != "animalchessV3-b10c384n_sgd-s233204736-d263512651")
        throw StringError("unexpected model/rules");
      std::cerr << "MODEL_READY " << nn->getInternalModelName() << std::endl;
    } else if (argc != 2 || std::string(argv[1]) != "--inspect") {
      throw StringError("usage: --inspect | --write-tuner PATH | --gpu MODEL TUNER LOCAL_CACHE");
    }
    std::string line;
    while (std::getline(std::cin,line)) {
      if (line.empty()) continue;
      std::cout << inspect(json::parse(line),nn.get(),logger).dump() << std::endl;
    }
    nn.reset(); NeuralNet::globalCleanup();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << std::endl; return 1;
  }
}
