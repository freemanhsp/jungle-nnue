// Versioned data adapter; the frozen v1 bridge and upstream snapshots stay intact.
#define main jungle_teacher_v1_main
#include "teacher_bridge.cpp"
#undef main

static json inspectV2(const json& request, NNEvaluator* nn, Logger& logger) {
  const std::string mode = request.at("mode").get<std::string>();
  if(mode != "root" && mode != "recommend") throw StringError("unsupported v2 mode");
  json result = inspect(request,nullptr,logger);
  result["schema"] = "jungle-teacher-v2"; result["mode"] = mode;
  result["status"] = "ok";
  result["chosen_move"] = nullptr; result["chosen_state"] = nullptr;
  result["action"] = nullptr; result["search_stages"] = json::array();
  if(nn == nullptr || !result.at("winner").is_null()) return result;
  Board b = restore(request.at("initial"));
  BoardHistory h(b,b.nextPla,rules(request.at("initial")));
  for(const auto& m: request.at("moves")) completeMove(b,h,m);
  nn->clearCache(); uint64_t before = nn->numRowsProcessed();
  MiscNNInputParams input; input.resultsBeforeNN.init(b,h,b.nextPla); input.symmetry = 0;
  NNResultBuf buf; auto start = Clock::now();
  nn->evaluate(b,h,b.nextPla,input,buf,true);
  result["neural_system"] = probabilities(*buf.result,b.nextPla);
  result["neural_seconds"] = std::chrono::duration<double>(Clock::now()-start).count();
  int visits = request.at("visits").get<int>();
  if(visits < 1 || visits > 64) throw StringError("visits outside 1..64");
  json first = stageSearch(b,h,*nn,logger,visits,"teacher-1729-source");
  result["search_stages"].push_back(first);
  int source = first.at("chosen_square").get<int>();
  if(source == -1) {
    result["action"] = {{"kind","surrender"},{"stage",0}};
  } else if(mode == "root") {
    result["action"] = {{"kind","source"},{"square",source}};
  } else {
    halfmove(b,h,loc(source));
    json second = stageSearch(b,h,*nn,logger,visits,"teacher-1729-target");
    result["search_stages"].push_back(second);
    int target = second.at("chosen_square").get<int>();
    if(target == -1) {
      result["action"] = {{"kind","surrender"},{"stage",1},{"source",source}};
    } else {
      halfmove(b,h,loc(target));
      result["action"] = {{"kind","move"}};
      result["chosen_move"] = {source,target}; result["chosen_state"] = state(b);
    }
  }
  result["nn_rows"] = nn->numRowsProcessed()-before;
  return result;
}

int main(int argc,char** argv) {
  try {
    Board::initHash(); Logger logger(nullptr,false,true,false);
    std::unique_ptr<NNEvaluator> nn;
    if(argc == 5 && std::string(argv[1]) == "--gpu") {
      NeuralNet::globalInitialize();
      nn.reset(new NNEvaluator("dandelion31-v201",argv[2],"",&logger,4,4,9,9,false,false,
                              12,8,false,argv[3],argv[4],false,enabled_t::False,enabled_t::False,
                              1,{0},"teacher-1729",false,0));
      nn->spawnServerThreads(); bool supported;
      nn->getSupportedRules(Rules(0,0,1),supported);
      if(!supported || nn->getInternalModelName() != "animalchessV3-b10c384n_sgd-s233204736-d263512651")
        throw StringError("unexpected model/rules");
      std::cerr << "MODEL_READY " << nn->getInternalModelName() << std::endl;
    } else if(argc != 2 || std::string(argv[1]) != "--inspect") {
      throw StringError("usage: --inspect | --gpu MODEL TUNER LOCAL_CACHE");
    }
    std::string line;
    while(std::getline(std::cin,line)) {
      if(line.empty()) continue;
      json request = json::parse(line);
      try { std::cout << inspectV2(request,nn.get(),logger).dump() << std::endl; }
      catch(const std::exception& e) {
        std::cout << json({{"schema","jungle-teacher-v2"},{"id",request.value("id","")},
                          {"status","native_error"},{"error",e.what()}}).dump() << std::endl;
      }
    }
    nn.reset(); NeuralNet::globalCleanup(); return 0;
  } catch(const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
}
