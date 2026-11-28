// *******************************************************************
// Multi-threaded self-play pipeline with batched NN inference.
// Adapted from c4a0's NNThread + MctsThread architecture.
// *******************************************************************

#if !defined(__selfplay_h__)
#define __selfplay_h__

#include "../mcts/search.h"
#include "thread_queue.h"

#include <atomic>
#include <functional>
#include <memory>
#include <vector>

// NN evaluation function signature.
// Called by NNThread with GIL acquired.
//   states:     contiguous float buffer [batch_size, 1449]
//   batch_size: number of positions in the batch
//   policy_out: output buffer [batch_size, 1008] (logits)
//   value_out:  output buffer [batch_size] (scalar values in [-1,1])
using EvalFn = std::function<void(float const* states, int batch_size,
                                  float* policy_out, float* value_out)>;

// Job sent from NNThread to MctsThread after NN eval completes.
struct MctsJob {
    enum class Type { Job, PoisonPill } type;
    std::unique_ptr<MctsGame> game;
    // NN results (valid when type == Job and game's leaf is not terminal)
    std::vector<float> policy;  // 1008 logits
    float value;
};

// Result for a completed game.
struct GameResult {
    int game_id;
    std::vector<TrainingExample> examples;
};

// Run the full self-play pipeline:
//   - Creates num_games MctsGame objects
//   - Launches 1 NNThread + (ncpus-1) MctsThreads
//   - NNThread batches leaf positions, calls eval_fn
//   - MctsThreads process NN results, advance MCTS
//   - Returns all game results when done
//
// eval_fn is called WITH the GIL held (caller must arrange this).
// The pipeline runs WITHOUT the GIL (caller releases it before calling).
std::vector<GameResult> play_games(EvalFn const& eval_fn,
                                   SelfPlayConfig const& config);

#endif
