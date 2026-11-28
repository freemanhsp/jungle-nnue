// *******************************************************************
// Suspendable MCTS game — runs one iteration at a time, suspending
// at each leaf node to await batched NN evaluation.
// *******************************************************************

#if !defined(__mcts_search_h__)
#define __mcts_search_h__

#include "node.h"
#include "../core/game.h"
#include "../inference/state_encoder.h"

#include <vector>

struct MCTSConfig {
    int   num_simulations      = 800;
    float c_puct               = 1.5f;
    float dirichlet_alpha      = 0.3f;
    float dirichlet_epsilon    = 0.25f;
};

struct SelfPlayConfig {
    MCTSConfig mcts;
    int num_games             = 100;
    int max_game_length       = 300;
    int temperature_threshold = 30;
    int max_nn_batch_size     = 64;
};

struct TrainingExample {
    float state[StateEncoder::TENSOR_SIZE];     // 1449
    float policy[StateEncoder::NUM_ACTIONS];    // 1008
    float value;                                 // +1, -1, or 0
};

// A single self-play game with suspendable MCTS.
// The game alternates between:
//   1. Waiting at a leaf for NN eval (leaf_ != nullptr)
//   2. Processing the NN result: expand, backup, select next leaf
class MctsGame {
public:
    MctsGame(int game_id, MCTSConfig const& config,
             int max_game_length, int temperature_threshold);

    // --- Leaf access (called by NNThread) ---

    // Encode the position at the current leaf for NN evaluation.
    void encode_leaf_state(float output[StateEncoder::TENSOR_SIZE]) const;

    // Is the leaf a terminal position? (if so, skip NN eval)
    bool is_leaf_terminal() const { return leaf_is_terminal_; }

    // --- NN result callback (called by MctsThread) ---

    // Process NN result: expand leaf, backpropagate, select new leaf.
    // After this call, the game is either:
    //   - waiting at a new leaf (needs_more_simulations() true)
    //   - ready to make a move (needs_more_simulations() false)
    void on_received_policy(float const* policy_logits, float value);

    // --- Move selection ---

    bool needs_more_simulations() const;
    bool is_game_over() const { return game_over_; }

    // Select and play a move based on root visit counts.
    // Records training example. Resets tree for next MCTS search.
    // Returns true if game continues, false if game is now over.
    bool make_move();

    // --- Results ---

    // Finalize training examples with game outcome.
    std::vector<TrainingExample> finalize() const;

    int game_id() const { return game_id_; }

private:
    void expand_leaf(float const* policy_logits);
    void backpropagate(float value);
    void select_new_leaf();
    MCTSNode* select_puct(MCTSNode& node);
    void add_dirichlet_noise();
    int select_action(float const policy[StateEncoder::NUM_ACTIONS],
                      float temperature);

    // Game state
    Game game_;
    int game_id_;
    MCTSConfig config_;
    int max_game_length_;
    int temperature_threshold_;
    int move_count_;
    bool game_over_;

    // MCTS tree
    MCTSNode root_;
    MCTSNode* leaf_;           // current leaf awaiting NN eval
    int leaf_depth_;           // depth from root to leaf (for undo)
    bool leaf_is_terminal_;    // true if leaf is terminal (skip NN)
    bool root_expanded_;       // has root been expanded?
    bool noise_added_;         // has Dirichlet noise been applied?

    // Training data
    struct RawExample {
        float state[StateEncoder::TENSOR_SIZE];
        float policy[StateEncoder::NUM_ACTIONS];
        int turn;
    };
    std::vector<RawExample> raw_examples_;
};

#endif
