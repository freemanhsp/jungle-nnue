// *******************************************************************
// Suspendable MCTS game — implementation.
// *******************************************************************

#include "search.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <random>

static thread_local std::mt19937 g_rng{std::random_device{}()};

MctsGame::MctsGame(int game_id, MCTSConfig const& config,
                   int max_game_length, int temperature_threshold)
    : game_id_(game_id),
      config_(config),
      max_game_length_(max_game_length),
      temperature_threshold_(temperature_threshold),
      move_count_(0),
      game_over_(false),
      leaf_(nullptr),
      leaf_depth_(0),
      leaf_is_terminal_(false),
      root_expanded_(false),
      noise_added_(false)
{
    game_.initial();

    // Start by selecting root as the first leaf
    root_ = MCTSNode();
    leaf_ = &root_;
    leaf_depth_ = 0;

    // Check if initial position is terminal
    if (game_.is_terminal()) {
        leaf_is_terminal_ = true;
        root_.is_terminal = true;
        if (game_.is_won()) {
            root_.terminal_value = -1.0f;
        } else {
            root_.terminal_value = 0.0f;
        }
    }
}

void MctsGame::encode_leaf_state(float output[StateEncoder::TENSOR_SIZE]) const
{
    Position const& pos = game_.position();
    int turn = pos.is_white_turn() ? 0 : 1;
    StateEncoder::encode_state(
        [&](int sq) { return pos.board(static_cast<uint32_t>(sq)); },
        turn, output);
}

void MctsGame::on_received_policy(float const* policy_logits, float value)
{
    assert(leaf_ != nullptr);

    if (leaf_is_terminal_) {
        // Use terminal value, ignore NN output
        value = leaf_->terminal_value;
    } else {
        // Expand the leaf with NN policy
        expand_leaf(policy_logits);
    }

    // Record visit on leaf
    leaf_->N += 1;
    leaf_->W += value;

    if (!root_expanded_) {
        // First expansion was the root
        root_expanded_ = true;
    }

    // Backpropagate (from leaf's parent up to root)
    backpropagate(value);

    // Undo moves to return to root position
    for (int i = 0; i < leaf_depth_; ++i) {
        game_.undo_move();
    }

    // Add Dirichlet noise to root after first expansion
    if (!noise_added_ && root_expanded_ && !root_.children.empty()) {
        add_dirichlet_noise();
        noise_added_ = true;
    }

    // Select next leaf
    select_new_leaf();
}

bool MctsGame::needs_more_simulations() const
{
    return root_.N < config_.num_simulations + 1;  // +1 for root expansion
}

bool MctsGame::make_move()
{
    assert(!needs_more_simulations());

    int turn = game_.position().is_white_turn() ? 0 : 1;

    // Encode current state for training
    RawExample ex;
    ex.turn = turn;
    StateEncoder::encode_state(
        [&](int sq) {
            return game_.position().board(static_cast<uint32_t>(sq));
        },
        turn, ex.state);

    // Extract policy from root visit counts
    std::memset(ex.policy, 0, sizeof(ex.policy));
    float total = 0.0f;
    for (auto const& child : root_.children) {
        int idx = StateEncoder::encode_action(child.move.piece,
                                               child.move.to, turn);
        ex.policy[idx] = static_cast<float>(child.N);
        total += static_cast<float>(child.N);
    }
    if (total > 0.0f) {
        for (int i = 0; i < StateEncoder::NUM_ACTIONS; ++i) {
            ex.policy[i] /= total;
        }
    }
    raw_examples_.push_back(ex);

    // Select action with temperature
    float temperature = (move_count_ < temperature_threshold_) ? 1.0f : 0.0f;
    int action_idx = select_action(ex.policy, temperature);

    // Decode action to find matching legal move
    uint32_t piece_id, to_square;
    StateEncoder::decode_action(action_idx, turn, piece_id, to_square);

    Move moves[MAX_MOVES];
    int count = game_.generate_moves(moves);

    bool found = false;
    for (int i = 0; i < count; ++i) {
        if (moves[i].piece == piece_id && moves[i].to == to_square) {
            game_.do_move(moves[i]);
            found = true;
            break;
        }
    }
    if (!found) {
        // Fallback: pick highest policy move
        float best_p = -1.0f;
        int best_idx = 0;
        for (int i = 0; i < count; ++i) {
            int idx = StateEncoder::encode_action(
                moves[i].piece, moves[i].to, turn);
            if (ex.policy[idx] > best_p) {
                best_p = ex.policy[idx];
                best_idx = i;
            }
        }
        game_.do_move(moves[best_idx]);
    }

    ++move_count_;

    // Check if game is over
    if (game_.is_terminal() || move_count_ >= max_game_length_) {
        game_over_ = true;
        return false;
    }

    // Reset tree for new position
    root_ = MCTSNode();
    leaf_ = &root_;
    leaf_depth_ = 0;
    leaf_is_terminal_ = false;
    root_expanded_ = false;
    noise_added_ = false;

    // Check if new position is terminal
    if (game_.is_terminal()) {
        leaf_is_terminal_ = true;
        root_.is_terminal = true;
        if (game_.is_won()) {
            root_.terminal_value = -1.0f;
        } else {
            root_.terminal_value = 0.0f;
        }
    }

    return true;
}

std::vector<TrainingExample> MctsGame::finalize() const
{
    std::vector<TrainingExample> examples;
    examples.reserve(raw_examples_.size());

    float outcome = 0.0f;
    int winner = -1;
    if (game_.is_won()) {
        // After winning move, loser is to move
        winner = game_.position().is_white_turn() ? 1 : 0;
    }

    for (auto const& raw : raw_examples_) {
        TrainingExample te;
        std::memcpy(te.state, raw.state, sizeof(te.state));
        std::memcpy(te.policy, raw.policy, sizeof(te.policy));
        if (winner >= 0) {
            te.value = (raw.turn == winner) ? 1.0f : -1.0f;
        } else {
            te.value = 0.0f;  // draw
        }
        examples.push_back(te);
    }

    return examples;
}

void MctsGame::expand_leaf(float const* policy_logits)
{
    assert(!leaf_->is_expanded());

    Position const& pos = game_.position();
    int turn = pos.is_white_turn() ? 0 : 1;

    // Generate legal moves
    Move moves[MAX_MOVES];
    int count = game_.generate_moves(moves);

    if (count == 0) {
        leaf_->is_terminal = true;
        leaf_->terminal_value = 0.0f;  // stalemate = draw
        return;
    }

    // Softmax over legal move logits
    float max_logit = -1e30f;
    int action_indices[MAX_MOVES];
    for (int i = 0; i < count; ++i) {
        action_indices[i] = StateEncoder::encode_action(
            moves[i].piece, moves[i].to, turn);
        float logit = policy_logits[action_indices[i]];
        if (logit > max_logit) max_logit = logit;
    }

    float sum_exp = 0.0f;
    float priors[MAX_MOVES];
    for (int i = 0; i < count; ++i) {
        priors[i] = std::exp(policy_logits[action_indices[i]] - max_logit);
        sum_exp += priors[i];
    }
    if (sum_exp > 0.0f) {
        for (int i = 0; i < count; ++i) {
            priors[i] /= sum_exp;
        }
    }

    // Create children
    leaf_->children.resize(count);
    for (int i = 0; i < count; ++i) {
        leaf_->children[i].move = moves[i];
        leaf_->children[i].parent = leaf_;
        leaf_->children[i].P = priors[i];
    }
}

void MctsGame::backpropagate(float value)
{
    float current_value = -value;
    MCTSNode* parent = leaf_->parent;
    while (parent != nullptr) {
        parent->N += 1;
        parent->W += current_value;
        current_value = -current_value;
        parent = parent->parent;
    }
}

void MctsGame::select_new_leaf()
{
    // Walk from root via PUCT, calling do_move at each step
    MCTSNode* node = &root_;
    leaf_depth_ = 0;
    leaf_is_terminal_ = false;

    while (node->is_expanded() && !node->is_terminal) {
        MCTSNode* child = select_puct(*node);
        game_.do_move(child->move);
        ++leaf_depth_;
        node = child;
    }

    leaf_ = node;

    if (node->is_terminal) {
        leaf_is_terminal_ = true;
    } else if (game_.is_terminal()) {
        // Game engine says terminal but node not yet marked
        node->is_terminal = true;
        if (game_.is_won()) {
            node->terminal_value = -1.0f;
        } else {
            node->terminal_value = 0.0f;
        }
        leaf_is_terminal_ = true;
    }
}

MCTSNode* MctsGame::select_puct(MCTSNode& node)
{
    int total_N = 0;
    for (auto& c : node.children) total_N += c.N;
    float sqrt_total = total_N > 0 ? std::sqrt(static_cast<float>(total_N))
                                    : 1.0f;

    MCTSNode* best = nullptr;
    float best_score = -1e30f;

    for (auto& child : node.children) {
        float q = -child.Q();  // Q from parent's perspective
        float u = config_.c_puct * child.P * sqrt_total
                  / (1.0f + static_cast<float>(child.N));
        float score = q + u;
        if (score > best_score) {
            best_score = score;
            best = &child;
        }
    }

    return best;
}

void MctsGame::add_dirichlet_noise()
{
    int n = static_cast<int>(root_.children.size());
    if (n == 0) return;

    std::gamma_distribution<float> gamma(config_.dirichlet_alpha, 1.0f);
    std::vector<float> noise(n);
    float noise_sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        noise[i] = gamma(g_rng);
        noise_sum += noise[i];
    }
    if (noise_sum > 0.0f) {
        for (int i = 0; i < n; ++i) noise[i] /= noise_sum;
    }

    float eps = config_.dirichlet_epsilon;
    for (int i = 0; i < n; ++i) {
        root_.children[i].P = (1.0f - eps) * root_.children[i].P
                               + eps * noise[i];
    }
}

int MctsGame::select_action(float const policy[StateEncoder::NUM_ACTIONS],
                             float temperature)
{
    if (temperature < 1e-8f) {
        float max_val = -1.0f;
        int best = 0;
        for (int i = 0; i < StateEncoder::NUM_ACTIONS; ++i) {
            if (policy[i] > max_val) {
                max_val = policy[i];
                best = i;
            }
        }
        return best;
    }

    float adjusted[StateEncoder::NUM_ACTIONS];
    float total = 0.0f;
    for (int i = 0; i < StateEncoder::NUM_ACTIONS; ++i) {
        if (policy[i] > 0.0f) {
            adjusted[i] = std::pow(policy[i], 1.0f / temperature);
        } else {
            adjusted[i] = 0.0f;
        }
        total += adjusted[i];
    }

    if (total < 1e-12f) {
        std::vector<int> nonzero;
        for (int i = 0; i < StateEncoder::NUM_ACTIONS; ++i) {
            if (policy[i] > 0.0f) nonzero.push_back(i);
        }
        if (nonzero.empty()) return 0;
        std::uniform_int_distribution<int> dist(0, nonzero.size() - 1);
        return nonzero[dist(g_rng)];
    }

    std::uniform_real_distribution<float> dist(0.0f, total);
    float r = dist(g_rng);
    float cumulative = 0.0f;
    for (int i = 0; i < StateEncoder::NUM_ACTIONS; ++i) {
        cumulative += adjusted[i];
        if (cumulative >= r) return i;
    }
    return StateEncoder::NUM_ACTIONS - 1;
}
