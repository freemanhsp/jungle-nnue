// *******************************************************************
// MCTS node for PUCT-based tree search.
// *******************************************************************

#if !defined(__mcts_node_h__)
#define __mcts_node_h__

#include "../core/move.h"

#include <vector>

struct MCTSNode {
    Move move;                        // move that led here (undefined for root)
    MCTSNode* parent;
    std::vector<MCTSNode> children;

    int   N;             // visit count
    float W;             // total value (from this node's player POV)
    float P;             // prior probability from NN

    bool  is_terminal;
    float terminal_value;

    MCTSNode()
        : move(), parent(nullptr), N(0), W(0.0f), P(0.0f),
          is_terminal(false), terminal_value(0.0f) {}

    float Q() const { return N > 0 ? W / static_cast<float>(N) : 0.0f; }
    bool is_expanded() const { return !children.empty() || is_terminal; }
};

#endif
