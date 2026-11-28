// *******************************************************************
// State encoding for neural network input.
// Must exactly match python/doushouqi/state.py
// *******************************************************************

#if !defined(__state_encoder_h__)
#define __state_encoder_h__

#include "../core/pieces.h"
#include "../core/terrain.h"

#include <cstring>

namespace StateEncoder {

static constexpr int NUM_PLANES  = 23;
static constexpr int BOARD_ROWS  = 9;
static constexpr int BOARD_COLS  = 7;
static constexpr int NUM_SQUARES = 63;
static constexpr int NUM_ACTIONS = 1008;  // 16 * 63
static constexpr int TENSOR_SIZE = NUM_PLANES * NUM_SQUARES;  // 1449

// Encode board state as a flat float array of shape (23, 9, 7) = 1449 floats.
// Layout: output[plane * 63 + square]
//
// board_accessor: callable(int sq) -> uint32_t piece_id, for sq in [0, 62]
//   (typically wrapping Position::board())
// turn: 0 = white to move, 1 = black to move
template <typename BoardAccessor>
inline void encode_state(BoardAccessor board_at, int turn,
                         float output[TENSOR_SIZE])
{
    std::memset(output, 0, sizeof(float) * TENSOR_SIZE);

    if (turn == 0) {
        // White's perspective: board as-is
        for (int sq = 0; sq < NUM_SQUARES; ++sq) {
            uint32_t piece = board_at(sq);
            if (piece < 16) {
                output[piece * NUM_SQUARES + sq] = 1.0f;
            }
        }
        // Terrain planes (17-22)
        for (int sq = 0; sq < NUM_SQUARES; ++sq) {
            uint32_t t = TERRAIN[sq];
            output[(17 + t) * NUM_SQUARES + sq] = 1.0f;
        }
    } else {
        // Black's perspective: rotate 180° and swap colors
        for (int sq = 0; sq < NUM_SQUARES; ++sq) {
            uint32_t piece = board_at(62 - sq);
            if (piece < 16) {
                uint32_t swapped = piece ^ 1;
                output[swapped * NUM_SQUARES + sq] = 1.0f;
            }
        }
        // Terrain planes: rotate 180° then swap trap/den
        for (int sq = 0; sq < NUM_SQUARES; ++sq) {
            uint32_t t = TERRAIN[62 - sq];
            int remapped;
            switch (t) {
                case FLOOR:      remapped = 0; break;
                case WATER:      remapped = 1; break;
                case WHITE_TRAP: remapped = 3; break;  // becomes BLACK_TRAP
                case BLACK_TRAP: remapped = 2; break;  // becomes WHITE_TRAP
                case WHITE_DEN:  remapped = 5; break;  // becomes BLACK_DEN
                case BLACK_DEN:  remapped = 4; break;  // becomes WHITE_DEN
                default:         remapped = 0; break;
            }
            output[(17 + remapped) * NUM_SQUARES + sq] = 1.0f;
        }
    }

    // Turn plane (16): always all 1s
    float* turn_plane = output + 16 * NUM_SQUARES;
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        turn_plane[sq] = 1.0f;
    }
}

// Convenience overload taking a raw uint32_t board[64] array.
inline void encode_state(const uint32_t board[64], int turn,
                         float output[TENSOR_SIZE])
{
    encode_state([&](int sq) { return board[sq]; }, turn, output);
}

// Encode a move into a network action index with perspective flip.
inline int encode_action(uint32_t piece_id, uint32_t to_square, int turn)
{
    if (turn == 1) {
        piece_id ^= 1;
        to_square = 62 - to_square;
    }
    return static_cast<int>(piece_id) * NUM_SQUARES
         + static_cast<int>(to_square);
}

// Decode a network action index back to engine (piece_id, to_square).
inline void decode_action(int action_index, int turn,
                          uint32_t &piece_id, uint32_t &to_square)
{
    piece_id  = static_cast<uint32_t>(action_index / NUM_SQUARES);
    to_square = static_cast<uint32_t>(action_index % NUM_SQUARES);
    if (turn == 1) {
        piece_id ^= 1;
        to_square = 62 - to_square;
    }
}

} // namespace StateEncoder

#endif
