// *******************************************************************
// Multi-threaded self-play pipeline — implementation.
// *******************************************************************

#include "selfplay.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// NNThread: collects leaf positions from games, batches NN inference
// ---------------------------------------------------------------------------
static void nn_thread_loop(
    EvalFn const& eval_fn,
    ThreadQueue<std::unique_ptr<MctsGame>>& nn_queue,
    ThreadQueue<MctsJob>& mcts_queue,
    int max_batch_size)
{
    std::vector<std::unique_ptr<MctsGame>> pending;

    while (true) {
        // Phase 1: block if pending is empty, then drain
        if (pending.empty()) {
            std::unique_ptr<MctsGame> game;
            if (!nn_queue.pop(game)) break;  // closed + empty
            pending.push_back(std::move(game));
        }
        // Drain remaining available items (non-blocking)
        {
            std::unique_ptr<MctsGame> game;
            while (nn_queue.try_pop(game)) {
                pending.push_back(std::move(game));
            }
        }

        // Phase 2: separate terminal and non-terminal games
        // Terminal games don't need NN eval
        std::vector<std::unique_ptr<MctsGame>> non_terminal;
        for (auto& g : pending) {
            if (g->is_leaf_terminal()) {
                MctsJob job;
                job.type = MctsJob::Type::Job;
                job.value = 0.0f;  // ignored for terminals
                job.game = std::move(g);
                mcts_queue.push(std::move(job));
            } else {
                non_terminal.push_back(std::move(g));
            }
        }
        pending.clear();

        if (non_terminal.empty()) continue;

        // Phase 3: batch NN inference for non-terminal leaves
        int batch_size = std::min(static_cast<int>(non_terminal.size()),
                                  max_batch_size);

        // Encode states into contiguous buffer
        std::vector<float> state_batch(batch_size * StateEncoder::TENSOR_SIZE);
        for (int i = 0; i < batch_size; ++i) {
            non_terminal[i]->encode_leaf_state(
                &state_batch[i * StateEncoder::TENSOR_SIZE]);
        }

        // Call NN (eval_fn acquires GIL internally)
        std::vector<float> policy_batch(batch_size * StateEncoder::NUM_ACTIONS);
        std::vector<float> value_batch(batch_size);
        eval_fn(state_batch.data(), batch_size,
                policy_batch.data(), value_batch.data());

        // Dispatch results to MCTS threads
        for (int i = 0; i < batch_size; ++i) {
            MctsJob job;
            job.type = MctsJob::Type::Job;
            job.policy.assign(
                &policy_batch[i * StateEncoder::NUM_ACTIONS],
                &policy_batch[(i + 1) * StateEncoder::NUM_ACTIONS]);
            job.value = value_batch[i];
            job.game = std::move(non_terminal[i]);
            mcts_queue.push(std::move(job));
        }

        // Games beyond max_batch_size go back to pending
        for (int i = batch_size; i < static_cast<int>(non_terminal.size()); ++i) {
            pending.push_back(std::move(non_terminal[i]));
        }
    }
}

// ---------------------------------------------------------------------------
// MctsThread: processes one MCTS iteration per game, routes games back
// ---------------------------------------------------------------------------
static void mcts_thread_loop(
    ThreadQueue<MctsJob>& mcts_queue,
    ThreadQueue<std::unique_ptr<MctsGame>>& nn_queue,
    ThreadQueue<GameResult>& done_queue,
    std::atomic<int>& games_remaining,
    int n_mcts_threads,
    SelfPlayConfig const& config)
{
    while (true) {
        MctsJob job;
        if (!mcts_queue.pop(job)) break;  // closed + empty

        if (job.type == MctsJob::Type::PoisonPill) break;

        auto& game = job.game;

        // Process the NN result: expand leaf, backup, select new leaf
        game->on_received_policy(job.policy.data(), job.value);

        if (game->needs_more_simulations()) {
            // More MCTS iterations needed — send back for another NN eval
            nn_queue.push(std::move(game));
        } else if (!game->is_game_over()) {
            // Enough simulations — select and play a move
            bool continues = game->make_move();
            if (continues) {
                // New position needs MCTS — send to NN for root expansion
                nn_queue.push(std::move(game));
            } else {
                // Game is over
                GameResult result;
                result.game_id = game->game_id();
                result.examples = game->finalize();
                done_queue.push(std::move(result));

                int remaining = --games_remaining;
                if (remaining == 0) {
                    // This thread detected completion — poison others
                    for (int i = 0; i < n_mcts_threads - 1; ++i) {
                        MctsJob pill;
                        pill.type = MctsJob::Type::PoisonPill;
                        mcts_queue.push(std::move(pill));
                    }
                    break;
                }
            }
        } else {
            // Game already over (e.g., terminal from start)
            GameResult result;
            result.game_id = game->game_id();
            result.examples = game->finalize();
            done_queue.push(std::move(result));

            int remaining = --games_remaining;
            if (remaining == 0) {
                for (int i = 0; i < n_mcts_threads - 1; ++i) {
                    MctsJob pill;
                    pill.type = MctsJob::Type::PoisonPill;
                    mcts_queue.push(std::move(pill));
                }
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// play_games: top-level pipeline
// ---------------------------------------------------------------------------
std::vector<GameResult> play_games(EvalFn const& eval_fn,
                                   SelfPlayConfig const& config)
{
    int n_games = config.num_games;
    int n_cpus = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    int n_mcts_threads = std::max(1, n_cpus - 1);

    // Queues
    ThreadQueue<std::unique_ptr<MctsGame>> nn_queue;
    ThreadQueue<MctsJob> mcts_queue;
    ThreadQueue<GameResult> done_queue;

    std::atomic<int> games_remaining(n_games);

    // Create and enqueue all games
    for (int i = 0; i < n_games; ++i) {
        auto game = std::make_unique<MctsGame>(
            i, config.mcts, config.max_game_length,
            config.mcts.num_simulations > 0 ? config.temperature_threshold : 0);
        nn_queue.push(std::move(game));
    }

    // Launch threads
    std::vector<std::thread> threads;

    // 1 NN thread
    threads.emplace_back(nn_thread_loop,
                         std::cref(eval_fn),
                         std::ref(nn_queue),
                         std::ref(mcts_queue),
                         config.max_nn_batch_size);

    // N-1 MCTS threads (at least 1)
    for (int i = 0; i < n_mcts_threads; ++i) {
        threads.emplace_back(mcts_thread_loop,
                             std::ref(mcts_queue),
                             std::ref(nn_queue),
                             std::ref(done_queue),
                             std::ref(games_remaining),
                             n_mcts_threads,
                             std::cref(config));
    }

    // Collect results
    std::vector<GameResult> results;
    results.reserve(n_games);
    for (int i = 0; i < n_games; ++i) {
        GameResult result;
        done_queue.pop(result);
        results.push_back(std::move(result));
    }

    // Signal NNThread to stop: close nn_queue after all MCTS threads are done
    nn_queue.close();

    // Wait for all threads
    for (auto& t : threads) {
        t.join();
    }

    return results;
}
