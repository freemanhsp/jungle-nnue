// *******************************************************************
// pybind11 module — exposes C++ self-play pipeline to Python.
// *******************************************************************

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>

#include "selfplay/selfplay.h"
#include "inference/state_encoder.h"

#include <cstring>
#include <vector>

namespace py = pybind11;

PYBIND11_MODULE(doushouqi_cpp, m) {
    m.doc() = "Dou Shou Qi C++ self-play engine with batched NN inference";

    m.def("play_games",
        [](py::function py_eval_fn,
           int num_games,
           int num_simulations,
           int max_batch_size,
           float c_puct,
           float dirichlet_alpha,
           float dirichlet_epsilon,
           int max_game_length,
           int temperature_threshold) -> py::dict {

        // Wrap Python callback: acquires GIL, calls PyTorch model
        EvalFn eval_fn = [&py_eval_fn](
            float const* states, int batch_size,
            float* policy_out, float* value_out)
        {
            py::gil_scoped_acquire acquire;

            // Create numpy view of C++ state buffer (no copy)
            auto input = py::array_t<float>(
                {batch_size, StateEncoder::NUM_PLANES,
                 StateEncoder::BOARD_ROWS, StateEncoder::BOARD_COLS},
                {static_cast<py::ssize_t>(StateEncoder::TENSOR_SIZE * sizeof(float)),
                 static_cast<py::ssize_t>(StateEncoder::NUM_SQUARES * sizeof(float)),
                 static_cast<py::ssize_t>(StateEncoder::BOARD_COLS * sizeof(float)),
                 static_cast<py::ssize_t>(sizeof(float))},
                states);

            // Call Python eval function
            py::tuple result = py_eval_fn(input);

            // Extract policy [B, 1008] and value [B]
            auto policy_arr = result[0].cast<py::array_t<float,
                py::array::c_style | py::array::forcecast>>();
            auto value_arr = result[1].cast<py::array_t<float,
                py::array::c_style | py::array::forcecast>>();

            auto policy_buf = policy_arr.unchecked<2>();
            auto value_buf = value_arr.unchecked<1>();

            for (int i = 0; i < batch_size; ++i) {
                std::memcpy(&policy_out[i * StateEncoder::NUM_ACTIONS],
                            policy_buf.data(i, 0),
                            StateEncoder::NUM_ACTIONS * sizeof(float));
                value_out[i] = value_buf(i);
            }
        };

        // Build config
        SelfPlayConfig config;
        config.mcts.num_simulations = num_simulations;
        config.mcts.c_puct = c_puct;
        config.mcts.dirichlet_alpha = dirichlet_alpha;
        config.mcts.dirichlet_epsilon = dirichlet_epsilon;
        config.num_games = num_games;
        config.max_game_length = max_game_length;
        config.temperature_threshold = temperature_threshold;
        config.max_nn_batch_size = max_batch_size;

        // Release GIL and run the pipeline
        std::vector<GameResult> results;
        {
            py::gil_scoped_release release;
            results = play_games(eval_fn, config);
        }

        // Convert results to numpy arrays
        size_t total_examples = 0;
        for (auto const& r : results) {
            total_examples += r.examples.size();
        }

        // Allocate output arrays
        auto states = py::array_t<float>(
            {static_cast<py::ssize_t>(total_examples),
             static_cast<py::ssize_t>(StateEncoder::NUM_PLANES),
             static_cast<py::ssize_t>(StateEncoder::BOARD_ROWS),
             static_cast<py::ssize_t>(StateEncoder::BOARD_COLS)});

        auto policies = py::array_t<float>(
            {static_cast<py::ssize_t>(total_examples),
             static_cast<py::ssize_t>(StateEncoder::NUM_ACTIONS)});

        auto values = py::array_t<float>(
            {static_cast<py::ssize_t>(total_examples)});

        auto s_ptr = static_cast<float*>(states.mutable_data());
        auto p_ptr = static_cast<float*>(policies.mutable_data());
        auto v_ptr = static_cast<float*>(values.mutable_data());

        size_t idx = 0;
        for (auto const& r : results) {
            for (auto const& ex : r.examples) {
                std::memcpy(&s_ptr[idx * StateEncoder::TENSOR_SIZE],
                            ex.state, sizeof(ex.state));
                std::memcpy(&p_ptr[idx * StateEncoder::NUM_ACTIONS],
                            ex.policy, sizeof(ex.policy));
                v_ptr[idx] = ex.value;
                ++idx;
            }
        }

        py::dict out;
        out["states"] = states;
        out["policies"] = policies;
        out["values"] = values;
        out["num_games"] = static_cast<int>(results.size());

        return out;
    },
    py::arg("eval_fn"),
    py::arg("num_games") = 100,
    py::arg("num_simulations") = 800,
    py::arg("max_batch_size") = 64,
    py::arg("c_puct") = 1.5f,
    py::arg("dirichlet_alpha") = 0.3f,
    py::arg("dirichlet_epsilon") = 0.25f,
    py::arg("max_game_length") = 300,
    py::arg("temperature_threshold") = 30,
    "Run multi-threaded self-play games with batched NN inference.\n\n"
    "Args:\n"
    "    eval_fn: Callable that takes numpy array [B,23,9,7] and returns\n"
    "             (policy_logits [B,1008], values [B])\n"
    "    num_games: Number of games to play\n"
    "    num_simulations: MCTS simulations per move\n"
    "    max_batch_size: Maximum NN inference batch size\n\n"
    "Returns:\n"
    "    dict with keys: states [N,23,9,7], policies [N,1008], values [N]"
    );
}
