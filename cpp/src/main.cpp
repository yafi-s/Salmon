#include <atomic>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "backend.hpp"
#include "puct.hpp"

namespace {

void print_usage(const char* prog) {
    std::cerr << "Salmon v1.0 C++20 UCI Chess Engine\n"
              << "Usage: " << prog << " [options]\n"
              << "  --onnx <path>       Path to exported salmon_v1.onnx (ONNX Runtime backend)\n"
              << "  --trt <path>        Path to serialized TensorRT .engine file\n"
              << "  --cuda              Use CUDA Execution Provider with ONNX Runtime (default)\n"
              << "  --trt-ep            Use TensorRT Execution Provider inside ONNX Runtime\n"
              << "  --cpu               Force CPU Execution Provider\n"
              << "  --mock              Use lightweight mock backend (testing only)\n"
              << "  --nodes <N>         Default PUCT nodes per move (default: 400)\n"
              << "  --rerank <K>        Top-K 1-ply value rerank when nodes==1 (default: 0)\n"
              << "  --batch-size <B>    GPU PUCT wave batch size (default: 16)\n"
              << "  --threads <T>       ORT intra-op CPU threads (default: 4)\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string onnx_path;
    std::string trt_path;
    bool use_cuda = true;
    bool use_trt_ep = false;
    bool use_mock = false;
    int intra_threads = 4;
    salmon::SearchConfig cfg;
    cfg.nodes = 400;
    cfg.batch_size = 16;
    int move_overhead_ms = 30;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--onnx" && i + 1 < argc) onnx_path = argv[++i];
        else if (a == "--trt" && i + 1 < argc) trt_path = argv[++i];
        else if (a == "--cuda") use_cuda = true;
        else if (a == "--trt-ep") { use_trt_ep = true; use_cuda = true; }
        else if (a == "--cpu") { use_cuda = false; use_trt_ep = false; }
        else if (a == "--mock") use_mock = true;
        else if (a == "--nodes" && i + 1 < argc) cfg.nodes = std::max(1, std::stoi(argv[++i]));
        else if (a == "--rerank" && i + 1 < argc) cfg.rerank_top_k = std::max(0, std::stoi(argv[++i]));
        else if (a == "--batch-size" && i + 1 < argc) cfg.batch_size = std::max(1, std::stoi(argv[++i]));
        else if (a == "--threads" && i + 1 < argc) intra_threads = std::max(1, std::stoi(argv[++i]));
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
    }

    (void)intra_threads;
    (void)use_cuda;
    (void)use_trt_ep;
    std::shared_ptr<salmon::EvalBackend> backend;
    try {
        if (use_mock) {
            backend = std::make_shared<salmon::MockBackend>();
        } else if (!trt_path.empty()) {
#ifdef SALMON_ENABLE_TRT
            backend = std::make_shared<salmon::TensorRTBackend>(trt_path, std::max(64, cfg.batch_size));
#else
            std::cerr << "Error: binary was built without -DSALMON_ENABLE_TRT=ON\n";
            return 1;
#endif
        } else if (!onnx_path.empty()) {
#ifdef SALMON_ENABLE_ORT
            backend = std::make_shared<salmon::OnnxRuntimeBackend>(onnx_path, use_cuda, use_trt_ep, intra_threads);
#else
            std::cerr << "Error: binary was built without -DSALMON_ENABLE_ORT=ON\n";
            return 1;
#endif
        } else {
            backend = std::make_shared<salmon::MockBackend>();
        }
    } catch (const std::exception& e) {
        std::cerr << "Backend init error: " << e.what() << "\n";
        return 1;
    }

    salmon::PUCTSearcher searcher(backend);
    chess::Board board;
    std::vector<chess::Move> history_moves;
    std::string base_fen = chess::constants::STARTPOS;
    std::atomic<bool> stop_flag{false};
    std::thread search_thread;

    auto join_search = [&]() {
        stop_flag.store(true, std::memory_order_relaxed);
        if (search_thread.joinable()) search_thread.join();
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;

        if (cmd == "uci") {
            std::cout << "id name Salmon v1.0 C++ (" << backend->name() << ")\n"
                      << "id author Safwan Ali & Qualia\n"
                      << "option name Nodes type spin default " << cfg.nodes << " min 1 max 1000000\n"
                      << "option name RerankTopK type spin default " << cfg.rerank_top_k << " min 0 max 32\n"
                      << "option name BatchSize type spin default " << cfg.batch_size << " min 1 max 64\n"
                      << "option name CPuct type spin default " << static_cast<int>(cfg.c_puct * 100) << " min 50 max 500\n"
                      << "option name FpuReduction type spin default " << static_cast<int>(cfg.fpu_reduction * 100) << " min 0 max 100\n"
                      << "option name Contempt type spin default " << static_cast<int>(cfg.contempt * 100) << " min -30 max 30\n"
                      << "option name MoveOverhead type spin default " << move_overhead_ms << " min 0 max 5000\n"
                      << "option name ReuseTree type check default " << (cfg.reuse_tree ? "true" : "false") << "\n"
                      << "uciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "ucinewgame") {
            join_search();
            board = chess::Board();
            base_fen = chess::constants::STARTPOS;
            history_moves.clear();
            searcher.clear_tree();
        } else if (cmd == "setoption") {
            std::string tok, name, val;
            bool in_name = false, in_val = false;
            while (iss >> tok) {
                if (tok == "name") { in_name = true; in_val = false; continue; }
                if (tok == "value") { in_name = false; in_val = true; continue; }
                if (in_name) name += (name.empty() ? "" : " ") + tok;
                else if (in_val) val += (val.empty() ? "" : " ") + tok;
            }
            if (name == "Nodes") cfg.nodes = std::max(1, std::stoi(val));
            else if (name == "RerankTopK") cfg.rerank_top_k = std::max(0, std::stoi(val));
            else if (name == "BatchSize") cfg.batch_size = std::clamp(std::stoi(val), 1, 64);
            else if (name == "CPuct") cfg.c_puct = std::stoi(val) / 100.0f;
            else if (name == "FpuReduction") cfg.fpu_reduction = std::stoi(val) / 100.0f;
            else if (name == "Contempt") cfg.contempt = std::stoi(val) / 100.0f;
            else if (name == "MoveOverhead") move_overhead_ms = std::max(0, std::stoi(val));
            else if (name == "ReuseTree") cfg.reuse_tree = (val == "true" || val == "1");
        } else if (cmd == "position") {
            join_search();
            std::string sub;
            iss >> sub;
            std::string new_fen = chess::constants::STARTPOS;
            std::vector<std::string> move_strs;

            if (sub == "startpos") {
                std::string next;
                if (iss >> next && next == "moves") {
                    while (iss >> next) move_strs.push_back(next);
                }
            } else if (sub == "fen") {
                std::string part;
                new_fen.clear();
                while (iss >> part && part != "moves") {
                    if (!new_fen.empty()) new_fen += " ";
                    new_fen += part;
                }
                if (part == "moves") {
                    while (iss >> part) move_strs.push_back(part);
                }
            }

            chess::Board new_board(new_fen);
            std::vector<chess::Move> new_moves;
            new_moves.reserve(move_strs.size());
            for (const auto& ms : move_strs) {
                chess::Move mv = chess::uci::uciToMove(new_board, ms);
                new_board.makeMove(mv);
                new_moves.push_back(mv);
            }

            // Subtree reuse when extending the previous game trajectory
            bool extended = (new_fen == base_fen) && (new_moves.size() >= history_moves.size());
            if (extended) {
                for (size_t i = 0; i < history_moves.size(); ++i) {
                    if (new_moves[i] != history_moves[i]) { extended = false; break; }
                }
            }
            if (extended && cfg.reuse_tree) {
                std::vector<chess::Move> delta(new_moves.begin() + history_moves.size(), new_moves.end());
                searcher.advance_root_by_moves(board, delta);
            } else {
                searcher.clear_tree();
            }

            board = std::move(new_board);
            base_fen = std::move(new_fen);
            history_moves = std::move(new_moves);
        } else if (cmd == "go") {
            join_search();
            salmon::SearchConfig go_cfg = cfg;
            int movetime_ms = 0;
            int wtime = -1, btime = -1, winc = 0, binc = 0, movestogo = 30;
            bool infinite = false;

            std::string tok;
            while (iss >> tok) {
                if (tok == "nodes" && (iss >> tok)) {
                    go_cfg.nodes = std::max(1, std::stoi(tok));
                    if (go_cfg.nodes > 1) go_cfg.rerank_top_k = 0;
                } else if (tok == "movetime" && (iss >> tok)) {
                    movetime_ms = std::max(1, std::stoi(tok));
                    go_cfg.nodes = 10000000;
                } else if (tok == "wtime" && (iss >> tok)) wtime = std::stoi(tok);
                else if (tok == "btime" && (iss >> tok)) btime = std::stoi(tok);
                else if (tok == "winc" && (iss >> tok)) winc = std::stoi(tok);
                else if (tok == "binc" && (iss >> tok)) binc = std::stoi(tok);
                else if (tok == "movestogo" && (iss >> tok)) movestogo = std::max(1, std::stoi(tok));
                else if (tok == "infinite") { infinite = true; go_cfg.nodes = 100000000; }
            }

            if (movetime_ms == 0 && !infinite && (wtime >= 0 || btime >= 0)) {
                int rem = (board.sideToMove() == chess::Color::WHITE) ? wtime : btime;
                int inc = (board.sideToMove() == chess::Color::WHITE) ? winc : binc;
                if (rem >= 0) {
                    int budget = rem / std::max(15, movestogo) + static_cast<int>(0.7 * inc) - move_overhead_ms;
                    movetime_ms = std::clamp(budget, 15, std::max(15, rem / 3));
                    go_cfg.nodes = 10000000;
                }
            }

            stop_flag.store(false, std::memory_order_relaxed);
            chess::Board search_board = board;
            search_thread = std::thread([&, search_board, go_cfg, movetime_ms]() {
                auto res = searcher.search(search_board, go_cfg, movetime_ms, &stop_flag, true);
                const int cp = salmon::PUCTSearcher::win_prob_to_cp(res.win_prob);
                const int64_t nps = static_cast<int64_t>(res.nodes_done * 1000.0 / std::max(1.0, res.elapsed_ms));
                std::cout << "info depth " << res.max_depth << " nodes " << res.nodes_done
                          << " nps " << nps << " time " << static_cast<int64_t>(res.elapsed_ms)
                          << " score cp " << cp << " wdl "
                          << static_cast<int>(res.wdl[0] * 1000) << " "
                          << static_cast<int>(res.wdl[1] * 1000) << " "
                          << static_cast<int>(res.wdl[2] * 1000) << " pv";
                for (const auto& mv : res.pv) std::cout << " " << chess::uci::moveToUci(mv);
                std::cout << "\nbestmove " << chess::uci::moveToUci(res.best_move) << std::endl;
            });
        } else if (cmd == "stop") {
            join_search();
        } else if (cmd == "quit") {
            join_search();
            break;
        }
    }

    join_search();
    return 0;
}
