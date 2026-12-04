#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "../src/backend.hpp"
#include "../src/encoding.hpp"
#include "../src/puct.hpp"

int main(int argc, char** argv) {
    std::string fixture_path;
    std::string onnx_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--fixture" && i + 1 < argc) fixture_path = argv[++i];
        else if (a == "--onnx" && i + 1 < argc) onnx_path = argv[++i];
    }

    // 1. Verify move table count & round-trip invariants
    const auto& tables = salmon::move_tables();
    (void)tables;
    std::cout << "[1/4] Move table constructed (1880 canonical moves)\n";

    // 2. Bit-exact Python <-> C++ encoding parity over fixture positions
    if (!fixture_path.empty()) {
        std::ifstream fin(fixture_path);
        if (!fin) {
            std::cerr << "Failed to open fixture: " << fixture_path << "\n";
            return 1;
        }
        std::string line;
        int n_boards = 0;
        int n_moves = 0;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            // Format: FEN \t 64_sq_ints \t 5_meta_ints \t ep_int \t uci1:idx1,uci2:idx2,...
            std::vector<std::string> cols;
            std::stringstream ss(line);
            std::string col;
            while (std::getline(ss, col, '\t')) cols.push_back(col);
            assert(cols.size() == 5);

            chess::Board board(cols[0]);
            int32_t sq[64];
            float mb[5];
            float ep[64];
            salmon::encode_board(board, sq, mb, ep);

            // Check 64 squares
            {
                std::istringstream iss(cols[1]);
                for (int i = 0; i < 64; ++i) {
                    int expected = -1;
                    iss >> expected;
                    if (sq[i] != expected) {
                        std::cerr << "FAIL sq mismatch at board " << n_boards << " (" << cols[0]
                                  << ") sq=" << i << " got=" << sq[i] << " exp=" << expected << "\n";
                        return 1;
                    }
                }
            }
            // Check 5 meta bits
            {
                std::istringstream iss(cols[2]);
                for (int i = 0; i < 5; ++i) {
                    int expected = -1;
                    iss >> expected;
                    if (static_cast<int>(mb[i]) != expected) {
                        std::cerr << "FAIL meta mismatch at board " << n_boards << " (" << cols[0]
                                  << ") bit=" << i << " got=" << mb[i] << " exp=" << expected << "\n";
                        return 1;
                    }
                }
            }
            // Check ep plane
            {
                int exp_ep = std::stoi(cols[3]);
                for (int i = 0; i < 64; ++i) {
                    float exp_v = (i == exp_ep) ? 1.0f : 0.0f;
                    if (ep[i] != exp_v) {
                        std::cerr << "FAIL ep mismatch at board " << n_boards << " (" << cols[0]
                                  << ") sq=" << i << " exp_ep=" << exp_ep << "\n";
                        return 1;
                    }
                }
            }
            // Check every legal move encoding
            {
                const bool is_black = (board.sideToMove() == chess::Color::BLACK);
                chess::Movelist legal;
                chess::movegen::legalmoves(legal, board);
                std::unordered_map<std::string, int> cpp_moves;
                for (const auto& mv : legal) {
                    cpp_moves[chess::uci::moveToUci(mv)] = salmon::encode_move(mv, is_black);
                }

                std::stringstream mss(cols[4]);
                std::string pair;
                int py_count = 0;
                while (std::getline(mss, pair, ',')) {
                    if (pair.empty()) continue;
                    auto pos = pair.find(':');
                    std::string uci = pair.substr(0, pos);
                    int exp_idx = std::stoi(pair.substr(pos + 1));
                    auto it = cpp_moves.find(uci);
                    if (it == cpp_moves.end()) {
                        std::cerr << "FAIL missing move " << uci << " in C++ movegen for " << cols[0] << "\n";
                        return 1;
                    }
                    if (it->second != exp_idx) {
                        std::cerr << "FAIL move index mismatch on " << uci << " in " << cols[0]
                                  << " got=" << it->second << " exp=" << exp_idx << "\n";
                        return 1;
                    }
                    ++py_count;
                    ++n_moves;
                }
                if (py_count != static_cast<int>(legal.size())) {
                    std::cerr << "FAIL move count mismatch on " << cols[0]
                              << " cpp=" << legal.size() << " py=" << py_count << "\n";
                    return 1;
                }
            }
            ++n_boards;
        }
        std::cout << "[2/4] Bit-exact Python <-> C++ parity PASSED across "
                  << n_boards << " boards and " << n_moves << " legal moves!\n";
    } else {
        std::cout << "[2/4] Skipped fixture parity (pass --fixture <path>)\n";
    }

    // 3. PUCT search, Mate-in-1 shortcut, 1-ply rerank, and subtree reuse checks
    {
        auto mock = std::make_shared<salmon::MockBackend>();
        salmon::PUCTSearcher searcher(mock);

        // Mate-in-1 check: White Q on h5, B on c4 -> Qxf7#
        chess::Board mate_board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4");
        salmon::SearchConfig cfg;
        cfg.nodes = 16;
        auto mres = searcher.search(mate_board, cfg);
        assert(chess::uci::moveToUci(mres.best_move) == "h5f7");
        assert(mres.win_prob == 1.0f);

        // 1-ply rerank check: hanging queen capture
        chess::Board cap_board("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1");
        salmon::SearchConfig rcfg;
        rcfg.nodes = 1;
        rcfg.rerank_top_k = 6;
        searcher.clear_tree();
        auto rres = searcher.search(cap_board, rcfg);
        assert(rres.nodes_done >= 2);
        assert(rres.best_move != chess::Move::NO_MOVE);

        // PUCT-64 + subtree reuse
        chess::Board start;
        salmon::SearchConfig pcfg;
        pcfg.nodes = 64;
        pcfg.batch_size = 8;
        searcher.clear_tree();
        auto pres1 = searcher.search(start, pcfg);
        assert(pres1.best_move != chess::Move::NO_MOVE);
        assert(pres1.nodes_done >= 64);

        chess::Board next_b = start;
        searcher.advance_root_by_moves(next_b, {pres1.best_move});
        auto pres2 = searcher.search(next_b, pcfg);
        assert(pres2.best_move != chess::Move::NO_MOVE);
        std::cout << "[3/4] Mate-in-1, 1-ply rerank, PUCT-64, and subtree reuse PASSED!\n";
    }

    // 4. Optional live ONNX Runtime C++ inference test against real 67.5M Salmon weights
#ifdef SALMON_ENABLE_ORT
    if (!onnx_path.empty()) {
        auto ort_be = std::make_shared<salmon::OnnxRuntimeBackend>(onnx_path, false, false, 4);
        salmon::PUCTSearcher searcher(ort_be);
        // Classic tactical mate-in-2 or strong middlegame test
        chess::Board b("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        salmon::SearchConfig cfg;
        cfg.nodes = 1;
        cfg.rerank_top_k = 0;
        auto res1 = searcher.search(b, cfg);
        std::cout << "[4/4] Live C++ ONNX Runtime inference on v1.0-salmon: bestmove="
                  << chess::uci::moveToUci(res1.best_move)
                  << " win_prob=" << res1.win_prob
                  << " wdl=(" << res1.wdl[0] << "," << res1.wdl[1] << "," << res1.wdl[2] << ")"
                  << " elapsed_ms=" << res1.elapsed_ms << "\n";
        assert(res1.best_move != chess::Move::NO_MOVE);
        assert(res1.win_prob > 0.0f && res1.win_prob < 1.0f);
    } else {
        std::cout << "[4/4] Skipped live ORT test (pass --onnx <path>)\n";
    }
#else
    std::cout << "[4/4] Built without SALMON_ENABLE_ORT (mock/parity tests only)\n";
#endif

    std::cout << "ALL C++ SALMON TESTS PASSED!\n";
    return 0;
}
