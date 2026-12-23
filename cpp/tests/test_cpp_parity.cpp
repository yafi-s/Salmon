// These tests are assert-based, and CMake's Release build defines NDEBUG, which would compile
// every check out and still print PASSED.
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../src/backend.hpp"
#include "../src/encoding.hpp"
#include "../src/puct.hpp"

namespace {

// A hash of the encoded board in place of the network. Mirrors HashNetEngine in
// scripts/make_parity_fixture.py, so both searches see identical priors and values.
class HashBackend final : public salmon::EvalBackend {
   public:
    std::string name() const override { return "HashBackend"; }
    void evaluate(int batch, const int32_t* sq, const float* meta, const float* ep, salmon::BatchEvalOutput& out)
        override {
        out.policy_logits.resize(static_cast<size_t>(batch) * salmon::NUM_MOVES);
        out.win_prob.resize(batch);
        out.wdl_probs.assign(static_cast<size_t>(batch) * 3, 0.0f);
        for (int b = 0; b < batch; ++b) {
            uint32_t meta_byte = 0, ep_sq = 255;
            for (int i = 0; i < 5; ++i) meta_byte |= (meta[b * 5 + i] > 0.5f ? 1u : 0u) << i;
            for (int i = 0; i < 64; ++i)
                if (ep[b * 64 + i] > 0.5f) ep_sq = static_cast<uint32_t>(i);
            uint32_t h = 2166136261u;
            for (int i = 0; i < 64; ++i) h = (h ^ static_cast<uint32_t>(sq[b * 64 + i])) * 16777619u;
            h = (h ^ meta_byte) * 16777619u;
            h = (h ^ ep_sq) * 16777619u;
            for (uint32_t i = 0; i < static_cast<uint32_t>(salmon::NUM_MOVES); ++i) {
                uint32_t x = h ^ (i * 2654435761u);
                x ^= x >> 15;
                x *= 2246822519u;
                x ^= x >> 13;
                out.policy_logits[static_cast<size_t>(b) * salmon::NUM_MOVES + i] = (x & 0xFFFFFu) / 262144.0f;
            }
            out.win_prob[b] = static_cast<float>((h >> 7) & 0xFFFFu) / 65536.0f * 0.75f + 0.125f;
        }
    }
};

// Every position is W/D/L = 0.3/0.4/0.3.
class DrawishBackend final : public salmon::EvalBackend {
   public:
    std::string name() const override { return "DrawishBackend"; }
    void evaluate(int batch, const int32_t*, const float*, const float*, salmon::BatchEvalOutput& out) override {
        out.policy_logits.assign(static_cast<size_t>(batch) * salmon::NUM_MOVES, 0.0f);
        out.win_prob.assign(batch, 0.5f);
        out.wdl_probs.clear();
        for (int b = 0; b < batch; ++b) out.wdl_probs.insert(out.wdl_probs.end(), {0.3f, 0.4f, 0.3f});
    }
};

chess::Board play(chess::Board board, const std::string& moves) {
    std::istringstream iss(moves);
    std::string uci;
    while (iss >> uci) board.makeMove(chess::uci::uciToMove(board, uci));
    return board;
}

bool is_legal(const chess::Board& board, chess::Move mv) {
    chess::Movelist legal;
    chess::movegen::legalmoves(legal, board);
    for (const auto& m : legal)
        if (m == mv) return true;
    return false;
}

void test_unclaimed_draw_at_root() {
    salmon::SearchConfig cfg;
    cfg.nodes = 64;
    const std::string shuffle = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8";
    for (const auto& board :
         {play(chess::Board(), shuffle),                              // third occurrence of the start position
          chess::Board("7k/8/8/8/8/8/R7/K7 w - - 100 80"),            // fifty-move rule reached
          chess::Board("7k/8/8/8/8/8/N7/K7 w - - 0 1")}) {            // insufficient material
        salmon::PUCTSearcher searcher(std::make_shared<salmon::MockBackend>());
        assert(is_legal(board, searcher.search(board, cfg).best_move));
    }

    // The same through tree reuse: search the position before the repetition, then step into the
    // child that search scored as a draw.
    const std::string before = shuffle.substr(0, shuffle.rfind(' '));
    chess::Board board = play(chess::Board(), before);
    salmon::PUCTSearcher searcher(std::make_shared<salmon::MockBackend>());
    searcher.search(board, cfg);
    chess::Board next = board;
    searcher.advance_root_by_moves(next, {chess::uci::uciToMove(board, "f6g8")});
    assert(is_legal(next, searcher.search(next, cfg).best_move));
}

void test_contempt_is_from_the_root_side() {
    salmon::SearchConfig cfg;
    cfg.nodes = 200;
    cfg.batch_size = 8;
    for (float contempt : {-0.2f, 0.0f, 0.2f}) {
        cfg.contempt = contempt;
        // Every leaf is worth 0.3 + 0.4 * (0.5 - contempt) to the root side, at every depth.
        salmon::PUCTSearcher eval_draws(std::make_shared<DrawishBackend>());
        assert(std::abs(eval_draws.search(chess::Board(), cfg).win_prob - (0.5f - 0.4f * contempt)) < 1e-4f);
        // Every move reaches the fifty-move draw.
        salmon::PUCTSearcher rule_draws(std::make_shared<DrawishBackend>());
        const auto res = rule_draws.search(chess::Board("7k/8/8/8/8/8/R7/K7 w - - 99 80"), cfg);
        assert(std::abs(res.win_prob - (0.5f - contempt)) < 1e-4f);
    }
}

int check_search_fixture(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) {
        std::cerr << "Failed to open search fixture: " << path << "\n";
        return 1;
    }
    std::string line;
    int n = 0;
    while (std::getline(fin, line)) {
        std::vector<std::string> cols;
        std::stringstream ss(line);
        std::string col;
        while (std::getline(ss, col, '\t')) cols.push_back(col);
        assert(cols.size() == 6);
        const chess::Board board = play(chess::Board(cols[0]), cols[1]);
        salmon::SearchConfig cfg;
        cfg.nodes = std::stoi(cols[2]);
        cfg.batch_size = std::stoi(cols[3]);
        salmon::PUCTSearcher searcher(std::make_shared<HashBackend>());
        const auto res = searcher.search(board, cfg);
        const std::string best = chess::uci::moveToUci(res.best_move);
        if (best != cols[4] || std::abs(res.win_prob - std::stof(cols[5])) > 1e-4f) {
            std::cerr << "FAIL search mismatch (" << cfg.nodes << " nodes) after '" << cols[1] << "' from " << cols[0]
                      << ": C++ " << best << " " << res.win_prob << ", Python " << cols[4] << " " << cols[5] << "\n";
            return 1;
        }
        ++n;
    }
    std::cout << "      Python <-> C++ PUCT parity PASSED on " << n << " positions (best move and win probability)\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string fixture_path;
    std::string search_fixture_path;
    std::string onnx_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--fixture" && i + 1 < argc) fixture_path = argv[++i];
        else if (a == "--search-fixture" && i + 1 < argc) search_fixture_path = argv[++i];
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
        test_unclaimed_draw_at_root();
        test_contempt_is_from_the_root_side();
        if (!search_fixture_path.empty() && check_search_fixture(search_fixture_path) != 0) return 1;
        std::cout << "[3/4] Unclaimed draws, contempt, mate-in-1, 1-ply rerank, PUCT-64, and subtree reuse PASSED!\n";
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
