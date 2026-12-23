#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backend.hpp"
#include "encoding.hpp"

namespace salmon {

struct SearchConfig {
    int nodes = 64;
    int rerank_top_k = 0;        // When nodes == 1 and rerank_top_k > 1, runs single-batch 1-ply value rerank!
    int batch_size = 16;         // GPU leaf batch size (16-32 ideal on RTX 3070 for >=256 nodes; 4-8 for <=64)
    float c_puct = 1.75f;
    float c_puct_base = 19652.0f;
    float fpu_reduction = 0.20f;
    float contempt = 0.0f;       // A draw scores 0.5 - contempt for the side to move at the root (in [-0.3, 0.3])
    bool reuse_tree = true;
    size_t max_cache_entries = 131072;
};

struct SearchResult {
    chess::Move best_move = chess::Move::NO_MOVE;
    float win_prob = 0.5f;
    float wdl[3] = {0.0f, 1.0f, 0.0f};
    int nodes_done = 0;
    int max_depth = 1;
    std::vector<chess::Move> pv;
    double elapsed_ms = 0.0;
};

struct PUCTNode {
    chess::Move move = chess::Move::NO_MOVE;
    float prior = 0.0f;
    int visits = 0;
    double value_sum = 0.0;
    float wdl[3] = {0.0f, 1.0f, 0.0f};
    bool expanded = false;
    bool has_terminal = false;
    float terminal_value = 0.5f;  // From THIS node's side-to-move POV
    std::vector<std::unique_ptr<PUCTNode>> children;

    double q_value() const { return visits > 0 ? (value_sum / visits) : 0.5; }
};

struct CachedEval {
    float win_prob = 0.5f;
    float wdl[3] = {0.0f, 1.0f, 0.0f};
    std::vector<std::pair<uint16_t, float>> move_priors;  // (raw Move bits, prior prob)
};

class PUCTSearcher {
   public:
    explicit PUCTSearcher(std::shared_ptr<EvalBackend> backend) : backend_(std::move(backend)) {}

    void clear_tree() {
        root_.reset();
        root_hash_ = 0;
        cache_.clear();
    }

    // Attempt to reuse an existing subtree when the board matches root or a depth-1/2 child
    bool try_reuse_root(const chess::Board& board) {
        const uint64_t h = board.hash();
        if (!root_) return false;
        if (h == root_hash_) return true;
        for (auto& ch : root_->children) {
            // Check 1-ply match by scanning root children's hashes isn't stored; keep clean exact hash check
            (void)ch;
        }
        return false;
    }

    void advance_root_by_moves(chess::Board& prev_board, const std::vector<chess::Move>& delta_moves) {
        if (!root_) return;
        for (const auto& mv : delta_moves) {
            std::unique_ptr<PUCTNode> next_root;
            for (auto& ch : root_->children) {
                if (ch->move == mv) {
                    next_root = std::move(ch);
                    break;
                }
            }
            prev_board.makeMove(mv);
            if (!next_root) {
                root_.reset();
                root_hash_ = 0;
                return;
            }
            root_ = std::move(next_root);
            root_hash_ = prev_board.hash();
        }
    }

    SearchResult search(
        const chess::Board& root_board,
        const SearchConfig& cfg,
        int movetime_ms = 0,
        const std::atomic<bool>* stop_flag = nullptr,
        bool uci_info = false
    ) {
        const auto t_start = std::chrono::steady_clock::now();
        SearchResult res;

        chess::Movelist root_legal;
        chess::movegen::legalmoves(root_legal, root_board);
        if (root_legal.empty()) return res;
        if (root_legal.size() == 1) {
            res.best_move = root_legal[0];
            res.nodes_done = 1;
            return res;
        }

        // Instant mate-in-1 root shortcut (never waste search on mate-in-1!)
        {
            chess::Board tmp = root_board;
            for (const auto& mv : root_legal) {
                tmp.makeMove(mv);
                auto [reason, gres] = tmp.isGameOver();
                tmp.unmakeMove(mv);
                if (reason == chess::GameResultReason::CHECKMATE) {
                    res.best_move = mv;
                    res.win_prob = 1.0f;
                    res.wdl[0] = 1.0f;
                    res.wdl[1] = 0.0f;
                    res.wdl[2] = 0.0f;
                    res.nodes_done = 1;
                    res.pv = {mv};
                    return res;
                }
            }
        }

        // Mode A: Pure 1-Pass or Single-Batch 1-Ply Top-K Value Rerank
        if (cfg.nodes <= 1 && movetime_ms <= 0) {
            return run_single_or_rerank(root_board, root_legal, cfg, t_start);
        }

        // Mode B: Batched GPU PUCT Tree Search
        // A reused node that was scored as a draw inside the previous tree has no children to choose from.
        if (!cfg.reuse_tree || !root_ || root_hash_ != root_board.hash() || root_->has_terminal) {
            root_ = std::make_unique<PUCTNode>();
            root_->prior = 1.0f;
            root_hash_ = root_board.hash();
        }

        if (!root_->expanded) {
            std::vector<PendingLeaf> init{{root_.get(), root_board, {root_.get()}}};
            expand_batch(init, cfg);
        }

        int nodes_done = std::max(1, root_->visits);
        const int target_nodes = (movetime_ms > 0 && cfg.nodes <= 1) ? 10000000 : cfg.nodes;
        const int eff_batch = std::min(cfg.batch_size, (target_nodes <= 64) ? 4 : cfg.batch_size);
        int max_depth = 1;
        auto last_info_time = t_start;

        while (nodes_done < target_nodes) {
            if (stop_flag && stop_flag->load(std::memory_order_relaxed)) break;
            if (movetime_ms > 0) {
                auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - t_start
                               )
                                   .count();
                if (elapsed >= movetime_ms) break;
            }

            const int cur_batch = std::min(eff_batch, target_nodes - nodes_done);
            std::vector<PendingLeaf> pending;
            pending.reserve(cur_batch);

            for (int b = 0; b < cur_batch; ++b) {
                PUCTNode* node = root_.get();
                chess::Board board = root_board;
                std::vector<PUCTNode*> path;
                path.reserve(32);
                path.push_back(node);

                while (node->expanded && !node->children.empty() && !node->has_terminal) {
                    const float sqrt_n = std::sqrt(static_cast<float>(std::max(1, node->visits)));
                    const float c_eff =
                        cfg.c_puct + std::log((static_cast<float>(node->visits) + cfg.c_puct_base + 1.0f) / cfg.c_puct_base);
                    // Corrected FPU: node->q_value() is already from node's side-to-move POV
                    const float fpu = std::max(0.0f, static_cast<float>(node->q_value()) - cfg.fpu_reduction);

                    float best_score = -1e9f;
                    PUCTNode* best_ch = nullptr;
                    for (auto& ch_ptr : node->children) {
                        PUCTNode* ch = ch_ptr.get();
                        const float q_ours = (ch->visits > 0) ? static_cast<float>(1.0 - ch->q_value()) : fpu;
                        const float u = c_eff * ch->prior * sqrt_n / (1.0f + static_cast<float>(ch->visits));
                        const float sc = q_ours + u;
                        if (sc > best_score) {
                            best_score = sc;
                            best_ch = ch;
                        }
                    }
                    if (!best_ch) break;
                    board.makeMove(best_ch->move);
                    node = best_ch;
                    path.push_back(node);
                }

                if (static_cast<int>(path.size()) > max_depth) {
                    max_depth = static_cast<int>(path.size());
                }

                // Neutral virtual loss (encourages batch diversity without flipping minimax sign)
                for (size_t i = 1; i < path.size(); ++i) {
                    path[i]->visits += 1;
                    path[i]->value_sum += 0.5;
                }
                pending.push_back(PendingLeaf{node, std::move(board), std::move(path)});
            }

            // Undo virtual loss right before actual backprop
            for (auto& leaf : pending) {
                for (size_t i = 1; i < leaf.path.size(); ++i) {
                    leaf.path[i]->visits -= 1;
                    leaf.path[i]->value_sum -= 0.5;
                }
            }

            expand_batch(pending, cfg);
            nodes_done += cur_batch;

            if (uci_info) {
                auto now = std::chrono::steady_clock::now();
                auto since = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_info_time).count();
                if (since >= 250) {
                    emit_uci_info(nodes_done, max_depth, t_start);
                    last_info_time = now;
                }
            }
        }

        // Select child with highest visits (tie-broken by highest Q)
        PUCTNode* best_ch = nullptr;
        for (auto& ch_ptr : root_->children) {
            PUCTNode* ch = ch_ptr.get();
            if (!best_ch || ch->visits > best_ch->visits ||
                (ch->visits == best_ch->visits && (1.0 - ch->q_value()) > (1.0 - best_ch->q_value()))) {
                best_ch = ch;
            }
        }

        auto t_end = std::chrono::steady_clock::now();
        res.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        res.nodes_done = nodes_done;
        res.max_depth = max_depth;
        if (best_ch) {
            res.best_move = best_ch->move;
            res.win_prob = static_cast<float>(best_ch->visits > 0 ? (1.0 - best_ch->q_value()) : root_->q_value());
            res.wdl[0] = best_ch->wdl[2];
            res.wdl[1] = best_ch->wdl[1];
            res.wdl[2] = best_ch->wdl[0];
            res.pv = extract_pv();
        }
        return res;
    }

    static int win_prob_to_cp(float wp) {
        const double w = std::clamp(static_cast<double>(wp), 1e-5, 1.0 - 1e-5);
        return static_cast<int>(std::llround(std::log(w / (1.0 - w)) / 0.00368208));
    }

   private:
    struct PendingLeaf {
        PUCTNode* node;
        chess::Board board;
        std::vector<PUCTNode*> path;
    };

    // Draw score from the leaf's side to move. Contempt belongs to the root side, so its sign flips
    // on every other ply (path[0] is the root).
    static float draw_score(const std::vector<PUCTNode*>& path, float contempt) {
        const bool root_side_to_move = (path.size() % 2) == 1;
        return root_side_to_move ? 0.5f - contempt : 0.5f + contempt;
    }

    static float adjust_value_with_contempt(
        float wp, const float wdl[3], const std::vector<PUCTNode*>& path, float contempt
    ) {
        if (std::abs(contempt) < 1e-5f) return wp;
        float adj = wdl[0] + draw_score(path, contempt) * wdl[1];
        return std::clamp(adj, 0.0f, 1.0f);
    }

    static bool check_terminal(const chess::Board& b, float& out_val_stm, float draw_val = 0.5f) {
        auto [reason, gres] = b.isGameOver();
        if (gres == chess::GameResult::NONE) return false;
        if (reason == chess::GameResultReason::CHECKMATE) {
            out_val_stm = 0.0f;  // Side to move is checkmated
        } else {
            out_val_stm = draw_val;  // Stalemate, repetition, 50-move, insufficient material
        }
        return true;
    }

    static void backprop(const std::vector<PUCTNode*>& path, float val) {
        double v = static_cast<double>(val);
        for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
            path[i]->visits += 1;
            path[i]->value_sum += v;
            v = 1.0 - v;
        }
    }

    SearchResult run_single_or_rerank(
        const chess::Board& root_board,
        const chess::Movelist& legal,
        const SearchConfig& cfg,
        std::chrono::steady_clock::time_point t_start
    ) {
        SearchResult res;
        std::vector<int32_t> sq(64);
        std::vector<float> mb(5);
        std::vector<float> ep(64);
        encode_board(root_board, sq.data(), mb.data(), ep.data());

        BatchEvalOutput out;
        backend_->evaluate(1, sq.data(), mb.data(), ep.data(), out);

        const bool is_black = (root_board.sideToMove() == chess::Color::BLACK);
        std::vector<std::pair<float, chess::Move>> scored;
        scored.reserve(legal.size());
        float max_l = -1e9f;
        for (const auto& mv : legal) {
            int idx = encode_move(mv, is_black);
            float l = (idx >= 0 && idx < NUM_MOVES) ? out.policy_logits[idx] : -1e9f;
            if (l > max_l) max_l = l;
            scored.emplace_back(l, mv);
        }

        // Softmax over legal moves
        float sum_e = 0.0f;
        for (auto& p : scored) {
            p.first = std::exp(p.first - max_l);
            sum_e += p.first;
        }
        for (auto& p : scored) p.first /= std::max(sum_e, 1e-12f);

        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        res.wdl[0] = out.wdl_probs[0];
        res.wdl[1] = out.wdl_probs[1];
        res.wdl[2] = out.wdl_probs[2];
        res.win_prob = out.win_prob[0];
        res.nodes_done = 1;

        if (cfg.rerank_top_k > 1 && scored.size() > 1) {
            const int K = std::min(cfg.rerank_top_k, static_cast<int>(scored.size()));
            std::vector<float> cand_wps(K, 0.5f);
            std::vector<int> eval_slots;
            std::vector<int32_t> c_sq;
            std::vector<float> c_mb;
            std::vector<float> c_ep;

            for (int k = 0; k < K; ++k) {
                chess::Board b2 = root_board;
                b2.makeMove(scored[k].second);
                float tv = 0.5f;
                if (check_terminal(b2, tv)) {
                    cand_wps[k] = 1.0f - tv;
                } else {
                    const size_t pos = eval_slots.size();
                    eval_slots.push_back(k);
                    c_sq.resize((pos + 1) * 64);
                    c_mb.resize((pos + 1) * 5);
                    c_ep.resize((pos + 1) * 64);
                    encode_board(b2, c_sq.data() + pos * 64, c_mb.data() + pos * 5, c_ep.data() + pos * 64);
                }
            }

            if (!eval_slots.empty()) {
                BatchEvalOutput c_out;
                backend_->evaluate(static_cast<int>(eval_slots.size()), c_sq.data(), c_mb.data(), c_ep.data(), c_out);
                for (size_t i = 0; i < eval_slots.size(); ++i) {
                    cand_wps[eval_slots[i]] = 1.0f - c_out.win_prob[i];
                }
                res.nodes_done = 1 + static_cast<int>(eval_slots.size());
            }

            int best_k = 0;
            float best_blend = -1e9f;
            for (int k = 0; k < K; ++k) {
                float blend = cand_wps[k] + 0.02f * scored[k].first;
                if (blend > best_blend) {
                    best_blend = blend;
                    best_k = k;
                }
            }
            res.best_move = scored[best_k].second;
            res.win_prob = cand_wps[best_k];
        } else {
            res.best_move = scored[0].second;
        }

        res.pv = {res.best_move};
        res.elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        return res;
    }

    void expand_batch(std::vector<PendingLeaf>& leaves, const SearchConfig& cfg) {
        std::vector<size_t> to_eval;
        std::vector<uint64_t> to_eval_hashes;
        to_eval.reserve(leaves.size());
        to_eval_hashes.reserve(leaves.size());

        for (size_t i = 0; i < leaves.size(); ++i) {
            auto& leaf = leaves[i];
            float tv = 0.5f;
            // The root has legal moves, so it is always searched: the game may continue past an
            // unclaimed draw, and UCI still needs a legal bestmove.
            if (leaf.node != root_.get() && check_terminal(leaf.board, tv, draw_score(leaf.path, cfg.contempt))) {
                leaf.node->has_terminal = true;
                leaf.node->terminal_value = tv;
                leaf.node->expanded = true;
                backprop(leaf.path, tv);
                continue;
            }

            const uint64_t h = leaf.board.hash();
            auto it = cache_.find(h);
            if (it != cache_.end()) {
                const auto& ce = it->second;
                if (!leaf.node->expanded) {
                    leaf.node->children.reserve(ce.move_priors.size());
                    for (const auto& [mv_bits, pr] : ce.move_priors) {
                        auto ch = std::make_unique<PUCTNode>();
                        ch->move = chess::Move(mv_bits);
                        ch->prior = pr;
                        leaf.node->children.push_back(std::move(ch));
                    }
                    leaf.node->wdl[0] = ce.wdl[0];
                    leaf.node->wdl[1] = ce.wdl[1];
                    leaf.node->wdl[2] = ce.wdl[2];
                    leaf.node->expanded = true;
                }
                backprop(leaf.path, adjust_value_with_contempt(ce.win_prob, ce.wdl, leaf.path, cfg.contempt));
            } else {
                to_eval.push_back(i);
                to_eval_hashes.push_back(h);
            }
        }

        if (to_eval.empty()) return;

        const int B = static_cast<int>(to_eval.size());
        std::vector<int32_t> sq(static_cast<size_t>(B) * 64);
        std::vector<float> mb(static_cast<size_t>(B) * 5);
        std::vector<float> ep(static_cast<size_t>(B) * 64);

        for (int b = 0; b < B; ++b) {
            encode_board(leaves[to_eval[b]].board, sq.data() + b * 64, mb.data() + b * 5, ep.data() + b * 64);
        }

        BatchEvalOutput out;
        backend_->evaluate(B, sq.data(), mb.data(), ep.data(), out);

        for (int b = 0; b < B; ++b) {
            auto& leaf = leaves[to_eval[b]];
            const float* pol = out.policy_logits.data() + static_cast<size_t>(b) * NUM_MOVES;
            const float wp = out.win_prob[b];
            const float wdl[3] = {out.wdl_probs[b * 3], out.wdl_probs[b * 3 + 1], out.wdl_probs[b * 3 + 2]};

            chess::Movelist legal;
            chess::movegen::legalmoves(legal, leaf.board);
            const bool is_black = (leaf.board.sideToMove() == chess::Color::BLACK);

            std::vector<float> raw_l(legal.size());
            float max_l = -1e9f;
            for (int k = 0; k < legal.size(); ++k) {
                int idx = encode_move(legal[k], is_black);
                float l = (idx >= 0 && idx < NUM_MOVES) ? pol[idx] : -1e9f;
                raw_l[k] = l;
                if (l > max_l) max_l = l;
            }
            float sum_e = 0.0f;
            for (int k = 0; k < legal.size(); ++k) {
                raw_l[k] = std::exp(raw_l[k] - max_l);
                sum_e += raw_l[k];
            }
            const float inv_s = 1.0f / std::max(sum_e, 1e-12f);

            CachedEval ce;
            ce.win_prob = wp;
            ce.wdl[0] = wdl[0];
            ce.wdl[1] = wdl[1];
            ce.wdl[2] = wdl[2];
            ce.move_priors.reserve(legal.size());

            if (!leaf.node->expanded) {
                leaf.node->children.reserve(legal.size());
                for (int k = 0; k < legal.size(); ++k) {
                    const float pr = raw_l[k] * inv_s;
                    ce.move_priors.emplace_back(legal[k].move(), pr);
                    auto ch = std::make_unique<PUCTNode>();
                    ch->move = legal[k];
                    ch->prior = pr;
                    leaf.node->children.push_back(std::move(ch));
                }
                leaf.node->wdl[0] = wdl[0];
                leaf.node->wdl[1] = wdl[1];
                leaf.node->wdl[2] = wdl[2];
                leaf.node->expanded = true;
            } else {
                for (int k = 0; k < legal.size(); ++k) {
                    ce.move_priors.emplace_back(legal[k].move(), raw_l[k] * inv_s);
                }
            }

            if (cache_.size() < cfg.max_cache_entries) {
                cache_.emplace(to_eval_hashes[b], std::move(ce));
            }
            backprop(leaf.path, adjust_value_with_contempt(wp, wdl, leaf.path, cfg.contempt));
        }
    }

    std::vector<chess::Move> extract_pv() const {
        std::vector<chess::Move> pv;
        const PUCTNode* cur = root_.get();
        for (int d = 0; d < 16 && cur && !cur->children.empty(); ++d) {
            const PUCTNode* best = nullptr;
            for (const auto& ch : cur->children) {
                if (!best || ch->visits > best->visits) best = ch.get();
            }
            if (!best || best->visits == 0) break;
            pv.push_back(best->move);
            cur = best;
        }
        return pv;
    }

    void emit_uci_info(int nodes, int max_depth, std::chrono::steady_clock::time_point t_start) const {
        auto pv = extract_pv();
        if (pv.empty()) return;
        const PUCTNode* best = nullptr;
        for (const auto& ch : root_->children) {
            if (!best || ch->visits > best->visits) best = ch.get();
        }
        if (!best) return;
        const double ms =
            std::max(1.0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count());
        const int64_t nps = static_cast<int64_t>(nodes * 1000.0 / ms);
        const float wp = static_cast<float>(1.0 - best->q_value());
        const int cp = win_prob_to_cp(wp);
        std::cout << "info depth " << max_depth << " nodes " << nodes << " nps " << nps
                  << " time " << static_cast<int64_t>(ms) << " score cp " << cp << " pv";
        for (const auto& mv : pv) std::cout << " " << chess::uci::moveToUci(mv);
        std::cout << std::endl;
    }

    std::shared_ptr<EvalBackend> backend_;
    std::unique_ptr<PUCTNode> root_;
    uint64_t root_hash_ = 0;
    std::unordered_map<uint64_t, CachedEval> cache_;
};

}  // namespace salmon
