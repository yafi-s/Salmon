#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "../third_party/chess.hpp"

namespace salmon {

constexpr int NUM_MOVES = 1880;

struct MoveTables {
    // [from_sq][to_sq][promo_id] -> move index in [0, 1879], or -1 if invalid
    // promo_id: 0 = non-promotion, 1 = Q, 2 = R, 3 = B, 4 = N
    std::array<std::array<std::array<int16_t, 5>, 64>, 64> lookup{};

    MoveTables() {
        for (auto& a : lookup)
            for (auto& b : a)
                b.fill(-1);

        int16_t idx = 0;

        // 1. All 1,792 queen-ray and knight-jump non-promotion (from, to) pairs
        for (int from_sq = 0; from_sq < 64; ++from_sq) {
            int fr = from_sq / 8;
            int ff = from_sq % 8;
            for (int to_sq = 0; to_sq < 64; ++to_sq) {
                if (from_sq == to_sq) continue;
                int tr = to_sq / 8;
                int tf = to_sq % 8;
                int dr = (tr > fr) ? (tr - fr) : (fr - tr);
                int df = (tf > ff) ? (tf - ff) : (ff - tf);
                bool is_queen = (dr == 0) || (df == 0) || (dr == df);
                bool is_knight = (dr == 2 && df == 1) || (dr == 1 && df == 2);
                if (is_queen || is_knight) {
                    lookup[from_sq][to_sq][0] = idx++;
                }
            }
        }
        if (idx != 1792) throw std::runtime_error("Expected 1792 base moves");

        // 2. All 22 x 4 = 88 explicit canonical pawn promotion moves (rank 6 -> rank 7)
        for (int ff = 0; ff < 8; ++ff) {
            int from_sq = 6 * 8 + ff;
            for (int df = -1; df <= 1; ++df) {
                int tf = ff + df;
                if (tf >= 0 && tf < 8) {
                    int to_sq = 7 * 8 + tf;
                    for (int promo_id = 1; promo_id <= 4; ++promo_id) {
                        lookup[from_sq][to_sq][promo_id] = idx++;
                    }
                }
            }
        }
        if (idx != NUM_MOVES) throw std::runtime_error("Expected 1880 total moves");
    }
};

inline const MoveTables& move_tables() {
    static const MoveTables tables;
    return tables;
}

inline int encode_move(const chess::Move& mv, bool is_black_to_move) {
    int from_sq = mv.from().index();
    int to_sq = mv.to().index();

    // chess.hpp stores standard castling internally as king-captures-rook (e1h1 / e1a1);
    // convert to standard UCI king destination (e1g1 / e1c1) to match Salmon's canonical space.
    if (mv.typeOf() == chess::Move::CASTLING) {
        int rank = from_sq / 8;
        int dest_file = (to_sq > from_sq) ? 6 : 2;  // FILE_G or FILE_C
        to_sq = rank * 8 + dest_file;
    }

    if (is_black_to_move) {
        from_sq ^= 56;
        to_sq ^= 56;
    }

    int promo_id = 0;
    if (mv.typeOf() == chess::Move::PROMOTION) {
        auto pt = mv.promotionType();
        if (pt == chess::PieceType::QUEEN) promo_id = 1;
        else if (pt == chess::PieceType::ROOK) promo_id = 2;
        else if (pt == chess::PieceType::BISHOP) promo_id = 3;
        else if (pt == chess::PieceType::KNIGHT) promo_id = 4;
    }

    return static_cast<int>(move_tables().lookup[from_sq][to_sq][promo_id]);
}

// Encode a chess::Board directly into ONNX / TensorRT flat input buffers for one batch element:
//   squares_out:   int32[64]  canonical piece IDs in 0..12
//   meta_bits_out: float[5]   [us_K, us_Q, them_K, them_Q, was_black]
//   ep_plane_out:  float[64]  1.0 at canonical en-passant square else 0.0
inline void encode_board(
    const chess::Board& board,
    int32_t* squares_out,
    float* meta_bits_out,
    float* ep_plane_out
) {
    const chess::Color stm = board.sideToMove();
    const bool is_black = (stm == chess::Color::BLACK);

    std::memset(squares_out, 0, 64 * sizeof(int32_t));
    std::memset(ep_plane_out, 0, 64 * sizeof(float));

    // chess.hpp Piece enum: 0..5 = White P,N,B,R,Q,K; 6..11 = Black p,n,b,r,q,k; 12 = NONE
    chess::Bitboard occ = board.occ();
    while (occ) {
        const int sq = static_cast<int>(occ.pop());
        const chess::Piece p = board.at(chess::Square(sq));
        const int pint = static_cast<int>(p);
        const int csq = is_black ? (sq ^ 56) : sq;
        int ch = 0;
        if (!is_black) {
            ch = pint + 1;  // 1..6 = White (us), 7..12 = Black (them)
        } else {
            ch = (pint >= 6) ? (pint - 6 + 1) : (pint + 7);  // 1..6 = Black (us), 7..12 = White (them)
        }
        squares_out[csq] = ch;
    }

    const auto cr = board.castlingRights();
    const chess::Color opp = ~stm;
    meta_bits_out[0] = cr.has(stm, chess::Board::CastlingRights::Side::KING_SIDE) ? 1.0f : 0.0f;
    meta_bits_out[1] = cr.has(stm, chess::Board::CastlingRights::Side::QUEEN_SIDE) ? 1.0f : 0.0f;
    meta_bits_out[2] = cr.has(opp, chess::Board::CastlingRights::Side::KING_SIDE) ? 1.0f : 0.0f;
    meta_bits_out[3] = cr.has(opp, chess::Board::CastlingRights::Side::QUEEN_SIDE) ? 1.0f : 0.0f;
    meta_bits_out[4] = is_black ? 1.0f : 0.0f;

    const chess::Square ep = board.enpassantSq();
    if (ep != chess::Square::NO_SQ) {
        int cep = ep.index();
        if (is_black) cep ^= 56;
        ep_plane_out[cep] = 1.0f;
    }
}

}  // namespace salmon
