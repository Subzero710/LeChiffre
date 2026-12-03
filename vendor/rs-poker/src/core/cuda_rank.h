#pragma once

#include <stdint.h>

// These tables are built by rs-poker and shared with its CPU ranker.
struct RankTables {
    const uint64_t *card_keys;
    const uint64_t *card_masks;
    const uint32_t *offsets;
    const uint16_t *ranks;
    const uint16_t *flushes;
    uint64_t default_key;
    uint32_t row_shift;
    uint32_t offsets_len;
    uint32_t ranks_len;
    uint32_t flushes_len;
};

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint16_t rank_seven(const uint8_t *cards, const RankTables &tables) {
    uint64_t key = tables.default_key;
    uint64_t mask = 0;
    for (unsigned i = 0; i < 7; ++i) {
        key += tables.card_keys[cards[i]];
        mask |= tables.card_masks[cards[i]];
    }
    uint64_t flush = (key >> 48) & 0x8888;
    if (flush != 0) {
        unsigned suit = 0;
        while ((flush & 8) == 0) {
            ++suit;
            flush >>= 4;
        }
        const uint64_t pattern = (mask >> (13 * suit)) & 0x1fff;
        return tables.flushes[pattern & (tables.flushes_len - 1)];
    }
    const uint32_t rank_key = static_cast<uint32_t>(key);
    const uint32_t row = (rank_key >> tables.row_shift) & (tables.offsets_len - 1);
    return tables.ranks[(rank_key + tables.offsets[row]) & (tables.ranks_len - 1)];
}
