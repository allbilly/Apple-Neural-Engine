// Offline search. Integer units are 2^-24, including the 24 input octet totals.
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

using Row = std::array<int, 24>;
constexpr int full = (1 << 24) - 1;

// biased selects ties toward +infinity in forward runs, -infinity in reverse.
int rounded(int x, int bits, bool biased) {
    const unsigned mag = x < 0 ? -x : x;
    if (mag < (1u << bits)) return x;
    const unsigned step = 1u << (32 - __builtin_clz(mag) - bits);
    const bool inward = biased && ((x < 0) == (bits == 24));
    const int value = (mag + step / 2 - inward) & ~(step - 1);
    return x < 0 ? -value : value;
}

int center(int sum, bool even) {
    int mag = sum < 0 ? -sum : sum;
    int q = mag / 768, r = mag % 768;
    q += r > 384 || (r == 384 && (!even || q % 2));
    return sum < 0 ? -q : q;
}

int main() {
    int bits, biased;
    if (!(std::cin >> bits >> biased) || (bits != 24 && bits != 25)) return 1;
    std::array<Row, 6> rows;
    std::array<int, 6> target;
    for (int i = 0; i < 6; ++i) {
        if (!(std::cin >> target[i])) return 1;
        for (auto &v : rows[i]) if (!(std::cin >> v)) return 1;
    }
    // The two lanes are complementary subsets. Fix octet 23 to lane 0.
    std::vector<int> table(full + 1);
    std::vector<uint8_t> live(1 << 23, 3);
    for (int i = 0; i < 6; ++i) {
        // At each step, append the next term to every subset of earlier terms.
        // Store bits in traversal order; convert back before emitting results.
        for (int k = 0; k < 24; ++k) {
            int term = rows[i][bits == 24 ? k : 23-k];
            for (int m = 0; m < (1 << k); ++m)
                table[m + (1 << k)] = rounded(table[m]+term, bits, biased);
        }
        for (int m = 0; m < (1 << 23); ++m) {
            if (!live[m]) continue;
            int sum = table[m] + table[full ^ m];
            // Both final merges are exact because the large inputs cancel.
            assert(sum == rounded(sum, bits, biased));
            live[m] &= (center(sum, false) == target[i]) | ((center(sum, true) == target[i]) << 1);
        }
    }
    for (int m = 0; m < (1 << 23); ++m) {
        if (!live[m]) continue;
        int mask = m;
        if (bits == 25) {
            mask = 0;
            for (int j = 0; j < 24; ++j) mask |= ((m >> j) & 1) << (23-j);
            if (mask >> 23) mask ^= full;
        }
        std::cout << mask << ' ' << int(live[m]) << '\n';
    }
}
