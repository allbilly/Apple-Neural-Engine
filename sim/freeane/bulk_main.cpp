// Little-endian stream adapter for bulk_replay. One request per matrix tile.
#include "Vbulk_replay.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Clock = std::chrono::steady_clock;
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "little-endian host required");

static void require(bool ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "bulk replay: %s\n", message);
        std::exit(1);
    }
}

int main() {
    Vbulk_replay dut;
    auto tick = [&]() {
        dut.clk = 1;
        dut.eval();
        dut.clk = 0;
        dut.eval();
    };
    dut.rst_n = dut.start = dut.load = 0;
    tick();
    dut.rst_n = 1;
    uint32_t header[3];
    while (true) {
        size_t bytes = fread(header, 1, sizeof header, stdin);
        if (!bytes && feof(stdin)) break;
        require(bytes == sizeof header, "short header");
        const auto [m, n, k] = header;
        require(m && m <= 32 && n && n <= 32 && !(n%2) &&
                k && k <= 4096 && !(k%4), "invalid dimensions");
        dut.rows = m;
        dut.columns = n;
        dut.pitch_k = k;
        dut.load = 1;
        for (unsigned bank = 0; bank < 4; ++bank) {
            dut.bank = bank;
            unsigned rows = bank == 0 || bank == 3 ? m : n/2;
            unsigned words = bank == 3 ? n/2 : k/4;
            for (unsigned r = 0; r < rows; ++r) {
                for (unsigned j = 0; j < words; ++j) {
                    uint64_t word = 0;
                    require(fread(&word, bank == 3 ? 4 : 8, 1, stdin) == 1, "short bank");
                    dut.addr = r*(bank == 3 ? 16 : 1024) + j;
                    dut.data = word;
                    tick();
                }
            }
        }
        dut.load = 0;
        std::vector<uint32_t> output;
        output.reserve(m*n/2);
        auto start = Clock::now();
        dut.start = 1;
        tick();
        dut.start = 0;
        require(dut.busy && !dut.invalid, "start rejected");
        for (unsigned i = 0; !dut.done; ++i) {
            require(i < m*n*k/4 + 32, "timeout");
            if (dut.result_valid) {
                require(dut.result_index == 2*output.size(), "out of order");
                output.push_back(dut.result_bits);
            }
            tick();
        }
        uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        require(output.size() == m*n/2 && !dut.busy, "incomplete tile");
        uint32_t status[] = {dut.cycles, dut.passed, dut.failed, dut.first_index,
                             dut.expected, dut.actual};
        require(fwrite(status, sizeof status, 1, stdout) == 1 &&
                fwrite(&ns, sizeof ns, 1, stdout) == 1 &&
                fwrite(output.data(), 4, output.size(), stdout) == output.size() &&
                fflush(stdout) == 0, "response failed");
    }
    dut.final();
}
