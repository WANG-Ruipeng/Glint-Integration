#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <intrin.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

struct XY {
    float x, y;
};
struct Face {
    XY p, q, r;
};
float cross(XY a, XY b) {
    return a.x * b.y - a.y * b.x;
}
XY sub(XY a, XY b) {
    return {a.x - b.x, a.y - b.y};
}
XY add(XY a, XY b) {
    return {a.x + b.x, a.y + b.y};
}
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

template <class T> void dump(const fs::path &file, const std::vector<T> &a) {
    std::ofstream out(file, std::ios::binary);
    if (!out.write(reinterpret_cast<const char *>(a.data()), sizeof(T) * a.size()))
        throw std::runtime_error("Failed to write " + file.string());
}
struct Edge {
    double nx, ny, offset;
};
struct Binner {
    int k, macro, tiles;
    double halo, step;
    // All finite GPU values and bin arithmetic have a small margin on bin boundaries.
    static constexpr double domain = .32, pad = .000004;
    std::vector<Face> faces;
    bool triangleSat;
    int bin(double x) const {
        return std::clamp(static_cast<int>(std::floor((x + domain) / step)), 0, k - 1);
    }
    template <class F> void visit(F emit) const {
        for (int y = 0; y < 1024; y++)
            for (int x = 0; x < 1024; x++)
                for (int side = 0; side < 2; side++) {
                    const auto f = faces[2 * (1024 * y + x) + side];
                    double x0 = std::min({f.p.x, f.q.x, f.r.x}), x1 = std::max({f.p.x, f.q.x, f.r.x});
                    double y0 = std::min({f.p.y, f.q.y, f.r.y}), y1 = std::max({f.p.y, f.q.y, f.r.y});
                    int l = bin(x0 - halo - pad), r = bin(x1 + halo + pad), t = bin(y0 - halo - pad),
                        b = bin(y1 + halo + pad);
                    double half = step * .5 + halo + pad;
                    const XY p[3] = {f.p, f.q, f.r};
                    Edge e[3];
                    double orient = cross(sub(f.q, f.p), sub(f.r, f.p)) >= 0 ? 1. : -1.;
                    for (int j = 0; j < 3; j++) {
                        XY a = p[j], z = p[(j + 1) % 3];
                        double nx = orient * (a.y - z.y), ny = orient * (z.x - a.x);
                        e[j] = {nx, ny, -nx * a.x - ny * a.y + half * (std::abs(nx) + std::abs(ny))};
                    }
                    uint32_t tile = (y / macro) * tiles + x / macro;
                    uint16_t id = uint16_t(2 * ((y % macro) * macro + x % macro) + side);
                    for (int v = t; v <= b; v++) {
                        double cy = (v + .5) * step - domain;
                        for (int u = l; u <= r; u++) {
                            double cx = (u + .5) * step - domain;
                            if (triangleSat) {
                                bool ok = true;
                                for (auto h : e) ok &= (h.nx * cx + h.ny * cy + h.offset >= -1e-12);
                                if (!ok) continue;
                            }
                            emit(uint32_t((v * k + u) * tiles * tiles + tile), id);
                        }
                    }
                }
    }
};

int wmain(int argc, wchar_t **argv) try {
    if (argc != 3) throw std::runtime_error("Usage: index normal output_directory");
    auto t0 = Clock::now();
    fs::path out = argv[2];
    fs::create_directories(out);
    constexpr int k = 64, m = 32;
    Binner index{k, m, 1024 / m, 0., .64 / k, {}, true};
    std::vector<XY> normals(1024 * 1024);
    std::ifstream in(fs::path(argv[1]), std::ios::binary);
    if (!in.read((char *)normals.data(), normals.size() * sizeof(XY)))
        throw std::runtime_error("Cannot read normal map");
    int repaired = 0;
    float minX = 1, minY = 1, maxX = -1, maxY = -1;
    for (int y = 0; y < 1024; y++)
        for (int x = 0; x < 1024; x++)
            for (int side = 0; side < 2; side++) {
                auto n = [&](int i, int j) { return normals[((y + j) & 1023) * 1024 + ((x + i) & 1023)]; };
                XY a = n(0, 0), b = n(1, 0), c = n(0, 1), d = n(1, 1);
                Face f = side ? Face{d, c, b} : Face{a, b, c};
                XY ab = side ? sub(f.r, f.p) : sub(f.p, f.r);
                XY ac = side ? sub(f.q, f.p) : sub(f.q, f.r);
                if (std::abs(cross(ab, ac)) < 1e-6f) {
                    XY r = add(b, {.000537284965911771f, -.00031020161970069985f});
                    XY l = add(b, {-.000537284965911771f, -.00031020161970069985f});
                    f = {add(b, {0, .0006204032394013997f}), side ? l : r, side ? r : l};
                    repaired++;
                }
                for (auto p : {f.p, f.q, f.r}) {
                    minX = std::min(minX, p.x);
                    maxX = std::max(maxX, p.x);
                    minY = std::min(minY, p.y);
                    maxY = std::max(maxY, p.y);
                }
                index.faces.push_back(f);
            }
    if (std::max({maxX, maxY, -minX, -minY}) >= .32f)
        throw std::runtime_error("Normal projection exceeds index domain");
    uint32_t tiles = index.tiles;
    {
        size_t slots = size_t(k) * k * tiles * tiles;
        struct Header {
            uint32_t low = 0, high = 0, start = 0;
        };
        std::vector<Header> headers(slots);
        auto item = [](uint16_t id, uint32_t &micro, uint32_t &bit) {
            uint32_t x = (id >> 1) % 32, y = (id >> 1) / 32;
            micro = (y / 4) * 8 + x / 4;
            bit = 2 * ((y % 4) * 4 + x % 4) + (id & 1);
        };
        uint64_t memberships = 0;
        index.visit([&](uint32_t slot, uint16_t id) {
            uint32_t micro, bit;
            item(id, micro, bit);
            auto &h = headers[slot];
            (micro < 32 ? h.low : h.high) |= (1u << (micro & 31));
            memberships++;
        });
        uint32_t count = 0;
        auto pop = [](uint32_t v) { return (uint32_t)__popcnt(v); };
        for (auto &h : headers) {
            h.start = count;
            count += pop(h.low) + pop(h.high);
        }
        std::vector<uint32_t> words(count);
        index.visit([&](uint32_t slot, uint16_t id) {
            uint32_t micro, bit;
            item(id, micro, bit);
            auto &h = headers[slot];
            uint32_t word = micro < 32 ? h.low : h.high, lowMask = (uint32_t(1) << (micro & 31)) - 1;
            uint32_t at = h.start + (micro < 32 ? 0 : pop(h.low)) + pop(word & lowMask);
            words[at] |= 1u << bit;
        });
        dump(out / "offsets.bin", headers);
        dump(out / "ids.bin", words);
        double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
        std::cout << memberships << " memberships, " << words.size() << " mask words, " << elapsed
                  << " s\n";
        return 0;
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
