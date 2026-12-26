// Fit a shared 256-entry codebook and optimize the 19 periodic spatial grids.
#include "book.h"

namespace {
using u32 = std::uint32_t;
using u16 = std::uint16_t;
using u8 = std::uint8_t;
using Q = Book<3>;
using V = Q::Row;
using Link = std::array<int, 8>;
constexpr int count = 263168, K = 128, bins = 256;
constexpr float slope = .012f;

template<class T> std::vector<T> read(const char *name, size_t n) {
    std::vector<T> values(n);
    std::ifstream src(name, std::ios::binary);
    src.read(reinterpret_cast<char*>(values.data()), n*sizeof(T));
    if (!src || src.peek()!=EOF) throw std::runtime_error(name);
    return values;
}

void fit(const std::vector<u16> &input, std::vector<u32> &codes, std::vector<u8> &indices) {
    std::vector<int> freq(65536);
    for (auto i : input) ++freq[i];
    std::vector<u16> keys;
    Q book;
    for (int i=0; i<65536; ++i) if (freq[i] && (i&255)) {
        float w = (i&255)/255.f; w *= w;
        int x = ((i>>8)&15)-7, y = (i>>12)-7;
        V row{w, slope*w*(x*std::abs(x)), slope*w*(y*std::abs(y))};
        book.data.push_back({row, float(freq[i])});
        keys.push_back(u16(i));
    }
    book.learn(8);
    auto &ctr = book.centers;
    // Keep entry zero for empty cells. Refit the others, then round-trip
    // each through the actual 16 + 8 + 8 bit representation.
    std::swap(ctr[0], *std::min_element(ctr.begin(), ctr.end(),
                                      [](auto a, auto b){return a[0]<b[0];}));
    ctr[0] = {};
    for (int it=0; it<4; ++it) {
        book.init();
        std::vector<Q::Cluster> c(ctr.size());
        for (auto &p : book.data) c[book.search(p.p)].add(p);
        for (int j=1; j<bins; ++j) if (c[j].w) ctr[j] = c[j].mean();
    }
    auto encode = [](float x, int limit) {return u32(std::clamp(std::round(x), 0.f, float(limit)));};
    for (int j=0; j<bins; ++j) {
        auto t = ctr[j];
        float r = 127.f/(49*slope*std::max(1.e-10f, t[0]));
        u32 m = encode(65535*std::sqrt(t[0]), 65535);
        u32 x = encode(t[1]*r+127, 254), y = encode(t[2]*r+127, 254);
        codes[j] = m | (x<<16) | (y<<24);
        float w = (m/65535.f)*(m/65535.f);
        ctr[j] = {w, (float(x)-127)*w*slope*49.f/127, (float(y)-127)*w*slope*49.f/127};
    }
    book.init();
    std::vector<u8> ids(65536);
    for (size_t j=0; j<keys.size(); ++j) {
        auto p = book.data[j].p;
        int id = book.search(p);
        if (j%251==0) book.check(p, id);
        ids[keys[j]] = u8(id);
    }
    for (size_t j=0; j<input.size(); ++j) indices[j] = ids[input[j]];
}

void refine(const std::vector<u16> &input, const std::vector<u32> &codes, std::vector<u8> &indices) {
    auto adj = read<Link>("neighbors.bin", count);
    for (int i=0; i<count; ++i) for (int j=0; j<8; ++j) {
        int id = adj[i][j];
        if (id<0 || id>=count || adj[id][j^1]!=i) throw std::runtime_error("adjacency");
    }
    Q q;
    for (u32 i : codes) {
        float w = (i&65535)/65535.f; w *= w;
        float x = float((i>>16)&255)-127, y = float(i>>24)-127;
        q.centers.push_back({w, slope*w*49.f*x/127, slope*w*49.f*y/127});
    }
    q.init();
    // Each sweep visits neighbors in the same order and updates in place.
    constexpr int block = 16;
    std::vector<V> expected(count*block), err(count*block);
    for (int u=0; u<K; u+=block) {
        for (int r=0; r<count; ++r) for (int j=0; j<block; ++j) {
            int k=K*r+u+j, t=block*r+j;
            u16 i = input[k];
            float w = (i&255)/255.f; w *= w;
            int x = ((i>>8)&15)-7, y = (i>>12)-7;
            expected[t] = {w, slope*w*x*std::abs(x), slope*w*y*std::abs(y)};
            for (int l=0; l<3; ++l) err[t][l] = q.centers[indices[k]][l]-expected[t][l];
        }
        for (int sweep=0; sweep<3; ++sweep) for (int off=0; off<count; ++off) {
            int r = sweep%2 ? count-1-off : off;
            for (int j=0; j<block; ++j) {
                int k=K*r+u+j, t=block*r+j;
                if ((input[k]&255)==0) continue;
                V z{}, target=expected[t];
                for (int s=0; s<8; ++s) {
                    const V &x = err[adj[r][s]*block+j];
                    for (int l=0; l<3; ++l) z[l] += (s<4 ? .4f : .16f)*x[l];
                }
                for (int l=0; l<3; ++l) target[l] -= z[l];
                int id = q.search(target);
                if (k%13457==0) q.check(target, id);
                if (id==indices[k]) continue;
                indices[k] = u8(id);
                for (int l=0; l<3; ++l) err[t][l] = q.centers[id][l]-expected[t][l];
            }
        }
    }
}
} // namespace

int main() try {
    auto input = read<u16>("moments.bin", count*K);
    std::vector<u32> codes(bins);
    std::vector<u8> indices(count*K);
    fit(input, codes, indices);
    refine(input, codes, indices);
    std::ofstream dst("coded.bin", std::ios::binary);
    dst.write(reinterpret_cast<const char*>(codes.data()), codes.size()*4);
    dst.write(reinterpret_cast<const char*>(indices.data()), indices.size());
    dst.close();
    if (!dst) throw std::runtime_error("writing spatial codes");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
