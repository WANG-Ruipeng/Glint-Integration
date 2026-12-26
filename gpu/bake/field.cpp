// Per-cluster normal moments of the two triangles in each texture cell.
// The eight sample positions use the same rounding as the GPU experiments.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr int N = 1024, K = 128, bins = 512;
struct V { float x, y; };
struct Stats {
    double count=0, x=0, y=0, xx=0, xy=0, yy=0;
    void add(double a, double b) {
        count++; x += a; y += b;
        xx += a*a; xy += a*b; yy += b*b;
    }
    void merge(const Stats &s) {
        count += s.count; x += s.x; y += s.y;
        xx += s.xx; xy += s.xy; yy += s.yy;
    }
    void residual(const Stats &s) {
        if (!s.count) return;
        count += s.count;
        xx += s.xx - s.x*s.x/s.count;
        xy += s.xy - s.x*s.y/s.count;
        yy += s.yy - s.y*s.y/s.count;
    }
};
static_assert(sizeof(Stats) == 6*sizeof(double));
using Tile = std::array<Stats, K>;

int index(float x) {
    float u = std::copysign(std::sqrt(std::min(1.f, std::abs(x)/.32f)), x);
    return std::min(int((u*.5f+.5f)*bins), bins-1);
}

template<class Op> void visit(V a,V b,V c,V d,Op op,int col=0,int row=0){
    for(int upper=0;upper<2;upper++){
        V p=upper?d:a,q=upper?c:b,r=upper?b:c;
        float ax=upper?r.x-p.x:p.x-r.x,ay=upper?r.y-p.y:p.y-r.y;
        float bx=upper?q.x-p.x:q.x-r.x,by=upper?q.y-p.y:q.y-r.y;
        if(std::abs(ax*by-ay*bx)<1.e-6f){
            p={b.x,b.y+.0006204032394013997f};
            q={b.x+.000537284965911771f,b.y-.00031020161970069985f};
            r={b.x-.000537284965911771f,b.y-.00031020161970069985f};
            if(upper)std::swap(q,r);
        }
        static const double s[4][2]={{1./6,1./6},{2./3,1./6},{1./6,2./3},{1./3,1./3}};
        for(int i=0;i<4;i++){
            // Match the generator's absolute coordinate and fractional part,
            // including the rounding of x + 1/6 at large integer x.
            double u=(col+(upper?1.-s[i][0]:s[i][0]))-col;
            double v=(row+(upper?1.-s[i][1]:s[i][1]))-row;
            if(upper){u=1.-u;v=1.-v;}
            float x=float(p.x+u*(double(q.x)-p.x)+v*(double(r.x)-p.x));
            float y=float(p.y+u*(double(q.y)-p.y)+v*(double(r.y)-p.y));
            op(x,y);
        }
    }
}

template<class T> std::vector<T> read(const char *name, size_t count) {
    std::vector<T> values(count);
    std::ifstream src(name, std::ios::binary);
    src.read(reinterpret_cast<char*>(values.data()), count*sizeof(T));
    if (!src || src.peek()!=EOF) throw std::runtime_error(name);
    return values;
}
} // namespace

int main() try {
    const auto normals = read<V>("xy.bin", N*N);
    const auto labels = read<uint8_t>("partition.bin", bins*bins);
    if (*std::max_element(labels.begin(), labels.end())>=K) throw std::runtime_error("invalid partition");

    std::vector<Tile> tiles((N/16)*(N/16));
    std::ofstream field("field.bin", std::ios::binary);
    for (int y=0; y<N; y+=2) {
        std::vector<Tile> blocks(N/2);
        for (int j=y; j<y+2; ++j) {
            const V *top = normals.data()+j*N, *bottom = normals.data()+((j+1)%N)*N;
            for (int x=0; x<N; ++x) {
                int u = (x+1)%N;
                visit(top[x], top[u], bottom[x], bottom[u], [&](float a, float b) {
                    int k = labels[index(b)*bins+index(a)];
                    blocks[x/2][k].add(a, b);
                    tiles[(j/16)*(N/16)+x/16][k].add(a, b);
                }, x, j);
            }
        }
        std::vector<float> row;
        row.reserve((N/2)*K*3);
        for (const auto &block : blocks) for (const auto &s : block) {
            row.push_back(float(s.count/32));
            row.push_back(float(s.x/32));
            row.push_back(float(s.y/32));
        }
        field.write(reinterpret_cast<const char*>(row.data()), row.size()*sizeof(float));
    }

    // Center before pooling within-tile covariances at widths 16,32,64,128.
    std::ofstream stats("stats.bin", std::ios::binary);
    Tile global{};
    for (int n=N/16; n>=N/128; n/=2) {
        Tile within{};
        std::vector<Tile> parents(n*n/4);
        for (int y=0; y<n; ++y) for (int x=0; x<n; ++x) for (int k=0; k<K; ++k) {
            const auto &s = tiles[y*n+x][k];
            within[k].residual(s);
            parents[(y/2)*(n/2)+x/2][k].merge(s);
            if (n==N/16) global[k].merge(s);
        }
        stats.write(reinterpret_cast<const char*>(&within), sizeof(Tile));
        tiles.swap(parents);
    }
    stats.write(reinterpret_cast<const char*>(&global), sizeof(Tile));
    field.close();
    stats.close();
    if (!field || !stats) throw std::runtime_error("writing normal fields");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
