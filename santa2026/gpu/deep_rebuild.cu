// Deep rebuild search for Santa 2026 - The Elf Calculator (CUDA + C++).
//
// For every produced value X of a program's value set, cut X together with its private
// cone (helpers used only by the cut values, never targets) and look for a way to rebuild
// X from the remaining values with fewer new values than were cut:
//
//   m=1  X = a o b                         (CPU)
//   m=2  X = a o w,  w = b o c              (CPU)
//   m=3  X = w1 o w2  (both pair values)    (CPU)
//        X = ((w o b) o a)                  (CPU, Horner chain)
//   m=4  X = w1 o (w2 o c)                  (GPU kernel k_split)
//        X = (((w o b) o a) o e)            (GPU kernel k_chain)
//
// a, b, c, e are surviving values, w* are new pair values (o = + - * / in either order).
// Moves are printed as JSON lines; the Python side applies them, re-schedules registers
// and replays every candidate with the referee, so this file only has to propose moves.
//
// Input (stdin): number of puzzles, then per puzzle
//   id limit n_starts n_targets n_recipes / starts / targets / n_recipes lines "v op a b"
// Options: --max-new N (1..4, default 4)  --gpu-min-cone K (default 5)  --max-hits H (default 4)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

typedef unsigned long long u64;

#define CUDA_OK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

// ---------------------------------------------------------------- arithmetic (exact, bounded)

__host__ __device__ inline bool mul_ok(u64 a, u64 b, u64 lim, u64& out) {
#ifdef __CUDA_ARCH__
    if (__umul64hi(a, b)) return false;
    out = a * b;
#else
    if (a != 0 && b > lim / a) return false;
    out = a * b;
#endif
    return out <= lim;
}

// Forward forms: t from (w, c). F0 w+c, F1 w*c, F2 w-c, F3 c-w, F4 w/c, F5 c/w.
__host__ __device__ inline bool fwd(int f, u64 w, u64 c, u64 lim, u64& t) {
    switch (f) {
        case 0: t = w + c; return t <= lim;
        case 1: return mul_ok(w, c, lim, t);
        case 2: if (w <= c) return false; t = w - c; return true;
        case 3: if (c <= w) return false; t = c - w; return true;
        case 4: if (w % c) return false; t = w / c; return true;
        default: if (c % w) return false; t = c / w; return true;
    }
}

// Inverse forms: given X and a known operand p, the q with X = recipe(p, q).
// G0 X=p+q, G1 X=q-p, G2 X=p-q, G3 X=p*q, G4 X=q/p, G5 X=p/q.
__host__ __device__ inline bool inv(int g, u64 x, u64 p, u64 lim, u64& q) {
    switch (g) {
        case 0: if (x <= p) return false; q = x - p; return true;
        case 1: q = x + p; return q <= lim;
        case 2: if (p <= x) return false; q = p - x; return true;
        case 3: if (x % p) return false; q = x / p; return true;
        case 4: return mul_ok(x, p, lim, q);
        default: if (p % x) return false; q = p / x; return q >= 1;
    }
}

struct Recipe { char op; u64 a, b; };

static Recipe fwd_recipe(int f, u64 w, u64 c) {
    const char ops[6] = {'+', '*', '-', '-', '/', '/'};
    bool swap = (f == 3 || f == 5);
    return Recipe{ops[f], swap ? c : w, swap ? w : c};
}
static Recipe inv_recipe(int g, u64 p, u64 q) {
    switch (g) {
        case 0: return Recipe{'+', p, q};
        case 1: return Recipe{'-', q, p};
        case 2: return Recipe{'-', p, q};
        case 3: return Recipe{'*', p, q};
        case 4: return Recipe{'/', q, p};
        default: return Recipe{'/', p, q};
    }
}

// ---------------------------------------------------------------- open-addressing hash set

__host__ __device__ inline u64 hmix(u64 x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}
__host__ __device__ inline int hfind(const u64* keys, const int* idx, u64 mask, u64 v) {
    u64 h = hmix(v) & mask;
    while (true) {
        u64 k = keys[h];
        if (k == v) return idx[h];
        if (k == 0) return -1;
        h = (h + 1) & mask;
    }
}

struct HostHash {
    std::vector<u64> keys; std::vector<int> idx; std::vector<u64> used; u64 mask = 0;
    void reset(size_t need) {
        size_t size = 1024;
        while (size < 2 * need + 16) size <<= 1;
        if (keys.size() != size) { keys.assign(size, 0); idx.assign(size, -1); used.clear(); }
        else { for (u64 h : used) keys[h] = 0; used.clear(); }
        mask = size - 1;
    }
    // Insert v -> i if absent. Returns the stored index.
    int insert(u64 v, int i) {
        u64 h = hmix(v) & mask;
        while (keys[h] != 0) { if (keys[h] == v) return idx[h]; h = (h + 1) & mask; }
        keys[h] = v; idx[h] = i; used.push_back(h);
        return i;
    }
    int find(u64 v) const { return hfind(keys.data(), idx.data(), mask, v); }
};

// ---------------------------------------------------------------- GPU kernels (m = 4)

struct Hit { int i0, i1, i2; int f0, f1, f2; };
#define MAX_GPU_HITS 64

struct DevCtx {
    // pair values D' (new, allowed) as a hash of value -> index into dvals
    const u64* dkeys; const int* didx; u64 dmask; const u64* dvals; int nd;
    // banned values (existing values other than the cut cone, plus X itself)
    const u64* bkeys; const int* bidx; u64 bmask;
    const u64* avail; int na;
    u64 x, lim;
    Hit* hits; int* nhits;
};

__device__ inline bool is_banned(const DevCtx& c, u64 v) { return hfind(c.bkeys, c.bidx, c.bmask, v) >= 0; }
__device__ inline int d_find(const DevCtx& c, u64 v) { return hfind(c.dkeys, c.didx, c.dmask, v); }

__device__ inline void push_hit(const DevCtx& c, Hit h) {
    int k = atomicAdd(c.nhits, 1);
    if (k < MAX_GPU_HITS) c.hits[k] = h;
}

// X = w1 o t, t = w2 o c with w1, w2 in D', c available. One thread per (w2, c).
__global__ void k_split(DevCtx c, u64 begin, u64 count) {
    for (u64 id = begin + blockIdx.x * (u64)blockDim.x + threadIdx.x; id < begin + count;
         id += (u64)gridDim.x * blockDim.x) {
        if (*c.nhits >= MAX_GPU_HITS) return;
        int iw2 = (int)(id / c.na), ic = (int)(id % c.na);
        u64 w2 = c.dvals[iw2], cv = c.avail[ic];
        for (int f = 0; f < 6; ++f) {
            u64 t;
            if (!fwd(f, w2, cv, c.lim, t) || t == w2 || t == c.x || is_banned(c, t)) continue;
            for (int g = 0; g < 6; ++g) {
                u64 w1;
                if (!inv(g, c.x, t, c.lim, w1) || w1 == t) continue;
                int i1 = d_find(c, w1);
                if (i1 >= 0) push_hit(c, Hit{iw2, ic, i1, f, g, 0});
            }
        }
    }
}

// X = y1 o e, y1 = y2 o a, y2 = w o b with w in D'. One thread per (e, a, b).
__global__ void k_chain(DevCtx c, u64 begin, u64 count) {
    u64 na = c.na;
    for (u64 id = begin + blockIdx.x * (u64)blockDim.x + threadIdx.x; id < begin + count;
         id += (u64)gridDim.x * blockDim.x) {
        if (*c.nhits >= MAX_GPU_HITS) return;
        int ie = (int)(id / (na * na)), ia = (int)((id / na) % na), ib = (int)(id % na);
        u64 e = c.avail[ie], a = c.avail[ia], b = c.avail[ib];
        for (int g0 = 0; g0 < 6; ++g0) {
            u64 y1;
            if (!inv(g0, c.x, e, c.lim, y1) || y1 == c.x || is_banned(c, y1)) continue;
            for (int g1 = 0; g1 < 6; ++g1) {
                u64 y2;
                if (!inv(g1, y1, a, c.lim, y2) || y2 == c.x || y2 == y1 || is_banned(c, y2)) continue;
                for (int g2 = 0; g2 < 6; ++g2) {
                    u64 w;
                    if (!inv(g2, y2, b, c.lim, w) || w == y1 || w == y2) continue;
                    int iw = d_find(c, w);
                    if (iw >= 0) push_hit(c, Hit{ie, ia, ib, g0, g1, g2});
                }
            }
        }
    }
}

// ---------------------------------------------------------------- puzzle and search driver

struct Puzzle {
    std::string id; u64 lim = 0;
    std::vector<u64> starts, targets;
    std::vector<u64> rv; std::vector<Recipe> rr;  // produced values in order, with recipes
};

struct Move { u64 x; std::vector<u64> cone; std::vector<std::pair<u64, Recipe>> fresh; };

struct GpuBuffers {
    u64 *dkeys = nullptr, *dvals = nullptr, *bkeys = nullptr, *avail = nullptr;
    int *didx = nullptr, *bidx = nullptr, *nhits = nullptr; Hit* hits = nullptr;
    size_t dcap = 0, dvcap = 0, bcap = 0, acap = 0;
    template <class T> static void grow(T*& p, size_t& cap, size_t need) {
        if (need <= cap) return;
        if (p) cudaFree(p);
        cap = std::max(need, cap * 2);
        CUDA_OK(cudaMalloc(&p, cap * sizeof(T)));
    }
};

class Searcher {
  public:
    int max_new = 4, gpu_min_cone = 5, max_hits = 4;
    bool gpu = true;
    GpuBuffers g; size_t gpu_dcap_idx = 0, gpu_bcap_idx = 0;
    double gpu_seconds = 0;

    std::vector<Move> run(const Puzzle& P) {
        std::vector<Move> moves;
        const int ns = (int)P.starts.size(), np = (int)P.rv.size(), n = ns + np;
        // ids: 0..ns-1 starts, ns.. produced
        std::unordered_map<u64, int> id_of;
        std::vector<u64> val(n);
        for (int i = 0; i < ns; ++i) { val[i] = P.starts[i]; id_of[P.starts[i]] = i; }
        for (int i = 0; i < np; ++i) { val[ns + i] = P.rv[i]; id_of[P.rv[i]] = ns + i; }
        std::vector<int> opa(n, -1), opb(n, -1);
        std::vector<std::vector<int>> users(n);
        for (int i = 0; i < np; ++i) {
            opa[ns + i] = id_of.at(P.rr[i].a); opb[ns + i] = id_of.at(P.rr[i].b);
            users[opa[ns + i]].push_back(ns + i);
            if (opb[ns + i] != opa[ns + i]) users[opb[ns + i]].push_back(ns + i);
        }
        std::vector<char> is_target(n, 0);
        for (u64 t : P.targets) { auto it = id_of.find(t); if (it != id_of.end()) is_target[it->second] = 1; }

        std::vector<char> in_cone(n), in_desc(n);
        for (int x = ns; x < n; ++x) {
            // private cone of x, to a fixed point
            std::fill(in_cone.begin(), in_cone.end(), 0);
            std::vector<int> cone{x}; in_cone[x] = 1;
            for (bool changed = true; changed;) {
                changed = false;
                for (size_t ci = 0; ci < cone.size(); ++ci) {
                    for (int u : {opa[cone[ci]], opb[cone[ci]]}) {
                        if (u < ns || in_cone[u] || is_target[u]) continue;
                        bool priv = true;
                        for (int w : users[u]) if (!in_cone[w]) { priv = false; break; }
                        if (priv) { in_cone[u] = 1; cone.push_back(u); changed = true; }
                    }
                }
            }
            int k = (int)cone.size();
            if (k < 2) continue;
            // descendants of x (they cannot be operands of the rebuild)
            std::fill(in_desc.begin(), in_desc.end(), 0);
            std::vector<int> st(users[x].begin(), users[x].end());
            while (!st.empty()) {
                int u = st.back(); st.pop_back();
                if (in_desc[u] || in_cone[u]) continue;
                in_desc[u] = 1;
                for (int w : users[u]) st.push_back(w);
            }
            std::vector<u64> A;
            for (int i = 0; i < n; ++i) if (!in_cone[i] && !in_desc[i]) A.push_back(val[i]);
            int limit_m = std::min(k - 1, max_new);
            std::vector<Move> found = search_cut(P, val[x], A, id_of, in_cone, x, limit_m, k);
            for (auto& mv : found) {
                for (int c : cone) mv.cone.push_back(val[c]);
                moves.push_back(std::move(mv));
            }
        }
        return moves;
    }

  private:
    HostHash D, B;
    std::vector<u64> dv; std::vector<Recipe> dr;

    bool banned(u64 v, const std::unordered_map<u64, int>& id_of, const std::vector<char>& in_cone, int x) const {
        auto it = id_of.find(v);
        return it != id_of.end() && (!in_cone[it->second] || it->second == x);
    }

    std::vector<Move> search_cut(const Puzzle& P, u64 X, const std::vector<u64>& A,
                                 const std::unordered_map<u64, int>& id_of, const std::vector<char>& in_cone,
                                 int x, int limit_m, int k) {
        std::vector<Move> out;
        const u64 lim = P.lim;
        const int na = (int)A.size();
        // pair values D': new values one operation away from A
        D.reset((size_t)na * na * 2 + 16); dv.clear(); dr.clear();
        bool m1 = false; Recipe r1{};
        for (int i = 0; i < na; ++i) {
            for (int j = i; j < na; ++j) {
                for (int f = 0; f < 6; ++f) {
                    if (i == j && f != 0 && f != 1) continue;
                    u64 t;
                    if (!fwd(f, A[i], A[j], lim, t)) continue;
                    if (t == X) { m1 = true; r1 = fwd_recipe(f, A[i], A[j]); continue; }
                    if (banned(t, id_of, in_cone, x)) continue;
                    int at = D.insert(t, (int)dv.size());
                    if (at == (int)dv.size()) { dv.push_back(t); dr.push_back(fwd_recipe(f, A[i], A[j])); }
                }
            }
        }
        auto add = [&](std::vector<std::pair<u64, Recipe>> fresh) {
            if ((int)out.size() < max_hits) out.push_back(Move{X, {}, std::move(fresh)});
        };
        auto drec = [&](u64 w) { return dr[D.find(w)]; };
        if (m1) { add({{X, r1}}); return out; }
        if (limit_m < 2) return out;
        // m = 2: X = a o w
        for (u64 a : A)
            for (int g = 0; g < 6; ++g) {
                u64 w;
                if (inv(g, X, a, lim, w) && D.find(w) >= 0) add({{X, inv_recipe(g, a, w)}, {w, drec(w)}});
            }
        if (!out.empty() || limit_m < 3) return out;
        // m = 3a: X = w1 o w2
        for (size_t i = 0; i < dv.size() && (int)out.size() < max_hits; ++i)
            for (int g = 0; g < 6; ++g) {
                u64 w2;
                if (inv(g, X, dv[i], lim, w2) && D.find(w2) >= 0)
                    add({{X, inv_recipe(g, dv[i], w2)}, {dv[i], dr[i]}, {w2, drec(w2)}});
            }
        // m = 3b: X = (w o b) o a
        for (u64 a : A) {
            if ((int)out.size() >= max_hits) break;
            for (int g0 = 0; g0 < 6; ++g0) {
                u64 y;
                if (!inv(g0, X, a, lim, y) || y == X || banned(y, id_of, in_cone, x) || D.find(y) >= 0) continue;
                for (u64 b : A)
                    for (int g1 = 0; g1 < 6; ++g1) {
                        u64 w;
                        if (inv(g1, y, b, lim, w) && w != y && D.find(w) >= 0)
                            add({{X, inv_recipe(g0, a, y)}, {y, inv_recipe(g1, b, w)}, {w, drec(w)}});
                    }
            }
        }
        if (!out.empty() || limit_m < 4 || !gpu || k < gpu_min_cone) return out;
        // m = 4 on the GPU
        auto t0 = std::chrono::steady_clock::now();
        gpu_m4(P, X, A, id_of, in_cone, x, out);
        gpu_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }

    void gpu_m4(const Puzzle& P, u64 X, const std::vector<u64>& A, const std::unordered_map<u64, int>& id_of,
                const std::vector<char>& in_cone, int x, std::vector<Move>& out) {
        if (dv.empty()) return;
        // banned set as a hash
        B.reset(id_of.size() + 1);
        for (auto& kv : id_of) if (!in_cone[kv.second] || kv.second == x) B.insert(kv.first, 1);
        const size_t nd = dv.size(), na = A.size();
        GpuBuffers::grow(g.dkeys, g.dcap, D.keys.size());
        GpuBuffers::grow(g.didx, gpu_dcap_idx, D.idx.size());
        GpuBuffers::grow(g.dvals, g.dvcap, nd);
        GpuBuffers::grow(g.bkeys, g.bcap, B.keys.size());
        GpuBuffers::grow(g.bidx, gpu_bcap_idx, B.idx.size());
        GpuBuffers::grow(g.avail, g.acap, na);
        if (!g.hits) { CUDA_OK(cudaMalloc(&g.hits, MAX_GPU_HITS * sizeof(Hit))); CUDA_OK(cudaMalloc(&g.nhits, sizeof(int))); }
        CUDA_OK(cudaMemcpy(g.dkeys, D.keys.data(), D.keys.size() * sizeof(u64), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g.didx, D.idx.data(), D.idx.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g.dvals, dv.data(), nd * sizeof(u64), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g.bkeys, B.keys.data(), B.keys.size() * sizeof(u64), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g.bidx, B.idx.data(), B.idx.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g.avail, A.data(), na * sizeof(u64), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(g.nhits, 0, sizeof(int)));
        DevCtx c{g.dkeys, g.didx, D.mask, g.dvals, (int)nd, g.bkeys, g.bidx, B.mask, g.avail, (int)na,
                 X, P.lim, g.hits, g.nhits};
        // launch in chunks: Windows kills kernels that hold a display GPU for more than ~2 s
        const u64 chunk = 1ull << 24;
        auto launch = [&](bool split, u64 total) {
            for (u64 b = 0; b < total; b += chunk) {
                u64 cnt = std::min(chunk, total - b);
                int blocks = (int)std::min<u64>((cnt + 255) / 256, 65535);
                if (split) k_split<<<blocks, 256>>>(c, b, cnt); else k_chain<<<blocks, 256>>>(c, b, cnt);
                CUDA_OK(cudaGetLastError());
                int nh = 0;
                CUDA_OK(cudaMemcpy(&nh, g.nhits, sizeof(int), cudaMemcpyDeviceToHost));
                if (nh > 0) return;
            }
        };
        int nh = 0;
        Hit hits[MAX_GPU_HITS];
        auto collect = [&](bool split) {
            CUDA_OK(cudaMemcpy(&nh, g.nhits, sizeof(int), cudaMemcpyDeviceToHost));
            nh = std::min(nh, MAX_GPU_HITS);
            CUDA_OK(cudaMemcpy(hits, g.hits, nh * sizeof(Hit), cudaMemcpyDeviceToHost));
            for (int h = 0; h < nh && (int)out.size() < max_hits; ++h) {
                const Hit& H = hits[h];
                std::vector<std::pair<u64, Recipe>> fresh;
                if (split) {
                    u64 w2 = dv[H.i0], cv = A[H.i1], w1 = dv[H.i2], t;
                    fwd(H.f0, w2, cv, P.lim, t);
                    fresh = {{X, inv_recipe(H.f1, t, w1)}, {t, fwd_recipe(H.f0, w2, cv)},
                             {w1, dr[H.i2]}, {w2, dr[H.i0]}};
                } else {
                    u64 e = A[H.i0], a = A[H.i1], b = A[H.i2], y1, y2, w;
                    inv(H.f0, X, e, P.lim, y1); inv(H.f1, y1, a, P.lim, y2); inv(H.f2, y2, b, P.lim, w);
                    fresh = {{X, inv_recipe(H.f0, e, y1)}, {y1, inv_recipe(H.f1, a, y2)},
                             {y2, inv_recipe(H.f2, b, w)}, {w, dr[D.find(w)]}};
                }
                out.push_back(Move{X, {}, std::move(fresh)});
            }
        };
        launch(true, (u64)nd * na);
        collect(true);
        if (!out.empty()) return;
        CUDA_OK(cudaMemset(g.nhits, 0, sizeof(int)));
        launch(false, (u64)na * na * na);
        collect(false);
    }
};

static void print_move(const std::string& pid, const Move& m) {
    printf("{\"id\":\"%s\",\"x\":%llu,\"cone\":[", pid.c_str(), m.x);
    for (size_t i = 0; i < m.cone.size(); ++i) printf("%s%llu", i ? "," : "", m.cone[i]);
    printf("],\"new\":[");
    for (size_t i = 0; i < m.fresh.size(); ++i) {
        const auto& f = m.fresh[i];
        printf("%s[%llu,\"%c\",%llu,%llu]", i ? "," : "", f.first, f.second.op, f.second.a, f.second.b);
    }
    printf("]}\n");
}

int main(int argc, char** argv) {
    Searcher s;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--max-new" && i + 1 < argc) s.max_new = atoi(argv[++i]);
        else if (a == "--gpu-min-cone" && i + 1 < argc) s.gpu_min_cone = atoi(argv[++i]);
        else if (a == "--max-hits" && i + 1 < argc) s.max_hits = atoi(argv[++i]);
        else if (a == "--no-gpu") s.gpu = false;
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    if (s.gpu) {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
            fprintf(stderr, "no CUDA device: running without the GPU (m <= 3)\n");
            s.gpu = false;
        }
    }
    int np;
    if (scanf("%d", &np) != 1) return 1;
    auto t0 = std::chrono::steady_clock::now();
    long total_moves = 0;
    for (int p = 0; p < np; ++p) {
        Puzzle P; char idbuf[128]; int ns, nt, nr;
        if (scanf("%127s %llu %d %d %d", idbuf, &P.lim, &ns, &nt, &nr) != 5) return 1;
        P.id = idbuf;
        P.starts.resize(ns); P.targets.resize(nt); P.rv.resize(nr); P.rr.resize(nr);
        for (auto& v : P.starts) if (scanf("%llu", &v) != 1) return 1;
        for (auto& v : P.targets) if (scanf("%llu", &v) != 1) return 1;
        for (int i = 0; i < nr; ++i) {
            char op[4];
            if (scanf("%llu %3s %llu %llu", &P.rv[i], op, &P.rr[i].a, &P.rr[i].b) != 4) return 1;
            P.rr[i].op = op[0];
        }
        std::vector<Move> moves = s.run(P);
        for (const auto& m : moves) print_move(P.id, m);
        fflush(stdout);
        total_moves += (long)moves.size();
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[%d/%d] %s: %zu moves (%.0fs, gpu %.0fs)\n", p + 1, np, P.id.c_str(), moves.size(), el, s.gpu_seconds);
    }
    fprintf(stderr, "done: %ld moves\n", total_moves);
    return 0;
}
