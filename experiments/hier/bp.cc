// E3 stage 2 kernel (experiments.md §3.5): code-capacity outer trials with flooding sum-product BP.
// Compiled and loaded by bp.py.
//
// Every trial draws n inner records i.i.d. All estimators see the same draw: they share the outer
// error (`fail`) and differ only in the prior LLR attached to each record.

#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct Rng {  // xoshiro256++ seeded by splitmix64
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        for (auto& x : s) {
            seed += 0x9E3779B97F4A7C15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            x = z ^ (z >> 31);
        }
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t next() {
        const uint64_t out = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return out;
    }
    uint64_t below(uint64_t n) { return (uint64_t)(((unsigned __int128)next() * n) >> 64); }
};

// tanh(x / 2) and 2 atanh(x) in plain arithmetic, so that the compiler can vectorise the loops below.
// Relative error of exp and log about 1e-15; bp_functions exposes them to the tests.

inline double exp_fast(double x) {  // |x| <= 40
    const double shift = 6755399441055744.0;  // 1.5 * 2^52: rounds to an integer in the low bits
    const double y = x * 1.4426950408889634 + shift, k = y - shift;
    const double r = (x - k * 0.693147180369123816490) - k * 1.90821492927058770002e-10;
    double p = 1.0 / 6227020800;
    p = p * r + 1.0 / 479001600;
    p = p * r + 1.0 / 39916800;
    p = p * r + 1.0 / 3628800;
    p = p * r + 1.0 / 362880;
    p = p * r + 1.0 / 40320;
    p = p * r + 1.0 / 5040;
    p = p * r + 1.0 / 720;
    p = p * r + 1.0 / 120;
    p = p * r + 1.0 / 24;
    p = p * r + 1.0 / 6;
    p = p * r + 0.5;
    p = p * r + 1;
    p = p * r + 1;
    int64_t i;
    std::memcpy(&i, &y, 8);
    const int64_t bits = (int64_t)((uint64_t)(i + 1023) << 52);
    double scale;
    std::memcpy(&scale, &bits, 8);
    return p * scale;
}

inline double log_fast(double x) {  // positive normal x
    int64_t i;
    std::memcpy(&i, &x, 8);
    const int64_t k = (i - 0x3FE6A09E667F3BCDLL) >> 52;  // mantissa in [sqrt(1/2), sqrt(2))
    const int64_t m = i - (int64_t)((uint64_t)k << 52);
    double f;
    std::memcpy(&f, &m, 8);
    const double z = (f - 1) / (f + 1), w = z * z;
    double p = 1.0 / 21;
    p = p * w + 1.0 / 19;
    p = p * w + 1.0 / 17;
    p = p * w + 1.0 / 15;
    p = p * w + 1.0 / 13;
    p = p * w + 1.0 / 11;
    p = p * w + 1.0 / 9;
    p = p * w + 1.0 / 7;
    p = p * w + 1.0 / 5;
    p = p * w + 1.0 / 3;
    p = p * w + 1;
    return 2 * z * p + (double)k * 0.6931471805599453;
}

inline double tanh_half(double x) {
    x = x > 40 ? 40 : x < -40 ? -40 : x;
    const double e = exp_fast(x);
    return (e - 1) / (e + 1);
}

inline double two_atanh(double x) {
    const double LIMIT = 1 - 1e-15;
    x = x > LIMIT ? LIMIT : x < -LIMIT ? -LIMIT : x;
    return log_fast((1 + x) / (1 - x));
}

struct Decoder {
    int n, m;
    const int32_t* check_begin;  // CSR over checks
    const int32_t* check_var;
    std::vector<double> msg;  // check -> variable, per edge
    std::vector<double> total, t;

    Decoder(int n, int m, const int32_t* cb, const int32_t* cv)
        : n(n), m(m), check_begin(cb), check_var(cv), msg(cb[m]), total(n), t(cb[m]) {}

    // Returns the iteration (1-based) at which the hard decision matches the syndrome, 0 if the
    // prior alone already does, or -1. `guess` holds the hard decision. `posterior`: optional output.
    int run(const double* prior, const uint8_t* syndrome, int max_iter, bool stop, uint8_t* guess) {
        const int edges = check_begin[m];
        for (auto& x : msg)
            x = 0;
        for (int v = 0; v < n; v++)
            total[v] = prior[v];
        for (int it = 0;; it++) {
            for (int v = 0; v < n; v++)
                guess[v] = total[v] < 0;
            bool ok = true;
            for (int c = 0; c < m && ok; c++) {
                uint8_t s = syndrome[c];
                for (int e = check_begin[c]; e < check_begin[c + 1]; e++)
                    s ^= guess[check_var[e]];
                ok = s == 0;
            }
            if (ok && stop)
                return it;
            if (it == max_iter)
                return ok ? it : -1;
            // Flooding: all messages of this iteration use the totals of the previous one.
            for (int e = 0; e < edges; e++)
                t[e] = total[check_var[e]] - msg[e];
            for (int e = 0; e < edges; e++)
                t[e] = tanh_half(t[e]);
            for (int c = 0; c < m; c++) {
                const int b = check_begin[c], w = check_begin[c + 1] - b;
                double suffix[64];
                suffix[w] = 1;
                for (int j = w - 1; j >= 0; j--)
                    suffix[j] = suffix[j + 1] * t[b + j];
                double prefix = syndrome[c] ? -1 : 1;
                for (int j = 0; j < w; j++) {
                    msg[b + j] = prefix * suffix[j + 1];
                    prefix *= t[b + j];
                }
            }
            for (int e = 0; e < edges; e++)
                msg[e] = two_atanh(msg[e]);
            for (int v = 0; v < n; v++)
                total[v] = prior[v];
            for (int e = 0; e < edges; e++)
                total[check_var[e]] += msg[e];
        }
    }
};

}  // namespace

extern "C" {

void bp_functions(int n, const double* x, double* th, double* ath) {
    for (int i = 0; i < n; i++)
        th[i] = tanh_half(x[i]);
    for (int i = 0; i < n; i++)
        ath[i] = two_atanh(th[i]);
}

// One decode, for tests. With stop = 0 it always runs max_iter iterations. `posterior` gets the LLRs.
int bp_decode(
    int n, int m, const int32_t* cb, const int32_t* cv, const double* prior, const uint8_t* syndrome, int max_iter,
    int stop, uint8_t* guess, double* posterior) {
    Decoder d(n, m, cb, cv);
    int it = d.run(prior, syndrome, max_iter, stop != 0, guess);
    for (int v = 0; v < n; v++)
        posterior[v] = d.total[v];
    return it;
}

// good[k * (max_iter + 1) + i] / bad[...]: trials in which estimator k converged at iteration i to a
// correct / logically wrong residual. Trials that never converge are in neither. joint[mask]: trials in
// which exactly the estimators in `mask` failed. inner_fails: total number of failed blocks drawn.
void bp_trials(
    int n, int m, const int32_t* cb, const int32_t* cv, int k_logical, const uint64_t* logical_z, int64_t num_records,
    const uint8_t* fail, int num_estimators, const float* llr, int64_t trials, uint64_t seed, int max_iter,
    int64_t* good, int64_t* bad, int64_t* joint, int64_t* inner_fails) {
    Rng rng(seed);
    Decoder d(n, m, cb, cv);
    const int words = (n + 63) / 64;
    std::vector<int64_t> draw(n);
    std::vector<uint8_t> error(n), syndrome(m), guess(n);
    std::vector<double> prior(n);
    std::vector<uint64_t> residual(words);
    for (int64_t trial = 0; trial < trials; trial++) {
        for (int v = 0; v < n; v++) {
            draw[v] = (int64_t)rng.below((uint64_t)num_records);
            error[v] = fail[draw[v]];
            *inner_fails += error[v];
        }
        for (int c = 0; c < m; c++) {
            syndrome[c] = 0;
            for (int e = cb[c]; e < cb[c + 1]; e++)
                syndrome[c] ^= error[cv[e]];
        }
        int failed = 0;
        for (int k = 0; k < num_estimators; k++) {
            for (int v = 0; v < n; v++)
                prior[v] = llr[k * num_records + draw[v]];
            const int it = d.run(prior.data(), syndrome.data(), max_iter, true, guess.data());
            if (it < 0) {
                failed |= 1 << k;
                continue;
            }
            for (auto& w : residual)
                w = 0;
            for (int v = 0; v < n; v++)
                residual[v / 64] |= (uint64_t)(error[v] ^ guess[v]) << (v % 64);
            bool wrong = false;
            for (int l = 0; l < k_logical && !wrong; l++) {
                uint64_t x = 0;
                for (int w = 0; w < words; w++)
                    x ^= residual[w] & logical_z[l * words + w];
                wrong = __builtin_parityll(x);
            }
            (wrong ? bad : good)[k * (max_iter + 1) + it]++;
            failed |= (int)wrong << k;
        }
        joint[failed]++;
    }
}
}
