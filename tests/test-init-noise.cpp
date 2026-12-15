// test-init-noise.cpp: CPU unit and HTTP integration tests for external initial latent noise

#include "debug.h"
#include "init-noise.h"
#include "model-store.h"
#include "philox.h"
#include "pipeline-synth-impl.h"
#include "pipeline-synth-ops.h"
#include "request.h"
#include "tools/server-init-noise.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#    include <process.h>
#else
#    include <unistd.h>
#endif

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", #cond, __FILE__, __LINE__);               \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

namespace {

static uint64_t current_pid() {
#ifdef _WIN32
    return (uint64_t) _getpid();
#else
    return (uint64_t) getpid();
#endif
}

class ScopedTempDir {
  public:
    ScopedTempDir() {
        static std::atomic<uint64_t> seq{ 0 };
        std::error_code              ec;
        const std::filesystem::path  base = std::filesystem::temp_directory_path(ec);
        if (ec || base.empty()) {
            return;
        }
        std::random_device rd;
        std::mt19937_64    rng(((uint64_t) rd() << 32) ^ (uint64_t) rd() ^ current_pid());

        for (int attempt = 0; attempt < 64; attempt++) {
            const auto     now = std::chrono::steady_clock::now().time_since_epoch().count();
            const uint64_t id  = seq.fetch_add(1, std::memory_order_relaxed);
            const std::string name = "acestep-init-noise-" + std::to_string(current_pid()) + "-" +
                                     std::to_string((long long) now) + "-" + std::to_string(id) + "-" +
                                     std::to_string((unsigned long long) (rng() & 0xffffffffULL));
            const std::filesystem::path candidate = base / name;
            if (std::filesystem::create_directory(candidate, ec) && !ec) {
                dir_ = candidate;
                return;
            }
        }
    }

    ~ScopedTempDir() {
        if (!dir_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
    }

    ScopedTempDir(const ScopedTempDir &)             = delete;
    ScopedTempDir & operator=(const ScopedTempDir &) = delete;

    bool valid() const { return !dir_.empty(); }

    const std::filesystem::path & path() const { return dir_; }

    std::filesystem::path child(const std::string & name) const { return dir_ / name; }

  private:
    std::filesystem::path dir_;
};

static void encode_f32_le_bytes(float val, uint8_t out[4]) {
    uint32_t bits = 0;
    memcpy(&bits, &val, sizeof(uint32_t));
    out[0] = (uint8_t) (bits & 0xffu);
    out[1] = (uint8_t) ((bits >> 8) & 0xffu);
    out[2] = (uint8_t) ((bits >> 16) & 0xffu);
    out[3] = (uint8_t) ((bits >> 24) & 0xffu);
}

static void append_u32_le(std::vector<uint8_t> & dst, uint32_t bits) {
    dst.push_back((uint8_t) (bits & 0xffu));
    dst.push_back((uint8_t) ((bits >> 8) & 0xffu));
    dst.push_back((uint8_t) ((bits >> 16) & 0xffu));
    dst.push_back((uint8_t) ((bits >> 24) & 0xffu));
}

static std::vector<uint8_t> floats_to_le_bytes(const std::vector<float> & vals) {
    std::vector<uint8_t> raw(vals.size() * 4);
    for (size_t i = 0; i < vals.size(); i++) {
        encode_f32_le_bytes(vals[i], &raw[i * 4]);
    }
    return raw;
}

static uint32_t float_bits(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(uint32_t));
    return bits;
}

static uint64_t ref_fnv1a64_bytes(const uint8_t * raw, size_t nbytes) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; i++) {
        h ^= raw[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool write_bytes_file(const std::filesystem::path & p, const uint8_t * data, size_t len) {
    const std::string path_str = p.string();
    FILE *            f        = fopen(path_str.c_str(), "wb");
    if (!f) {
        return false;
    }
    const size_t written = len > 0 ? fwrite(data, 1, len, f) : 0;
    const int    rc      = fclose(f);
    return written == len && rc == 0;
}

}  // namespace

static void init_dummy_ctx(DiTMeta & meta, AceSynth & ctx, int patch_size) {
    memset(&meta.cfg, 0, sizeof(meta.cfg));
    meta.cfg.out_channels = 64;
    meta.cfg.in_channels  = 192;
    meta.cfg.patch_size   = patch_size;
    meta.is_turbo         = false;

    ctx.store  = nullptr;
    ctx.meta   = &meta;
    ctx.Oc     = 64;
    ctx.ctx_ch = 128;
    ace_synth_default_params(&ctx.params);
}

static void init_dummy_state(const AceSynth & ctx, SynthState & s, int64_t seed, float duration) {
    request_init(&s.rr);
    s.rr.seed            = seed;
    s.rr.duration        = duration;
    s.Oc                 = ctx.Oc;
    s.ctx_ch             = ctx.ctx_ch;
    s.have_cover         = false;
    s.is_repaint         = false;
    s.is_lego_region     = false;
    s.use_source_context = false;
    s.have_codes         = false;
    s.max_codes_len      = 0;
    s.duration           = duration;
    s.num_steps          = 8;
    s.guidance_scale     = 1.0f;
    s.shift              = 1.0f;
    s.cover_steps        = -1;
    s.T_unpadded         = 0;
    s.T                  = 0;
    s.S                  = 0;
    s.enc_S              = 0;
    debug_init(&s.dbg, nullptr);
    ops_build_schedule(s);
}

static std::vector<float> make_synthetic_noise(int T, int ch, uint32_t tag) {
    std::vector<float> buf((size_t) T * (size_t) ch);
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < ch; c++) {
            const float x            = (float) ((t * 131 + c * 17 + (int) tag) % 997) * 0.0031f - 1.5f;
            buf[(size_t) t * ch + c] = x;
        }
    }
    return buf;
}

static int test_default_philox_unchanged() {
    DiTMeta  meta;
    AceSynth ctx;
    init_dummy_ctx(meta, ctx, 2);

    AceRequest reqs[2];
    request_init(&reqs[0]);
    request_init(&reqs[1]);
    reqs[0].seed     = 42;
    reqs[1].seed     = 1337;
    reqs[0].duration = 0.4f;
    reqs[1].duration = 0.4f;

    SynthState s;
    init_dummy_state(ctx, s, reqs[0].seed, 0.4f);
    CHECK(ops_resolve_T(&ctx, s) == 0);
    CHECK(s.T_unpadded == 10);
    CHECK(s.T == 10);
    s.context.assign((size_t) 2 * s.T * s.ctx_ch, 0.0f);

    CHECK(ops_init_noise(&ctx, reqs, 2, s) == 0);
    CHECK(s.noise.size() == (size_t) 2 * s.Oc * s.T);

    std::vector<float> ref0((size_t) s.Oc * s.T);
    std::vector<float> ref1((size_t) s.Oc * s.T);
    philox_randn(42, ref0.data(), s.Oc * s.T, true);
    philox_randn(1337, ref1.data(), s.Oc * s.T, true);

    CHECK(memcmp(s.noise.data(), ref0.data(), ref0.size() * sizeof(float)) == 0);
    CHECK(memcmp(s.noise.data() + ref0.size(), ref1.data(), ref1.size() * sizeof(float)) == 0);
    printf("[PASS] [UNIT] test_default_philox_unchanged\n");
    return 0;
}

static int test_exact_injection_and_seed_independence() {
    DiTMeta  meta;
    AceSynth ctx;
    init_dummy_ctx(meta, ctx, 2);

    const int          T   = 8;
    std::vector<float> ext = make_synthetic_noise(T, 64, 7);
    const uint64_t     h   = init_noise_fnv1a64(ext.data(), ext.size());

    AceRequest req_a;
    request_init(&req_a);
    req_a.seed     = 42;
    req_a.duration = (float) T / 25.0f;

    AceRequest req_b = req_a;
    req_b.seed       = 987654321LL;

    SynthState sa, sb;
    init_dummy_state(ctx, sa, req_a.seed, req_a.duration);
    init_dummy_state(ctx, sb, req_b.seed, req_b.duration);
    CHECK(ops_resolve_T(&ctx, sa) == 0);
    CHECK(ops_resolve_T(&ctx, sb) == 0);
    sa.context.assign((size_t) sa.T * sa.ctx_ch, 0.0f);
    sb.context.assign((size_t) sb.T * sb.ctx_ch, 0.0f);

    CHECK(ops_init_noise(&ctx, &req_a, 1, sa, ext.data(), T) == 0);
    CHECK(ops_init_noise(&ctx, &req_b, 1, sb, ext.data(), T) == 0);

    CHECK(sa.noise.size() == ext.size());
    CHECK(memcmp(sa.noise.data(), ext.data(), ext.size() * sizeof(float)) == 0);
    CHECK(memcmp(sb.noise.data(), ext.data(), ext.size() * sizeof(float)) == 0);
    CHECK(init_noise_fnv1a64(sa.noise.data(), sa.noise.size()) == h);
    CHECK(sa.seeds[0] == 42 && sb.seeds[0] == 987654321LL);

    printf("[PASS] [UNIT] test_exact_injection_and_seed_independence\n");
    return 0;
}

static int test_odd_even_padding_generalized() {
    // 1. patch_size=2 with T_unpadded=4435 -> T=4436 (887 codes @ 5 frames/code)
    {
        DiTMeta  meta;
        AceSynth ctx;
        init_dummy_ctx(meta, ctx, 2);

        AceRequest req;
        request_init(&req);
        req.seed = 100;

        SynthState s;
        init_dummy_state(ctx, s, req.seed, 177.4f);
        s.have_codes    = true;
        s.max_codes_len = 887;
        CHECK(ops_resolve_T(&ctx, s) == 0);
        CHECK(s.T_unpadded == 4435);
        CHECK(s.T == 4436);
        s.context.assign((size_t) s.T * s.ctx_ch, 0.0f);

        std::vector<float> ext_4435 = make_synthetic_noise(4435, 64, 19);
        CHECK(ops_init_noise(&ctx, &req, 1, s, ext_4435.data(), 4435) == 0);
        CHECK(s.noise.size() == (size_t) 4436 * 64);
        CHECK(memcmp(s.noise.data(), ext_4435.data(), ext_4435.size() * sizeof(float)) == 0);
        for (int c = 0; c < 64; c++) {
            CHECK(s.noise[(size_t) 4435 * 64 + c] == 0.0f);
        }

        // Exact padded 4436 also accepted verbatim
        std::vector<float> ext_4436 = make_synthetic_noise(4436, 64, 23);
        CHECK(ops_init_noise(&ctx, &req, 1, s, ext_4436.data(), 4436) == 0);
        CHECK(memcmp(s.noise.data(), ext_4436.data(), ext_4436.size() * sizeof(float)) == 0);

        // Neighboring invalid lengths rejected without fallback
        std::vector<float> bad_4434 = make_synthetic_noise(4434, 64, 1);
        std::vector<float> bad_4437 = make_synthetic_noise(4437, 64, 1);
        CHECK(ops_init_noise(&ctx, &req, 1, s, bad_4434.data(), 4434) != 0);
        CHECK(ops_init_noise(&ctx, &req, 1, s, bad_4437.data(), 4437) != 0);
    }

    // 2. Generalized patch_size=4: T_unpadded=9 -> T=12
    {
        std::vector<float> dst;
        int                zpad = -1;
        std::string        err;
        std::vector<float> ext9 = make_synthetic_noise(9, 64, 31);
        CHECK(init_noise_prepare(ext9.data(), 9, 9, 12, 64, 1, dst, &zpad, &err) == 0);
        CHECK(zpad == 3);
        CHECK(dst.size() == (size_t) 12 * 64);
        CHECK(memcmp(dst.data(), ext9.data(), ext9.size() * sizeof(float)) == 0);
        for (size_t i = (size_t) 9 * 64; i < dst.size(); i++) {
            CHECK(float_bits(dst[i]) == 0x00000000u);
        }

        // Intermediate unaligned lengths 8, 10, 11 must be rejected
        std::vector<float> ext11 = make_synthetic_noise(11, 64, 1);
        CHECK(init_noise_prepare(ext11.data(), 8, 9, 12, 64, 1, dst, &zpad, &err) != 0);
        CHECK(init_noise_prepare(ext11.data(), 10, 9, 12, 64, 1, dst, &zpad, &err) != 0);
        CHECK(init_noise_prepare(ext11.data(), 11, 9, 12, 64, 1, dst, &zpad, &err) != 0);
    }

    // 3. Already-aligned T_unpadded=6 -> T=6 rejects T_in=5
    {
        std::vector<float> dst;
        std::string        err;
        std::vector<float> ext5 = make_synthetic_noise(5, 64, 1);
        CHECK(init_noise_prepare(ext5.data(), 5, 6, 6, 64, 1, dst, nullptr, &err) != 0);
    }

    printf("[PASS] [UNIT] test_odd_even_padding_generalized\n");
    return 0;
}

static int test_strict_validation_errors() {
    std::string        err;
    std::vector<float> valid = make_synthetic_noise(6, 64, 5);

    // Empty / non-multiple / oversized buffer checks
    CHECK(init_noise_validate_buffer(valid.data(), 0, 64, INIT_NOISE_MAX_FRAMES, &err) == INIT_NOISE_ERR_INVALID);
    CHECK(init_noise_validate_buffer(nullptr, 256, 64, INIT_NOISE_MAX_FRAMES, &err) == INIT_NOISE_ERR_INVALID);
    CHECK(init_noise_validate_buffer(valid.data(), 255, 64, INIT_NOISE_MAX_FRAMES, &err) == INIT_NOISE_ERR_INVALID);
    CHECK(init_noise_validate_buffer(valid.data(), 257, 64, INIT_NOISE_MAX_FRAMES, &err) == INIT_NOISE_ERR_INVALID);
    CHECK(init_noise_validate_buffer(valid.data(), (size_t) (INIT_NOISE_MAX_FRAMES + 1) * 64 * sizeof(float), 64,
                                     INIT_NOISE_MAX_FRAMES, &err) == INIT_NOISE_ERR_TOO_LARGE);

    // NaN / +Inf / -Inf rejected
    {
        std::vector<float> bad = valid;
        bad[0]                 = std::numeric_limits<float>::quiet_NaN();
        CHECK(init_noise_validate_buffer(bad.data(), bad.size() * sizeof(float), 64, INIT_NOISE_MAX_FRAMES, &err) ==
              INIT_NOISE_ERR_INVALID);
    }
    {
        std::vector<float> bad = valid;
        bad[bad.size() / 2]    = std::numeric_limits<float>::infinity();
        CHECK(init_noise_validate_buffer(bad.data(), bad.size() * sizeof(float), 64, INIT_NOISE_MAX_FRAMES, &err) ==
              INIT_NOISE_ERR_INVALID);
    }
    {
        std::vector<float> bad = valid;
        bad.back()             = -std::numeric_limits<float>::infinity();
        CHECK(init_noise_validate_buffer(bad.data(), bad.size() * sizeof(float), 64, INIT_NOISE_MAX_FRAMES, &err) ==
              INIT_NOISE_ERR_INVALID);
    }

    // No silent fallback to Philox in ops_init_noise when invalid or batch_n > 1
    DiTMeta  meta;
    AceSynth ctx;
    init_dummy_ctx(meta, ctx, 2);

    AceRequest reqs[2];
    request_init(&reqs[0]);
    request_init(&reqs[1]);
    reqs[0].seed = 77;
    reqs[1].seed = 78;

    {
        SynthState s;
        init_dummy_state(ctx, s, 77, 0.24f);
        CHECK(ops_resolve_T(&ctx, s) == 0);
        CHECK(s.T == 6);
        s.context.assign((size_t) s.T * s.ctx_ch, 0.0f);

        // Wrong length -> must return -1 and leave s.noise empty (not Philox!)
        CHECK(ops_init_noise(&ctx, reqs, 1, s, valid.data(), 4) != 0);
        CHECK(s.noise.empty());

        // nullptr with non-zero init_noise_T -> must return -1 and leave s.noise empty
        CHECK(ops_init_noise(&ctx, reqs, 1, s, nullptr, 6) != 0);
        CHECK(s.noise.empty());

        // NaN injected via direct C API -> must return -1 and leave s.noise empty
        std::vector<float> bad = valid;
        bad[10]                = std::numeric_limits<float>::quiet_NaN();
        CHECK(ops_init_noise(&ctx, reqs, 1, s, bad.data(), 6) != 0);
        CHECK(s.noise.empty());

        // batch_n == 2 with external noise -> must return -1
        CHECK(ops_init_noise(&ctx, reqs, 2, s, valid.data(), 6) != 0);
        CHECK(s.noise.empty());
    }

    printf("[PASS] [UNIT] test_strict_validation_errors\n");
    return 0;
}

static int test_file_loader_roundtrip_and_errors() {
    ScopedTempDir tmp;
    CHECK(tmp.valid());

    std::vector<float> out;
    int                out_T = -1;
    std::string        err;

    // Missing file inside isolated temp dir
    const std::string p_missing = tmp.child("nonexistent_init_noise.f32").string();
    CHECK(!init_noise_load_file(p_missing.c_str(), 64, INIT_NOISE_MAX_FRAMES, out, &out_T, &err));
    CHECK(out.empty() && out_T == 0);

    // Valid synthetic file roundtrip (written as explicit LE bytes)
    const std::filesystem::path p_ok  = tmp.child("ok.f32");
    std::vector<float>          ref   = make_synthetic_noise(10, 64, 41);
    std::vector<uint8_t>        bytes = floats_to_le_bytes(ref);
    CHECK(write_bytes_file(p_ok, bytes.data(), bytes.size()));
    CHECK(init_noise_load_file(p_ok.string().c_str(), 64, INIT_NOISE_MAX_FRAMES, out, &out_T, &err));
    CHECK(out_T == 10);
    CHECK(out.size() == ref.size());
    CHECK(memcmp(out.data(), ref.data(), ref.size() * sizeof(float)) == 0);

    // Empty file
    const std::filesystem::path p_empty = tmp.child("empty.f32");
    CHECK(write_bytes_file(p_empty, nullptr, 0));
    CHECK(!init_noise_load_file(p_empty.string().c_str(), 64, INIT_NOISE_MAX_FRAMES, out, &out_T, &err));
    CHECK(out.empty() && out_T == 0);

    // Truncated file (not a multiple of 64 * 4 bytes: 255 bytes)
    const std::filesystem::path p_trunc = tmp.child("trunc.f32");
    CHECK(write_bytes_file(p_trunc, bytes.data(), 255));
    CHECK(!init_noise_load_file(p_trunc.string().c_str(), 64, INIT_NOISE_MAX_FRAMES, out, &out_T, &err));
    CHECK(out.empty() && out_T == 0);

    // File containing NaN encoded in LE bytes
    const std::filesystem::path p_nan     = tmp.child("nan.f32");
    std::vector<uint8_t>        nan_bytes = bytes;
    const size_t                nan_off   = 128 * 4;
    nan_bytes[nan_off + 0]                = 0x00;
    nan_bytes[nan_off + 1]                = 0x00;
    nan_bytes[nan_off + 2]                = 0xc0;
    nan_bytes[nan_off + 3]                = 0x7f;
    CHECK(write_bytes_file(p_nan, nan_bytes.data(), nan_bytes.size()));
    CHECK(!init_noise_load_file(p_nan.string().c_str(), 64, INIT_NOISE_MAX_FRAMES, out, &out_T, &err));
    CHECK(out.empty() && out_T == 0);

    printf("[PASS] [UNIT] test_file_loader_roundtrip_and_errors\n");
    return 0;
}

static int test_cover_noise_strength_blend() {
    DiTMeta  meta;
    AceSynth ctx;
    init_dummy_ctx(meta, ctx, 2);

    AceRequest req;
    request_init(&req);
    req.seed                 = 42;
    req.cover_noise_strength = 0.5f;

    SynthState s;
    init_dummy_state(ctx, s, req.seed, 0.32f);
    s.rr.cover_noise_strength = 0.5f;
    s.use_source_context      = true;
    s.have_cover              = true;
    s.T_cover                 = 8;
    s.T                       = 8;
    s.T_unpadded              = 8;
    s.S                       = 4;
    s.num_steps               = 5;
    // Schedule: [1.0, 0.75, 0.5, 0.25, 0.1] -> effective_noise_level = 0.5 -> nearest_t = 0.5 (index 2)
    s.schedule            = { 1.0f, 0.75f, 0.5f, 0.25f, 0.1f };
    s.cover_latents       = make_synthetic_noise(8, 64, 3);
    s.noise_blend_latents = make_synthetic_noise(8, 64, 9);
    s.context.assign((size_t) s.T * s.ctx_ch, 0.0f);

    std::vector<float> ext = make_synthetic_noise(8, 64, 15);
    CHECK(ops_init_noise(&ctx, &req, 1, s, ext.data(), 8) == 0);
    CHECK(s.num_steps == 3);

    for (size_t i = 0; i < ext.size(); i++) {
        const float expected = 0.5f * ext[i] + 0.5f * s.noise_blend_latents[i];
        CHECK(fabsf(s.noise[i] - expected) < 1e-6f);
    }

    printf("[PASS] [UNIT] test_cover_noise_strength_blend\n");
    return 0;
}

static int test_debug_dump_replay() {
    ScopedTempDir tmp;
    CHECK(tmp.valid());
    const std::string dump_dir = tmp.path().string();

    DiTMeta  meta;
    AceSynth ctx;
    init_dummy_ctx(meta, ctx, 2);

    AceRequest req;
    request_init(&req);
    req.seed = 2026;

    SynthState s;
    init_dummy_state(ctx, s, req.seed, 0.20f);
    s.have_codes    = true;
    s.max_codes_len = 1;  // T_unpadded=5 -> T=6
    CHECK(ops_resolve_T(&ctx, s) == 0);
    CHECK(s.T_unpadded == 5 && s.T == 6);
    s.context.assign((size_t) s.T * s.ctx_ch, 0.0f);
    debug_init(&s.dbg, dump_dir.c_str());

    std::vector<float> ext = make_synthetic_noise(5, 64, 73);
    CHECK(ops_init_noise(&ctx, &req, 1, s, ext.data(), 5) == 0);

    std::vector<int>   shape;
    std::vector<float> dumped = debug_load(tmp.child("noise.bin").string().c_str(), shape);

    CHECK(shape.size() == 2 && shape[0] == 6 && shape[1] == 64);
    CHECK(dumped.size() == s.noise.size());
    CHECK(memcmp(dumped.data(), s.noise.data(), s.noise.size() * sizeof(float)) == 0);
    CHECK(memcmp(dumped.data(), ext.data(), ext.size() * sizeof(float)) == 0);
    for (int c = 0; c < 64; c++) {
        CHECK(dumped[(size_t) 5 * 64 + c] == 0.0f);
    }

    printf("[PASS] [UNIT] test_debug_dump_replay\n");
    return 0;
}

static int test_unaligned_byte_decode_and_bounds() {
    std::vector<float>   ref     = make_synthetic_noise(3, 64, 99);
    std::vector<uint8_t> payload = floats_to_le_bytes(ref);
    std::string          err;
    std::vector<float>   decoded;

    // Decode from intentionally misaligned offsets (+1, +2, +3 bytes)
    for (size_t offset = 1; offset <= 3; offset++) {
        std::vector<uint8_t> padded(offset + payload.size() + 3, 0xa5);
        memcpy(padded.data() + offset, payload.data(), payload.size());
        const uint8_t * ptr = padded.data() + offset;

        CHECK(init_noise_decode_le_bytes(ptr, payload.size(), 64, INIT_NOISE_MAX_FRAMES, decoded, &err) == 3);
        CHECK(decoded.size() == ref.size());
        for (size_t i = 0; i < ref.size(); i++) {
            CHECK(float_bits(decoded[i]) == float_bits(ref[i]));
        }
    }

    // Boundary & overflow checks BEFORE allocation
    CHECK(init_noise_decode_le_bytes(payload.data(), 0, 64, INIT_NOISE_MAX_FRAMES, decoded, &err) ==
          INIT_NOISE_ERR_INVALID);
    CHECK(decoded.empty());
    CHECK(init_noise_decode_le_bytes(nullptr, payload.size(), 64, INIT_NOISE_MAX_FRAMES, decoded, &err) ==
          INIT_NOISE_ERR_INVALID);
    CHECK(init_noise_decode_le_bytes(payload.data(), 255, 64, INIT_NOISE_MAX_FRAMES, decoded, &err) ==
          INIT_NOISE_ERR_INVALID);
    CHECK(init_noise_decode_le_bytes(payload.data(), 257, 64, INIT_NOISE_MAX_FRAMES, decoded, &err) ==
          INIT_NOISE_ERR_INVALID);

    // Exact max frame count (15000 frames) succeeds
    {
        std::vector<uint8_t> max_buf((size_t) INIT_NOISE_MAX_FRAMES * 64 * 4, 0);
        // Put 1.0f LE (0x3f800000) in first and last float
        max_buf[2]                  = 0x80;
        max_buf[3]                  = 0x3f;
        max_buf[max_buf.size() - 2] = 0x80;
        max_buf[max_buf.size() - 1] = 0x3f;
        CHECK(init_noise_decode_le_bytes(max_buf.data(), max_buf.size(), 64, INIT_NOISE_MAX_FRAMES, decoded, &err) ==
              INIT_NOISE_MAX_FRAMES);
        CHECK(decoded.front() == 1.0f && decoded.back() == 1.0f);
    }

    // Overflow & > max_frames rejected before allocation
    size_t out_frames = 999;
    CHECK(init_noise_validate_raw_size((size_t) (INIT_NOISE_MAX_FRAMES + 1) * 256, 64, INIT_NOISE_MAX_FRAMES,
                                       &out_frames, &err) == INIT_NOISE_ERR_TOO_LARGE);
    CHECK(out_frames == 0);
    CHECK(init_noise_validate_raw_size(std::numeric_limits<size_t>::max() - 255, 64, INIT_NOISE_MAX_FRAMES,
                                       &out_frames, &err) == INIT_NOISE_ERR_TOO_LARGE);
    CHECK(init_noise_validate_raw_size(std::numeric_limits<size_t>::max() - 254, 64, INIT_NOISE_MAX_FRAMES,
                                       &out_frames, &err) == INIT_NOISE_ERR_INVALID);
    CHECK(init_noise_validate_raw_size(((size_t) std::numeric_limits<int>::max() + 1) * 4, 1,
                                       std::numeric_limits<int>::max(), &out_frames, &err) == INIT_NOISE_ERR_TOO_LARGE);
    CHECK(init_noise_validate_raw_size(std::numeric_limits<size_t>::max(), 1, std::numeric_limits<int>::max(),
                                       &out_frames, &err) == INIT_NOISE_ERR_INVALID);

    // Misaligned NaN / +Inf / -Inf rejected cleanly
    const uint32_t bad_patterns[3] = { 0x7fc00000u, 0x7f800000u, 0xff800000u };
    for (int k = 0; k < 3; k++) {
        std::vector<uint8_t> bad_padded(1 + 256, 0);
        uint8_t *            ptr = bad_padded.data() + 1;
        ptr[4 * 7 + 0]           = (uint8_t) (bad_patterns[k] & 0xffu);
        ptr[4 * 7 + 1]           = (uint8_t) ((bad_patterns[k] >> 8) & 0xffu);
        ptr[4 * 7 + 2]           = (uint8_t) ((bad_patterns[k] >> 16) & 0xffu);
        ptr[4 * 7 + 3]           = (uint8_t) ((bad_patterns[k] >> 24) & 0xffu);
        CHECK(init_noise_decode_le_bytes(ptr, 256, 64, INIT_NOISE_MAX_FRAMES, decoded, &err) == INIT_NOISE_ERR_INVALID);
        CHECK(decoded.empty());
    }

    printf("[PASS] [UNIT] test_unaligned_byte_decode_and_bounds\n");
    return 0;
}

static int test_le_byte_fixtures_and_fnv1a() {
    // Host-endianness-independent IEEE-754 little-endian bit patterns for 1 frame (64 floats)
    const uint32_t patterns[10] = {
        0x3f800000u,  // +1.0f
        0xbf800000u,  // -1.0f
        0x00000000u,  // +0.0f
        0x80000000u,  // -0.0f
        0x40490fdbu,  // 3.1415927f
        0xc2f6e979u,  // -123.456f
        0x00000001u,  // smallest positive subnormal
        0x80000001u,  // smallest negative subnormal
        0x7f7fffffu,  // FLT_MAX
        0xff7fffffu,  // -FLT_MAX
    };

    std::vector<uint8_t> fixture;
    fixture.reserve(64 * 4);
    for (int c = 0; c < 64; c++) {
        append_u32_le(fixture, patterns[c % 10]);
    }
    CHECK(fixture.size() == 256);

    // Decode from raw LE bytes and verify exact IEEE-754 bit patterns
    std::vector<float> decoded;
    std::string        err;
    CHECK(init_noise_decode_le_bytes(fixture.data(), fixture.size(), 64, INIT_NOISE_MAX_FRAMES, decoded, &err) == 1);
    CHECK(decoded.size() == 64);
    for (int c = 0; c < 64; c++) {
        CHECK(float_bits(decoded[c]) == patterns[c % 10]);
    }
    // Explicitly distinguish +0.0f and -0.0f
    CHECK(float_bits(decoded[2]) == 0x00000000u);
    CHECK(float_bits(decoded[3]) == 0x80000000u);

    // FNV-1a must match raw LE byte-stream FNV-1a
    CHECK(init_noise_fnv1a64(decoded.data(), decoded.size()) == ref_fnv1a64_bytes(fixture.data(), fixture.size()));

    // Zero-padding preserve exact bit patterns on frame 0 and exact +0.0f (0x00000000) on frame 1
    std::vector<float> prepared;
    int                zpad = -1;
    CHECK(init_noise_prepare(decoded.data(), 1, 1, 2, 64, 1, prepared, &zpad, &err) == 0);
    CHECK(zpad == 1);
    CHECK(prepared.size() == 128);
    for (int c = 0; c < 64; c++) {
        CHECK(float_bits(prepared[c]) == patterns[c % 10]);
        CHECK(float_bits(prepared[64 + c]) == 0x00000000u);
    }

    // File loader roundtrip over byte-level LE fixture
    ScopedTempDir tmp;
    CHECK(tmp.valid());
    const std::filesystem::path p_fix = tmp.child("le_fixture.f32");
    CHECK(write_bytes_file(p_fix, fixture.data(), fixture.size()));
    std::vector<float> loaded;
    int                loaded_T = 0;
    CHECK(init_noise_load_file(p_fix.string().c_str(), 64, INIT_NOISE_MAX_FRAMES, loaded, &loaded_T, &err));
    CHECK(loaded_T == 1 && loaded.size() == 64);
    for (int c = 0; c < 64; c++) {
        CHECK(float_bits(loaded[c]) == patterns[c % 10]);
    }

    // Invalid IEEE-754 non-finite LE fixtures: qNaN, sNaN, +Inf, -Inf
    const uint32_t nonfinite[4] = { 0x7fc00001u, 0x7f800001u, 0x7f800000u, 0xff800000u };
    for (int i = 0; i < 4; i++) {
        std::vector<uint8_t> bad_fix = fixture;
        bad_fix[0]                   = (uint8_t) (nonfinite[i] & 0xffu);
        bad_fix[1]                   = (uint8_t) ((nonfinite[i] >> 8) & 0xffu);
        bad_fix[2]                   = (uint8_t) ((nonfinite[i] >> 16) & 0xffu);
        bad_fix[3]                   = (uint8_t) ((nonfinite[i] >> 24) & 0xffu);
        CHECK(init_noise_decode_le_bytes(bad_fix.data(), bad_fix.size(), 64, INIT_NOISE_MAX_FRAMES, decoded, &err) ==
              INIT_NOISE_ERR_INVALID);
    }

    printf("[PASS] [UNIT] test_le_byte_fixtures_and_fnv1a\n");
    return 0;
}

static int test_scoped_temp_dir_raii() {
    std::filesystem::path p1;
    std::filesystem::path p2;
    std::filesystem::path sibling;
    {
        ScopedTempDir d1;
        ScopedTempDir d2;
        CHECK(d1.valid() && d2.valid());
        p1 = d1.path();
        p2 = d2.path();
        CHECK(p1 != p2);
        CHECK(!p1.is_relative());
        CHECK(std::filesystem::exists(p1) && std::filesystem::exists(p2));

        // Create files inside d1 and d2 plus a sibling that must NOT be deleted by d1/d2
        CHECK(write_bytes_file(d1.child("a.bin"), (const uint8_t *) "abc", 3));
        CHECK(write_bytes_file(d2.child("b.bin"), (const uint8_t *) "def", 3));
        sibling = p1.parent_path() / (p1.filename().string() + "-sibling.tmp");
        CHECK(write_bytes_file(sibling, (const uint8_t *) "keep", 4));
    }
    CHECK(!std::filesystem::exists(p1));
    CHECK(!std::filesystem::exists(p2));
    CHECK(std::filesystem::exists(sibling));
    std::error_code ec;
    std::filesystem::remove(sibling, ec);
    CHECK(!std::filesystem::exists(sibling));

    printf("[PASS] [UNIT] test_scoped_temp_dir_raii\n");
    return 0;
}

static int test_http_multipart_integration() {
    std::atomic<int>   jobs_enqueued{ 0 };
    std::mutex         cap_mu;
    std::vector<float> captured_noise;
    int                captured_T   = 0;
    uint64_t           captured_fnv = 0;

    httplib::Server svr;
    svr.set_payload_max_length(256 * 1024 * 1024);

    svr.Post("/synth", [&](const httplib::Request & req, httplib::Response & res) {
        if (!req.is_multipart_form_data()) {
            res.status = 400;
            res.set_content("{\"error\":\"expected multipart\"}", "application/json");
            return;
        }
        std::string json_body;
        if (req.form.has_file("request")) {
            json_body = req.form.get_file("request").content;
        } else if (req.form.has_field("request")) {
            json_body = req.form.get_field("request");
        } else {
            res.status = 400;
            res.set_content("{\"error\":\"missing request\"}", "application/json");
            return;
        }
        std::vector<AceRequest> ace_reqs;
        if (!request_parse_json_array(json_body.c_str(), &ace_reqs) || ace_reqs.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"invalid request json\"}", "application/json");
            return;
        }

        std::vector<float> noise;
        int                noise_T     = 0;
        int                http_status = 200;
        std::string        err;
        if (!server_extract_init_noise(req.form, noise, noise_T, http_status, err)) {
            res.status = http_status;
            res.set_content("{\"error\":\"" + err + "\"}", "application/json");
            return;
        }
        if (!server_validate_init_noise_batch(ace_reqs, noise_T, err)) {
            res.status = 400;
            res.set_content("{\"error\":\"" + err + "\"}", "application/json");
            return;
        }

        {
            std::lock_guard<std::mutex> lk(cap_mu);
            captured_noise = std::move(noise);
            captured_T     = noise_T;
            captured_fnv   = noise_T > 0 ? init_noise_fnv1a64(captured_noise.data(), captured_noise.size()) : 0;
        }
        jobs_enqueued.fetch_add(1);
        res.status = 200;
        res.set_content("{\"id\":\"job_test\"}", "application/json");
    });

    const int port = svr.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    std::thread srv_thread([&]() { svr.listen_after_bind(); });
    while (!svr.is_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(30);

    const std::string req_single = "{\"caption\":\"test track\",\"duration\":1.0,\"synth_batch_size\":1}";

    // 1. Valid 2-frame LE multipart upload -> 200, jobs_enqueued == 1, exact decoded payload
    {
        const std::vector<float>   ref     = make_synthetic_noise(2, 64, 55);
        const std::vector<uint8_t> raw     = floats_to_le_bytes(ref);
        const std::string          raw_str(reinterpret_cast<const char *>(raw.data()), raw.size());
        httplib::UploadFormDataItems items = {
            { "request",    req_single, "",               "application/json"         },
            { "init_noise", raw_str,    "init_noise.f32", "application/octet-stream" },
        };
        auto res = cli.Post("/synth", items);
        CHECK(res && res->status == 200);
        CHECK(jobs_enqueued.load() == 1);
        std::lock_guard<std::mutex> lk(cap_mu);
        CHECK(captured_T == 2);
        CHECK(captured_noise.size() == ref.size());
        CHECK(memcmp(captured_noise.data(), ref.data(), ref.size() * sizeof(float)) == 0);
        CHECK(captured_fnv == init_noise_fnv1a64(ref.data(), ref.size()));
    }

    const int baseline_jobs = jobs_enqueued.load();

    // 2. Empty (0 bytes), 255 bytes, 257 bytes -> 400, no job enqueued
    const size_t bad_sizes[3] = { 0, 255, 257 };
    for (size_t sz : bad_sizes) {
        std::string                  raw_str(sz, '\x01');
        httplib::UploadFormDataItems items = {
            { "request",    req_single, "",        "application/json"         },
            { "init_noise", raw_str,    "bad.f32", "application/octet-stream" },
        };
        auto res = cli.Post("/synth", items);
        CHECK(res && res->status == 400);
        CHECK(jobs_enqueued.load() == baseline_jobs);
    }

    // 3. NaN / +Inf / -Inf -> 400, no job enqueued
    const uint32_t bad_vals[3] = { 0x7fc00000u, 0x7f800000u, 0xff800000u };
    for (uint32_t pat : bad_vals) {
        std::string raw_str(256, '\0');
        raw_str[0] = (char) (pat & 0xffu);
        raw_str[1] = (char) ((pat >> 8) & 0xffu);
        raw_str[2] = (char) ((pat >> 16) & 0xffu);
        raw_str[3] = (char) ((pat >> 24) & 0xffu);
        httplib::UploadFormDataItems items = {
            { "request",    req_single, "",        "application/json"         },
            { "init_noise", raw_str,    "bad.f32", "application/octet-stream" },
        };
        auto res = cli.Post("/synth", items);
        CHECK(res && res->status == 400);
        CHECK(jobs_enqueued.load() == baseline_jobs);
    }

    // 4. Duplicate init_noise file parts -> 400, no job enqueued
    {
        std::string                  raw_str(256, '\0');
        httplib::UploadFormDataItems items = {
            { "request",    req_single, "",      "application/json"         },
            { "init_noise", raw_str,    "a.f32", "application/octet-stream" },
            { "init_noise", raw_str,    "b.f32", "application/octet-stream" },
        };
        auto res = cli.Post("/synth", items);
        CHECK(res && res->status == 400);
        CHECK(jobs_enqueued.load() == baseline_jobs);
    }

    // 5. init_noise sent as text form field without filename (e.g. path string) -> 400, no job enqueued
    {
        httplib::UploadFormDataItems items = {
            { "request",    req_single,           "", "application/json" },
            { "init_noise", "/etc/passwd",        "", "text/plain"       },
        };
        auto res = cli.Post("/synth", items);
        CHECK(res && res->status == 400);
        CHECK(jobs_enqueued.load() == baseline_jobs);
    }

    // 6. Batch > 1 (JSON array and synth_batch_size=2) with valid init_noise -> 400, no job enqueued
    {
        std::string raw_str(256, '\0');
        const std::string req_arr =
            "[{\"caption\":\"a\",\"duration\":1.0},{\"caption\":\"b\",\"duration\":1.0}]";
        httplib::UploadFormDataItems items1 = {
            { "request",    req_arr, "",        "application/json"         },
            { "init_noise", raw_str, "n.f32",   "application/octet-stream" },
        };
        auto res1 = cli.Post("/synth", items1);
        CHECK(res1 && res1->status == 400);
        CHECK(jobs_enqueued.load() == baseline_jobs);

        const std::string            req_sbs2 = "{\"caption\":\"a\",\"duration\":1.0,\"synth_batch_size\":2}";
        httplib::UploadFormDataItems items2   = {
            { "request",    req_sbs2, "",      "application/json"         },
            { "init_noise", raw_str,  "n.f32", "application/octet-stream" },
        };
        auto res2 = cli.Post("/synth", items2);
        CHECK(res2 && res2->status == 400);
        CHECK(jobs_enqueued.load() == baseline_jobs);
    }

    // 7. Oversized (15001 frames = 3840256 bytes) -> 413, no job enqueued
    {
        std::string                  oversized((size_t) (INIT_NOISE_MAX_FRAMES + 1) * 256, '\0');
        httplib::UploadFormDataItems items = {
            { "request",    req_single, "",         "application/json"         },
            { "init_noise", oversized,  "over.f32", "application/octet-stream" },
        };
        auto res = cli.Post("/synth", items);
        CHECK(res && res->status == 413);
        CHECK(jobs_enqueued.load() == baseline_jobs);
    }

    // 8. Exact limit (15000 frames = 3840000 bytes) -> 200, jobs_enqueued incremented
    {
        std::string                  exact_max((size_t) INIT_NOISE_MAX_FRAMES * 256, '\0');
        httplib::UploadFormDataItems items = {
            { "request",    req_single, "",        "application/json"         },
            { "init_noise", exact_max,  "max.f32", "application/octet-stream" },
        };
        auto res = cli.Post("/synth", items);
        CHECK(res && res->status == 200);
        CHECK(jobs_enqueued.load() == baseline_jobs + 1);
    }

    // 9. Omitted init_noise -> 200, default Philox path (captured_T == 0)
    {
        httplib::UploadFormDataItems items = {
            { "request", req_single, "", "application/json" },
        };
        auto res = cli.Post("/synth", items);
        CHECK(res && res->status == 200);
        CHECK(jobs_enqueued.load() == baseline_jobs + 2);
        std::lock_guard<std::mutex> lk(cap_mu);
        CHECK(captured_T == 0 && captured_noise.empty());
    }

    svr.stop();
    srv_thread.join();

    printf("[PASS] [HTTP-INTEGRATION] test_http_multipart_integration\n");
    return 0;
}

int main() {
    if (test_default_philox_unchanged() != 0) {
        return 1;
    }
    if (test_exact_injection_and_seed_independence() != 0) {
        return 1;
    }
    if (test_odd_even_padding_generalized() != 0) {
        return 1;
    }
    if (test_strict_validation_errors() != 0) {
        return 1;
    }
    if (test_file_loader_roundtrip_and_errors() != 0) {
        return 1;
    }
    if (test_cover_noise_strength_blend() != 0) {
        return 1;
    }
    if (test_debug_dump_replay() != 0) {
        return 1;
    }
    if (test_unaligned_byte_decode_and_bounds() != 0) {
        return 1;
    }
    if (test_le_byte_fixtures_and_fnv1a() != 0) {
        return 1;
    }
    if (test_scoped_temp_dir_raii() != 0) {
        return 1;
    }
    if (test_http_multipart_integration() != 0) {
        return 1;
    }
    printf("ALL test-init-noise CHECKS PASSED (11/11)\n");
    return 0;
}
