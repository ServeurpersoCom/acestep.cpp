// test-init-noise.cpp: CPU unit tests for external initial latent noise (init-noise.h + ops_init_noise)

#include "debug.h"
#include "init-noise.h"
#include "model-store.h"
#include "philox.h"
#include "pipeline-synth-impl.h"
#include "pipeline-synth-ops.h"
#include "request.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifdef _WIN32
#    include <direct.h>
#else
#    include <sys/stat.h>
#    include <unistd.h>
#endif

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", #cond, __FILE__, __LINE__);               \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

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
    s.rr.seed        = seed;
    s.rr.duration    = duration;
    s.Oc             = ctx.Oc;
    s.ctx_ch         = ctx.ctx_ch;
    s.have_cover     = false;
    s.is_repaint     = false;
    s.is_lego_region = false;
    s.use_source_context = false;
    s.have_codes     = false;
    s.max_codes_len  = 0;
    s.duration       = duration;
    s.num_steps      = 8;
    s.guidance_scale = 1.0f;
    s.shift          = 1.0f;
    s.cover_steps    = -1;
    s.T_unpadded     = 0;
    s.T              = 0;
    s.S              = 0;
    s.enc_S          = 0;
    debug_init(&s.dbg, nullptr);
    ops_build_schedule(s);
}

static std::vector<float> make_synthetic_noise(int T, int ch, uint32_t tag) {
    std::vector<float> buf((size_t) T * (size_t) ch);
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < ch; c++) {
            const float x              = (float) ((t * 131 + c * 17 + (int) tag) % 997) * 0.0031f - 1.5f;
            buf[(size_t) t * ch + c]   = x;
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
    printf("[PASS] test_default_philox_unchanged\n");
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

    printf("[PASS] test_exact_injection_and_seed_independence\n");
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
            CHECK(dst[i] == 0.0f);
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

    printf("[PASS] test_odd_even_padding_generalized\n");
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

    printf("[PASS] test_strict_validation_errors\n");
    return 0;
}

static int test_file_loader_roundtrip_and_errors() {
    std::vector<float> out;
    int                out_T = -1;
    std::string        err;

    // Missing file
    CHECK(!init_noise_load_file("/tmp/nonexistent_init_noise_test_file.f32", 64, INIT_NOISE_MAX_FRAMES, out, &out_T,
                                &err));
    CHECK(out.empty() && out_T == 0);

    // Valid synthetic file roundtrip
    const char *       p_ok = "/tmp/test_init_noise_ok.f32";
    std::vector<float> ref  = make_synthetic_noise(10, 64, 41);
    {
        FILE * f = fopen(p_ok, "wb");
        CHECK(f != nullptr);
        CHECK(fwrite(ref.data(), sizeof(float), ref.size(), f) == ref.size());
        fclose(f);
    }
    CHECK(init_noise_load_file(p_ok, 64, INIT_NOISE_MAX_FRAMES, out, &out_T, &err));
    remove(p_ok);
    CHECK(out_T == 10);
    CHECK(out.size() == ref.size());
    CHECK(memcmp(out.data(), ref.data(), ref.size() * sizeof(float)) == 0);

    // Empty file
    const char * p_empty = "/tmp/test_init_noise_empty.f32";
    {
        FILE * f = fopen(p_empty, "wb");
        CHECK(f != nullptr);
        fclose(f);
    }
    CHECK(!init_noise_load_file(p_empty, 64, INIT_NOISE_MAX_FRAMES, out, &out_T, &err));
    remove(p_empty);
    CHECK(out.empty() && out_T == 0);

    // Truncated file (not a multiple of 64 * 4 bytes)
    const char * p_trunc = "/tmp/test_init_noise_trunc.f32";
    {
        FILE * f = fopen(p_trunc, "wb");
        CHECK(f != nullptr);
        fwrite(ref.data(), 1, 255, f);
        fclose(f);
    }
    CHECK(!init_noise_load_file(p_trunc, 64, INIT_NOISE_MAX_FRAMES, out, &out_T, &err));
    remove(p_trunc);
    CHECK(out.empty() && out_T == 0);

    // File containing NaN
    const char * p_nan = "/tmp/test_init_noise_nan.f32";
    {
        std::vector<float> bad = ref;
        bad[128]               = std::numeric_limits<float>::quiet_NaN();
        FILE * f               = fopen(p_nan, "wb");
        CHECK(f != nullptr);
        fwrite(bad.data(), sizeof(float), bad.size(), f);
        fclose(f);
    }
    CHECK(!init_noise_load_file(p_nan, 64, INIT_NOISE_MAX_FRAMES, out, &out_T, &err));
    remove(p_nan);
    CHECK(out.empty() && out_T == 0);

    printf("[PASS] test_file_loader_roundtrip_and_errors\n");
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
    s.use_source_context = true;
    s.have_cover         = true;
    s.T_cover            = 8;
    s.T                  = 8;
    s.T_unpadded         = 8;
    s.S                  = 4;
    s.num_steps          = 5;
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

    printf("[PASS] test_cover_noise_strength_blend\n");
    return 0;
}

static int test_debug_dump_replay() {
    const char * dump_dir = "/tmp/test_init_noise_dump";
#ifdef _WIN32
    _mkdir(dump_dir);
#else
    mkdir(dump_dir, 0755);
#endif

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
    debug_init(&s.dbg, dump_dir);

    std::vector<float> ext = make_synthetic_noise(5, 64, 73);
    CHECK(ops_init_noise(&ctx, &req, 1, s, ext.data(), 5) == 0);

    std::vector<int>   shape;
    std::vector<float> dumped = debug_load("/tmp/test_init_noise_dump/noise.bin", shape);
    remove("/tmp/test_init_noise_dump/noise.bin");
    remove("/tmp/test_init_noise_dump/context.bin");
#ifdef _WIN32
    _rmdir(dump_dir);
#else
    rmdir(dump_dir);
#endif

    CHECK(shape.size() == 2 && shape[0] == 6 && shape[1] == 64);
    CHECK(dumped.size() == s.noise.size());
    CHECK(memcmp(dumped.data(), s.noise.data(), s.noise.size() * sizeof(float)) == 0);
    CHECK(memcmp(dumped.data(), ext.data(), ext.size() * sizeof(float)) == 0);
    for (int c = 0; c < 64; c++) {
        CHECK(dumped[(size_t) 5 * 64 + c] == 0.0f);
    }

    printf("[PASS] test_debug_dump_replay\n");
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
    printf("ALL test-init-noise CHECKS PASSED (7/7)\n");
    return 0;
}
