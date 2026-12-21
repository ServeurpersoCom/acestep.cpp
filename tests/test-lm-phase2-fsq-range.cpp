// test-lm-phase2-fsq-range.cpp: CPU unit tests for Phase 2 audio code FSQ codebook bounds.
//
// Verifies that Phase 2 sampling restricts audio codes to the valid FSQ codebook
// [0..63999] (global token IDs [151669..215668]) plus EOS (TOKEN_IM_END = 151645),
// excluding the 1535 excess tokenizer audio tokens [64000..65534] (215669..217203)
// in both full-vocab (prefill / full head) and partial lm_head_phase2 layouts.

#include "fsq-detok.h"
#include "prompt.h"
#include "sampling.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            g_fail++;                                                         \
        }                                                                     \
    } while (0)

static const int V_FULL       = AUDIO_CODE_BASE + AUDIO_CODE_COUNT;  // 217204
static const int V_PARTIAL    = V_FULL - TOKEN_IM_END;               // 65559
static const int PARTIAL_CODE = AUDIO_CODE_BASE - TOKEN_IM_END;      // 24
static const int FALLBACK_C   = 7;

static void run_peak_test(const char * label,
                          bool         partial,
                          bool         use_cfg,
                          int          peak_global_tok,
                          int          expected_tok,
                          float        temperature,
                          float        top_p,
                          int          top_k) {
    const int logit_len   = partial ? V_PARTIAL : V_FULL;
    const int eos_idx     = partial ? 0 : TOKEN_IM_END;
    const int code_offset = partial ? PARTIAL_CODE : AUDIO_CODE_BASE;
    const int base_shift  = partial ? TOKEN_IM_END : 0;

    std::vector<float> cond(logit_len, -20.0f);
    std::vector<float> uncond(logit_len, -20.0f);

    // Secondary legal candidate at code FALLBACK_C
    cond[code_offset + FALLBACK_C]   = 5.0f;
    uncond[code_offset + FALLBACK_C] = 4.0f;  // after CFG(2.0): 4 + 2*(5-4) = 6.0

    int local_peak = peak_global_tok - base_shift;
    if (local_peak >= 0 && local_peak < logit_len) {
        cond[local_peak]   = 20.0f;
        uncond[local_peak] = 0.0f;  // after CFG(2.0): 40.0
    }

    std::vector<float> compact_buf;
    std::mt19937       rng(12345);
    int                tok = sample_phase2_audio_token(
        cond.data(), use_cfg ? uncond.data() : nullptr, logit_len, eos_idx, code_offset, AUDIO_CODE_FSQ_COUNT, 2.0f,
        temperature, top_p, top_k, rng, compact_buf);

    bool is_legal = (tok == TOKEN_IM_END) || (tok >= AUDIO_CODE_BASE && tok < AUDIO_CODE_BASE + AUDIO_CODE_FSQ_COUNT);
    CHECK(is_legal, label);
    CHECK(tok == expected_tok, label);
}

int main() {
    // 1. Constants integrity: tokenizer span stays 65535, FSQ codebook is 64000
    int fsq_prod = 1;
    for (int d = 0; d < FSQ_NDIMS; d++) {
        fsq_prod *= FSQ_LEVELS[d];
    }
    CHECK(fsq_prod == 64000, "FSQ_LEVELS product == 64000");
    CHECK(FSQ_CODEBOOK_SIZE == 64000, "FSQ_CODEBOOK_SIZE == 64000");
    CHECK(AUDIO_CODE_FSQ_COUNT == 64000, "AUDIO_CODE_FSQ_COUNT == 64000");
    CHECK(AUDIO_CODE_COUNT == 65535, "AUDIO_CODE_COUNT tokenizer span preserved as 65535");
    CHECK(AUDIO_CODE_BASE == 151669, "AUDIO_CODE_BASE == 151669");
    CHECK(TOKEN_IM_END == 151645, "TOKEN_IM_END == 151645");

    // 2. Boundary & excess synthetic peaks across full/partial heads, CFG on/off, sampling modes
    struct PeakCase {
        const char * name;
        int          peak_tok;
        int          expected_tok;
    };
    const PeakCase cases[] = {
        { "code_0_valid", AUDIO_CODE_BASE + 0, AUDIO_CODE_BASE + 0 },
        { "code_63999_valid", AUDIO_CODE_BASE + 63999, AUDIO_CODE_BASE + 63999 },
        { "code_64000_oob_excluded", AUDIO_CODE_BASE + 64000, AUDIO_CODE_BASE + FALLBACK_C },
        { "code_64130_oob_excluded", AUDIO_CODE_BASE + 64130, AUDIO_CODE_BASE + FALLBACK_C },
        { "code_64223_oob_excluded", AUDIO_CODE_BASE + 64223, AUDIO_CODE_BASE + FALLBACK_C },
        { "code_65534_oob_excluded", AUDIO_CODE_BASE + 65534, AUDIO_CODE_BASE + FALLBACK_C },
        { "eos_preserved", TOKEN_IM_END, TOKEN_IM_END },
        { "text_tok_0_excluded", 0, AUDIO_CODE_BASE + FALLBACK_C },
        { "im_start_excluded", TOKEN_IM_START, AUDIO_CODE_BASE + FALLBACK_C },
        { "think_excluded", TOKEN_THINK, AUDIO_CODE_BASE + FALLBACK_C },
        { "think_end_excluded", TOKEN_THINK_END, AUDIO_CODE_BASE + FALLBACK_C },
    };

    for (const auto & tc : cases) {
        // Full head (prefill / full lm_head) and partial head (lm_head_phase2)
        for (int partial = 0; partial <= 1; partial++) {
            for (int use_cfg = 0; use_cfg <= 1; use_cfg++) {
                // Default top_p=0.9, top_k=0, temp=0.85
                run_peak_test(tc.name, partial != 0, use_cfg != 0, tc.peak_tok, tc.expected_tok, 0.85f, 0.9f, 0);
                // top_k=10, top_p=0.95
                run_peak_test(tc.name, partial != 0, use_cfg != 0, tc.peak_tok, tc.expected_tok, 0.85f, 0.95f, 10);
                // Greedy (temperature=0)
                run_peak_test(tc.name, partial != 0, use_cfg != 0, tc.peak_tok, tc.expected_tok, 0.0f, 1.0f, 0);
            }
        }
    }

    // 3. Full vs partial head bit-identical results across a batch of seeds
    {
        std::vector<float> full_c(V_FULL, -5.0f), full_u(V_FULL, -5.0f);
        std::mt19937       init_rng(777);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        for (int v = 0; v < V_FULL; v++) {
            full_c[v] = nd(init_rng);
            full_u[v] = nd(init_rng);
        }
        // Inject huge peaks in excess region and text region
        full_c[AUDIO_CODE_BASE + 64130] = 100.0f;
        full_c[AUDIO_CODE_BASE + 64223] = 100.0f;
        full_c[TOKEN_THINK_END]         = 100.0f;

        std::vector<float> part_c(full_c.begin() + TOKEN_IM_END, full_c.end());
        std::vector<float> part_u(full_u.begin() + TOKEN_IM_END, full_u.end());

        std::vector<float> buf_full, buf_part;
        for (uint32_t seed = 1; seed <= 16; seed++) {
            std::mt19937 r1(seed), r2(seed);
            int          t1 = sample_phase2_audio_token(full_c.data(), full_u.data(), V_FULL, TOKEN_IM_END,
                                                        AUDIO_CODE_BASE, AUDIO_CODE_FSQ_COUNT, 2.0f, 0.85f, 0.9f, 0, r1,
                                                        buf_full);
            int          t2 = sample_phase2_audio_token(part_c.data(), part_u.data(), V_PARTIAL, 0, PARTIAL_CODE,
                                                        AUDIO_CODE_FSQ_COUNT, 2.0f, 0.85f, 0.9f, 0, r2, buf_part);
            CHECK(t1 == t2, "full vs partial head identical");
            CHECK(t1 == TOKEN_IM_END || (t1 >= AUDIO_CODE_BASE && t1 < AUDIO_CODE_BASE + AUDIO_CODE_FSQ_COUNT),
                  "batch sampled token strictly in legal FSQ range or EOS");
        }
    }

    // 4. Non-finite values in excluded excess/text regions must NOT poison legal support
    {
        std::vector<float> cond(V_FULL, -20.0f);
        cond[AUDIO_CODE_BASE + 42]    = 10.0f;
        cond[0]                       = std::numeric_limits<float>::quiet_NaN();
        cond[AUDIO_CODE_BASE + 64000] = std::numeric_limits<float>::quiet_NaN();
        cond[AUDIO_CODE_BASE + 65534] = std::numeric_limits<float>::infinity();
        std::vector<float> buf;
        std::mt19937       rng(99);
        int                tok = sample_phase2_audio_token(cond.data(), nullptr, V_FULL, TOKEN_IM_END, AUDIO_CODE_BASE,
                                                           AUDIO_CODE_FSQ_COUNT, 1.0f, 0.85f, 0.9f, 0, rng, buf);
        CHECK(tok == AUDIO_CODE_BASE + 42, "excluded non-finite logits do not poison legal support");
    }

    // 5. Fail-closed edge cases: empty support, NaN/+Inf in legal support, invalid bounds
    {
        std::vector<float> buf;
        std::mt19937       rng(99);

        // 5a. Empty support (all -Inf)
        std::vector<float> all_neginf(V_PARTIAL, -std::numeric_limits<float>::infinity());
        CHECK(sample_phase2_audio_token(all_neginf.data(), nullptr, V_PARTIAL, 0, PARTIAL_CODE, AUDIO_CODE_FSQ_COUNT,
                                        1.0f, 0.85f, 0.9f, 0, rng, buf) == -1,
              "empty support (-Inf everywhere) fails closed");

        // 5b. NaN in legal audio code
        std::vector<float> nan_code(V_PARTIAL, -10.0f);
        nan_code[PARTIAL_CODE + 123] = std::numeric_limits<float>::quiet_NaN();
        CHECK(sample_phase2_audio_token(nan_code.data(), nullptr, V_PARTIAL, 0, PARTIAL_CODE, AUDIO_CODE_FSQ_COUNT,
                                        1.0f, 0.85f, 0.9f, 0, rng, buf) == -1,
              "NaN in legal audio code fails closed");

        // 5c. +Inf in EOS
        std::vector<float> pinf_eos(V_PARTIAL, -10.0f);
        pinf_eos[0] = std::numeric_limits<float>::infinity();
        CHECK(sample_phase2_audio_token(pinf_eos.data(), nullptr, V_PARTIAL, 0, PARTIAL_CODE, AUDIO_CODE_FSQ_COUNT,
                                        1.0f, 0.85f, 0.9f, 0, rng, buf) == -1,
              "+Inf in EOS fails closed");

        // 5d. Invalid n_codes > AUDIO_CODE_FSQ_COUNT
        std::vector<float> ok(V_PARTIAL, 0.0f);
        CHECK(sample_phase2_audio_token(ok.data(), nullptr, V_PARTIAL, 0, PARTIAL_CODE, AUDIO_CODE_COUNT, 1.0f, 0.85f,
                                        0.9f, 0, rng, buf) == -1,
              "n_codes > AUDIO_CODE_FSQ_COUNT rejected");

        // 5e. Truncated logit_len
        CHECK(sample_phase2_audio_token(ok.data(), nullptr, PARTIAL_CODE + AUDIO_CODE_FSQ_COUNT - 1, 0, PARTIAL_CODE,
                                        AUDIO_CODE_FSQ_COUNT, 1.0f, 0.85f, 0.9f, 0, rng, buf) == -1,
              "truncated logit_len rejected");

        // 5f. Partial -Inf support with at least one finite candidate still succeeds
        std::vector<float> sparse(V_PARTIAL, -std::numeric_limits<float>::infinity());
        sparse[PARTIAL_CODE + 63999] = 3.0f;
        CHECK(sample_phase2_audio_token(sparse.data(), nullptr, V_PARTIAL, 0, PARTIAL_CODE, AUDIO_CODE_FSQ_COUNT, 1.0f,
                                        0.85f, 0.9f, 0, rng, buf) == AUDIO_CODE_BASE + 63999,
              "sparse finite support succeeds on 63999");
    }

    // 6. FSQ decode boundary sanity (0 and 63999 in [-1, 1])
    {
        float out0[FSQ_NDIMS], out_max[FSQ_NDIMS];
        fsq_decode_index(0, out0);
        fsq_decode_index(FSQ_CODEBOOK_SIZE - 1, out_max);
        bool ok0 = true, okm = true;
        for (int d = 0; d < FSQ_NDIMS; d++) {
            if (std::fabs(out0[d] - (-1.0f)) > 1e-6f) {
                ok0 = false;
            }
            if (std::fabs(out_max[d] - 1.0f) > 1e-6f) {
                okm = false;
            }
        }
        CHECK(ok0, "fsq_decode_index(0) == all -1.0");
        CHECK(okm, "fsq_decode_index(63999) == all +1.0");
    }

    printf("test-lm-phase2-fsq-range: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
