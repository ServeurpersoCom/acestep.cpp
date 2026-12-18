#pragma once
// ggml-ik-compat.h: compatibility shims for building acestep with ik_llama's ggml fork.
//
// When AUDIOCPP_GGML_IK_LLAMA is defined, this header provides shims for APIs
// that exist in stock llama.cpp ggml but not in ik_llama, and vice versa.
//
// Include this AFTER ggml.h / ggml-backend.h (it depends on them).

#ifdef AUDIOCPP_GGML_IK_LLAMA

// Ensure both ggml.h and ggml-backend.h are available.
// If the caller hasn't included them yet, we do it here.
#ifndef GGML_H
#include <ggml.h>
#endif
#ifndef GGML_BACKEND_H
#include <ggml-backend.h>
#endif

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// -----------------------------------------------------------------
// 1. Backend device/registry API
//    Stock ggml exposes ggml_backend_dev_by_name/type/count/get/init,
//    ggml_backend_init_best, ggml_backend_load_all, etc.
//    ik_llama only has the lower-level ggml_backend_reg_* API.
// -----------------------------------------------------------------

typedef struct ggml_backend_reg_s { ggml_backend_t backend; size_t index; const char * name; } ggml_backend_reg_s;
typedef ggml_backend_reg_s * ggml_backend_reg_t;

typedef struct ggml_backend_dev_s {
    ggml_backend_t backend;
    size_t index;
    const char * name;
    const char * description;
    int type;
} ggml_backend_dev_s;
typedef ggml_backend_dev_s * ggml_backend_dev_t;

#ifndef GGML_BACKEND_DEVICE_TYPE_CPU
enum ggml_backend_dev_type {
    GGML_BACKEND_DEVICE_TYPE_CPU = 0,
    GGML_BACKEND_DEVICE_TYPE_GPU = 1,
    GGML_BACKEND_DEVICE_TYPE_IGPU = 2,
    GGML_BACKEND_DEVICE_TYPE_ACCEL = 3,
    GGML_BACKEND_DEVICE_TYPE_META = 4,
};
#endif

typedef void (*ggml_backend_set_n_threads_t)(ggml_backend_t backend, int n_threads);

namespace ggml_ik_compat_impl {
static std::vector<ggml_backend_reg_s> s_regs;
static std::vector<ggml_backend_dev_s> s_devs;
static bool s_initialized = false;

static void ensure_initialized() {
    if (s_initialized) return;
    s_initialized = true;
    size_t n = ggml_backend_reg_get_count();
    for (size_t i = 0; i < n; i++) {
        const char * name = ggml_backend_reg_get_name(i);
        if (!name) name = "";
        ggml_backend_dev_s dev;
        dev.backend = nullptr; dev.index = i; dev.name = name; dev.description = name;
        dev.type = (std::strcmp(name, "CPU") == 0) ? GGML_BACKEND_DEVICE_TYPE_CPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        s_devs.push_back(dev);
        ggml_backend_reg_s reg; reg.backend = nullptr; reg.index = i; reg.name = name;
        s_regs.push_back(reg);
    }
}
}

static inline size_t ggml_backend_dev_count(void) {
    ggml_ik_compat_impl::ensure_initialized();
    return ggml_ik_compat_impl::s_devs.size();
}
static inline ggml_backend_dev_t ggml_backend_dev_get(size_t index) {
    ggml_ik_compat_impl::ensure_initialized();
    if (index >= ggml_ik_compat_impl::s_devs.size()) return nullptr;
    return &ggml_ik_compat_impl::s_devs[index];
}
static inline ggml_backend_dev_t ggml_backend_dev_by_name(const char * name) {
    ggml_ik_compat_impl::ensure_initialized();
    for (auto & dev : ggml_ik_compat_impl::s_devs) {
        if (dev.name && std::strcmp(dev.name, name) == 0) return &dev;
    }
    return nullptr;
}
static inline ggml_backend_dev_t ggml_backend_dev_by_type(enum ggml_backend_dev_type type) {
    ggml_ik_compat_impl::ensure_initialized();
    for (auto & dev : ggml_ik_compat_impl::s_devs) {
        if (dev.type == type) return &dev;
    }
    return nullptr;
}
static inline const char * ggml_backend_dev_name(ggml_backend_dev_t d) { return d ? d->name : nullptr; }
static inline const char * ggml_backend_dev_description(ggml_backend_dev_t d) { return d ? d->description : nullptr; }
static inline void ggml_backend_dev_memory(ggml_backend_dev_t d, size_t * free, size_t * total) {
    (void)d; if (free) *free = 0; if (total) *total = 0;
}
static inline enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t d) {
    return d ? static_cast<enum ggml_backend_dev_type>(d->type) : GGML_BACKEND_DEVICE_TYPE_CPU;
}
static inline ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t d) {
    if (!d) return nullptr; ggml_ik_compat_impl::ensure_initialized();
    if (d->index >= ggml_ik_compat_impl::s_regs.size()) return nullptr;
    return &ggml_ik_compat_impl::s_regs[d->index];
}
static inline ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t d, const char * params) {
    if (!d) return nullptr;
    return ggml_backend_reg_init_backend(d->index, params);
}
static inline ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t d) {
    (void)d; return nullptr;
}

static inline ggml_backend_t ggml_backend_init_by_type(enum ggml_backend_dev_type type, const char * params) {
    if (type == GGML_BACKEND_DEVICE_TYPE_CPU) return ggml_backend_cpu_init();
    return ggml_backend_reg_init_backend_from_str(params ? params : "");
}
static inline ggml_backend_t ggml_backend_init_by_name(const char * name, const char * params) {
    ggml_ik_compat_impl::ensure_initialized();
    for (auto & dev : ggml_ik_compat_impl::s_devs) {
        if (dev.name && std::strcmp(dev.name, name) == 0) {
            return ggml_backend_reg_init_backend(dev.index, params);
        }
    }
    return nullptr;
}
static inline ggml_backend_t ggml_backend_init_best(void) {
    return ggml_backend_cpu_init();
}

static inline void ggml_backend_load_all(void) { ggml_ik_compat_impl::ensure_initialized(); }

static inline void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    (void)reg;
    if (!name) return nullptr;
    if (std::strcmp(name, "ggml_backend_set_n_threads") == 0) return (void*)ggml_backend_cpu_set_n_threads;
    return nullptr;
}

static inline size_t ggml_backend_reg_count(void) {
    ggml_ik_compat_impl::ensure_initialized();
    return ggml_ik_compat_impl::s_regs.size();
}
static inline ggml_backend_reg_t ggml_backend_reg_get(size_t index) {
    ggml_ik_compat_impl::ensure_initialized();
    if (index >= ggml_ik_compat_impl::s_regs.size()) return nullptr;
    return &ggml_ik_compat_impl::s_regs[index];
}
static inline const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    return reg ? reg->name : nullptr;
}
static inline size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    return reg ? 1 : 0;
}
static inline ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    ggml_ik_compat_impl::ensure_initialized();
    if (!reg || index >= ggml_ik_compat_impl::s_devs.size()) return nullptr;
    return &ggml_ik_compat_impl::s_devs[reg->index];
}

static inline ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    ggml_ik_compat_impl::ensure_initialized();
    if (!backend) return nullptr;
    const char * bname = ggml_backend_name(backend);
    if (!bname) return nullptr;
    for (auto & dev : ggml_ik_compat_impl::s_devs) {
        if (dev.name && std::strcmp(dev.name, bname) == 0) { dev.backend = backend; return &dev; }
    }
    return nullptr;
}

// -----------------------------------------------------------------
// 2. ggml_type_traits / ggml_get_type_traits
//    Stock ggml: struct ggml_type_traits, returns const struct ggml_type_traits *
//    ik_llama: typedef struct {..} ggml_type_traits_t, returns by value via ggml_internal_get_type_traits
// -----------------------------------------------------------------
struct ggml_type_traits {
    int64_t  blck_size;
    int64_t  blck_size_interleave;
    size_t   type_size;
    bool     is_quantized;
    void (*to_float)(const void *, float *, int64_t);
    void (*from_float)(const float *, void *, int64_t);
    void (*from_float_ref)(const float *, void *, int64_t);
    void (*from_float_to_mat)(const float *, void *, int64_t, int64_t);
    void (*vec_dot)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
    enum ggml_type vec_dot_type;
    int64_t nrows;
    int64_t ncols;
    void (*gemv)(int, float *, size_t, const void *, size_t, const void *, size_t, int, int, int);
    void (*gemm)(int, float *, size_t, const void *, size_t, const void *, size_t, int, int, int);
    int64_t row_meta_size;
};

static inline const struct ggml_type_traits * ggml_get_type_traits_compat(enum ggml_type type) {
    static thread_local ggml_type_traits_t cached_raw;
    cached_raw = ggml_internal_get_type_traits(type);
    return reinterpret_cast<const struct ggml_type_traits*>(&cached_raw);
}
#define ggml_get_type_traits ggml_get_type_traits_compat

// -----------------------------------------------------------------
// 3. ggml_prec_set_acc: set op_params directly (no ggml_set_op_params_i32)
// -----------------------------------------------------------------
static inline bool ggml_prec_set_acc(struct ggml_tensor * a, enum ggml_prec prec) {
    const int32_t prec_i32 = (int32_t) prec;
    switch (a->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            a->op_params[0] = prec_i32;
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            a->op_params[3] = prec_i32;
            break;
        default:
            return false;
    }
    return true;
}

// -----------------------------------------------------------------
// 4. ggml_conv_2d_direct: native GGML_OP_CONV_2D if ik_llama provides it,
//    otherwise via im2col + mul_mat + permute
// -----------------------------------------------------------------
static inline struct ggml_tensor * ggml_conv_2d_direct_compat(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    struct ggml_tensor  * b,
    int s0, int s1, int p0, int p1, int d0, int d1)
{
    // a: conv kernel [KW, KH, IC, OC]; b: input [W, H, C, N]
    // output: [OW, OH, OC, N] with b->type.
    using fn_t = struct ggml_tensor * (*)(struct ggml_context *, struct ggml_tensor *, struct ggml_tensor *,
                                           int, int, int, int, int, int);
    // ik_llama's ggml_conv_2d() is an im2col+mul_mat decomposition that leaves
    // full-size intermediate tensors + a permute+cont copy in the graph (this
    // dominated the VAE decode time: ~56 s of 82 s at T=750). The fused
    // GGML_OP_CONV_2D kernel exists in ik_llama but had no builder; a patched
    // ik_llama exports ggml_conv_2d_direct(). Use it when present (resolved
    // lazily so acestep still links against unpatched ik_llama builds).
    static fn_t native = nullptr;
    static bool resolved = false;
    if (!resolved) {
        resolved = true;
        native = reinterpret_cast<fn_t>(dlsym(RTLD_DEFAULT, "ggml_conv_2d_direct"));
    }
    if (native) {
        return native(ctx, a, b, s0, s1, p0, p1, d0, d1);
    }
    GGML_ASSERT(a->ne[2] == b->ne[2]);
    // ggml_im2col(ctx, kernel, input, ...) -> [KW*KH*IC, OW, OH, N]
    struct ggml_tensor * im2col = ggml_im2col(ctx, a, b, s0, s1, p0, p1, d0, d1, true, a->type);
    const int64_t OW = im2col->ne[1];
    const int64_t OH = im2col->ne[2];
    const int64_t N  = im2col->ne[3];
    const int64_t OC = a->ne[3];
    // result [OC, OW*OH*N]: src0 = kernel_2d [K, OC], src1 = im2col_2d [K, OW*OH*N]
    struct ggml_tensor * kernel_2d = ggml_reshape_2d(ctx, a, a->ne[0] * a->ne[1] * a->ne[2], OC);
    struct ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, im2col->ne[0], OW * OH * N);
    struct ggml_tensor * result    = ggml_mul_mat(ctx, kernel_2d, im2col_2d);
    // result: [OC, OW*OH*N] -> [OC, OW, OH, N] -> permute to [OW, OH, OC, N]
    result = ggml_reshape_4d(ctx, result, OC, OW, OH, N);
    // ggml_permute(ctx, a, axis0..3): source axis i lands at destination axis_i.
    // old [OC, OW, OH, N] -> new [OW, OH, OC, N]: old0->new2, old1->new0, old2->new1.
    result = ggml_cont(ctx, ggml_permute(ctx, result, 2, 0, 1, 3));
    GGML_ASSERT(result->ne[0] == OW && result->ne[1] == OH && result->ne[2] == OC && result->ne[3] == N);
    return result;
}
// Note: the #define must not shadow the native ggml_conv_2d_direct declaration
// in ggml.h when ik_llama is patched; dlsym bypasses the macro entirely.
#define ggml_conv_2d_direct ggml_conv_2d_direct_compat

// -----------------------------------------------------------------
// 5. ggml_col2im_1d: custom op (scatter-add)
// -----------------------------------------------------------------
namespace ggml_ik_compat_impl {
struct col2im_params { int s0; int oc; int p0; };

// Gather implementation, matching stock ggml's ggml_compute_forward_col2im_1d:
//   col layout: [K*OC, T_in], element (oc*K + k, t_in)
//   dst layout: [T_out, OC], element (t_out, oc)
// Parallelized over the time axis; each output reads ceil(K/s) disjoint inputs,
// so no zero-init barrier or scatter-add atomics are needed (the previous
// scatter-add version had both the (k*oc+oc) vs (oc*K+k) layout bug and a
// race between threads zeroing dst and adding into it).
static void col2im_kernel(struct ggml_tensor * dst, int ith, int nth, void * ud) {
    const struct ggml_tensor * src = dst->src[0];
    const col2im_params * p = (const col2im_params *)ud;
    GGML_ASSERT(src->nb[0] == sizeof(float));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    const int64_t K_OC  = src->ne[0];
    const int64_t T_in  = src->ne[1];
    const int64_t OC    = p->oc;
    const int64_t K     = K_OC / OC;
    const int64_t T_out = dst->ne[0];
    GGML_ASSERT(dst->ne[1] == OC);
    const float * col_data = (const float *) src->data;
    float       * dst_data = (float *)       dst->data;

    const int64_t dr  = (T_out + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = it0 + dr < T_out ? it0 + dr : T_out;

    for (int64_t oc = 0; oc < OC; oc++) {
        for (int64_t t_out = it0; t_out < it1; t_out++) {
            const int64_t t_abs = t_out + p->p0;
            int64_t t_in_min = (t_abs - K + 1 + p->s0 - 1) / p->s0;
            if (t_in_min < 0) t_in_min = 0;
            int64_t t_in_max = t_abs / p->s0;
            if (t_in_max >= T_in) t_in_max = T_in - 1;
            float sum = 0.0f;
            for (int64_t t_in = t_in_min; t_in <= t_in_max; t_in++) {
                int64_t k = t_abs - t_in * p->s0;
                if (k >= 0 && k < K) {
                    sum += col_data[(oc * K + k) + t_in * K_OC];
                }
            }
            dst_data[t_out + oc * T_out] = sum;
        }
    }
}
}

static inline struct ggml_tensor * ggml_col2im_1d_compat(
    struct ggml_context * ctx, struct ggml_tensor * a,
    int s0, int oc, int p0) {
    GGML_ASSERT(ggml_is_matrix(a));
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(a->ne[0] % oc == 0);
    const int64_t K_OC = a->ne[0];
    const int64_t T_in = a->ne[1];
    const int64_t K = K_OC / oc;
    const int64_t T_out = (T_in - 1) * s0 + K - 2 * p0;
    GGML_ASSERT(K > 0 && T_out > 0);
    const int64_t ne[4] = { T_out, oc, 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
    ggml_ik_compat_impl::col2im_params params = { s0, oc, p0 };
    struct { ggml_custom1_op_t fun; int n_tasks; void * userdata; } p;
    p.fun = [](struct ggml_tensor * dst, const struct ggml_tensor *, int ith, int nth, void * ud) {
        ggml_ik_compat_impl::col2im_kernel(dst, ith, nth, ud);
    };
    p.n_tasks = GGML_N_TASKS_MAX;
    // Store params after the struct in op_params
    std::memcpy(result->op_params, &p, sizeof(p));
    std::memcpy((char*)result->op_params + sizeof(p), &params, sizeof(params));
    p.userdata = (void*)((char*)result->op_params + sizeof(p));
    // Overwrite with final p that has correct userdata pointer
    std::memcpy(result->op_params, &p, sizeof(p));
    result->op = GGML_OP_MAP_CUSTOM1;
    result->src[0] = a;
    return result;
}
#define ggml_col2im_1d ggml_col2im_1d_compat

// -----------------------------------------------------------------
// 6. ggml_add: handle mixed F32/F16 broadcasting
// -----------------------------------------------------------------
static inline struct ggml_tensor * ggml_add_compat(
        struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b) {
    if (a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F16) {
        b = ggml_cast(ctx, b, GGML_TYPE_F32);
    } else if (a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F32) {
        a = ggml_cast(ctx, a, GGML_TYPE_F32);
    }
    return ggml_add(ctx, a, b);
}
#define ggml_add(ctx, a, b) ggml_add_compat(ctx, a, b)

// -----------------------------------------------------------------
// 7. ggml_flash_attn_ext: normalize args for ik_llama's stricter contract
// -----------------------------------------------------------------
static inline struct ggml_tensor * ggml_flash_attn_ext_compat(
        struct ggml_context * ctx, struct ggml_tensor * q, struct ggml_tensor * k, struct ggml_tensor * v,
        struct ggml_tensor * mask, float scale, float max_bias, float logit_softcap) {
    if (q->type != GGML_TYPE_F32) {
        q = ggml_cast(ctx, q, GGML_TYPE_F32);
    }
    const bool kv_native = k->type == v->type &&
        (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q6_0);
    if (!kv_native) {
        if (k->type != GGML_TYPE_F16) k = ggml_cast(ctx, k, GGML_TYPE_F16);
        if (v->type != GGML_TYPE_F16) v = ggml_cast(ctx, v, GGML_TYPE_F16);
    }
    if (mask) {
        // Squeeze 4D mask [n_kv, 1, 1, N] -> [n_kv, N] for ik_llama's 2D-only FA.
        // The mask is shared across heads (ne[2]==1), so ne[3] just indexes batches.
        // For FA, each batch element uses the same causal mask structure.
        if (mask->ne[2] == 1 && mask->ne[3] > 1) {
            mask = ggml_reshape_2d(ctx, mask, mask->ne[0], mask->ne[3]);
        }
        GGML_ASSERT(mask->ne[2] == 1 && mask->ne[3] == 1 && "ik_llama FA cannot take per-head masks");
        const int64_t need = GGML_PAD(q->ne[1], GGML_KQ_MASK_PAD);
        if (mask->ne[1] < need) {
            struct ggml_tensor * m = mask;
            if (m->type != GGML_TYPE_F32) m = ggml_cast(ctx, m, GGML_TYPE_F32);
            else if (!ggml_is_contiguous(m)) m = ggml_cont(ctx, m);
            m = ggml_pad(ctx, m, 0, (int) (need - mask->ne[1]), 0, 0);
            mask = ggml_cast(ctx, m, GGML_TYPE_F16);
        } else if (mask->type != GGML_TYPE_F16) {
            mask = ggml_cast(ctx, mask, GGML_TYPE_F16);
        }
    }
    return ggml_flash_attn_ext(ctx, q, k, v, mask, scale, max_bias, logit_softcap);
}
#define ggml_flash_attn_ext ggml_flash_attn_ext_compat
// ggml_soft_max_ext: ik_llama requires 2D mask (matrix), stock allows 4D with broadcasting.
// For 4D inputs [D, S, H, B], softmax is along dim 0 independently for each (s,h,b).
// We reshape a to [ne0, ne1*ne2*ne3] and mask to [ne0, ne1*ne2*ne3], apply softmax,
// then reshape back.
static inline struct ggml_tensor * ggml_soft_max_ext_compat(
    struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * mask,
    float scale, float max_bias) {
    if (mask && (mask->ne[2] != 1 || mask->ne[3] != 1)) {
        // 4D case: reshape both a and mask to 2D for ik_llama's 2D-only softmax.
        const int64_t cols = a->ne[1] * a->ne[2] * a->ne[3];
        struct ggml_tensor * a2d = ggml_reshape_2d(ctx, a, a->ne[0], cols);
        struct ggml_tensor * m2d = ggml_reshape_2d(ctx, mask, mask->ne[0],
            mask->ne[1] * mask->ne[2] * mask->ne[3]);
        struct ggml_tensor * r2d = ggml_soft_max_ext(ctx, a2d, m2d, scale, max_bias);
        struct ggml_tensor * r   = ggml_reshape_4d(ctx, r2d, a->ne[0], a->ne[1], a->ne[2], a->ne[3]);
        return r;
    }
    struct ggml_tensor * r = ggml_soft_max_ext(ctx, a, mask, scale, max_bias);
    // ik_llama's graph-compute loop fuses a SOFT_MAX node with an immediately
    // following MUL_MAT (nodes[i+1]->src[1] == softmax) whenever
    // softmax->ne[0] < 8, softmax->type == F32 and the mul_mat's src[0] is F32
    // (see the GGML_OP_SOFT_MAX case in ggml_compute_forward). That fused
    // kernel (ggml_compute_forward_fused_softmax_small_gemm_f32) is only valid
    // when the softmax has NO mask (it asserts src1->src[1] == NULL and ignores
    // the mask otherwise) and when the shapes line up exactly
    // (src0->ne[2] == src1->ne[2], i.e. no GQA broadcast). Short sequences such
    // as the timbre encoder at S=1 (scores [1,1,16,1] with a 1x1 mask, K/V head
    // count 8 vs Q head count 16) violate both, and abort.
    // Insert a DUP so the softmax is no longer the mul_mat's direct src[1];
    // GGML_OP_DUP is not part of the fusion pattern, so the generic softmax
    // kernel runs with the mask honoured and GQA broadcasting intact.
    // This only triggers on the tiny ne[0] < 8 softmaxes, so the extra copy is
    // negligible.
    if (a->ne[0] < 8) {
        return ggml_dup(ctx, r);
    }
    return r;
}
#define ggml_soft_max_ext ggml_soft_max_ext_compat


// -----------------------------------------------------------------
// 8. ggml_tallocr_alloc: returns void in ik_llama
// -----------------------------------------------------------------
static inline enum ggml_status ggml_tallocr_alloc_compat(struct ggml_tallocr * talloc, struct ggml_tensor * tensor) {
    ggml_tallocr_alloc(talloc, tensor);
    return GGML_STATUS_SUCCESS;
}
#define ggml_tallocr_alloc ggml_tallocr_alloc_compat

// -----------------------------------------------------------------
// 9. ggml_backend_tensor_copy: ik_llama takes non-const src
// -----------------------------------------------------------------
static inline void ggml_backend_tensor_copy_compat(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_tensor_copy(const_cast<struct ggml_tensor*>(src), dst);
}
#define ggml_backend_tensor_copy ggml_backend_tensor_copy_compat

// -----------------------------------------------------------------
// 10. ggml_backend_view_init: returns void in ik_llama
// -----------------------------------------------------------------
static inline enum ggml_status ggml_backend_view_init_compat(struct ggml_tensor * tensor) {
    ggml_backend_view_init(tensor);
    return GGML_STATUS_SUCCESS;
}
#define ggml_backend_view_init ggml_backend_view_init_compat

// -----------------------------------------------------------------
// 11. ggml_log_set: no-op (ik_llama logs directly to stderr)
// -----------------------------------------------------------------
static inline void ggml_log_set(void (*)(enum ggml_log_level, const char *, void *), void *) {
}

// -----------------------------------------------------------------
// 12. ggml_backend_sched_new: ik_llama takes 5 args (no op_offload)
// -----------------------------------------------------------------
static inline ggml_backend_sched_t ggml_backend_sched_new_compat(
    ggml_backend_t * backends, ggml_backend_buffer_type_t * bufts, int n_backends,
    size_t graph_size, bool parallel, bool /* op_offload */)
{
    return ggml_backend_sched_new(backends, bufts, n_backends, graph_size, parallel);
}
#define ggml_backend_sched_new ggml_backend_sched_new_compat

// -----------------------------------------------------------------
// 13. ggml_graph_set_n_nodes
// -----------------------------------------------------------------
static inline void ggml_graph_set_n_nodes(struct ggml_cgraph * g, int n) { g->n_nodes = n; }

// -----------------------------------------------------------------
// 14. RoPE type constant
// -----------------------------------------------------------------
#ifndef GGML_ROPE_TYPE_NORMAL
#define GGML_ROPE_TYPE_NORMAL 0
#endif

// -----------------------------------------------------------------
// 15. Element-wise ops via custom ops (sin, cos, round, floor)
// -----------------------------------------------------------------
namespace ggml_ik_compat_impl {
enum class unary_kind : intptr_t { sin_op = 1, cos_op, round_op, floor_op };

static inline float unary_apply(unary_kind k, float x) {
    switch (k) {
        case unary_kind::sin_op:   return std::sin(x);
        case unary_kind::cos_op:   return std::cos(x);
        case unary_kind::round_op: return std::round(x);
        case unary_kind::floor_op: return std::floor(x);
    }
    return x;
}

static inline float load_f(const char * p, enum ggml_type t) {
    return t == GGML_TYPE_F16 ? ggml_fp16_to_fp32(*(const ggml_fp16_t *) p) : *(const float *) p;
}
static inline void store_f(char * p, enum ggml_type t, float v) {
    if (t == GGML_TYPE_F16) *(ggml_fp16_t *) p = ggml_fp32_to_fp16(v); else *(float *) p = v;
}

static void unary_kernel(struct ggml_tensor * dst, const struct ggml_tensor * src, int ith, int nth, void * ud) {
    const unary_kind k = static_cast<unary_kind>(reinterpret_cast<intptr_t>(ud));
    GGML_ASSERT(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == src->type);
    const int64_t nr = ggml_nrows(src);
    const int64_t rows_per_thread = (nr + nth - 1) / nth;
    const int64_t r0 = rows_per_thread * ith;
    const int64_t r1 = std::min<int64_t>(r0 + rows_per_thread, nr);
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i3 = r / (src->ne[2] * src->ne[1]);
        const int64_t i2 = (r - i3 * src->ne[2] * src->ne[1]) / src->ne[1];
        const int64_t i1 = r - i3 * src->ne[2] * src->ne[1] - i2 * src->ne[1];
        const char * sp = (const char *) src->data + i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3];
        char *       dp = (char *) dst->data       + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
        for (int64_t i0 = 0; i0 < src->ne[0]; ++i0) {
            store_f(dp + i0 * dst->nb[0], dst->type, unary_apply(k, load_f(sp + i0 * src->nb[0], src->type)));
        }
    }
}

static inline struct ggml_tensor * unary_op(struct ggml_context * ctx, struct ggml_tensor * a, unary_kind k) {
    return ggml_map_custom1(ctx, a, unary_kernel, GGML_N_TASKS_MAX,
        reinterpret_cast<void *>(static_cast<intptr_t>(k)));
}
}

#define ggml_sin   ggml_sin_compat
#define ggml_cos   ggml_cos_compat
#define ggml_round ggml_round_compat
#define ggml_floor ggml_floor_compat

static inline struct ggml_tensor * ggml_sin_compat(struct ggml_context * ctx, struct ggml_tensor * a) {
    return ggml_ik_compat_impl::unary_op(ctx, a, ggml_ik_compat_impl::unary_kind::sin_op);
}
static inline struct ggml_tensor * ggml_cos_compat(struct ggml_context * ctx, struct ggml_tensor * a) {
    return ggml_ik_compat_impl::unary_op(ctx, a, ggml_ik_compat_impl::unary_kind::cos_op);
}
static inline struct ggml_tensor * ggml_round_compat(struct ggml_context * ctx, struct ggml_tensor * a) {
    return ggml_ik_compat_impl::unary_op(ctx, a, ggml_ik_compat_impl::unary_kind::round_op);
}
static inline struct ggml_tensor * ggml_floor_compat(struct ggml_context * ctx, struct ggml_tensor * a) {
    return ggml_ik_compat_impl::unary_op(ctx, a, ggml_ik_compat_impl::unary_kind::floor_op);
}

// -----------------------------------------------------------------
// 16. ggml_graph_plan: stock takes 3 args, ik takes 2
// -----------------------------------------------------------------
static inline struct ggml_cplan ggml_graph_plan_compat(const struct ggml_cgraph * g, int nt, void * buf_type) {
    (void)buf_type;
    return ggml_graph_plan(g, nt);
}
#define ggml_graph_plan ggml_graph_plan_compat

// ggml_reset: resets context object counter so next graph build reuses same addresses.
// ik_llama's ggml_context is opaque (no public n_objects/objects_begin/objects_end).
// We use a hack: free and realloc with the same buffer size to get the same memory.
// This is a best-effort shim; CUDA graph caching may be less effective.
static inline void ggml_reset(struct ggml_context * ctx) {
    (void)ctx;
    // No-op: ik_llama doesn't expose ggml_reset.
    // The graph arena will still work, but tensor addresses may differ between builds,
    // reducing CUDA graph cache hit rate.
}

// -----------------------------------------------------------------
// 17. ggml_quantize_chunk: ik_llama added user_data param (8th arg)
// -----------------------------------------------------------------
static inline size_t ggml_quantize_chunk_compat(
    enum ggml_type type, const float * src, void * dst,
    int64_t start, int64_t nrows, int64_t n_per_row, const float * imatrix)
{
    return ggml_quantize_chunk(type, src, dst, start, nrows, n_per_row, imatrix, nullptr);
}
#define ggml_quantize_chunk ggml_quantize_chunk_compat

#endif // AUDIOCPP_GGML_IK_LLAMA
