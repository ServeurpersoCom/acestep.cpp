#pragma once
// init-noise.h: external initial latent noise validation, loading, and padding
//
// Format contract:
//   - Raw IEEE-754 float32 little-endian, no header
//   - Shape: [T_in, channels] time-major (channels = 64 for ACE-Step DiT latents)
//   - Accepted T_in: either padded T (multiple of patch_size) or unpadded
//     T_unpadded when T was rounded up to patch_size (trailing frames are
//     zero-padded to T). All other frame counts are rejected without fallback.
//   - Single-track only (batch_n == 1).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static_assert(sizeof(float) == 4, "init-noise requires 32-bit IEEE-754 float");
static_assert(std::numeric_limits<float>::is_iec559, "init-noise requires IEEE-754 float");

static const int INIT_NOISE_CHANNELS   = 64;
static const int INIT_NOISE_MAX_FRAMES = 15000;

enum InitNoiseError {
    INIT_NOISE_OK            = 0,
    INIT_NOISE_ERR_INVALID   = -1,
    INIT_NOISE_ERR_TOO_LARGE = -2,
};

// Decode one IEEE-754 float32 from 4 little-endian bytes without alignment assumptions.
static inline float init_noise_decode_f32_le(const uint8_t * p) {
    const uint32_t bits =
        (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    float val = 0.0f;
    memcpy(&val, &bits, sizeof(float));
    return val;
}

// Deterministic FNV-1a 64-bit hash over canonical IEEE-754 little-endian float32 bytes
// (for provenance logging; matches raw memory bytes on little-endian hosts and is
// defined over LE wire byte order regardless of host endianness).
static inline uint64_t init_noise_fnv1a64(const float * data, size_t n_floats) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n_floats; i++) {
        uint32_t bits = 0;
        memcpy(&bits, &data[i], sizeof(uint32_t));
        for (int shift = 0; shift < 32; shift += 8) {
            h ^= (uint8_t) ((bits >> shift) & 0xffu);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

// Validate raw byte size, frame alignment, bounds, and overflow before any allocation.
// Returns frame count T > 0 on success, or InitNoiseError (< 0) on failure.
static inline int init_noise_validate_raw_size(size_t        byte_size,
                                               int           channels,
                                               int           max_frames,
                                               size_t *      out_frames = nullptr,
                                               std::string * err_out    = nullptr) {
    auto set_err = [&](const std::string & msg) {
        if (out_frames) {
            *out_frames = 0;
        }
        if (err_out) {
            *err_out = msg;
        }
    };

    if (channels <= 0 || max_frames <= 0) {
        set_err("invalid noise geometry parameters");
        return INIT_NOISE_ERR_INVALID;
    }
    if ((size_t) channels > std::numeric_limits<size_t>::max() / sizeof(float)) {
        set_err("invalid noise geometry parameters");
        return INIT_NOISE_ERR_INVALID;
    }
    if (byte_size == 0) {
        set_err("init_noise payload is empty");
        return INIT_NOISE_ERR_INVALID;
    }

    const size_t frame_bytes = (size_t) channels * sizeof(float);
    if ((byte_size % frame_bytes) != 0) {
        set_err("init_noise byte size (" + std::to_string(byte_size) + ") is not a multiple of frame size (" +
                std::to_string(frame_bytes) + " bytes)");
        return INIT_NOISE_ERR_INVALID;
    }

    const size_t n_frames = byte_size / frame_bytes;
    if (n_frames > (size_t) max_frames) {
        set_err("init_noise frame count (" + std::to_string(n_frames) + ") exceeds max (" +
                std::to_string(max_frames) + ")");
        return INIT_NOISE_ERR_TOO_LARGE;
    }
    if (n_frames > std::numeric_limits<size_t>::max() / (size_t) channels ||
        n_frames > (size_t) std::numeric_limits<int>::max()) {
        set_err("init_noise frame count overflows capacity");
        return INIT_NOISE_ERR_TOO_LARGE;
    }

    if (out_frames) {
        *out_frames = n_frames;
    }
    return (int) n_frames;
}

// Decode and strictly validate raw IEEE-754 little-endian float32 bytes into aligned
// host float storage without pointer casts or unaligned access.
// Returns frame count T > 0 on success, or InitNoiseError (< 0) on failure.
static inline int init_noise_decode_le_bytes(const uint8_t *      raw_bytes,
                                             size_t               byte_size,
                                             int                  channels,
                                             int                  max_frames,
                                             std::vector<float> & out,
                                             std::string *        err_out = nullptr) {
    out.clear();

    auto set_err = [&](const std::string & msg) {
        out.clear();
        if (err_out) {
            *err_out = msg;
        }
    };

    if (!raw_bytes || byte_size == 0) {
        set_err("init_noise payload is empty");
        return INIT_NOISE_ERR_INVALID;
    }

    size_t    n_frames = 0;
    const int rc       = init_noise_validate_raw_size(byte_size, channels, max_frames, &n_frames, err_out);
    if (rc <= 0) {
        return rc;
    }

    const size_t n_floats = n_frames * (size_t) channels;
    out.resize(n_floats);
    for (size_t i = 0; i < n_floats; i++) {
        const float val = init_noise_decode_f32_le(raw_bytes + i * sizeof(float));
        if (!std::isfinite(val)) {
            const size_t frame = i / (size_t) channels;
            const size_t ch    = i % (size_t) channels;
            set_err("non-finite value in init_noise at frame " + std::to_string(frame) + ", channel " +
                    std::to_string(ch));
            return INIT_NOISE_ERR_INVALID;
        }
        out[i] = val;
    }

    return rc;
}

// Validate an in-memory f32 buffer of [T * channels] elements.
// Returns frame count T > 0 on success, or InitNoiseError (< 0) on failure.
static inline int init_noise_validate_buffer(const float * data,
                                             size_t        byte_size,
                                             int           channels,
                                             int           max_frames,
                                             std::string * err_out = nullptr) {
    auto set_err = [&](const std::string & msg) {
        if (err_out) {
            *err_out = msg;
        }
    };

    if (!data) {
        set_err("init_noise payload is empty");
        return INIT_NOISE_ERR_INVALID;
    }

    size_t    n_frames = 0;
    const int rc       = init_noise_validate_raw_size(byte_size, channels, max_frames, &n_frames, err_out);
    if (rc <= 0) {
        return rc;
    }

    const size_t n_floats = n_frames * (size_t) channels;
    for (size_t i = 0; i < n_floats; i++) {
        if (!std::isfinite(data[i])) {
            const size_t frame = i / (size_t) channels;
            const size_t ch    = i % (size_t) channels;
            set_err("non-finite value in init_noise at frame " + std::to_string(frame) + ", channel " +
                    std::to_string(ch));
            return INIT_NOISE_ERR_INVALID;
        }
    }

    return rc;
}

// Load and strictly validate a raw little-endian f32 initial noise file from disk.
static inline bool init_noise_load_file(const char *         path,
                                        int                  channels,
                                        int                  max_frames,
                                        std::vector<float> & out,
                                        int *                out_T,
                                        std::string *        err_out = nullptr) {
    auto set_err = [&](const std::string & msg) {
        out.clear();
        if (out_T) {
            *out_T = 0;
        }
        if (err_out) {
            *err_out = msg;
        }
    };

    if (!path || !path[0]) {
        set_err("init_noise file path is empty");
        return false;
    }
    if (channels <= 0 || max_frames <= 0 ||
        (size_t) channels > std::numeric_limits<size_t>::max() / sizeof(float)) {
        set_err("invalid noise geometry parameters");
        return false;
    }
    const size_t frame_bytes = (size_t) channels * sizeof(float);
    if ((size_t) max_frames > std::numeric_limits<size_t>::max() / frame_bytes) {
        set_err("invalid noise geometry parameters");
        return false;
    }
    const size_t max_bytes = (size_t) max_frames * frame_bytes;

    FILE * f = fopen(path, "rb");
    if (!f) {
        set_err(std::string("cannot open init_noise file '") + path + "'");
        return false;
    }

#ifdef _WIN32
    if (_fseeki64(f, 0, SEEK_END) != 0) {
        fclose(f);
        set_err(std::string("failed to seek init_noise file '") + path + "'");
        return false;
    }
    long long fsize = _ftelli64(f);
    if (fsize < 0 || _fseeki64(f, 0, SEEK_SET) != 0) {
        fclose(f);
        set_err(std::string("failed to determine size of init_noise file '") + path + "'");
        return false;
    }
#else
    if (fseeko(f, 0, SEEK_END) != 0) {
        fclose(f);
        set_err(std::string("failed to seek init_noise file '") + path + "'");
        return false;
    }
    off_t fsize = ftello(f);
    if (fsize < 0 || fseeko(f, 0, SEEK_SET) != 0) {
        fclose(f);
        set_err(std::string("failed to determine size of init_noise file '") + path + "'");
        return false;
    }
#endif

    if (fsize == 0) {
        fclose(f);
        set_err(std::string("init_noise file '") + path + "' is empty");
        return false;
    }
    if ((uint64_t) fsize > (uint64_t) max_bytes) {
        fclose(f);
        set_err(std::string("init_noise file '") + path + "' exceeds max size (" + std::to_string(max_bytes) +
                " bytes)");
        return false;
    }
    if (((size_t) fsize % frame_bytes) != 0) {
        fclose(f);
        set_err(std::string("init_noise file '") + path + "' size (" + std::to_string((size_t) fsize) +
                " bytes) is not a multiple of " + std::to_string(frame_bytes) + " bytes");
        return false;
    }

    std::vector<uint8_t> raw((size_t) fsize);
    const size_t         n_read = fread(raw.data(), 1, raw.size(), f);
    fclose(f);
    if (n_read != raw.size()) {
        set_err(std::string("short read on init_noise file '") + path + "'");
        return false;
    }

    const int rc = init_noise_decode_le_bytes(raw.data(), raw.size(), channels, max_frames, out, err_out);
    if (rc <= 0) {
        out.clear();
        if (out_T) {
            *out_T = 0;
        }
        return false;
    }

    if (out_T) {
        *out_T = rc;
    }
    return true;
}

// Validate and materialize external noise [ext_T, channels] into dst_noise [T_padded, channels].
// Accepts ext_T == T_padded, or ext_T == T_unpadded (zero-padding the remaining
// patch_size alignment frames to T_padded). Rejects all other dimensions.
static inline int init_noise_prepare(const float *        ext_noise,
                                     int                  ext_T,
                                     int                  T_unpadded,
                                     int                  T_padded,
                                     int                  channels,
                                     int                  batch_n,
                                     std::vector<float> & dst_noise,
                                     int *                out_zpad_frames = nullptr,
                                     std::string *        err_out         = nullptr) {
    auto set_err = [&](const std::string & msg) {
        if (err_out) {
            *err_out = msg;
        }
    };

    if (batch_n != 1) {
        set_err("external init_noise requires batch_n == 1 (got " + std::to_string(batch_n) + ")");
        return -1;
    }
    if (!ext_noise || ext_T <= 0) {
        set_err("external init_noise buffer is null or empty (T=" + std::to_string(ext_T) + ")");
        return -1;
    }
    if (channels <= 0 || T_unpadded <= 0 || T_padded <= 0 || T_unpadded > T_padded ||
        T_padded > INIT_NOISE_MAX_FRAMES ||
        (size_t) channels > std::numeric_limits<size_t>::max() / (size_t) T_padded) {
        set_err("invalid target dimensions for init_noise (T_unpadded=" + std::to_string(T_unpadded) +
                ", T_padded=" + std::to_string(T_padded) + ", channels=" + std::to_string(channels) + ")");
        return -1;
    }

    const bool match_padded   = (ext_T == T_padded);
    const bool match_unpadded = (T_unpadded < T_padded && ext_T == T_unpadded);
    if (!match_padded && !match_unpadded) {
        set_err("init_noise frame count mismatch: got " + std::to_string(ext_T) + " frames, expected " +
                std::to_string(T_padded) +
                (T_unpadded < T_padded ? (" (or unpadded " + std::to_string(T_unpadded) + ")") : ""));
        return -1;
    }

    const size_t in_floats = (size_t) ext_T * (size_t) channels;
    for (size_t i = 0; i < in_floats; i++) {
        if (!std::isfinite(ext_noise[i])) {
            const size_t frame = i / (size_t) channels;
            const size_t ch    = i % (size_t) channels;
            set_err("non-finite value in init_noise at frame " + std::to_string(frame) + ", channel " +
                    std::to_string(ch));
            return -1;
        }
    }

    const size_t out_floats = (size_t) T_padded * (size_t) channels;
    dst_noise.assign(out_floats, 0.0f);
    memcpy(dst_noise.data(), ext_noise, in_floats * sizeof(float));

    if (out_zpad_frames) {
        *out_zpad_frames = T_padded - ext_T;
    }
    return 0;
}
