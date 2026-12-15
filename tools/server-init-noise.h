#pragma once
// server-init-noise.h: secure multipart extraction and batch validation for POST /synth init_noise

#include "init-noise.h"
#include "request.h"

#ifdef __GNUC__
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wshadow"
#endif
#include "httplib.h"
#ifdef __GNUC__
#    pragma GCC diagnostic pop
#endif

#include <cstdint>
#include <string>
#include <vector>

// Extract and validate an optional multipart binary file part "init_noise".
// Returns true if absent (out_T == 0) or valid (out_T > 0, out populated).
// Returns false with http_status (400 or 413) and err on duplicate, non-file,
// empty, misaligned, oversized, or non-finite payloads.
static inline bool server_extract_init_noise(const httplib::MultipartFormData & form,
                                             std::vector<float> &               out,
                                             int &                              out_T,
                                             int &                              http_status,
                                             std::string &                      err) {
    out.clear();
    out_T       = 0;
    http_status = 200;
    err.clear();

    const size_t n_files  = form.get_file_count("init_noise");
    const size_t n_fields = form.get_field_count("init_noise");
    if (n_files + n_fields == 0) {
        return true;
    }
    if (n_files + n_fields > 1) {
        http_status = 400;
        err         = "Multipart: duplicate 'init_noise' part";
        return false;
    }
    if (n_fields > 0) {
        http_status = 400;
        err         = "Multipart: 'init_noise' must be uploaded as a binary file part";
        return false;
    }

    const auto & file = form.get_file("init_noise");
    const int    T =
        init_noise_decode_le_bytes(reinterpret_cast<const uint8_t *>(file.content.data()), file.content.size(),
                                   INIT_NOISE_CHANNELS, INIT_NOISE_MAX_FRAMES, out, &err);
    if (T <= 0) {
        http_status = (T == INIT_NOISE_ERR_TOO_LARGE) ? 413 : 400;
        return false;
    }

    out_T = T;
    return true;
}

// Enforce batch=1 whenever external init_noise was provided.
static inline bool server_validate_init_noise_batch(const std::vector<AceRequest> & ace_reqs,
                                                    int                             init_noise_T,
                                                    std::string &                   err) {
    err.clear();
    if (init_noise_T <= 0) {
        return true;
    }
    int expanded_batch = 0;
    for (size_t ri = 0; ri < ace_reqs.size(); ri++) {
        const int sbs = ace_reqs[ri].synth_batch_size;
        expanded_batch += sbs < 1 ? 1 : (sbs > 9 ? 9 : sbs);
    }
    if (expanded_batch != 1) {
        err = "init_noise requires batch size 1 (single request, synth_batch_size=1)";
        return false;
    }
    return true;
}
