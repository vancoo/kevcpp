#pragma once

#include "kev_backend.h"
#include "llama.h"
#include "../third_party/llama.cpp/src/llama-ext.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <utility>
#include <vector>

namespace kev_backend_selected_logits {

inline bool requested(const kev_backend_params * p) {
    return p->struct_size >= offsetof(kev_backend_params, allow_selected_logits) + sizeof(p->allow_selected_logits) &&
           p->allow_selected_logits != 0;
}

inline bool fallback(const char * reason) {
    std::fprintf(stderr, "[kev] selected LM head unavailable: %s; using normal head configuration\n", reason);
    return false;
}

template <typename Backend>
bool prepare(Backend * kb, const kev_backend_params * p) {
    if (!requested(p)) return false;
    if (!p->lm_head) return fallback("logits output is disabled");
    if (p->lora_path && p->lora_path[0] != '\0' && !p->lora_premerged) {
        return fallback("dynamic LoRA is unsupported");
    }
    char arch[32] = {};
    const int32_t arch_len = llama_model_meta_val_str(kb->model, "general.architecture", arch, sizeof(arch));
    if (arch_len != 6 || std::strcmp(arch, "qwen35") != 0) {
        return fallback("requires qwen35 dense architecture");
    }
    if (!kb->vocab || kb->n_embd <= 0 || llama_model_n_embd_out(kb->model) != kb->n_embd ||
        llama_vocab_n_tokens(kb->vocab) <= 0) {
        return fallback("invalid vocabulary or embedding dimensions");
    }

    try {
        llama_token tokens[28];
        std::vector<float> rows[28];
        const char * binary_labels[2] = { "no", "yes" };
        for (int i = 0; i < 28; ++i) {
            const char letter[2] = { (char) ('A' + i - 2), '\0' };
            const char * label = i < 2 ? binary_labels[i] : letter;
            tokens[i] = LLAMA_TOKEN_NULL;
            const int32_t n = llama_tokenize(kb->vocab, label, (int32_t) std::strlen(label),
                                             &tokens[i], 1, false, false);
            if (n != 1 || tokens[i] < 0 || tokens[i] >= llama_vocab_n_tokens(kb->vocab)) {
                std::fprintf(stderr, "[kev] selected LM head: invalid single-token label '%s'\n", label);
                return fallback("required token is unavailable");
            }
            if (i == 1 && tokens[0] == tokens[1]) {
                return fallback("no and yes tokens are not distinct");
            }
            rows[i].resize((size_t) kb->n_embd);
            if (llama_model_get_output_row(kb->model, tokens[i], rows[i].data(), rows[i].size()) != 0) {
                std::fprintf(stderr, "[kev] selected LM head: cannot extract output row for '%s'\n", label);
                return fallback("required output row is unavailable");
            }
        }
        for (int i = 0; i < 2; ++i) {
            kb->selected_tokens[i] = tokens[i];
            kb->selected_rows[i] = std::move(rows[i]);
        }
        for (int i = 0; i < 26; ++i) {
            kb->letter_tokens[i] = tokens[i + 2];
            kb->letter_rows[i] = std::move(rows[i + 2]);
        }
        return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[kev] selected LM head: row preparation failed: %s\n", e.what());
        return fallback("cannot prepare output rows");
    }
}

template <typename Backend>
void init_context(Backend * kb, const kev_backend_params * p, llama_context_params & cparams) {
    cparams.lm_head = !kb->selected_lm_head && p->lm_head != 0;
    kb->ctx = llama_init_from_model(kb->model, cparams);
    if (!kb->ctx && kb->selected_lm_head) {
        fallback("selected context creation failed");
        kb->selected_lm_head = false;
        cparams.lm_head = p->lm_head != 0;
        kb->ctx = llama_init_from_model(kb->model, cparams);
    }
    if (kb->ctx && kb->selected_lm_head) {
        llama_set_embeddings_nextn(kb->ctx, true, true);
        std::fprintf(stderr, "[kev] selected LM head enabled: no=%d yes=%d, 26 letter rows, %d F32 values per row\n",
                     kb->selected_tokens[0], kb->selected_tokens[1], kb->n_embd);
    }
}

template <typename Backend>
bool output_valid(const Backend * kb, int32_t out_idx) {
    if (out_idx >= 0) {
        return (size_t) out_idx < kb->selected_outputs.size() && kb->selected_outputs[(size_t) out_idx] != 0;
    }
    int64_t count = 0;
    for (int8_t output : kb->selected_outputs) count += output != 0;
    return -(int64_t) out_idx <= count;
}

template <typename Backend>
void record_outputs(Backend * kb, const llama_batch & batch, int result) {
    if (!kb->selected_lm_head) return;
    kb->selected_outputs.clear();
    if (result == 0) {
        if (kb->selected_output_all) kb->selected_outputs.assign((size_t) batch.n_tokens, 1);
        else kb->selected_outputs.assign(batch.logits, batch.logits + batch.n_tokens);
    }
}

template <typename Backend>
int read(const Backend * kb, int32_t out_idx, int32_t token_id, float * out) {
    const std::vector<float> * row = nullptr;
    for (int i = 0; i < 2; ++i) {
        if (token_id == kb->selected_tokens[i] && token_id != LLAMA_TOKEN_NULL) row = &kb->selected_rows[i];
    }
    if (!row) {
        for (int i = 0; i < 26; ++i) {
            if (token_id == kb->letter_tokens[i] && token_id != LLAMA_TOKEN_NULL) {
                row = &kb->letter_rows[i];
                break;
            }
        }
    }
    if (!row || kb->n_embd <= 0 || row->size() != (size_t) kb->n_embd || !output_valid(kb, out_idx)) return 1;
    const float * hidden = llama_get_embeddings_nextn_ith(kb->ctx, out_idx);
    if (!hidden) return 1;
    float logit = 0.0f;
    for (int32_t i = 0; i < kb->n_embd; ++i) logit += hidden[i] * (*row)[(size_t) i];
    *out = logit;
    return 0;
}

} // namespace kev_backend_selected_logits
