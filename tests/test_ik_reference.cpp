#include "llama.h"
#include <cstdio>
#include <cstring>
#include <vector>

// Separate process: compare the plugin with IK's native logits and embedding modes.
int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto vocab = llama_model_get_vocab(model);
    int32_t ids[128];
    const char * text = "The quick brown fox jumps over the lazy dog.";
    int n = llama_vocab_tokenize(vocab, text, int32_t(std::strlen(text)), ids, 128, true, false);
    if (n < 4) return 1;
    FILE * file = std::fopen(argv[2], "wb");
    if (!file) return 1;
    for (int embedding = 0; embedding < 2; ++embedding) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 4; cp.n_seq_max = 4;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.embeddings = embedding != 0; cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) return 1;
        std::vector<llama_pos> pos(n);
        std::vector<int32_t> counts(n, 1);
        std::vector<llama_seq_id> seq(n, 0);
        std::vector<llama_seq_id *> ptrs(n);
        std::vector<int8_t> flags(n, 0);
        for (int i = 0; i < n; ++i) { pos[i] = i; ptrs[i] = &seq[i]; }
        flags[1] = flags[n - 1] = 1;
        llama_batch batch{};
        batch.n_tokens = n; batch.token = ids; batch.pos = pos.data();
        batch.n_seq_id = counts.data(); batch.seq_id = ptrs.data(); batch.logits = flags.data();
        if (llama_decode(ctx, batch)) return 1;
        const int width = embedding ? llama_model_n_embd(model) : llama_vocab_n_tokens(vocab);
        for (int row : {1, n - 1}) {
            float * values = embedding ? llama_get_embeddings_ith(ctx, row) : llama_get_logits_ith(ctx, row);
            if (!values || std::fwrite(values, sizeof(float), width, file) != size_t(width)) return 1;
        }
        llama_free(ctx);
    }
    std::fclose(file);
    llama_free_model(model);
    return 0;
}
