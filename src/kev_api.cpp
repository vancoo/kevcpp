// kev_api.cpp — TypeSafe /v1/systemone 映射层(复刻 kev/api.py 语义)
#include "kev_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using nlohmann::json;

namespace kev {

static constexpr int MAX_LETTER_OPTIONS = 26;
static constexpr int MAX_CHOICE_OPTIONS = 255;

// 旧顺序 (Context -> Choice -> Question) 打分 prompt 为默认(已验收的 121/231 配置)。
// KEV_PROMPT_LEGACY=0 显式选择 head-first 顺序(全局前缀复用实验路径, 231 题 97/231)。
static bool prompt_legacy_default() {
    static const bool legacy = [] {
        const char * e = std::getenv("KEV_PROMPT_LEGACY");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    return legacy;
}

// TRACE: 仅当环境变量 KEV_TRACE=1 时打印逐环节耗时(性能拆解临时探针, 默认关闭, 不影响任何逻辑)。
static bool env_trace_enabled() {
    return false;
}
static double now_us() {
    return (double) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count() / 1e3;
}

// ---------- render / option_text (api.py) ----------
static std::string scalar_str(const json & v) {
    if (v.is_null()) return "";
    if (v.is_boolean()) return v.get<bool>() ? "True" : "False";
    if (v.is_number_integer()) return std::to_string(v.get<long long>());
    if (v.is_number_unsigned()) return std::to_string(v.get<unsigned long long>());
    if (v.is_number_float()) {
        double x = v.get<double>();
        if (std::isnan(x)) return "nan";
        if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
        if (x == (double)(long long) x && std::fabs(x) < 1e17) { char b[64]; std::snprintf(b, sizeof b, "%.1f", x); return b; }
        for (int p = 1; p <= 17; ++p) { char b[64]; std::snprintf(b, sizeof b, "%.*g", p, x); if (std::stod(b) == x) return b; }
        char b[64]; std::snprintf(b, sizeof b, "%.17g", x); return b;
    }
    if (v.is_string()) return v.get<std::string>();
    return v.dump();
}

static std::string render_rec(const json & v, int indent);
static std::string lstrip(const std::string & s) {
    size_t i = 0; while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i; return s.substr(i);
}

static std::string render_rec(const json & v, int indent) {
    std::string pad(2 * indent, ' ');
    if (v.is_null()) return "";
    if (v.is_primitive()) return scalar_str(v);
    if (v.is_array()) {
        std::string out;
        bool first = true;
        for (const auto & x : v) {
            std::string r = lstrip(render_rec(x, indent + 1));
            std::string line = pad + "- " + r;
            if (!first) out += "\n";
            out += line; first = false;
        }
        return out;
    }
    std::string out; bool first = true;
    for (auto it = v.begin(); it != v.end(); ++it) {
        std::string line;
        const std::string & k = it.key();
        const json & x = it.value();
        if (x.is_object() || x.is_array()) line = pad + k + ":\n" + render_rec(x, indent + 1);
        else line = pad + k + ": " + scalar_str(x);
        if (!first) out += "\n";
        out += line; first = false;
    }
    return out;
}

std::string render(const json & v) { return render_rec(v, 0); }

static std::string option_text(const std::string & name, const json & desc) {
    if (desc.is_null() || (desc.is_string() && desc.get<std::string>().empty())) return name;
    return name + ": " + render_rec(desc, 0);
}

static std::vector<std::string> question_keys(const std::string & qtype, const json & criteria) {
    std::vector<std::string> k;
    if (qtype == "choice") {
        for (auto it = criteria.begin(); it != criteria.end(); ++it) k.push_back(it.key());
    } else if (qtype == "noul") {
        k = {"false", "true"};
    } else {
        for (int i = 0; i < (int) criteria.size(); ++i) k.push_back(std::to_string(i));
    }
    return k;
}

bool parse_systemone(const json & body, ParsedSystemOne & out, std::string * err) {
    auto errf = [&](const std::string & m) { if (err) *err = m; return false; };
    if (!body.contains("state")) return errf("missing 'state'");
    if (!body.contains("questions") || !body["questions"].is_object() || body["questions"].empty())
        return errf("missing or empty 'questions'");

    out.rec.state = render_rec(body["state"], 0);
    for (auto it = body["questions"].begin(); it != body["questions"].end(); ++it) {
        const std::string & qid = it.key();
        const json & q = it.value();
        if (!q.contains("type")) return errf("question '" + qid + "' missing type");
        std::string type = q["type"].get<std::string>();
        std::string instr = q.contains("instructions") ? render_rec(q["instructions"], 0) : std::string();

        SystemOneMeta m; m.id = qid; m.type = type;
        std::vector<std::string> opts;
        if (type == "noul") {
            json crit = (q.contains("criteria") && q["criteria"].is_object()) ? q["criteria"] : json::object();
            json nullv(nullptr);
            opts.push_back(option_text("no",  crit.contains("false") ? crit["false"] : nullv));
            opts.push_back(option_text("yes", crit.contains("true")  ? crit["true"]  : nullv));
        } else if (type == "choice") {
            if (!q.contains("criteria") || !q["criteria"].is_object() || q["criteria"].empty())
                return errf("choice '" + qid + "' needs criteria entries");
            for (auto cit = q["criteria"].begin(); cit != q["criteria"].end(); ++cit)
                opts.push_back(option_text(cit.key(), cit.value()));
        } else if (type == "score") {
            if (!q.contains("criteria") || !q["criteria"].is_array() || q["criteria"].empty())
                return errf("score '" + qid + "' needs criteria levels");
            for (const auto & x : q["criteria"]) opts.push_back(render_rec(x, 0));
            m.legend = opts;
        } else {
            return errf("unsupported question type: " + type);
        }
        const int max_options = type == "choice" || (type == "score" && prompt_legacy_default())
            ? MAX_CHOICE_OPTIONS : MAX_LETTER_OPTIONS;
        if ((int) opts.size() < 1 || (int) opts.size() > max_options)
            return errf(type + " '" + qid + "' needs 1.." + std::to_string(max_options) + " options");
        m.keys = question_keys(type, q.contains("criteria") ? q["criteria"] : json::object());

        KevQuestion kq; kq.instr = instr; kq.options = opts; kq.keys = m.keys;
        out.rec.questions.push_back(std::move(kq));
        out.meta.push_back(std::move(m));
    }
    out.rec.labels.assign(out.rec.questions.size(), 0);
    return true;
}

// ---------- confidence / to_answers (api.py) ----------
static std::vector<double> normalize(const std::vector<double> & p) {
    double t = 0; for (double x : p) t += x;
    if (t == 0) { std::vector<double> u(p.size(), 1.0 / p.size()); return u; }
    std::vector<double> n; for (double x : p) n.push_back(x / t); return n;
}
static double choice_confidence(const std::vector<double> & p) {
    int K = (int) p.size(); if (K == 1) return 1.0;
    auto n = normalize(p);
    double mx = *std::max_element(n.begin(), n.end());
    return (mx - 1.0 / K) / (1.0 - 1.0 / K);
}
static double round_prob(double x) {
    // 2026-11-12 修正(待修清单第1项): 非有限值(NaN/±Inf)不再静默传递。
    // 之前 NaN 会穿过 copysign/floor/fmod 一路变 NaN，序列化成 JSON 的 null，
    // 服务仍返回 HTTP 200，下游完全看不出来(实测 JevBench 231 题中 11 例)。
    // 这里统一钳到 0.0，保证输出始终是合法数值；真正的错误由调用方
    // to_answers 的 is_finite 检查上报(见下)。
    if (!std::isfinite(x)) return 0.0;
    double s = std::copysign(1.0, x);
    x = std::fabs(x) * 1e4;
    double f = std::floor(x), diff = x - f;
    if (diff > 0.5) f += 1.0;
    else if (diff == 0.5 && std::fmod(f, 2.0) != 0.0) f += 1.0;
    return s * f / 1e4;
}

json to_answers(const std::vector<std::vector<float>> & probs,
                const std::vector<SystemOneMeta> & meta,
                std::string * err) {
    json answers = json::object();
    for (size_t q = 0; q < meta.size(); ++q) {
        const auto & M = meta[q];
        if (q >= probs.size() || probs[q].size() != M.keys.size()) {
            if (err) *err = "probability vector size mismatch for answer '" + M.id + "': got "
                          + std::to_string(q < probs.size() ? probs[q].size() : 0)
                          + ", expected " + std::to_string(M.keys.size());
            return json(nullptr);
        }
        std::vector<double> p; for (float x : probs[q]) p.push_back(x);
        // 2026-11-12 修正(待修清单第1项): 概率向量含非有限值时直接报错返回空，
        // 而不是把 null 写进 answers 让下游当成正常结果。
        for (size_t i = 0; i < p.size(); ++i) {
            if (!std::isfinite(p[i])) {
                if (err) *err = "non-finite probability in answer '" + M.id + "' at index "
                              + std::to_string(i) + " (type=" + M.type + ")";
                return json(nullptr);
            }
        }
        if (M.type == "noul") {
            answers[M.id] = {{"type", "noul"}, {"noul", round_prob(p[1])}};
        } else if (M.type == "choice") {
            int argmax = (int) (std::max_element(p.begin(), p.end()) - p.begin());
            json dist; for (size_t i = 0; i < M.keys.size(); ++i) dist[M.keys[i]] = round_prob(p[i]);
            answers[M.id] = {{"type", "choice"}, {"choice", M.keys[argmax]},
                             {"confidence", round_prob(choice_confidence(p))}, {"probabilities", std::move(dist)}};
        } else {
            double score = 0; for (size_t i = 0; i < p.size(); ++i) score += i * p[i];
            json legend; for (size_t i = 0; i < M.legend.size(); ++i) legend[std::to_string(i)] = M.legend[i];
            json dist; for (size_t i = 0; i < p.size(); ++i) dist[std::to_string(i)] = round_prob(p[i]);
            answers[M.id] = {{"type", "score"}, {"score", round_prob(score)}, {"legend", std::move(legend)},
                             {"probabilities", std::move(dist)}, {"confidence", round_prob(choice_confidence(p))}};
        }
    }
    return answers;
}

json systemone_json(KevModel & model, const nlohmann::ordered_json & body, double * t_model_ms, std::string * err) {
    const bool TR = env_trace_enabled();
    double w = 0.0, t_parse_c = 0.0, t_enc_c = 0.0, t_probs_c = 0.0, t_ans_c = 0.0, t_ct_c = 0.0;
    if (TR) w = now_us();
    ParsedSystemOne ps;
    if (!parse_systemone(json(body), ps, err)) return json(nullptr);
    {
        using ordered_json = nlohmann::ordered_json;
        auto content = [](const ordered_json & value) {
            return value.is_string() ? value.get<std::string>() : json(value).dump();
        };
        const std::string state = content(body["state"]);
        ps.rec.binary_context = "Context:\n" + state;
        // 旧顺序 (Context -> Choice -> Question) 为默认: head-first 顺序
        // (Question -> Choice -> Context, 供全局前缀复用) 实测 231 题准确率
        // 97/231 vs 121/231, 不可作为默认。KEV_PROMPT_LEGACY=0 显式开启 head-first。
        static const bool legacy_prompt = prompt_legacy_default();
        for (size_t i = 0; i < ps.meta.size(); ++i) {
            auto & q = ps.rec.questions[i];
            auto & m = ps.meta[i];
            const auto & source = body["questions"][m.id];
            const std::string objective = source.contains("instructions") && !source["instructions"].is_null()
                ? content(source["instructions"]) : "Evaluate the candidate.";
            // Head-first ordering (Question -> Choice -> Context/state) so the
            // varying state sits at the END of the prompt: the stable head
            // (question + choices) becomes the reusable global-prefix checkpoint
            // across requests that differ only in state.
            const std::string head = "Question:\n" + objective;
            q.binary_messages.clear();
            if (m.type == "choice") {
                std::vector<std::string> candidates;
                m.keys.clear();
                for (auto it = source["criteria"].begin(); it != source["criteria"].end(); ++it) {
                    m.keys.push_back(it.key());
                    candidates.push_back(it.value().is_null() ? it.key() : it.key() + ": " + content(it.value()));
                }
                q.keys = m.keys;
                const size_t n = candidates.size();
                std::string choices_block;
                std::vector<std::string> labels;
                for (size_t j = 0; j < n; ++j) {
                    std::string label(1, (char) ('A' + (j % MAX_LETTER_OPTIONS)));
                    if (j >= MAX_LETTER_OPTIONS) label += std::to_string(j / MAX_LETTER_OPTIONS);
                    labels.push_back(label);
                    choices_block += (j ? "\n" : "") + label + ": " + candidates[j];
                }
                if (n <= MAX_LETTER_OPTIONS) {
                    q.letter_choice = true;
                    if (legacy_prompt) {
                        q.binary_messages.push_back("Context:\n" + state + "\nChoice:\n" + choices_block +
                                                    "\nQuestion:\n" + objective +
                                                    "\nAnswer with the letter of the best choice.");
                    } else {
                    const std::string h = head + "\n\nChoice:\n" + choices_block;
                    q.binary_probe_head = h;
                    q.binary_messages.push_back(h + "\n\nContext:\n" + state +
                                                "\nAnswer with the letter of the best choice.");
                    }
                } else {
                    if (legacy_prompt) {
                        for (size_t j = 0; j < n; ++j)
                            q.binary_messages.push_back("Context:\n" + state + "\nChoice:\n" + choices_block +
                                                        "\nQuestion:\n" + objective +
                                                        "\nIs this candidate \"" + labels[j] + ": " + candidates[j] + "\" best?");
                    } else {
                    const std::string h = head + "\n\nChoice:\n" + choices_block;
                    q.binary_probe_head = h;
                    for (size_t j = 0; j < n; ++j)
                        q.binary_messages.push_back(h + "\n\nContext:\n" + state +
                                                    "\nIs this candidate \"" + labels[j] + ": " + candidates[j] + "\" best?");
                    }
                }
            } else if (m.type == "score") {
                std::vector<std::string> levels;
                for (const auto & value : source["criteria"]) levels.push_back(content(value));
                if (legacy_prompt) {
                    // 旧路径(已验收 121/231 配置): 每个等级一条 yes/no 二元 prompt,
                    // 读 "no"/"yes" logit 归一化, 与 choice/noul 的二元打分同构。
                    const std::string base = "Context:\n" + state + "\n\nQuestion:\n" + objective;
                    std::string scale = "Rating scale, from lower to higher:\n";
                    for (size_t j = 0; j < levels.size(); ++j) {
                        if (j) scale += "\n";
                        scale += "- " + levels[j];
                    }
                    for (const auto & level : levels)
                        q.binary_messages.push_back(base + "\n" + scale +
                                                    "\nIs rating \"" + level + "\" the most appropriate rating?");
                } else {
                std::string choices_block;
                for (size_t j = 0; j < levels.size(); ++j)
                    choices_block += (j ? "\n" : "") + std::string(1, (char) ('A' + j)) + ": " + levels[j];
                q.letter_choice = true;
                const std::string h = head + "\n\nChoice:\n" + choices_block;
                q.binary_probe_head = h;
                q.binary_messages.push_back(h + "\n\nContext:\n" + state +
                                            "\nAnswer with the letter of the best choice.");
                }
            } else {
                q.binary_noul = true;
                const std::string base = legacy_prompt
                    ? "Context:\n" + state + "\n\nQuestion:\n" + objective
                    : head + "\n\nContext:\n" + state;
                if (!legacy_prompt) q.binary_probe_head = head;
                const ordered_json criteria = source.contains("criteria") && source["criteria"].is_object()
                    ? source["criteria"] : ordered_json::object();
                if (criteria.empty()) {
                    q.binary_bare_noul = true;
                    q.binary_messages.push_back(base);
                } else {
                    std::string comparison = "All candidates:\n";
                    bool first = true;
                    for (const char * key : {"true", "false"}) {
                        if (criteria.contains(key) && !criteria[key].is_null()) {
                            if (!first) comparison += "\n";
                            comparison += "- " + content(criteria[key]);
                            first = false;
                        }
                    }
                    // Internal noul order is false, true; L1 normalization is order-independent.
                    for (const char * key : {"false", "true"}) {
                        const bool present = criteria.contains(key) && !criteria[key].is_null();
                        q.binary_messages.push_back(base + (present
                            ? "\n" + comparison + "\nIs this candidate \"" + content(criteria[key]) + "\" the best answer?"
                            : std::string("\nCandidate answer: ") + (std::string(key) == "true" ? "yes" : "no")));
                    }
                }
            }
        }
    }
    if (TR) { t_parse_c = now_us() - w; w = now_us(); }

    if (TR) { t_enc_c = now_us() - w; w = now_us(); }

    auto t0 = std::chrono::steady_clock::now();
    std::string enc_err;
    auto res = model.probs(ps.rec, &enc_err);
    double model_ms = (double) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count() / 1e3;
    if (TR) t_probs_c = now_us() - w;
    if (t_model_ms) *t_model_ms = model_ms;
    if (res.probs.empty()) {
        // 失败时把内部错误上抛给调用方(维持原 422 detail 语义)。
        if (err && err->empty() && !enc_err.empty()) *err = enc_err;
        return json(nullptr);
    }
    int input_tokens = (int) res.input_tokens;

    std::string model_name = body.value("model", std::string("kev-latest"));
    if (TR) w = now_us();
    auto answers = to_answers(res.probs, ps.meta, err);
    if (answers.is_null()) return json(nullptr);
    std::string answers_str = answers.dump();
    if (TR) { t_ans_c = now_us() - w; w = now_us(); }
    int output_tokens = model.count_tokens(answers_str);
    if (TR) t_ct_c = now_us() - w;

    if (TR) {
        std::fprintf(stderr, "[TRACE] sysone parse_systemone=%.2fms token_count=%.2fms probs(model_ms)=%.2fms "
                             "to_answers+dump=%.2fms count_tokens=%.2fms answers_str_len=%zu Q=%zu out_tok=%d\n",
                     t_parse_c, t_enc_c, t_probs_c, t_ans_c, t_ct_c, answers_str.size(),
                     ps.meta.size(), output_tokens);
    }

    json resp;
    resp["model"] = model_name;
    resp["answers"] = std::move(answers);
    resp["usage"] = {{"input_tokens", input_tokens}, {"output_tokens", output_tokens}};
    resp["latency_ms"] = std::round(model_ms * 10.0) / 10.0;
    return resp;
}

} // namespace kev
