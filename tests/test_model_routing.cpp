#include "../src/kev_model.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>

namespace fs = std::filesystem;

static void check(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

static void env(const char * name, const std::string & value) {
#ifdef _WIN32
    check(_putenv_s(name, value.c_str()) == 0, "set environment");
#else
    check((value.empty() ? unsetenv(name) : setenv(name, value.c_str(), 1)) == 0, "set environment");
#endif
}

struct fixtures {
    fs::path dir = fs::current_path() /
        ("kev-routing-" + std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    fs::path model = dir / "model with spaces.gguf";
    fs::path log = dir / "events.txt";
    fixtures() {
        std::error_code ec;
        check(fs::create_directory(dir, ec), "create fixture directory: " + ec.message());
        env("KEV_ROUTING_TEST_LOG", log.string());
    }
    ~fixtures() { std::error_code ec; fs::remove_all(dir, ec); }

    void write_arch(const std::string & arch) const {
        std::ofstream f(model, std::ios::binary | std::ios::trunc);
        auto number = [&](uint64_t n, int width) {
            for (int i = 0; i < width; ++i) f.put(static_cast<char>(n >> (8 * i)));
        };
        auto text = [&](const std::string & s) { number(s.size(), 8); f.write(s.data(), s.size()); };
        f.write("GGUF", 4); number(3, 4); number(0, 8); number(1, 8);
        text("general.architecture"); number(8, 4); text(arch);
        check(bool(f), "write model fixture");
    }
    void reset_log() const { std::error_code ec; fs::remove(log, ec); check(!ec, "reset log"); }
    std::string events() const { std::ifstream f(log); std::ostringstream s; s << f.rdbuf(); return s.str(); }
};

static std::string expected_events(const std::string & plugin, const kev::KevModelOptions & opt,
                                   uint64_t budget, int automatic, int moe) {
    std::ostringstream s;
    s << "create " << plugin << "\ninit " << plugin << ' ' << std::quoted(opt.model_path)
      << ' ' << budget << ' ' << automatic << ' ' << moe << ' ' << opt.n_gpu_layers
      << ' ' << opt.n_ctx << ' ' << opt.n_batch << ' ' << opt.n_ubatch
      << "\ndestroy " << plugin << '\n';
    return s.str();
}

static void succeeds(const fixtures & f, const std::string & label, const kev::KevModelOptions & opt,
                     const std::string & plugin, uint64_t budget, int automatic, int moe) {
    f.reset_log();
    std::string err = "stale";
    {
        kev::KevModel model;
        check(model.init(opt, &err), label + ": init: " + err);
        check(err.empty(), label + ": stale error");
        check(model.backend_name() == plugin, label + ": selected wrong plugin");
    }
    const auto expected = expected_events(plugin, opt, budget, automatic, moe);
    check(f.events() == expected, label + ": unexpected plugin calls/parameters: " + f.events());
}

static void fails(const fixtures & f, const std::string & label, const kev::KevModelOptions & opt,
                  const std::string & error, const std::string & events = "") {
    f.reset_log();
    std::string err = "stale";
    {
        kev::KevModel model;
        check(!model.init(opt, &err), label + ": unexpectedly succeeded");
        check(err.find(error) != std::string::npos, label + ": wrong error: " + err);
    }
    check(f.events() == events, label + ": unexpected plugin calls: " + f.events());
}

static int run(int argc, char ** argv) {
    check(argc == 2, "expected full or missing mode");
    fixtures f;
    env("KEV_ROUTING_TEST_FAIL_INIT", "");
    kev::KevModelOptions opt;
    opt.model_path = f.model.string();
    opt.enable_batching = false;

    // These values mirror main_server's implicit defaults, not KevModelOptions defaults.
    opt.kv_budget_auto = true; opt.kv_budget_auto_default = true;
    opt.moe_offload = 1; opt.moe_offload_default = true;
    f.write_arch("llama");
    if (std::string(argv[1]) == "missing") {
        for (const std::string hardware : {"cpu", "vulkan", "cuda"}) {
            opt.backend = hardware;
            f.write_arch("llama");
            succeeds(f, "ordinary available " + hardware, opt, hardware, 0, 1, 1);
            f.write_arch("sensenova_loop");
            fails(f, "missing SenseNova " + hardware, opt,
                  "failed to load backend plugin 'kev-backend-sensenova-" + hardware + "'");
        }
        std::cout << "missing plugin routing tests passed\n";
        return 0;
    }
    check(std::string(argv[1]) == "full", "unknown mode");

    for (const std::string hardware : {"", "cpu", "vulkan", "cuda", "cuda0", "gpu", "llamacpp-gpu"}) {
        opt.backend = hardware;
        const std::string plugin = hardware.empty() ? "cpu" : hardware == "cuda0" ? "cuda" :
                                   hardware == "llamacpp-gpu" ? "gpu" : hardware;
        succeeds(f, "ordinary " + hardware, opt, plugin, 0, 1, 1);
    }
    opt.backend = "ik";
    opt.model_path = (f.dir / "missing.gguf").string();
    succeeds(f, "explicit ik bypasses probe", opt, "ik", 0, 1, 1);
    opt.model_path = f.model.string();

    f.write_arch("sensenova_loop");
    for (const std::string hardware : {"", "cpu", "vulkan", "cuda", "cuda0"}) {
        opt.backend = hardware;
        opt.n_gpu_layers = hardware.empty() || hardware == "cpu" ? 0 : -1;
        const std::string plugin = hardware.empty() || hardware == "cpu" ? "sensenova-cpu" :
                                   hardware == "vulkan" ? "sensenova-vulkan" : "sensenova-cuda";
        succeeds(f, "SenseNova defaults " + hardware, opt, plugin, 0, 0, 0);
    }
    for (const std::string hardware : {"gpu", "llamacpp-gpu"}) {
        opt.backend = hardware;
        fails(f, "unsupported HIP " + hardware, opt, "HIP");
    }
    opt.backend = "vulkan";
    opt.kv_budget_auto_default = false;
    fails(f, "explicit auto budget", opt, "does not support automatic KV budgets");
    opt.kv_budget_auto = false; opt.kv_budget_bytes = 123456789;
    succeeds(f, "explicit byte budget", opt, "sensenova-vulkan", 123456789, 0, 0);
    opt.moe_offload_default = false;
    fails(f, "explicit MoE offload", opt, "does not support MoE expert offload");
    opt.kv_budget_auto = true;
    fails(f, "explicit MoE and auto budget", opt, "does not support MoE expert offload");
    opt.kv_budget_auto = false;
    opt.moe_offload = 0;
    succeeds(f, "explicit MoE vram", opt, "sensenova-vulkan", 123456789, 0, 0);
    opt.kv_budget_bytes = 0;
    succeeds(f, "explicit zero budget", opt, "sensenova-vulkan", 0, 0, 0);

    env("KEV_ROUTING_TEST_FAIL_INIT", "1");
    fails(f, "plugin init failure does not fall back", opt, "synthetic init failure",
          expected_events("sensenova-vulkan", opt, 0, 0, 0));
    env("KEV_ROUTING_TEST_FAIL_INIT", "");
    opt.model_path = (f.dir / "missing.gguf").string();
    fails(f, "unreadable GGUF", opt, "cannot select backend");
    opt.model_path = f.model.string();
    { std::ofstream bad(f.model, std::ios::binary | std::ios::trunc); bad << "bad"; }
    fails(f, "malformed GGUF", opt, "cannot select backend");

    f.write_arch("llama");
    opt.backend = "cpu"; opt.kv_budget_auto = true; opt.moe_offload = 1;
    opt.kv_budget_auto_default = false; opt.moe_offload_default = false;
    opt.n_gpu_layers = 7; opt.n_ctx = 1024; opt.n_batch = 128; opt.n_ubatch = 64;
    succeeds(f, "ordinary explicit options", opt, "cpu", 0, 1, 1);
    opt.kv_budget_auto = false; opt.kv_budget_bytes = 987654321;
    succeeds(f, "ordinary explicit byte budget", opt, "cpu", 987654321, 0, 1);
    std::cout << "model routing tests passed\n";
    return 0;
}

int main(int argc, char ** argv) {
    try { return run(argc, argv); }
    catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
