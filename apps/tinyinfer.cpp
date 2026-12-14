#include <tinyinfer/core/buffer.h>
#include <tinyinfer/llm/qwen2.h>
#include <tinyinfer/llm/qwen2_tokenizer.h>
#include <tinyinfer/runtime/model_loader.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace{

using Clock = std::chrono::steady_clock;

constexpr std::string_view system_prompt = "You are a helpful assistant.";
constexpr size_t default_max_new_tokens = 1024;
constexpr size_t bytes_per_mib = 1024 * 1024;

size_t parse_max_new_tokens(std::string_view text){
    size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);

    if(error != std::errc{} || end != text.data() + text.size() || value == 0){
        throw std::invalid_argument("max-new-tokens must be a positive integer.");
    }
    return value;
}

size_t parse_max_context_tokens(std::string_view text){
    size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);

    if(error != std::errc{} || end != text.data() + text.size() || value == 0){
        throw std::invalid_argument("max-context-tokens must be a positive integer.");
    }
    return value;
}

size_t parse_memory_budget(std::string_view text){
    size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);

    if(
        error != std::errc{} || end != text.data() + text.size() || value == 0 ||
        value > std::numeric_limits<size_t>::max() / bytes_per_mib
    ){
        throw std::invalid_argument("persistent-memory-mib must be a positive integer.");
    }
    return value * bytes_per_mib;
}

int64_t argmax(const tinyinfer::Tensor& logits){
    const float* begin = logits.data();
    return static_cast<int64_t>(std::max_element(begin, begin + logits.numel()) - begin);
}

int inspect_qwen(
    const std::filesystem::path& model_directory,
    size_t max_context_tokens
){
    const tinyinfer::Qwen2ModelInfo info = tinyinfer::inspect_qwen2_model(
        model_directory / "model.tiq"
    );
    const tinyinfer::Qwen2MemoryPlan memory = tinyinfer::plan_qwen2_memory(
        info.config,
        info.weight_bytes,
        max_context_tokens
    );

    std::cout << "model_id=" << info.model_id << '\n'
              << "model_max_context_tokens=" << info.config.max_position_embeddings << '\n'
              << "max_context_tokens=" << max_context_tokens << '\n'
              << "weight_bytes=" << memory.weight_bytes << '\n'
              << "kv_cache_bytes=" << memory.kv_cache_bytes << '\n'
              << "persistent_bytes=" << memory.persistent_bytes() << '\n';
    return 0;
}

int fit_qwen(
    const std::filesystem::path& model_directory,
    size_t persistent_budget_bytes
){
    const tinyinfer::Qwen2ModelInfo info = tinyinfer::inspect_qwen2_model(
        model_directory / "model.tiq"
    );
    const size_t max_context_tokens = tinyinfer::fit_qwen2_context(
        info.config,
        info.weight_bytes,
        persistent_budget_bytes
    );
    const tinyinfer::Qwen2MemoryPlan memory = max_context_tokens == 0
        ? tinyinfer::Qwen2MemoryPlan{info.weight_bytes, 0}
        : tinyinfer::plan_qwen2_memory(
              info.config,
              info.weight_bytes,
              max_context_tokens
          );
    const size_t unused_bytes = persistent_budget_bytes > memory.persistent_bytes()
        ? persistent_budget_bytes - memory.persistent_bytes()
        : 0;

    std::cout << "model_id=" << info.model_id << '\n'
              << "persistent_budget_bytes=" << persistent_budget_bytes << '\n'
              << "fits=" << (max_context_tokens == 0 ? "false" : "true") << '\n'
              << "max_context_tokens=" << max_context_tokens << '\n'
              << "weight_bytes=" << memory.weight_bytes << '\n'
              << "kv_cache_bytes=" << memory.kv_cache_bytes << '\n'
              << "persistent_bytes=" << memory.persistent_bytes() << '\n'
              << "unused_bytes=" << unused_bytes << '\n';
    return 0;
}

tinyinfer::Tensor load_input(
    const std::filesystem::path& path,
    const tinyinfer::Shape& shape
){
    tinyinfer::Tensor input(shape);
    const size_t bytes = input.size_bytes();
    const uintmax_t file_size = std::filesystem::file_size(path);

    if(file_size != bytes){
        throw std::runtime_error(
            "Input file has " + std::to_string(file_size) +
            " bytes; model expects " + std::to_string(bytes) + "."
        );
    }

    std::ifstream stream(path, std::ios::binary);

    if(!stream){
        throw std::runtime_error("Cannot open input file: " + path.string());
    }

    if(bytes != 0){
        stream.read(reinterpret_cast<char*>(input.data()), static_cast<std::streamsize>(bytes));

        if(!stream){
            throw std::runtime_error("Failed to read input file: " + path.string());
        }
    }
    return input;
}

int run_graph(
    const std::filesystem::path& manifest,
    const std::filesystem::path& input_path
){
    auto session = tinyinfer::ModelLoader::load(manifest);
    size_t constant_bytes = 0;
    for(const auto& constant : session->graph().constants()){
        constant_bytes += constant.second.size_bytes();
    }

    const tinyinfer::Tensor input = load_input(input_path, session->metadata().input_shape);

    tinyinfer::RunProfile profile;
    const tinyinfer::Tensor output = session->run(input, profile);

    std::cout << "output_shape=";
    for(size_t axis = 0; axis < output.dim(); axis++){
        std::cout << (axis == 0 ? "" : "x") << output.shape()[axis];
    }

    std::cout << "\noutput_values=" << std::setprecision(9);
    const float* output_values = output.data();
    const size_t output_size = output.numel();

    for(size_t i = 0; i < output_size; i++){
        if(i != 0){
            std::cout << ' ';
        }
        std::cout << output_values[i];
    }

    std::cout << '\n';
    if(output_size != 0){
        std::cout << "predicted_index=" << argmax(output) << '\n';
    }
    
    std::cout << std::fixed << std::setprecision(3)
              << "inference_ms=" << static_cast<double>(profile.duration_ns) / 1'000'000.0 << '\n'
              << "peak_live_bytes=" << profile.peak_live_bytes << '\n'
              << "constant_bytes=" << constant_bytes << '\n'
              << "planned_arena_bytes="
              << session->session_state().memory_plan().arena_bytes() << '\n'
              << "peak_cpu_buffer_bytes=" << tinyinfer::cpu_buffer_stats().peak_bytes << '\n';
    return 0;
}

double milliseconds(Clock::duration duration){
    return std::chrono::duration<double, std::milli>(duration).count();
}

int generate(
    const std::filesystem::path& model_directory,
    std::string_view user_prompt,
    size_t max_new_tokens,
    std::optional<size_t> persistent_budget_bytes
){
    tinyinfer::Qwen2Tokenizer tokenizer = tinyinfer::load_qwen2_tokenizer(model_directory / "tokenizer.json");
    const std::vector<int64_t> prompt = tokenizer.encode(tinyinfer::qwen2_chat_prompt(system_prompt, user_prompt));

    const auto manifest = model_directory / "model.tiq";
    const tinyinfer::Qwen2ModelInfo info = tinyinfer::inspect_qwen2_model(manifest);
    const size_t context_limit = info.config.max_position_embeddings;
    // The last generated token is never fed back into the decoder.
    const size_t cached_gened_tokens = max_new_tokens - 1;

    if(prompt.size() > context_limit || cached_gened_tokens > context_limit - prompt.size()){
        throw std::length_error("Prompt and generated tokens exceed the model context limit.");
    }

    const size_t capacity = prompt.size() + cached_gened_tokens;
    if(persistent_budget_bytes){
        const size_t limit = tinyinfer::fit_qwen2_context(info.config, info.weight_bytes, *persistent_budget_bytes);
        if(capacity > limit){
            const size_t available = prompt.size() > limit ? 0 : limit - prompt.size() + 1;
            throw std::length_error(
                "Persistent memory budget exceeded. prompt_tokens=" + std::to_string(prompt.size()) +
                " max_context_tokens=" + std::to_string(limit) +
                " max_new_tokens=" + std::to_string(available)
            );
        }
    }

    tinyinfer::Qwen2Model model = tinyinfer::load_qwen2_model(manifest);
    const int64_t eos_token_id = model.config.eos_token_id;
    const size_t cpu_threads = std::max<size_t>(1, std::thread::hardware_concurrency());
    const size_t weight_bytes = model.weight_bytes;
    tinyinfer::Qwen2Decoder decoder(std::move(model), capacity, cpu_threads);
    const tinyinfer::Qwen2MemoryPlan memory{weight_bytes, decoder.kv_cache_bytes()};

    std::vector<int64_t> generated;
    generated.reserve(max_new_tokens);

    Clock::duration prefill_time{};
    Clock::duration decode_time{};

    size_t decode_steps = 0;

    const Clock::time_point prefill_start = Clock::now();
    tinyinfer::Tensor logits = decoder.prefill(prompt);
    prefill_time = Clock::now() - prefill_start;

    for(size_t step = 0; step < max_new_tokens; step++){
        // Get the token with the highest logit value
        const int64_t token = argmax(logits);
        generated.push_back(token);

        if(token == eos_token_id || step + 1 == max_new_tokens){
            break;
        }

        const Clock::time_point decode_start = Clock::now();
        logits = decoder.decode(token);
        decode_time += Clock::now() - decode_start;
        decode_steps++;
    }

    // Calculate performance metrics
    const double prefill_ms = milliseconds(prefill_time);
    const double decode_ms = milliseconds(decode_time);
    const double inference_ms = prefill_ms + decode_ms;
    const double decode_tokens_ps = decode_ms == 0.0 ? 0.0 : static_cast<double>(decode_steps) * 1000.0 / decode_ms;
    const double gened_tokens_ps = inference_ms == 0.0 ? 0.0 : static_cast<double>(generated.size()) * 1000.0 / inference_ms;
    const tinyinfer::CpuBufferStats memory_stats = tinyinfer::cpu_buffer_stats();

    std::cout << tokenizer.decode(generated, true) << "\n\n"
              << std::fixed << std::setprecision(3)
              << "cpu_threads=" << cpu_threads << '\n'
              << "prompt_tokens=" << prompt.size() << '\n'
              << "generated_tokens=" << generated.size() << '\n'
              << "prefill_ms=" << prefill_ms << '\n'
              << "decode_ms=" << decode_ms << '\n'
              << "decode_tokens_per_second=" << decode_tokens_ps << '\n'
              << "generated_tokens_per_second=" << gened_tokens_ps << '\n'
              << "weight_bytes=" << memory.weight_bytes << '\n'
              << "kv_cache_bytes=" << memory.kv_cache_bytes << '\n'
              << "persistent_bytes=" << memory.persistent_bytes() << '\n'
              << "peak_cpu_buffer_bytes=" << memory_stats.peak_bytes << '\n';
    return 0;
}

void print_usage(std::ostream& stream){
    stream << "Usage:\n" 
    << "  tinyinfer run <model.ti> <input.f32>\n" 
    << "  tinyinfer inspect <model-directory> <max-context-tokens>\n" 
    << "  tinyinfer fit <model-directory> <persistent-memory-mib>\n" 
    << "  tinyinfer generate <model-directory> <prompt> [max-new-tokens] [--persistent-mib <MiB>]\n";
}

}

int main(int argc, char** argv){
    try{
        if(argc == 2 && std::string_view(argv[1]) == "--help"){
            print_usage(std::cout);
            return 0;
        }

        if(argc == 4 && std::string_view(argv[1]) == "run"){
            return run_graph(argv[2], argv[3]);
        }

        if(argc == 4 && std::string_view(argv[1]) == "inspect"){
            const size_t max_context_tokens = parse_max_context_tokens(argv[3]);
            return inspect_qwen(argv[2], max_context_tokens);
        }

        if(argc == 4 && std::string_view(argv[1]) == "fit"){
            const size_t persistent_budget_bytes = parse_memory_budget(argv[3]);
            return fit_qwen(argv[2], persistent_budget_bytes);
        }

        if(argc < 4 || argc > 7 || std::string_view(argv[1]) != "generate"){
            print_usage(std::cerr);
            return 2;
        }

        const bool has_max = argc > 4 && std::string_view(argv[4]) != "--persistent-mib";
        const size_t max_new_tokens = has_max ? parse_max_new_tokens(argv[4]) : default_max_new_tokens;
        const int option = has_max ? 5 : 4;
        std::optional<size_t> persistent_budget_bytes;
        if(argc > option){
            if(argc != option + 2 || std::string_view(argv[option]) != "--persistent-mib"){
                print_usage(std::cerr);
                return 2;
            }
            persistent_budget_bytes = parse_memory_budget(argv[option + 1]);
        }

        return generate(argv[2], argv[3], max_new_tokens, persistent_budget_bytes);
    }catch(const std::exception& error){
        std::cerr << "tinyinfer: " << error.what() << '\n';
        return 1;
    }
}
