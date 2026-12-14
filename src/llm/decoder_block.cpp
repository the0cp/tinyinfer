#include <tinyinfer/llm/decoder_block.h>

#include <tinyinfer/llm/attention.h>
#include <tinyinfer/compute/ops.h>
#include <tinyinfer/runtime/threading_policy.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace tinyinfer{

namespace{

void require_shape(
    const Tensor& tensor,
    std::initializer_list<size_t> expected,
    const char* name
){
    if(
        tensor.dim() != expected.size() ||
        !std::equal(expected.begin(), expected.end(), tensor.shape().begin())
    ){
        throw std::invalid_argument(std::string(name) + " shape mismatch.");
    }
    if(
        (tensor.dtype() != DataType::Float32 &&
         tensor.dtype() != DataType::BFloat16) ||
        !tensor.is_contiguous()
    ){
        throw std::invalid_argument(
            std::string(name) + " must be contiguous float32 or bfloat16."
        );
    }
}

size_t validate_config(const DecoderBlockConfig& config){
    if(
        config.hidden_size == 0 || config.intermediate_size == 0 ||
        config.query_heads == 0 || config.kv_heads == 0
    ){
        throw std::invalid_argument("Decoder block dimensions must be positive.");
    }

    if(config.hidden_size % config.query_heads != 0){
        throw std::invalid_argument("Decoder hidden size must be divisible by query heads.");
    }

    if(config.query_heads % config.kv_heads != 0){
        throw std::invalid_argument("Decoder query heads must be divisible by KV heads.");
    }

    const size_t head_dim = config.hidden_size / config.query_heads;

    if(head_dim % 2 != 0){
        throw std::invalid_argument("Half-split RoPE requires an even head dimension.");
    }

    if(!std::isfinite(config.rms_norm_epsilon) || config.rms_norm_epsilon <= 0.0f){
        throw std::invalid_argument("Decoder RMSNorm epsilon must be finite and positive.");
    }

    if(!std::isfinite(config.rope_theta) || config.rope_theta <= 0.0f){
        throw std::invalid_argument("Decoder RoPE theta must be finite and positive.");
    }

    return head_dim;
}

void validate_weights(
    const DecoderBlockConfig& config,
    const DecoderBlockWeights& weights,
    size_t head_dim
){
    const size_t kv_size = config.kv_heads * head_dim;

    require_shape(weights.input_norm, {config.hidden_size}, "input_norm");
    require_shape(
        weights.q_weight,
        {config.hidden_size, config.hidden_size},
        "q_weight"
    );
    require_shape(weights.q_bias, {config.hidden_size}, "q_bias");
    require_shape(weights.k_weight, {config.hidden_size, kv_size}, "k_weight");
    require_shape(weights.k_bias, {kv_size}, "k_bias");
    require_shape(weights.v_weight, {config.hidden_size, kv_size}, "v_weight");
    require_shape(weights.v_bias, {kv_size}, "v_bias");
    require_shape(
        weights.o_weight,
        {config.hidden_size, config.hidden_size},
        "o_weight"
    );
    require_shape(
        weights.post_attention_norm,
        {config.hidden_size},
        "post_attention_norm"
    );
    require_shape(
        weights.gate_weight,
        {config.hidden_size, config.intermediate_size},
        "gate_weight"
    );
    require_shape(
        weights.up_weight,
        {config.hidden_size, config.intermediate_size},
        "up_weight"
    );
    require_shape(
        weights.down_weight,
        {config.intermediate_size, config.hidden_size},
        "down_weight"
    );
}

size_t validate_execution(
    const Tensor& hidden_states,
    const DecoderBlockConfig& config,
    const DecoderBlockWeights& weights,
    const ContiguousKvCache& cache
){
    const size_t head_dim = validate_config(config);
    validate_weights(config, weights, head_dim);

    if(hidden_states.dim() != 2 || hidden_states.shape()[1] != config.hidden_size){
        throw std::invalid_argument(
            "Decoder hidden states must have shape [tokens, hidden_size]."
        );
    }

    if(hidden_states.shape()[0] == 0){
        throw std::invalid_argument("Decoder block requires at least one token.");
    }

    if(hidden_states.dtype() != DataType::Float32 || !hidden_states.is_contiguous()){
        throw std::invalid_argument("Decoder hidden states must be contiguous float32.");
    }

    if(cache.num_heads() != config.kv_heads || cache.head_dim() != head_dim){
        throw std::invalid_argument("Decoder block shape does not match the KV cache.");
    }
    return head_dim;
}

ThreadPool* projection_pool(const Tensor& input, const Tensor& weight, ThreadPool* thread_pool){
    return thread_pool != nullptr && prefer_threaded_linear(
        input.shape()[0], input.shape()[1], weight.shape()[1], thread_pool->size()
    ) ? thread_pool : nullptr;
}

Tensor project(
    const Tensor& input,
    const Tensor& weight,
    ThreadPool* thread_pool,
    const Tensor* bias = nullptr
){
    return linear(input, weight, bias, projection_pool(input, weight, thread_pool));
}

ThreadPool* block_thread_pool(ThreadPool* thread_pool){
    return thread_pool != nullptr && thread_pool->is_current_worker_thread() ? nullptr : thread_pool;
}

Tensor rows(const Tensor& tensor, size_t first, size_t count){
    const size_t width = tensor.shape()[1];
    return Tensor(
        tensor.buffer(), tensor.byte_offset() + first * width * sizeof(float),
        {count, width}
    );
}

Tensor finish_block(
    const Tensor& hidden_states,
    Tensor attention,
    const DecoderBlockConfig& config,
    const DecoderBlockWeights& weights,
    ThreadPool* thread_pool
){
    // Concat attention heads and mix their features
    // [T, num_q_heads, head_dim] -> [T, hidden_size]
    // O = Concat(head_0, ..., head_n) * W_O

    const size_t tokens = hidden_states.shape()[0];
    Tensor residual = attention.reshape({tokens, config.hidden_size});
    Tensor attention_output = project(residual, weights.o_weight, thread_pool);

    // H1 = X + O: Preserves an identity path for information and gradients.
    add_out(hidden_states, attention_output, residual);

    // Pre-MLP normalization.
    // U = RMSNorm(H1)
    Tensor normalized = rms_norm(residual, weights.post_attention_norm, config.rms_norm_epsilon);

    // MLP rows are independent. Reuse gate and up across tiles.
    const size_t tile = std::min(tokens, mlp_tile_rows);
    Tensor gate_buffer({tile, config.intermediate_size});
    Tensor up_buffer({tile, config.intermediate_size});
    for(size_t first = 0; first < tokens; first += tile){
        const size_t count = std::min(tile, tokens - first);
        const Tensor input = rows(normalized, first, count);
        Tensor gate = rows(gate_buffer, 0, count);
        Tensor up = rows(up_buffer, 0, count);

        // SwiGLU FFN
        // F = SiLU(Gate) element-wise multiplied by Up
        // SiLU(x) = x * sigmoid(x)
        // F = SiLU(Gate) \odot Up
        ThreadPool* pool = projection_pool(input, weights.gate_weight, thread_pool);
        linear_out(input, weights.gate_weight, nullptr, gate, pool);
        linear_out(input, weights.up_weight, nullptr, up, pool);
        silu_mul_inplace(gate, up);

        // Down projection reuses O after the attention residual.
        // D = F * W_down: [T, 4864] -> [T, 896]
        Tensor down = rows(attention_output, first, count);
        linear_out(
            gate, weights.down_weight, nullptr, down,
            projection_pool(gate, weights.down_weight, thread_pool)
        );
    }

    // MLP residual connection
    // H_out = H1 + D: [T, hidden_size]
    add_out(residual, attention_output, normalized);
    return normalized;
}

Tensor project_attention(
    const Tensor& hidden_states,
    const DecoderBlockConfig& config,
    const DecoderBlockWeights& weights,
    size_t head_dim,
    ContiguousKvCache& cache,
    bool prefill,
    ThreadPool* thread_pool
){
    const Tensor normalized = rms_norm(
        hidden_states,
        weights.input_norm,
        config.rms_norm_epsilon
    );

    const size_t tokens = hidden_states.shape()[0];

    Tensor queries = project(
        normalized,
        weights.q_weight,
        thread_pool,
        &weights.q_bias
    ).reshape(
        {tokens, config.query_heads, head_dim}
    );

    Tensor keys = project(
        normalized,
        weights.k_weight,
        thread_pool,
        &weights.k_bias
    ).reshape(
        {tokens, config.kv_heads, head_dim}
    );

    Tensor values = project(
        normalized,
        weights.v_weight,
        thread_pool,
        &weights.v_bias
    ).reshape(
        {tokens, config.kv_heads, head_dim}
    );

    // Apply RoPE to Q and K before computing QK^T.
    // V remains unchanged because it carries the content
    queries = rope_half_split(queries, cache.size_tokens(), config.rope_theta);
    keys = rope_half_split(keys, cache.size_tokens(), config.rope_theta);
    if(prefill){
        return attention_prefill(queries, keys, values, cache);
    }
    return attention_decode(queries, keys, values, cache);
}

}

void validate_decoder_block(
    const DecoderBlockConfig& config,
    const DecoderBlockWeights& weights
){
    const size_t head_dim = validate_config(config);
    validate_weights(config, weights, head_dim);
}

/*
 * Rotary Position Embedding (RoPE)
 *
 * For dimension pair i at position p:
 *   omega_i = theta^(-2i / head_dim)
 *   angle   = p * omega_i
 *   q'_p    = R(angle) * q_p
 *   k'_p    = R(angle) * k_p
 *
 *   R(p*omega)^T * R(s*omega) = R((s-p)*omega)
 *
 * Therefore, the Q-K dot product depends on relative position (s-p), not only on absolute positions.
*/
Tensor rope_half_split(const Tensor& input, size_t position_offset, float theta){
    // input: [tokens, heads, head_dim]
    // RoPE rotates Q/K vectors without changing their shapes.
    // theta: RoPE frequency base

    // Each head is divided into d/2 independent 2D pairs.

    if(input.dim() != 3 || input.dtype() != DataType::Float32 || !input.is_contiguous()){
        throw std::invalid_argument(
            "rope_half_split expects contiguous float32 [tokens, heads, head_dim]."
        );
    }

    const size_t head_dim = input.shape()[2];

    if(input.shape()[0] == 0 || input.shape()[1] == 0 || head_dim == 0){
        throw std::invalid_argument("rope_half_split dimensions must be positive.");
    }

    if(head_dim % 2 != 0){
        throw std::invalid_argument("rope_half_split requires an even head dimension.");
    }

    if(!std::isfinite(theta) || theta <= 0.0f){
        throw std::invalid_argument("rope_half_split theta must be finite and positive.");
    }

    Tensor output(input.shape());
    const size_t half = head_dim / 2;
    const size_t heads = input.shape()[1];

    for(size_t i = 0; i < half; i++){
        // Frequency of the i-th dimension pair:
        // omega_i = theta^(-2i / head_dim)

        // Different pairs use different frequencies for position information at multiple scales.
        const float exponent = 2.0f * static_cast<float>(i) / static_cast<float>(head_dim);
        const float inverse_frequency = 1.0f / std::pow(theta, exponent);

        for(size_t token = 0; token < input.shape()[0]; token++){
            const float position = static_cast<float>(position_offset + token);
            // angle(p, i) = p * omega_i
            const float angle = position * inverse_frequency;
            const float cosine = std::cos(angle);
            const float sine = std::sin(angle);

            for(size_t head = 0; head < heads; head++){
                const size_t offset = (token * heads + head) * head_dim;

                // (x[i], x[i + head_dim/2])
                const float first = input.data()[offset + i];
                const float second = input.data()[offset + half + i];
                
                // 2D rotation:
                // x' = x*cos(angle) - y*sin(angle)
                // y' = x*sin(angle) + y*cos(angle)
                output.data()[offset + i] = first * cosine - second * sine;
                output.data()[offset + half + i] = second * cosine + first * sine;
            }
        }
    }

    return output;
}

Tensor decoder_block_prefill(
    const Tensor& hidden_states,
    const DecoderBlockConfig& config,
    const DecoderBlockWeights& weights,
    ContiguousKvCache& cache,
    ThreadPool* thread_pool
){
    const size_t head_dim = validate_execution(
        hidden_states,
        config,
        weights,
        cache
    );

    if(cache.size_tokens() != 0){
        throw std::logic_error("Decoder block prefill requires an empty KV cache.");
    }

    if(hidden_states.shape()[0] > cache.capacity_tokens()){
        throw std::length_error("Decoder block prefill exceeds KV cache capacity.");
    }

    thread_pool = block_thread_pool(thread_pool);

    Tensor attention = project_attention(
        hidden_states, config, weights, head_dim, cache, true, thread_pool
    );

    return finish_block(hidden_states, std::move(attention), config, weights, thread_pool);
}

Tensor decoder_block_decode(
    const Tensor& hidden_state,
    const DecoderBlockConfig& config,
    const DecoderBlockWeights& weights,
    ContiguousKvCache& cache,
    ThreadPool* thread_pool
){
    const size_t head_dim = validate_execution(
        hidden_state,
        config,
        weights,
        cache
    );

    if(hidden_state.shape()[0] != 1){
        throw std::invalid_argument("Decoder block decode accepts exactly one token.");
    }

    if(cache.size_tokens() == cache.capacity_tokens()){
        throw std::length_error("Decoder block decode exceeds KV cache capacity.");
    }

    thread_pool = block_thread_pool(thread_pool);

    Tensor attention = project_attention(
        hidden_state, config, weights, head_dim, cache, false, thread_pool
    );

    return finish_block(hidden_state, std::move(attention), config, weights, thread_pool);
}

}
