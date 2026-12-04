#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "encoding.hpp"

#ifdef SALMON_ENABLE_ORT
#include <onnxruntime_cxx_api.h>
#endif

#ifdef SALMON_ENABLE_TRT
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#endif

namespace salmon {

struct BatchEvalOutput {
    std::vector<float> policy_logits;  // [B * 1880]
    std::vector<float> win_prob;       // [B]
    std::vector<float> wdl_probs;      // [B * 3]
};

class EvalBackend {
   public:
    virtual ~EvalBackend() = default;
    virtual std::string name() const = 0;
    virtual void evaluate(
        int batch_size,
        const int32_t* squares,   // [B * 64]
        const float* meta_bits,   // [B * 5]
        const float* ep_plane,    // [B * 64]
        BatchEvalOutput& out
    ) = 0;
};

// Lightweight material-heuristic mock backend for standalone unit/UCI/PUCT testing without ORT/TRT
class MockBackend final : public EvalBackend {
   public:
    std::string name() const override { return "MockBackend"; }

    void evaluate(
        int batch_size,
        const int32_t* squares,
        const float* /*meta_bits*/,
        const float* /*ep_plane*/,
        BatchEvalOutput& out
    ) override {
        out.policy_logits.assign(static_cast<size_t>(batch_size) * NUM_MOVES, 0.0f);
        out.win_prob.resize(batch_size);
        out.wdl_probs.resize(static_cast<size_t>(batch_size) * 3);

        static constexpr float piece_val[13] = {
            0.0f, 1.0f, 3.0f, 3.2f, 5.0f, 9.0f, 0.0f,
            -1.0f, -3.0f, -3.2f, -5.0f, -9.0f, 0.0f
        };

        for (int b = 0; b < batch_size; ++b) {
            float mat = 0.0f;
            const int32_t* sq = squares + b * 64;
            for (int i = 0; i < 64; ++i) {
                if (sq[i] >= 0 && sq[i] < 13) mat += piece_val[sq[i]];
            }
            float wp = 1.0f / (1.0f + std::exp(-0.35f * mat));
            out.win_prob[b] = wp;
            out.wdl_probs[b * 3 + 0] = wp;
            out.wdl_probs[b * 3 + 1] = 0.0f;
            out.wdl_probs[b * 3 + 2] = 1.0f - wp;
        }
    }
};

#ifdef SALMON_ENABLE_ORT
class OnnxRuntimeBackend final : public EvalBackend {
   public:
    OnnxRuntimeBackend(
        const std::string& onnx_path,
        bool use_cuda = true,
        bool use_tensorrt_ep = false,
        int intra_threads = 4,
        int device_id = 0
    )
        : env_(ORT_LOGGING_LEVEL_WARNING, "salmon-uci"),
          mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(intra_threads);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        if (use_tensorrt_ep) {
            try {
                OrtTensorRTProviderOptions trt_opts{};
                trt_opts.device_id = device_id;
                trt_opts.trt_fp16_enable = 1;
                trt_opts.trt_engine_cache_enable = 1;
                trt_opts.trt_engine_cache_path = "./trt_cache";
                opts.AppendExecutionProvider_TensorRT(trt_opts);
                provider_name_ = "ONNXRuntime-TensorRT-FP16";
            } catch (const std::exception& e) {
                std::cerr << "info string TensorRT EP unavailable (" << e.what() << "), trying CUDA EP\n";
                use_tensorrt_ep = false;
            }
        }
        if (use_cuda && !use_tensorrt_ep) {
            try {
                OrtCUDAProviderOptions cuda_opts{};
                cuda_opts.device_id = device_id;
                opts.AppendExecutionProvider_CUDA(cuda_opts);
                provider_name_ = "ONNXRuntime-CUDA";
            } catch (const std::exception& e) {
                std::cerr << "info string CUDA EP unavailable (" << e.what() << "), falling back to CPU\n";
                provider_name_ = "ONNXRuntime-CPU";
            }
        } else if (!use_cuda && !use_tensorrt_ep) {
            provider_name_ = "ONNXRuntime-CPU";
        }

        session_ = std::make_unique<Ort::Session>(env_, onnx_path.c_str(), opts);
    }

    std::string name() const override { return provider_name_; }

    void evaluate(
        int batch_size,
        const int32_t* squares,
        const float* meta_bits,
        const float* ep_plane,
        BatchEvalOutput& out
    ) override {
        const int64_t B = static_cast<int64_t>(batch_size);
        std::array<int64_t, 2> sq_shape{B, 64};
        std::array<int64_t, 2> mb_shape{B, 5};
        std::array<int64_t, 3> ep_shape{B, 64, 1};

        std::array<Ort::Value, 3> inputs = {
            Ort::Value::CreateTensor<int32_t>(
                mem_info_, const_cast<int32_t*>(squares), static_cast<size_t>(B * 64), sq_shape.data(), sq_shape.size()
            ),
            Ort::Value::CreateTensor<float>(
                mem_info_, const_cast<float*>(meta_bits), static_cast<size_t>(B * 5), mb_shape.data(), mb_shape.size()
            ),
            Ort::Value::CreateTensor<float>(
                mem_info_, const_cast<float*>(ep_plane), static_cast<size_t>(B * 64), ep_shape.data(), ep_shape.size()
            ),
        };

        static constexpr const char* in_names[3] = {"squares", "meta_bits", "ep_plane"};
        static constexpr const char* out_names[3] = {"policy_logits", "win_prob", "wdl_probs"};

        auto outputs = session_->Run(
            Ort::RunOptions{nullptr},
            in_names,
            inputs.data(),
            3,
            out_names,
            3
        );

        const float* pol_ptr = outputs[0].GetTensorData<float>();
        const float* wp_ptr = outputs[1].GetTensorData<float>();
        const float* wdl_ptr = outputs[2].GetTensorData<float>();

        out.policy_logits.assign(pol_ptr, pol_ptr + static_cast<size_t>(B * NUM_MOVES));
        out.win_prob.assign(wp_ptr, wp_ptr + static_cast<size_t>(B));
        out.wdl_probs.assign(wdl_ptr, wdl_ptr + static_cast<size_t>(B * 3));
    }

   private:
    Ort::Env env_;
    Ort::MemoryInfo mem_info_;
    std::unique_ptr<Ort::Session> session_;
    std::string provider_name_ = "ONNXRuntime-CPU";
};
#endif

#ifdef SALMON_ENABLE_TRT
class TrtLogger final : public nvinfer1::ILogger {
   public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "info string [TRT] " << msg << "\n";
        }
    }
};

// Native zero-overhead TensorRT C++ backend for serialized FP16/INT8 .engine files (RTX 3070 optimum!)
class TensorRTBackend final : public EvalBackend {
   public:
    TensorRTBackend(const std::string& engine_path, int max_batch_size = 64)
        : max_batch_(max_batch_size) {
        std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot open TensorRT engine file: " + engine_path);
        const size_t sz = static_cast<size_t>(f.tellg());
        f.seekg(0);
        std::vector<char> blob(sz);
        f.read(blob.data(), static_cast<std::streamsize>(sz));

        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        engine_.reset(runtime_->deserializeCudaEngine(blob.data(), sz));
        if (!engine_) throw std::runtime_error("Failed to deserialize TensorRT engine");
        context_.reset(engine_->createExecutionContext());
        if (!context_) throw std::runtime_error("Failed to create TensorRT execution context");

        cudaStreamCreate(&stream_);
        cudaMalloc(&d_squares_, static_cast<size_t>(max_batch_) * 64 * sizeof(int32_t));
        cudaMalloc(&d_meta_, static_cast<size_t>(max_batch_) * 5 * sizeof(float));
        cudaMalloc(&d_ep_, static_cast<size_t>(max_batch_) * 64 * sizeof(float));
        cudaMalloc(&d_pol_, static_cast<size_t>(max_batch_) * NUM_MOVES * sizeof(float));
        cudaMalloc(&d_wp_, static_cast<size_t>(max_batch_) * sizeof(float));
        cudaMalloc(&d_wdl_, static_cast<size_t>(max_batch_) * 3 * sizeof(float));
    }

    ~TensorRTBackend() override {
        cudaFree(d_squares_);
        cudaFree(d_meta_);
        cudaFree(d_ep_);
        cudaFree(d_pol_);
        cudaFree(d_wp_);
        cudaFree(d_wdl_);
        cudaStreamDestroy(stream_);
    }

    std::string name() const override { return "TensorRT-Native"; }

    void evaluate(
        int batch_size,
        const int32_t* squares,
        const float* meta_bits,
        const float* ep_plane,
        BatchEvalOutput& out
    ) override {
        if (batch_size > max_batch_) {
            throw std::runtime_error("Batch size exceeds TensorRT max_batch_size");
        }
        const size_t B = static_cast<size_t>(batch_size);

        context_->setInputShape("squares", nvinfer1::Dims2{batch_size, 64});
        context_->setInputShape("meta_bits", nvinfer1::Dims2{batch_size, 5});
        context_->setInputShape("ep_plane", nvinfer1::Dims3{batch_size, 64, 1});

        context_->setTensorAddress("squares", d_squares_);
        context_->setTensorAddress("meta_bits", d_meta_);
        context_->setTensorAddress("ep_plane", d_ep_);
        context_->setTensorAddress("policy_logits", d_pol_);
        context_->setTensorAddress("win_prob", d_wp_);
        context_->setTensorAddress("wdl_probs", d_wdl_);

        cudaMemcpyAsync(d_squares_, squares, B * 64 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_meta_, meta_bits, B * 5 * sizeof(float), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_ep_, ep_plane, B * 64 * sizeof(float), cudaMemcpyHostToDevice, stream_);

        if (!context_->enqueueV3(stream_)) {
            throw std::runtime_error("TensorRT enqueueV3 failed");
        }

        out.policy_logits.resize(B * NUM_MOVES);
        out.win_prob.resize(B);
        out.wdl_probs.resize(B * 3);

        cudaMemcpyAsync(out.policy_logits.data(), d_pol_, B * NUM_MOVES * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(out.win_prob.data(), d_wp_, B * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(out.wdl_probs.data(), d_wdl_, B * 3 * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
    }

   private:
    struct TrtDeleter {
        template <typename T>
        void operator()(T* ptr) const { delete ptr; }
    };
    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime, TrtDeleter> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine, TrtDeleter> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext, TrtDeleter> context_;
    cudaStream_t stream_{};
    int max_batch_;
    void *d_squares_{}, *d_meta_{}, *d_ep_{}, *d_pol_{}, *d_wp_{}, *d_wdl_{};
};
#endif

}  // namespace salmon
