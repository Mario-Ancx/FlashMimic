#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

enum OrtLoggingLevel
{
    ORT_LOGGING_LEVEL_WARNING = 2
};

enum ExecutionMode
{
    ORT_SEQUENTIAL = 0
};

enum GraphOptimizationLevel
{
    ORT_ENABLE_EXTENDED = 2,
    ORT_ENABLE_ALL = 99
};

enum OrtAllocatorType
{
    OrtDeviceAllocator = 0,
    OrtArenaAllocator = 1
};

enum OrtMemType
{
    OrtMemTypeCPU = 0,
    OrtMemTypeDefault = 0
};

namespace Ort
{

struct Env
{
    Env(OrtLoggingLevel, const char*) {}
};

struct SessionOptions
{
    void SetIntraOpNumThreads(int) {}
    void SetInterOpNumThreads(int) {}
    void SetExecutionMode(ExecutionMode) {}
    void SetGraphOptimizationLevel(GraphOptimizationLevel) {}
    void AddConfigEntry(const char*, const char*) {}
};

struct AllocatorWithDefaultOptions {};

struct AllocatedStringPtr
{
    std::string val;
    const char* get() const { return val.c_str(); }
};

struct MemoryInfo
{
    static MemoryInfo CreateCpu(OrtAllocatorType, OrtMemType) { return {}; }
};

struct RunOptions
{
    explicit RunOptions(std::nullptr_t) {}
};

struct TensorTypeAndShapeInfo
{
    std::vector<int64_t> shape;
    std::vector<int64_t> GetShape() const { return shape; }
};

struct TypeInfo
{
    TensorTypeAndShapeInfo info;
    const TensorTypeAndShapeInfo& GetTensorTypeAndShapeInfo() const { return info; }
};

struct Value
{
    float* ptr = nullptr;
    size_t count = 0;

    template <typename T>
    static Value CreateTensor(const MemoryInfo&, T* data_ptr, size_t n, const int64_t*, size_t)
    {
        Value v;
        v.ptr = data_ptr;
        v.count = n;
        return v;
    }

    template <typename T>
    const T* GetTensorData() const
    {
        return ptr;
    }
};

struct Session
{
    static inline std::array<float, 29> next_action{};

    Session(Env&, const char*, SessionOptions&) {}

    size_t GetInputCount() const { return 1; }
    size_t GetOutputCount() const { return 1; }

    AllocatedStringPtr GetInputNameAllocated(size_t, AllocatorWithDefaultOptions&) const
    {
        return {"obs"};
    }

    AllocatedStringPtr GetOutputNameAllocated(size_t, AllocatorWithDefaultOptions&) const
    {
        return {"actions"};
    }

    TypeInfo GetInputTypeInfo(size_t) const { return {{{1, 1749}}}; }
    TypeInfo GetOutputTypeInfo(size_t) const { return {{{1, 29}}}; }

    void Run(
        const RunOptions&,
        const char* const*,
        const Value*,
        size_t,
        const char* const*,
        Value* out_tensors,
        size_t out_count)
    {
        if (out_count > 0 && out_tensors && out_tensors[0].ptr && out_tensors[0].count >= 29) {
            std::memcpy(out_tensors[0].ptr, next_action.data(), 29 * sizeof(float));
        }
    }
};

}  // namespace Ort
