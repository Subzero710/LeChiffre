#include <cuda_runtime.h>
#include <new>
#include "cuda_rank.h"

struct Ranker {
    RankTables tables;
    uint8_t *hands = nullptr;
    uint16_t *scores = nullptr;
    uint32_t capacity;

    ~Ranker() {
        cudaFree(hands);
        cudaFree(scores);
        cudaFree(const_cast<uint64_t *>(tables.card_keys));
        cudaFree(const_cast<uint64_t *>(tables.card_masks));
        cudaFree(const_cast<uint32_t *>(tables.offsets));
        cudaFree(const_cast<uint16_t *>(tables.ranks));
        cudaFree(const_cast<uint16_t *>(tables.flushes));
    }
};

template <typename T>
cudaError_t upload(const T *host, size_t count, const T **device) {
    T *buffer = nullptr;
    cudaError_t status = cudaMalloc(&buffer, count * sizeof(T));
    if (status != cudaSuccess) {
        return status;
    }
    *device = buffer;
    return cudaMemcpy(buffer, host, count * sizeof(T), cudaMemcpyHostToDevice);
}

extern "C" int rsp_cuda_new(const RankTables *host, uint32_t capacity, void **out) {
    Ranker *ranker = new (std::nothrow) Ranker{};
    if (ranker == nullptr) {
        return cudaErrorMemoryAllocation;
    }
    ranker->capacity = capacity;
    auto &tables = ranker->tables;
    tables.default_key = host->default_key;
    tables.row_shift = host->row_shift;
    tables.offsets_len = host->offsets_len;
    tables.ranks_len = host->ranks_len;
    tables.flushes_len = host->flushes_len;
    cudaError_t status = upload(host->card_keys, 64, &tables.card_keys);
    if (status == cudaSuccess) status = upload(host->card_masks, 64, &tables.card_masks);
    if (status == cudaSuccess) status = upload(host->offsets, host->offsets_len, &tables.offsets);
    if (status == cudaSuccess) status = upload(host->ranks, host->ranks_len, &tables.ranks);
    if (status == cudaSuccess) status = upload(host->flushes, host->flushes_len, &tables.flushes);
    if (status == cudaSuccess) status = cudaMalloc(&ranker->hands, size_t(capacity) * 7);
    if (status == cudaSuccess) status = cudaMalloc(&ranker->scores, size_t(capacity) * sizeof(uint16_t));
    if (status != cudaSuccess) {
        delete ranker;
        return status;
    }
    *out = ranker;
    return cudaSuccess;
}

__global__ void rank_batch(const uint8_t *hands, uint16_t *scores, uint32_t count, RankTables tables) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        scores[index] = rank_seven(hands + size_t(index) * 7, tables);
    }
}

extern "C" int rsp_cuda_rank(void *handle, const uint8_t *hands, uint32_t count, uint16_t *scores) {
    auto *ranker = static_cast<Ranker *>(handle);
    if (count == 0 || count > ranker->capacity) return cudaErrorInvalidValue;
    cudaError_t status = cudaMemcpy(ranker->hands, hands, size_t(count) * 7, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return status;
    constexpr uint32_t threads = 128;
    rank_batch<<<(count - 1) / threads + 1, threads>>>(ranker->hands, ranker->scores, count, ranker->tables);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    return cudaMemcpy(scores, ranker->scores, size_t(count) * sizeof(uint16_t), cudaMemcpyDeviceToHost);
}

extern "C" void rsp_cuda_free(void *handle) {
    delete static_cast<Ranker *>(handle);
}

extern "C" const char *rsp_cuda_error(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}
