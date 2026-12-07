//
// Created by michal on 3.04.2026.
//

#ifndef HNSW_HNSW_H
#define HNSW_HNSW_H

#include <vector>
#include <cstdint>
#include <memory>
#include <mdspan>
#include <immintrin.h>
#include <complex>
#include <mutex>
#include <hnsw/aligned_utils.h>
#include <hnsw/spinlock.h>
#include <cstring>

#include "utils.h"

class HNSW {
    static constexpr uint8_t HNSW_MAX_LEVEL = 6;
    static constexpr uint8_t MAX_EF = 200;

    // birthday paradox
    static constexpr uint32_t NUM_LOCKS = 4096;

    static constexpr uint16_t EMB_DIM = 768;
    static constexpr uint32_t HNSW_SIZE = 500000;
    static constexpr uint8_t M = 16;
    const float ml = 1.0 / std::log(M);

    uint32_t entryPointID;
    uint8_t actualMaxLevel;

    std::vector<PaddedSpinlock> nodeLocks;
    std::mutex globalMutex;

    PaddedSpinlock& getNodeLock(uint32_t id) noexcept {
        return nodeLocks[id & (NUM_LOCKS - 1)];
    }

    std::unique_ptr<uint64_t[]> externalIdsPtr;
    std::unique_ptr<uint8_t[]> upper_neighbors_countsPtr;
    std::unique_ptr<uint32_t[]> upper_neighborsPtr;
    std::unique_ptr<uint8_t[]> layer0_countsPtr;
    AlignedUniquePtr<uint32_t> layer0_neighborsPtr;

    std::atomic<uint32_t> embeddingsSize{0};
    AlignedUniquePtr<float> embeddingsPtr;

    std::mdspan<uint32_t, std::extents<size_t, HNSW_SIZE, M * 2>> layer0_neighborsView;

    std::mdspan<uint32_t, std::extents<size_t, HNSW_SIZE, HNSW_MAX_LEVEL, M>> upper_layer_neighborsView;
    std::mdspan<uint8_t, std::extents<size_t, HNSW_SIZE, HNSW_MAX_LEVEL>> upper_neighbors_countsView;
    std::mdspan<float, std::extents<size_t, HNSW_SIZE, EMB_DIM>> embeddingsView;

    struct ThreadVisitedSet {
        std::vector<uint16_t> array;
        uint16_t version = 1;

        explicit ThreadVisitedSet(const size_t size) : array(size, 0) {}
    };

    inline static thread_local ThreadVisitedSet visited{HNSW_SIZE};

    struct BufferElement {
        uint32_t id;
        float dist;
        constexpr bool operator<(const BufferElement& other) const noexcept {
            return dist < other.dist;
        }
    };

    struct SearchBufferElement : BufferElement {
        bool expanded;
    };

    [[nodiscard]] uint16_t select_neighbors_heuristic(uint32_t baseNodeID, std::span<uint32_t> candidates, std::span<uint32_t> foundedNeighbors, uint16_t m, bool keepPrunedConnections) const;

    [[nodiscard]] uint8_t getRandomLevel() const;

public:

    explicit HNSW();

    /**
     * @param embedding1 should be normalized
     * @param embedding2 should be normalized
     * @return cosine distance between embedding1 and embedding2.
     */
    static float calculateDistanceAVX512(const float* vec1, const float* vec2);
    static float calculateDistanceAVX512(const float* vec1, const float* vec2, const float* next_vec2);
    static float calculateDistance(const std::vector<float>& vec1, const std::vector<float>& vec2);
    [[nodiscard]] std::vector<uint64_t> search(const float* query_emb, uint16_t ef, uint16_t k);
    void addPoint(uint64_t externalID, const float* embedding, uint16_t ef=10);
    static void normalizeVectorAVX512(float* vec);
    static void normalizeVector(std::vector<float>& vec);

private:
    template<bool IsLayer0, bool isBuild, bool useLocks>
    uint16_t searchLayer(const float* query_emb, const uint32_t entry_point, const uint16_t ef, const uint8_t level, uint32_t* founded_neighbors) {

        auto& versionedSetArray = visited.array;
        auto& actualSetVersion = visited.version;

        // buffer on stack, is sorted. Last element is the farthest.
        std::array<SearchBufferElement, MAX_EF> buffer{};
        uint16_t buffer_size = 0;

        const float dist = calculateDistanceAVX512(query_emb, &embeddingsView[entry_point, 0]);

        buffer[buffer_size++] = {entry_point, dist, false};
        versionedSetArray[entry_point] = actualSetVersion;

        // for KBeans
        uint16_t consecutive_failures = 0;
        const uint16_t patience_max = ef;
        const uint16_t t_threshold = ef * 0.5f;

        while (true) {
            int32_t curr_idx = -1;
            for (uint16_t i = 0; i < buffer_size; ++i) {
                if (!buffer[i].expanded) {
                    curr_idx = i;
                    break;
                }
            }
            if (curr_idx == -1) break;

            buffer[curr_idx].expanded = true;
            const uint32_t currNodeID = buffer[curr_idx].id;

            // prefetch next nodes, TODO: maybe it's not worth it
            for (uint16_t next = curr_idx + 1; next < buffer_size; ++next) {
                if (!buffer[next].expanded) {
                    const uint32_t nextID = buffer[next].id;
                    if constexpr (IsLayer0) {
                        _mm_prefetch((&layer0_countsPtr[nextID]), _MM_HINT_T0);
                    } else {
                        _mm_prefetch((&upper_neighbors_countsView[nextID, level - 1]), _MM_HINT_T0);
                    }
                    break;
                }
            }

            uint8_t numNeighbors = 0;
            std::array<uint32_t, M * 2> local_neighbors{};
            const uint32_t* current_neighbors = nullptr;

            if constexpr (useLocks) {
                SpinlockGuard guard(getNodeLock(currNodeID));

                numNeighbors = IsLayer0
                    ? layer0_countsPtr[currNodeID]
                    : upper_neighbors_countsView[currNodeID, level - 1];
                const uint32_t* src = IsLayer0
                    ? &layer0_neighborsView[currNodeID, 0]
                    : &upper_layer_neighborsView[currNodeID, level - 1, 0];

                std::memcpy(local_neighbors.data(), src, numNeighbors * sizeof(uint32_t));
                current_neighbors = local_neighbors.data();
            } else {
                numNeighbors = IsLayer0
                    ? layer0_countsPtr[currNodeID]
                    : upper_neighbors_countsView[currNodeID, level - 1];
                current_neighbors = IsLayer0
                    ? &layer0_neighborsView[currNodeID, 0]
                    : &upper_layer_neighborsView[currNodeID, level - 1, 0];
            }

            for (uint8_t i = 0; i < numNeighbors; ++i) {
                if (i + 1 < numNeighbors) {
                    const uint32_t nextID = current_neighbors[i + 1];
                    _mm_prefetch((&embeddingsView[nextID, 0]), _MM_HINT_T0);
                    _mm_prefetch((&embeddingsView[nextID, 16]), _MM_HINT_T0);
                    _mm_prefetch((&versionedSetArray[nextID]), _MM_HINT_T0);
                }

                const uint32_t neighborID = current_neighbors[i];

                if (versionedSetArray[neighborID] == actualSetVersion) continue;
                versionedSetArray[neighborID] = actualSetVersion;

                const float d = calculateDistanceAVX512(query_emb, &embeddingsView[neighborID, 0]);

                const uint16_t insert_position = insertIntoBuffer<SearchBufferElement>(
                    SearchBufferElement{neighborID, d, false},
                    buffer,
                    buffer_size,
                    ef
                );
                // KBeas (2508)
                if constexpr (IsLayer0 && isBuild) {
                    if (insert_position > t_threshold) {
                        if (++consecutive_failures >= patience_max) {
                            goto out;
                        }
                    } else {
                        consecutive_failures = 0;
                    }
                }
            }
        }

        out:

        if (actualSetVersion == std::numeric_limits<uint16_t>::max()) {
            std::ranges::fill(versionedSetArray, 0);
            actualSetVersion = 1;
        } else {
            actualSetVersion++;
        }

        for (uint16_t i = 0; i < buffer_size; ++i) {
            founded_neighbors[i] = buffer[i].id;
        }

        return buffer_size;
    }
};

#endif
