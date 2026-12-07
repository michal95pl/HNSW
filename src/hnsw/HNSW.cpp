//
// Created by michal on 3.04.2026.
//

#include <algorithm>
#include "hnsw/HNSW.h"
#include <random>
#include <queue>
#include <unordered_set>
#include <immintrin.h>
#include <span>
#include <array>
#include <iostream>
#include <thread>

#include "hnsw/utils.h"

HNSW::HNSW() :
    nodeLocks(NUM_LOCKS),
    externalIdsPtr(std::make_unique<uint64_t[]>(HNSW_SIZE)),
    upper_neighbors_countsPtr(std::make_unique<uint8_t[]>(HNSW_SIZE * HNSW_MAX_LEVEL)),
    upper_neighborsPtr(std::make_unique<uint32_t[]>(HNSW_MAX_LEVEL * HNSW_SIZE * M)),
    layer0_countsPtr(std::make_unique<uint8_t[]>(HNSW_SIZE)),
    layer0_neighborsPtr(make_hugepage_array<uint32_t>(HNSW_SIZE * M * 2)),
    embeddingsPtr(make_hugepage_array<float>(HNSW_SIZE * EMB_DIM)),
    layer0_neighborsView(layer0_neighborsPtr.get()),
    upper_layer_neighborsView(upper_neighborsPtr.get()),
    upper_neighbors_countsView(upper_neighbors_countsPtr.get()),
    embeddingsView(embeddingsPtr.get()){}

uint8_t HNSW::getRandomLevel() const {
    thread_local std::mt19937 gen(
        42 + std::hash<std::thread::id>{}(std::this_thread::get_id())
    );
    thread_local std::uniform_real_distribution dis(0.0, 1.0);

    double r = dis(gen);
    if (r == 0) r = 1e-10;

    auto level = static_cast<uint8_t>(-std::log(r) * ml);
    if (level > HNSW_MAX_LEVEL) level = HNSW_MAX_LEVEL;
    return level;
}

void HNSW::addPoint(const uint64_t externalID, const float* embedding, const uint16_t ef) {
    const uint32_t newNodeID = embeddingsSize.fetch_add(1, std::memory_order_relaxed);
    const uint8_t level = getRandomLevel();

    std::memcpy(&embeddingsView[newNodeID, 0], embedding, EMB_DIM * sizeof(float));
    externalIdsPtr[newNodeID] = externalID;

    if (newNodeID == 0) {
        // lock to avoid race condition in graph entry point
        std::lock_guard lock(globalMutex);
        entryPointID = 0;
        actualMaxLevel = level;
        return;
    }

    uint32_t currNodeID;
    uint8_t maxLevelCopy;
    {
        std::lock_guard lock(globalMutex);
        currNodeID = entryPointID;
        maxLevelCopy = actualMaxLevel;
    }

    uint32_t search_results[MAX_EF];

    for (int l = maxLevelCopy; l > level; --l) {
        if (searchLayer<false, false, true>(&embeddingsView[newNodeID, 0], currNodeID, 1, l, search_results)) {
            currNodeID = search_results[0];
        }
    }

    for (int l = std::min<int>(level, maxLevelCopy); l >= 0; --l) {
        const bool isLayer0 = (l == 0);
        const uint16_t maxM = isLayer0 ? (M * 2) : M;

        uint16_t num_candidates = 0;
        if (isLayer0) {
            num_candidates = searchLayer<true, false, true>(&embeddingsView[newNodeID, 0], currNodeID, ef, 0, search_results);
        } else {
            num_candidates = searchLayer<false, false, true>(&embeddingsView[newNodeID, 0], currNodeID, ef, l, search_results);
        }
        if (num_candidates == 0) continue;


        std::array<uint32_t, M * 2> selected_neighbors{};
        const uint16_t selected_count = select_neighbors_heuristic(
            newNodeID,
            std::span(search_results, num_candidates),
            std::span(selected_neighbors.data(), maxM),
            maxM,
            true
        );

        {
            SpinlockGuard guard(getNodeLock(newNodeID));

            uint32_t* newNodeNeighbors = isLayer0
                ? &layer0_neighborsView[newNodeID, 0]
                : &upper_layer_neighborsView[newNodeID, l - 1, 0];

            std::memcpy(newNodeNeighbors, selected_neighbors.data(), selected_count * sizeof(uint32_t));

            if (isLayer0) {
                layer0_countsPtr[newNodeID] = selected_count;
            } else {
                upper_neighbors_countsView[newNodeID, l - 1] = selected_count;
            }
        }

        for (uint16_t i = 0; i < selected_count; ++i) {
            const uint32_t neighborID = selected_neighbors[i];
            SpinlockGuard guard(getNodeLock(neighborID));

            uint8_t& neighborCount = isLayer0
                ? layer0_countsPtr[neighborID]
                : upper_neighbors_countsView[neighborID, l - 1];

            uint32_t* neighborConnections = isLayer0
                ? &layer0_neighborsView[neighborID, 0]
                : &upper_layer_neighborsView[neighborID, l - 1, 0];

            if (neighborCount < maxM) {
                neighborConnections[neighborCount++] = newNodeID;
            } else {
                std::array<uint32_t, M * 2 + 1> neighbor_candidates{};
                std::memcpy(neighbor_candidates.data(), neighborConnections, neighborCount * sizeof(uint32_t));
                neighbor_candidates[neighborCount] = newNodeID;

                const uint16_t new_neighbor_count = select_neighbors_heuristic(
                    neighborID,
                    std::span(neighbor_candidates.data(), neighborCount + 1),
                    std::span(neighborConnections, maxM),
                    maxM,
                    true
                );
                neighborCount = new_neighbor_count;
            }
        }

        if (l > 0 && num_candidates > 0) {
            currNodeID = search_results[0];
        }
    }

    if (level > maxLevelCopy) {
        std::lock_guard lock(globalMutex);
        if (level > actualMaxLevel) {
            entryPointID = newNodeID;
            actualMaxLevel = level;
        }
    }
}

__attribute__((target("avx512f,fma")))
float HNSW::calculateDistanceAVX512(const float* vec1, const float* vec2) {
    __m512 sum1 = _mm512_setzero_ps();
    __m512 sum2 = _mm512_setzero_ps();
    __m512 sum3 = _mm512_setzero_ps();
    __m512 sum4 = _mm512_setzero_ps();

    for (size_t i = 0; i < EMB_DIM; i += 64) {
        sum1 = _mm512_fmadd_ps(_mm512_load_ps(&vec1[i]),      _mm512_load_ps(&vec2[i]),      sum1);
        sum2 = _mm512_fmadd_ps(_mm512_load_ps(&vec1[i + 16]), _mm512_load_ps(&vec2[i + 16]), sum2);
        sum3 = _mm512_fmadd_ps(_mm512_load_ps(&vec1[i + 32]), _mm512_load_ps(&vec2[i + 32]), sum3);
        sum4 = _mm512_fmadd_ps(_mm512_load_ps(&vec1[i + 48]), _mm512_load_ps(&vec2[i + 48]), sum4);
    }

    const __m512 total_sum = _mm512_add_ps(_mm512_add_ps(sum1, sum2), _mm512_add_ps(sum3, sum4));

    const float dot = _mm512_reduce_add_ps(total_sum);
    const float dist = 1.0f - dot;
    return dist < 0 ? 0 : dist;
}

std::vector<uint64_t> HNSW::search(const float* query_emb, const uint16_t ef, const uint16_t k) {
    uint32_t actualEntryPoint = entryPointID;

    uint32_t founded_neighbors[MAX_EF];
    for (int i = actualMaxLevel; i >= 1; --i) {
        if (searchLayer<false, false, false>(query_emb, actualEntryPoint, 1, i, founded_neighbors)) {
            actualEntryPoint = founded_neighbors[0];
        }
    }

    const uint16_t numNeighbours = searchLayer<true, false, false>(query_emb, actualEntryPoint, ef, 0, founded_neighbors);
    std::vector<uint64_t> result;
    const uint16_t actualK = std::min(k, numNeighbours);
    result.reserve(actualK);
    for (uint16_t i = 0; i < actualK; i++) {
        result.push_back(externalIdsPtr[founded_neighbors[i]]);
    }
    return result;
}

uint16_t HNSW::select_neighbors_heuristic(const uint32_t baseNodeID, const std::span<uint32_t> candidates, const std::span<uint32_t> foundedNeighbors, const uint16_t m, const bool keepPrunedConnections) const {
    std::array<BufferElement, MAX_EF> candidates_buffer{};
    uint16_t candidates_buffer_size = 0;

    std::array<BufferElement, M*2> discarded_buffer{};
    uint16_t discarded_buffer_size = 0;

    // sorted by distance
    for (const uint32_t candidateID : candidates) {
        const float dist = calculateDistanceAVX512(&embeddingsView[baseNodeID, 0], &embeddingsView[candidateID, 0]);
        insertIntoBuffer<BufferElement>(
            BufferElement{.id = candidateID, .dist = dist},
            candidates_buffer,
            candidates_buffer_size,
            MAX_EF
        );
    }

    uint16_t result_size = 0;
    for (uint16_t i = 0; i < candidates_buffer_size && result_size < m; ++i) {
        const BufferElement& candidate = candidates_buffer[i];

        bool is_closer_than_any = true;

        for (uint16_t j = 0; j < result_size; ++j) {
            const uint32_t accepted_neighbor = foundedNeighbors[j];
            const float dist = calculateDistanceAVX512(&embeddingsView[candidate.id, 0], &embeddingsView[accepted_neighbor, 0]);
            if (dist < candidate.dist) {
                is_closer_than_any = false;
                break;
            }
        }

        if (is_closer_than_any) {
            foundedNeighbors[result_size++] = candidate.id;
        } else if (keepPrunedConnections && discarded_buffer_size < m) {
            discarded_buffer[discarded_buffer_size++] = candidate;
        }
    }

    if (keepPrunedConnections && result_size < m) {
        for (uint16_t i = 0; i < discarded_buffer_size && result_size < m; ++i) {
            foundedNeighbors[result_size++] = discarded_buffer[i].id;
        }
    }
    return result_size;
}