/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "gtest/gtest.h"
#include "embedding_cache_combined.h"
#include "embedding_cache_combined.cuh"
#include "datagen.h"
#include <algorithm>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <type_traits>
#include "../common/check_error.h"
#include <default_allocator.hpp>
using namespace nve;

enum IndexFormat
{
    INDEX_FORMAT_UINT32_T,
};

struct TableConfig
{
    size_t numLines;
    size_t rowSizeInBytes;
    size_t rowStride;
    bool bLinearTable;
    uint32_t numTables;
};

struct SampleConfig
{
    size_t sampleSize;
    uint32_t numSamples;
    float alpha;
};

struct CacheConfig
{
    CACHE_IMPLEMENTATION_TYPE impl;
    uint32_t numSets;
    bool allocDataOnHost;
    float decayRate;
};

struct EnvConfig
{
    uint32_t numStreams;
};

// helper struct, can help debug by finiding a specifc test case by index. or some tests are agnostics to some of the config and can skip tests
// based on index. e.g a test testing the Key invalidate api doesn't depend on the sample, nor the table config and can skip all of those
struct TestIndex
{
    uint32_t tcIdx = 0;
    uint32_t scIdx = 0;
    uint32_t ecIdx = 0;
};

struct TestCase
{
    TestCase(const CacheConfig& _c, const TableConfig& _t, const SampleConfig& _s,  const EnvConfig& _e, const TestIndex& _i = {0}) : cache(_c), table(_t), sample(_s), env(_e), idx(_i) {}
    TestCase(std::tuple<CacheConfig,TableConfig,SampleConfig,EnvConfig,TestIndex> in) : cache(std::get<0>(in)), table(std::get<1>(in)), sample(std::get<2>(in)), env(std::get<3>(in)), idx(std::get<4>(in)) {}
    CacheConfig cache;
    TableConfig table;
    SampleConfig sample;
    EnvConfig env;
    TestIndex idx;
};

template<typename IndexT, typename TableDataType>
class ApiTest : public testing::TestWithParam<TestCase>
{
public:
    using IndexType = IndexT;
    using DataType = TableDataType;
    using checkResultFunc = std::function<void(uint32_t t)>;
    ApiTest() : m_allocator(DefaultAllocator::DEFAULT_HOST_ALLOC_THRESHOLD) {}
protected:
    void SetUp() override
    {
        TestCase t = GetParam();

        const size_t numIndices = t.sample.sampleSize * t.sample.numSamples;
        ASSERT_TRUE(t.table.rowSizeInBytes % sizeof(TableDataType) == 0);
        ASSERT_TRUE(t.table.rowSizeInBytes <= t.table.rowStride);
        const size_t tableSizeInBytes = t.table.numLines * t.table.rowSizeInBytes;
        const auto numTables = t.table.numTables;
        switch (t.cache.impl)
        {
        case CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_HOST_METADATA:
        {
            typename CacheSAHostModify<IndexT, IndexT>::CacheConfig config;
            config.cache_sz_in_bytes = t.cache.numSets * t.table.rowSizeInBytes * 8;
            config.embed_width_in_bytes = t.table.rowSizeInBytes;
            config.num_tables = t.table.numTables;
            config.allocate_data_on_host = t.cache.allocDataOnHost;
            config.decay_rate = t.cache.decayRate;
            m_pCache = std::make_shared<CacheSAHostModify<IndexT, IndexT>>(&m_allocator, &m_logger, config);
            break;
        }
        case CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_DEVICE_ONLY:
        {
            typename CacheSADeviceModify<IndexT, IndexT>::CacheConfig config;
            config.cache_sz_in_bytes = t.cache.numSets * t.table.rowSizeInBytes * 8;
            config.embed_width_in_bytes = t.table.rowSizeInBytes;
            config.num_tables = t.table.numTables;
            config.allocate_data_on_host = t.cache.allocDataOnHost;
            config.decay_rate = t.cache.decayRate;
            m_pCache = std::make_shared<CacheSADeviceModify<IndexT, IndexT>>(&m_allocator, &m_logger, config);
            break;
        }
        default:
            FAIL() << "Unkown Cache implemenation\n";
        }

        CHECK_EC(m_pCache->init());
        
        m_dMissingIndex.resize(numTables);
        m_dMissingKeys.resize(numTables);
        m_dKeys.resize(numTables);
        m_dMissingLen.resize(numTables);
        m_dValues.resize(numTables);
        m_hMissingIndex.resize(numTables);
        m_hMissingKeys.resize(numTables);
        m_hKeys.resize(numTables);
        m_hMissingLen.resize(numTables);
        m_hValues.resize(numTables);
        m_pTable.resize(numTables);
        
        for (uint32_t i = 0; i < numTables; i++)
        {
            CHECK_CUDA_ERROR(cudaMallocHost(&m_pTable.at(i), tableSizeInBytes));

            CHECK_CUDA_ERROR(cudaMalloc(&m_dMissingIndex.at(i), numIndices*sizeof(uint64_t)));
            CHECK_CUDA_ERROR(cudaMalloc(&m_dMissingKeys.at(i), numIndices*sizeof(IndexT)));
            CHECK_CUDA_ERROR(cudaMalloc(&m_dKeys.at(i), numIndices*sizeof(IndexT)));
            CHECK_CUDA_ERROR(cudaMalloc(&m_dMissingLen.at(i), sizeof(size_t)));
            CHECK_CUDA_ERROR(cudaMalloc(&m_dValues.at(i), numIndices*t.table.rowSizeInBytes));

            CHECK_CUDA_ERROR(cudaMallocHost(&m_hMissingIndex.at(i), numIndices*sizeof(uint64_t)));
            CHECK_CUDA_ERROR(cudaMallocHost(&m_hMissingKeys.at(i), numIndices*sizeof(IndexT)));
            CHECK_CUDA_ERROR(cudaMallocHost(&m_hKeys.at(i), numIndices*sizeof(IndexT)));
            CHECK_CUDA_ERROR(cudaMallocHost(&m_hMissingLen.at(i), sizeof(size_t)));
            CHECK_CUDA_ERROR(cudaMallocHost(&m_hValues.at(i), numIndices*t.table.rowSizeInBytes));
        }

        for (uint32_t i = 0; i < t.env.numStreams; i++)
        {
            cudaStream_t stream;
            CHECK_CUDA_ERROR(cudaStreamCreate(&stream));
            m_streams.push_back(stream);

            ModifyContextHandle hModify;
            LookupContextHandle hLookup;
            std::array<PerformanceMetric, NUM_PERFORMANCE_METRIC_TYPES> perfMetric;
            CHECK_EC(m_pCache->modify_context_create(hModify, static_cast<uint32_t>(numIndices)));
            // needs to be expended when more metrics will be introduced
            CHECK_EC(m_pCache->performance_metric_create(perfMetric[MERTIC_COUNT_MISSES], MERTIC_COUNT_MISSES));
            CHECK_EC(m_pCache->lookup_context_create(hLookup, perfMetric.data(), 1));
            m_hLookup.push_back(hLookup);
            m_hModify.push_back(hModify);
            m_perfMetric.push_back(perfMetric);
        }

        FillTable(t);
    }

    void FillTable(TestCase c)
    {
        TableConfig t = c.table;
        for (uint32_t i = 0; i < t.numTables; i++)
        {
            int8_t* m_pRaw = (int8_t*)m_pTable[i];
            for (uint32_t j = 0; j < t.numLines; j++)
            {
                size_t numRowElements = t.rowSizeInBytes / sizeof(TableDataType);
                for (size_t k = 0; k < numRowElements; k++)
                {
                    TableDataType* pElement = (TableDataType*)(m_pRaw + j * t.rowStride + k * sizeof(TableDataType));
                    *pElement = static_cast<TableDataType>(k == 0 ? i : j);
                }
            }
        }
    }

    void GenerateIndices(IndexT* h_indexSet, size_t numSamples, std::shared_ptr<FeatureGenerator<IndexT>>& sg)
    {
        for (size_t j = 0; j < numSamples; j++)
        {
            //m_mutex->lock();
            auto sample = sg->getCategoryIndices();
            //m_mutex->unlock();
            for (size_t i = 0; i < sample.size(); i++)
            {
                h_indexSet[j * sample.size() + i] =  sample[i];
            }
        }
    }

    void TearDown() override
    {
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        TestCase t = GetParam();

        for (uint32_t i = 0; i < t.env.numStreams; i++)
        {
            CHECK_EC(m_pCache->performance_metric_destroy(m_perfMetric.at(i).at(MERTIC_COUNT_MISSES)));
            CHECK_EC(m_pCache->lookup_context_destroy(m_hLookup.at(i)));
            CHECK_EC(m_pCache->modify_context_destroy(m_hModify.at(i)));
            CHECK_CUDA_ERROR(cudaStreamDestroy(m_streams.at(i)));
        }   

        for (uint32_t i = 0; i < t.table.numTables; i++)
        {
            CHECK_CUDA_ERROR(cudaFreeHost(m_pTable.at(i)));
            m_pTable.at(i) = nullptr;
            
            // Free device memory
            CHECK_CUDA_ERROR(cudaFree(m_dMissingIndex.at(i)));
            CHECK_CUDA_ERROR(cudaFree(m_dMissingKeys.at(i)));
            CHECK_CUDA_ERROR(cudaFree(m_dKeys.at(i)));
            CHECK_CUDA_ERROR(cudaFree(m_dMissingLen.at(i)));
            CHECK_CUDA_ERROR(cudaFree(m_dValues.at(i)));
            
            // Free host memory
            CHECK_CUDA_ERROR(cudaFreeHost(m_hMissingIndex.at(i)));
            CHECK_CUDA_ERROR(cudaFreeHost(m_hMissingKeys.at(i)));
            CHECK_CUDA_ERROR(cudaFreeHost(m_hKeys.at(i)));
            CHECK_CUDA_ERROR(cudaFreeHost(m_hMissingLen.at(i)));
            CHECK_CUDA_ERROR(cudaFreeHost(m_hValues.at(i)));
        }                   
    }

    void Lookup(const checkResultFunc& func, std::shared_ptr<FeatureGenerator<IndexT>>& sg, bool bInsertIndices, bool bUseUVM)
    {
        TestCase t = this->GetParam();
        for (uint32_t i = 0; i < t.table.numTables; i++)
        {
            this->GenerateIndices(this->m_hKeys[i], t.sample.numSamples, sg);
        }
        
        
        Lookup(func, m_hKeys, bInsertIndices, bUseUVM);
    }

    void Lookup(const checkResultFunc& func, std::vector<IndexT*>& hIdx, bool bInsertIndices, bool bUseUVM)
    {
        TestCase t = this->GetParam();
        const auto numIndices = t.sample.sampleSize * t.sample.numSamples;
        for (uint32_t i = 0; i < t.table.numTables; i++)
        {
            CHECK_CUDA_ERROR(cudaMemcpy(this->m_dKeys[i], hIdx[i], numIndices*sizeof(IndexT), cudaMemcpyDefault));
        }
        if (bInsertIndices)
        {
            DefaultECEvent syncEvent(m_streams);
            for (uint32_t i = 0; i < t.table.numTables; i++)
            {
                DefaultHistogram hist(hIdx[i], numIndices, (const int8_t*)m_pTable[i], t.table.rowStride, t.table.bLinearTable);
                
                CHECK_EC(m_pCache->insert(m_hModify[0], hist.get_keys(), hist.get_priority(), hist.get_data(), hist.get_num_bins(), i, &syncEvent, m_streams[0]));
                CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
            }
        }

        for (uint32_t i = 0; i < t.table.numTables;)
        {
            // distribute tables across streams
            for (uint32_t s = 0; s < t.env.numStreams && i < t.table.numTables; s++, i++)
            {
                if (bUseUVM)
                {
                    this->m_pCache->lookup(this->m_hLookup[s], this->m_dKeys[i], numIndices, (int8_t*)this->m_dValues[i], (const int8_t*)this->m_pTable[i], i, t.table.rowSizeInBytes, this->m_streams[s]);
                }
                else
                {
                    this->m_pCache->lookup(this->m_hLookup[s], this->m_dKeys[i], numIndices, (int8_t*)this->m_dValues[i], this->m_dMissingIndex[i], this->m_dMissingKeys[i], this->m_dMissingLen[i], i, t.table.rowSizeInBytes, this->m_streams[s]);
                    CHECK_CUDA_ERROR(cudaMemcpyAsync(this->m_hMissingLen[i], this->m_dMissingLen[i], sizeof(size_t), cudaMemcpyDefault, this->m_streams[s]));
                    
                    // disptach rest of copies this intentaionally doesn't optimize copy size to check all stream parrallisem doesn't cause issues
                    CHECK_CUDA_ERROR(cudaMemcpyAsync(this->m_hMissingIndex[i], this->m_dMissingIndex[i], numIndices*sizeof(size_t), cudaMemcpyDefault, this->m_streams[s]));
                    CHECK_CUDA_ERROR(cudaMemcpyAsync(this->m_hMissingKeys[i], this->m_dMissingKeys[i], numIndices*sizeof(IndexT), cudaMemcpyDefault, this->m_streams[s]));
                }
                CHECK_CUDA_ERROR(cudaMemcpyAsync(this->m_hValues[i], this->m_dValues[i], numIndices*t.table.rowSizeInBytes, cudaMemcpyDefault, this->m_streams[s]));
            }
        }

        // check results and synchronize 
        for (uint32_t s = 0; s < t.env.numStreams; s++)
        {
            CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[s]));
        }
        
        EXPECT_TRUE(t.table.numTables <= t.env.numStreams); // TRTREC-101: iterating over numTables below, might cause illegal access in performanceMetric array in func.
        for (uint32_t i = 0; i < t.table.numTables; i++)
        {
            func(i);
        }
    }

    void CheckKeysInCache(const std::set<IndexT> &keys, size_t missingTolerable)
    {
        std::vector<IndexT> outKeys(m_pCache->get_max_num_embedding_vectors_in_cache());
        size_t nKeys = 0;
        m_pCache->get_keys_stored_in_cache(m_hLookup[0], outKeys.data(), outKeys.size(), nKeys, 0);
        std::set<IndexT> cacheKeys(outKeys.begin(), outKeys.begin() + nKeys);
        size_t missingCount = 0;
        for (auto key : keys)
        {
            if (cacheKeys.find(key) == cacheKeys.end())
            {
                missingCount++;
            }
        }
        EXPECT_TRUE(missingCount <= missingTolerable);
    }

    void AssertCacheContainsExactly(const std::set<IndexT> &keys)
    {
        std::vector<IndexT> outKeys(m_pCache->get_max_num_embedding_vectors_in_cache());
        size_t nKeys = 0;
        m_pCache->get_keys_stored_in_cache(m_hLookup[0], outKeys.data(), outKeys.size(), nKeys, 0);
        std::set<IndexT> cacheKeys(outKeys.begin(), outKeys.begin() + nKeys);
        EXPECT_EQ(keys, cacheKeys);
        EXPECT_EQ(nKeys, keys.size());
    }

    void EmptyLookupInternal()
    {
        TestCase t = GetParam();
        auto sg = getSampleGenerator<IndexT>(t.sample.alpha, static_cast<uint32_t>(t.table.numLines), static_cast<uint32_t>(t.sample.sampleSize), 3458760);
        auto f = [&](uint32_t i)
        {
            auto numIndices = t.sample.sampleSize * t.sample.numSamples;
            EXPECT_EQ(*m_hMissingLen[i], numIndices);
            EXPECT_TRUE(std::equal(m_hKeys[i], m_hKeys[i] + numIndices, m_hMissingKeys[i], m_hMissingKeys[i] + numIndices));
        };
        Lookup(f, sg, false, false);
    }

    void SimpleLookupInternal()
    {
        TestCase t = GetParam();
        auto sg = getSampleGenerator<IndexT>(t.sample.alpha, static_cast<uint32_t>(t.table.numLines), static_cast<uint32_t>(t.sample.sampleSize), 3458760);
        auto f = [&](uint32_t i)
        {
            auto numIndices = t.sample.sampleSize * t.sample.numSamples;
            for (size_t j = 0; j < numIndices; j++)
            {
                size_t missingLen = *m_hMissingLen[i];
                if (std::find(m_hMissingIndex[i], m_hMissingIndex[i] + missingLen, j) != m_hMissingIndex[i] + missingLen)
                {
                    continue;
                }
                int8_t* pSrc = (int8_t*)m_hValues[i] + j * t.table.rowSizeInBytes;
                int8_t* pDst = (int8_t*)m_pTable[i] + m_hKeys[i][j] * t.table.rowStride;
                EXPECT_TRUE(std::equal(pSrc, pSrc + t.table.rowSizeInBytes, pDst));
            }
        };
        Lookup(f, sg, true, false);
    }

    void SimpleLookupUVMInternal()
    {
        TestCase t = GetParam();
        auto sg = getSampleGenerator<IndexT>(t.sample.alpha, static_cast<uint32_t>(t.table.numLines), static_cast<uint32_t>(t.sample.sampleSize), 3458760);
        auto f = [&](uint32_t i)
        {
            auto numIndices = t.sample.sampleSize * t.sample.numSamples;
            for (size_t j = 0; j < numIndices; j++)
            {
                int8_t* pSrc = (int8_t*)m_hValues[i] + j * t.table.rowSizeInBytes;
                int8_t* pDst = (int8_t*)m_pTable[i] + m_hKeys[i][j] * t.table.rowStride;
                EXPECT_TRUE(std::equal(pSrc, pSrc + t.table.rowSizeInBytes, pDst));
            }
        };
        Lookup(f, sg, true, true);
    }

    void CheckKeyRetrival()
    {
        constexpr size_t nIndices = 10;
        TestCase t = GetParam();
        if (t.idx.tcIdx != 0 || t.idx.scIdx != 0 || t.idx.ecIdx != 0)
        {
            return;
        }

        //insert indices
        DefaultECEvent syncEvent(m_streams);
        std::vector<IndexT> hIdx;
        for (size_t i = 0; i < nIndices; i++)
        {
            hIdx.push_back(static_cast<IndexT>(i));
        }
        DefaultHistogram hist(hIdx.data(), nIndices, (const int8_t*)m_pTable[0], t.table.rowStride, true);
        CHECK_EC(m_pCache->insert(m_hModify[0], hist.get_keys(), hist.get_priority(), hist.get_data(), hist.get_num_bins(), 0, &syncEvent, m_streams[0]));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
        AssertCacheContainsExactly(std::set<IndexT>(hIdx.begin(), hIdx.end()));

        CHECK_CUDA_ERROR(cudaMemcpy(this->m_dKeys[0], hIdx.data(), hIdx.size()*sizeof(IndexT), cudaMemcpyDefault));
        this->m_pCache->lookup(this->m_hLookup[0], this->m_dKeys[0], hIdx.size(), (int8_t*)this->m_dValues[0], this->m_dMissingIndex[0], this->m_dMissingKeys[0], this->m_dMissingLen[0], 0, t.table.rowSizeInBytes, this->m_streams[0]);
        CHECK_CUDA_ERROR(cudaMemcpyAsync(this->m_hMissingLen[0], this->m_dMissingLen[0], sizeof(size_t), cudaMemcpyDefault, this->m_streams[0]));
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        EXPECT_EQ(*this->m_hMissingLen[0], 0);
    }

    // Negative keys must not crash insert/lookup (non-UVM path). -1 collides
    // with the INVALID tag sentinel, so its hit/miss is undefined and we only
    // check that no CUDA error escapes.
    void NegativeKeyNoCrashInternal()
    {
        TestCase t = GetParam();
        if (t.idx.tcIdx != 0 || t.idx.scIdx != 0 || t.idx.ecIdx != 0)
        {
            return;
        }

        DefaultECEvent syncEvent(m_streams);
        std::vector<IndexT> hIdx = {
            static_cast<IndexT>(-1),
            static_cast<IndexT>(-100),
            static_cast<IndexT>(-12345)
        };

        // is_linear=false so DefaultHistogram offsets data pointers by array
        // position rather than key value (key * stride underflows for negatives).
        DefaultHistogram hist(hIdx.data(), hIdx.size(), (const int8_t*)m_pTable[0], t.table.rowStride, false);
        CHECK_EC(m_pCache->insert(m_hModify[0], hist.get_keys(), hist.get_priority(), hist.get_data(), hist.get_num_bins(), 0, &syncEvent, m_streams[0]));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));

        CHECK_CUDA_ERROR(cudaMemcpy(this->m_dKeys[0], hIdx.data(), hIdx.size()*sizeof(IndexT), cudaMemcpyDefault));
        this->m_pCache->lookup(this->m_hLookup[0], this->m_dKeys[0], hIdx.size(), (int8_t*)this->m_dValues[0], this->m_dMissingIndex[0], this->m_dMissingKeys[0], this->m_dMissingLen[0], 0, t.table.rowSizeInBytes, this->m_streams[0]);
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
        CHECK_CUDA_ERROR(cudaPeekAtLastError());
    }

    // Non-sentinel negative keys (anything != -1) must round-trip correctly
    // through insert + non-UVM lookup whenever TagT == IndexT — which is the
    // case for both ApiTest fixtures (CacheSAHostModify<IndexT, IndexT> and
    // CacheSADeviceModify<IndexT, IndexT>). Stronger assertion than
    // NegativeKeyNoCrashInternal: every key must be found.
    void NegativeKeyHitsInternal()
    {
        TestCase t = GetParam();
        if (t.idx.tcIdx != 0 || t.idx.scIdx != 0 || t.idx.ecIdx != 0)
        {
            return;
        }

        DefaultECEvent syncEvent(m_streams);
        std::vector<IndexT> hIdx = {
            static_cast<IndexT>(-2),
            static_cast<IndexT>(-100),
            static_cast<IndexT>(-12345)
        };

        // is_linear=false: see NegativeKeyNoCrashInternal — key * stride underflows for negative keys.
        DefaultHistogram hist(hIdx.data(), hIdx.size(), (const int8_t*)m_pTable[0], t.table.rowStride, false);
        CHECK_EC(m_pCache->insert(m_hModify[0], hist.get_keys(), hist.get_priority(), hist.get_data(), hist.get_num_bins(), 0, &syncEvent, m_streams[0]));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));

        CHECK_CUDA_ERROR(cudaMemcpy(this->m_dKeys[0], hIdx.data(), hIdx.size()*sizeof(IndexT), cudaMemcpyDefault));
        this->m_pCache->lookup(this->m_hLookup[0], this->m_dKeys[0], hIdx.size(), (int8_t*)this->m_dValues[0], this->m_dMissingIndex[0], this->m_dMissingKeys[0], this->m_dMissingLen[0], 0, t.table.rowSizeInBytes, this->m_streams[0]);
        CHECK_CUDA_ERROR(cudaMemcpyAsync(this->m_hMissingLen[0], this->m_dMissingLen[0], sizeof(size_t), cudaMemcpyDefault, this->m_streams[0]));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
        EXPECT_EQ(*this->m_hMissingLen[0], 0u);
    }

    void SimpleInvalidate()
    {
        // First put indices make sure those are in the cache
        constexpr size_t nIndices = 10;
        TestCase t = GetParam();
        if (t.idx.tcIdx != 0 || t.idx.scIdx != 0 || t.idx.ecIdx != 0)
        {
            return;
        }

        //insert indices
        DefaultECEvent syncEvent(m_streams);
        std::vector<IndexT> hIdx;
        for (size_t i = 0; i < nIndices; i++)
        {
            hIdx.push_back(static_cast<IndexT>(i));
        }
        std::set<IndexT> ref(hIdx.begin(), hIdx.end());
        DefaultHistogram hist(hIdx.data(), nIndices, (const int8_t*)m_pTable[0], t.table.rowStride, true);
        CHECK_EC(m_pCache->insert(m_hModify[0], hist.get_keys(), hist.get_priority(), hist.get_data(), hist.get_num_bins(), 0, &syncEvent, m_streams[0]));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
        {
            AssertCacheContainsExactly(ref);
        }

        std::vector<IndexT> invIdx;
        invIdx.push_back(3);
        invIdx.push_back(7);
        if (t.cache.impl == CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_DEVICE_ONLY) {
            CHECK_CUDA_ERROR(cudaMemcpy(this->m_dKeys[0], invIdx.data(), invIdx.size()*sizeof(IndexT), cudaMemcpyDefault));
            CHECK_EC(m_pCache->invalidate(m_hModify[0], this->m_dKeys[0], invIdx.size(), 0, &syncEvent, m_streams[0]));
        } else {
            CHECK_EC(m_pCache->invalidate(m_hModify[0], invIdx.data(), invIdx.size(), 0, &syncEvent, m_streams[0]));
        }
        for (auto i : invIdx)
        {
            ref.erase(i);
        }

        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
        {
            AssertCacheContainsExactly(ref);
            CHECK_CUDA_ERROR(cudaMemcpy(this->m_dKeys[0], invIdx.data(), invIdx.size()*sizeof(IndexT), cudaMemcpyDefault));
            this->m_pCache->lookup(this->m_hLookup[0], this->m_dKeys[0], invIdx.size(), (int8_t*)this->m_dValues[0], this->m_dMissingIndex[0], this->m_dMissingKeys[0], this->m_dMissingLen[0], 0, t.table.rowSizeInBytes, this->m_streams[0]);
            CHECK_CUDA_ERROR(cudaMemcpyAsync(this->m_hMissingLen[0], this->m_dMissingLen[0], sizeof(size_t), cudaMemcpyDefault, this->m_streams[0]));
            
            CHECK_CUDA_ERROR(cudaMemcpyAsync(this->m_hMissingKeys[0], this->m_dMissingKeys[0], invIdx.size()*sizeof(IndexT), cudaMemcpyDefault, this->m_streams[0]));
            CHECK_CUDA_ERROR(cudaDeviceSynchronize());
            EXPECT_EQ(*this->m_hMissingLen[0], invIdx.size());
            std::vector<IndexT> missKeys(this->m_hMissingKeys[0], this->m_hMissingKeys[0] + *this->m_hMissingLen[0]);
            EXPECT_EQ(missKeys, invIdx);
        }
    }

    void SimpleClear()
    {
        // first put indices make sure those are in the cache
        constexpr size_t nIndices = 10;
        TestCase t = GetParam();
        if (t.idx.tcIdx != 0 || t.idx.scIdx != 0 || t.idx.ecIdx != 0)
        {
            return;
        }

        //insert indices
        DefaultECEvent syncEvent(m_streams);
        std::vector<IndexT> hIdx;
        for (size_t i = 0; i < nIndices; i++)
        {
            hIdx.push_back(static_cast<IndexT>(i));
        }
        DefaultHistogram hist(hIdx.data(), nIndices, (const int8_t*)m_pTable[0], t.table.rowStride, true);
        CHECK_EC(m_pCache->insert(m_hModify[0], hist.get_keys(), hist.get_priority(), hist.get_data(), hist.get_num_bins(), 0, &syncEvent, m_streams[0]));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
        AssertCacheContainsExactly(std::set<IndexT>(hIdx.begin(), hIdx.end()));

        // clear cache
        CHECK_EC(m_pCache->clear_cache(m_streams[0]));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));

        AssertCacheContainsExactly(std::set<IndexT>());
    }

    void CheckMetric()
    {
        TestCase t = GetParam();
        auto sg = getSampleGenerator<IndexT>(t.sample.alpha, static_cast<uint32_t>(t.table.numLines), static_cast<uint32_t>(t.sample.sampleSize), 3458760);
        auto f = [&](uint32_t i)
        {
            auto numIndices = t.sample.sampleSize * t.sample.numSamples;
            EXPECT_EQ(*m_hMissingLen[i], numIndices);
            int64_t missCount = 0;
            m_pCache->performance_metric_get_value(m_perfMetric[i][MERTIC_COUNT_MISSES], &missCount, 0);
            CHECK_CUDA_ERROR(cudaDeviceSynchronize());
            EXPECT_EQ(missCount, numIndices);
        };
        Lookup(f, sg, false, false);
    }

    void Simpleupdate_accumulate()
    {
        // first put indices make sure those are in the cache
        constexpr size_t nIndices = 10;
        TestCase t = GetParam();
        if (t.idx.tcIdx != 0 || t.idx.scIdx != 0 || t.idx.ecIdx != 0)
        {
            return;
        }

        //insert indices
        DefaultECEvent syncEvent(m_streams);
        std::vector<IndexT> hIdx;
        for (size_t i = 0; i < nIndices; i++)
        {
            hIdx.push_back(static_cast<IndexT>(i));
        }
        
        DefaultHistogram hist(hIdx.data(), nIndices, (const int8_t*)m_pTable[0], t.table.rowStride, true);
        CHECK_EC(m_pCache->insert(m_hModify[0], hist.get_keys(), hist.get_priority(), hist.get_data(), hist.get_num_bins(), 0, &syncEvent, m_streams[0]));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
        
        // allocate and fill update data
        size_t rowSizeInElements = t.table.rowSizeInBytes/sizeof(DataType);
        float* gradUpdate = nullptr;
        CHECK_CUDA_ERROR(cudaMallocHost(&gradUpdate, t.table.rowSizeInBytes*nIndices));
        memset(gradUpdate, 0, t.table.rowSizeInBytes*nIndices);
        for (uint32_t i = 0; i < nIndices; i++)
        {
            gradUpdate[i*rowSizeInElements] = 1;
        }

        CHECK_CUDA_ERROR(cudaMemcpy(this->m_dValues[0], gradUpdate, hIdx.size()*t.table.rowSizeInBytes, cudaMemcpyDefault));
        if (t.cache.impl == CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_DEVICE_ONLY) {
            CHECK_CUDA_ERROR(cudaMemcpy(this->m_dKeys[0], hIdx.data(), hIdx.size()*sizeof(IndexT), cudaMemcpyDefault));
            CHECK_EC(m_pCache->update_accumulate(m_hModify[0], this->m_dKeys[0], (const int8_t*)this->m_dValues[0], t.table.rowSizeInBytes, hIdx.size(), 0, nve::DATATYPE_FP32, nve::DATATYPE_FP32, &syncEvent, m_streams[0]));
        } else {
            CHECK_EC(m_pCache->update_accumulate(m_hModify[0], hIdx.data(), (const int8_t*)this->m_dValues[0], t.table.rowSizeInBytes, hIdx.size(), 0, nve::DATATYPE_FP32, nve::DATATYPE_FP32, &syncEvent, m_streams[0]));
        }
        float* ref = nullptr;
        CHECK_CUDA_ERROR(cudaMallocHost(&ref, t.table.rowSizeInBytes*nIndices));

        for (uint32_t i = 0; i < nIndices; i++)
        {
            for (uint32_t j = 0; j < rowSizeInElements; j++)
            {
                ref[i * rowSizeInElements + j ] = gradUpdate[i*rowSizeInElements + j] + m_pTable[0][hIdx[i]*rowSizeInElements + j];
            }
        }

        float* test = nullptr;
        CHECK_CUDA_ERROR(cudaMallocHost(&test, t.table.rowSizeInBytes*nIndices));
        CHECK_CUDA_ERROR(cudaMemcpy(this->m_dKeys[0], hIdx.data(), hIdx.size()*sizeof(IndexT), cudaMemcpyDefault));
        this->m_pCache->lookup(this->m_hLookup[0], this->m_dKeys[0], hIdx.size(), (int8_t*)test, this->m_dMissingIndex[0], this->m_dMissingKeys[0], this->m_dMissingLen[0], 0, t.table.rowSizeInBytes, this->m_streams[0]);
        CHECK_CUDA_ERROR(cudaStreamSynchronize(m_streams[0]));
        for (uint32_t i = 0; i < nIndices*rowSizeInElements; i++) {
            EXPECT_EQ(ref[i], test[i]);
        }
    }

    void InsertInternal()
    {
        TestCase t = GetParam();
        // We'll define high priorities, low priorities, and original priorities.
        constexpr float HIGH_PRIORITY = 500000.0f; // 500 k
        constexpr float ORIGINAL_PRIORITY = 10000.0f; // 10k
        constexpr float LOW_PRIORITY = 0.00001f;
        // First populate the cache and make sure the keys are in the cache.
        size_t nSampleIndices = t.sample.numSamples * t.sample.sampleSize;
        size_t nMaxIndicesInCache = m_pCache->get_max_num_embedding_vectors_in_cache();
        size_t nChunksToInsert = ceil_div(nMaxIndicesInCache, nSampleIndices);
        DefaultECEvent syncEvent(m_streams);
        std::vector<IndexT> hOriginalIdx;
        std::vector<float> originalPriorities(nMaxIndicesInCache, ORIGINAL_PRIORITY);
        std::vector<const int8_t*> pOriginalData(nMaxIndicesInCache, nullptr);
        for (size_t i = 0; i < nMaxIndicesInCache; i++)
        {
            hOriginalIdx.push_back(static_cast<IndexT>(i));
            pOriginalData[i] = (const int8_t*)m_pTable[0] + i * t.table.rowSizeInBytes;
        }
        // Insert of large number of keys, should be done in batches due to maxModifySize
        for(size_t i = 0; i < (nChunksToInsert != 0 ? nChunksToInsert : 1); i++)
        {
            size_t startIndex = i * nSampleIndices;
            size_t endIndex = std::min(startIndex + nSampleIndices, nMaxIndicesInCache);
            size_t chunkSize = endIndex - startIndex;
            CHECK_EC(m_pCache->insert(m_hModify[0], hOriginalIdx.data() + startIndex, originalPriorities.data() + startIndex, pOriginalData.data() + startIndex, chunkSize, 0, &syncEvent, m_streams[0]));
        }
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
        std::set<IndexT> refOriginal(hOriginalIdx.begin(), hOriginalIdx.end());
        AssertCacheContainsExactly(refOriginal);

        // Now try to insert different set of keys with low priority, we'll expect no eviction and no replacing.
        size_t nOtherIndices = std::min({size_t(EmbedCacheSA<IndexT, IndexT>::NUM_WAYS), t.table.numLines - nMaxIndicesInCache, nSampleIndices}); //at least one set in the cache.
        std::vector<IndexT> hOtherIdx;
        std::vector<float> otherLowPriorities(nOtherIndices, LOW_PRIORITY);
        std::vector<const int8_t*> pOtherData(nOtherIndices, nullptr);
        for (size_t i = 0; i < nOtherIndices; i++)
        {
            size_t idx = i + nMaxIndicesInCache;
            hOtherIdx.push_back(static_cast<IndexT>(idx));
            pOtherData[i] = (const int8_t*)m_pTable[0] + idx * t.table.rowSizeInBytes;
        }
        CHECK_EC(m_pCache->insert(m_hModify[0], hOtherIdx.data(), otherLowPriorities.data(), pOtherData.data(), nOtherIndices, 0, &syncEvent, m_streams[0]));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
        AssertCacheContainsExactly(refOriginal);

        // Try to insert again with high priority, we'll expect the new keys to be fully inserted, which will result in some eviction and replacing.
        std::vector<float> otherHighPriorities(nOtherIndices, HIGH_PRIORITY);
        CHECK_EC(m_pCache->insert(m_hModify[0], hOtherIdx.data(), otherHighPriorities.data(), pOtherData.data(), nOtherIndices, 0, &syncEvent, m_streams[0]));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
        CheckKeysInCache(std::set<IndexT>(hOtherIdx.begin(), hOtherIdx.end()), 0);
        CheckKeysInCache(refOriginal, nOtherIndices);
    }

public:
    DefaultAllocator m_allocator; // Must precede m_pCache for destruction order
    std::shared_ptr<EmbedCacheBase<IndexT>> m_pCache;
    Logger m_logger;
    // per table
    std::vector<TableDataType*> m_pTable;
    std::vector<IndexT*> m_dKeys; 
    std::vector<IndexT*> m_hKeys; 
    std::vector<uint64_t*> m_dMissingIndex;
    std::vector<uint64_t*> m_hMissingIndex;
    std::vector<IndexT*> m_dMissingKeys;
    std::vector<IndexT*> m_hMissingKeys;
    std::vector<size_t*> m_dMissingLen;
    std::vector<size_t*> m_hMissingLen;
    std::vector<TableDataType*> m_dValues;
    std::vector<TableDataType*> m_hValues;

    // per stream
    std::vector<cudaStream_t> m_streams;

    std::vector<std::array<PerformanceMetric, NUM_PERFORMANCE_METRIC_TYPES>> m_perfMetric;
    std::vector<LookupContextHandle> m_hLookup;
    std::vector<ModifyContextHandle> m_hModify;
};

TEST(NegativeTests, InitZeroMemory)
{
    DefaultAllocator allocator(DefaultAllocator::DEFAULT_HOST_ALLOC_THRESHOLD);
    Logger logger;

    typename CacheSAHostModify<uint32_t, uint32_t>::CacheConfig config;

    config.cache_sz_in_bytes = 0;
    config.embed_width_in_bytes = 128;
    config.num_tables = 1;
    CacheSAHostModify<uint32_t, uint32_t> ec(&allocator, &logger, config);
    EXPECT_EQ(ec.init() , ECERROR_MEMORY_ALLOCATED_TO_CACHE_TOO_SMALL);
}

// A custom flow holds a shared lock that excludes invalidate and commit. A flow left open - e.g.
// because a kernel launch threw between start and end - blocks every later modify forever.
// Exposes the writer side so the test can assert the flow was closed without risking a hang.
template <typename IndexT>
class CustomFlowProbe : public CacheSAHostModify<IndexT, IndexT>
{
public:
    using CacheSAHostModify<IndexT, IndexT>::CacheSAHostModify;

    // Non-blocking: true iff no custom flow is currently open.
    bool writer_can_acquire()
    {
        typename EmbedCacheSA<IndexT, IndexT>::WriteLock lock(this->custom_flow_mutex_, std::try_to_lock);
        return lock.owns_lock();
    }
};

TEST(CustomFlow, ClosedWhenScopeExitsViaThrow)
{
    DefaultAllocator allocator(DefaultAllocator::DEFAULT_HOST_ALLOC_THRESHOLD);
    Logger logger;

    typename CacheSAHostModify<uint32_t, uint32_t>::CacheConfig config;
    config.cache_sz_in_bytes = 128 * 1024;
    config.embed_width_in_bytes = 128;
    config.num_tables = 1;

    CustomFlowProbe<uint32_t> cache(&allocator, &logger, config);
    ASSERT_TRUE(cache.writer_can_acquire()) << "no flow is open yet";

    try
    {
        typename EmbedCacheBase<uint32_t>::ScopedCustomFlow flow(cache);
        EXPECT_FALSE(cache.writer_can_acquire()) << "an open flow must exclude writers";
        throw std::runtime_error("simulated kernel launch failure");
    }
    catch (const std::runtime_error&)
    {
    }

    EXPECT_TRUE(cache.writer_can_acquire()) << "custom flow leaked on the throw path";
}

// An empty way holds sentinel_key as its tag. When the tag was key / num_sets, an empty way in
// set s looked like the key sentinel * num_sets + s. With sentinel 0 that is every key < num_sets.
// With sentinel -1 it is -num_sets + s, which only hashes back to set s when num_sets is a power
// of two, so the cache is sized to exactly 256 sets. Look up keys around the alias range on an
// empty cache (all must miss), then insert half of them and check exactly the other half miss.
template <typename IndexT, template <typename, typename> class CacheTmpl>
void RunSentinelAliasTest(IndexT sentinel)
{
    using CacheT = CacheTmpl<IndexT, IndexT>;
    constexpr size_t row_size = 64;
    constexpr size_t target_sets = 256;

    DefaultAllocator allocator(DefaultAllocator::DEFAULT_HOST_ALLOC_THRESHOLD);
    Logger logger;
    typename CacheT::CacheConfig config;
    config.embed_width_in_bytes = row_size;
    config.num_tables = 1;
    config.sentinel_key = sentinel;

    auto make_cache = [&](size_t cache_sz)
    {
        config.cache_sz_in_bytes = cache_sz;
        auto c = std::make_unique<CacheT>(&allocator, &logger, config);
        CHECK_EC(c->init());
        return c;
    };
    auto sets_of = [](const CacheT& c) { return c.get_max_num_embedding_vectors_in_cache() / CacheT::NUM_WAYS; };

    // num_sets = floor(cache_sz / bytes_per_set). One probe narrows bytes_per_set to a few
    // candidates; take the first that gives exactly target_sets.
    const size_t probe_sz = target_sets * row_size * CacheT::NUM_WAYS;
    const size_t probe_sets = sets_of(*make_cache(probe_sz));
    ASSERT_GT(probe_sets, 0u);
    std::unique_ptr<CacheT> cache_holder;
    for (size_t per_set = probe_sz / (probe_sets + 1) + 1; per_set <= probe_sz / probe_sets; per_set++)
    {
        cache_holder = make_cache(target_sets * per_set);
        if (sets_of(*cache_holder) == target_sets)
        {
            break;
        }
    }
    ASSERT_NE(cache_holder, nullptr);
    CacheT& cache = *cache_holder;
    const size_t num_sets = sets_of(cache);
    ASSERT_EQ(num_sets, target_sets);

    // 2 * num_sets keys starting at sentinel - num_sets, skipping the sentinel itself
    std::vector<IndexT> keys;
    for (size_t i = 0; i <= 2 * num_sets; i++)
    {
        const IndexT k = static_cast<IndexT>(sentinel - static_cast<IndexT>(num_sets) + static_cast<IndexT>(i));
        if (k != sentinel)
        {
            keys.push_back(k);
        }
    }
    const size_t n = keys.size();

    cudaStream_t stream;
    CHECK_CUDA_ERROR(cudaStreamCreate(&stream));
    LookupContextHandle h_lookup;
    ModifyContextHandle h_modify;
    CHECK_EC(cache.lookup_context_create(h_lookup, nullptr, 0));
    CHECK_EC(cache.modify_context_create(h_modify, static_cast<uint32_t>(n)));

    IndexT* d_keys = nullptr;
    IndexT* d_missing_keys = nullptr;
    uint64_t* d_missing_index = nullptr;
    size_t* d_missing_len = nullptr;
    int8_t* d_values = nullptr;
    int8_t* h_table = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&d_keys, n * sizeof(IndexT)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_missing_keys, n * sizeof(IndexT)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_missing_index, n * sizeof(uint64_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_missing_len, sizeof(size_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_values, n * row_size));
    CHECK_CUDA_ERROR(cudaMallocHost(&h_table, n * row_size));
    CHECK_CUDA_ERROR(cudaMemcpy(d_keys, keys.data(), n * sizeof(IndexT), cudaMemcpyDefault));

    auto missing_keys = [&]()
    {
        CHECK_EC(cache.lookup(h_lookup, d_keys, n, d_values, d_missing_index, d_missing_keys, d_missing_len, 0, row_size, stream));
        size_t missing_len = 0;
        CHECK_CUDA_ERROR(cudaMemcpyAsync(&missing_len, d_missing_len, sizeof(size_t), cudaMemcpyDefault, stream));
        CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
        std::vector<IndexT> out(missing_len);
        CHECK_CUDA_ERROR(cudaMemcpy(out.data(), d_missing_keys, missing_len * sizeof(IndexT), cudaMemcpyDefault));
        return std::set<IndexT>(out.begin(), out.end());
    };

    EXPECT_EQ(missing_keys(), std::set<IndexT>(keys.begin(), keys.end())) << "empty cache returned a hit";

    // insert every other key; is_linear=false so data pointers follow array position (keys may be negative)
    std::vector<IndexT> inserted;
    std::set<IndexT> not_inserted;
    for (size_t i = 0; i < n; i++)
    {
        if (i % 2 == 0)
        {
            inserted.push_back(keys[i]);
        }
        else
        {
            not_inserted.insert(keys[i]);
        }
    }
    std::vector<cudaStream_t> streams = {stream};
    DefaultECEvent sync_event(streams);
    DefaultHistogram hist(inserted.data(), inserted.size(), (const int8_t*)h_table, row_size, false);
    CHECK_EC(cache.insert(h_modify, hist.get_keys(), hist.get_priority(), hist.get_data(), hist.get_num_bins(), 0, &sync_event, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));

    EXPECT_EQ(missing_keys(), not_inserted);

    CHECK_EC(cache.lookup_context_destroy(h_lookup));
    CHECK_EC(cache.modify_context_destroy(h_modify));
    CHECK_CUDA_ERROR(cudaFree(d_keys));
    CHECK_CUDA_ERROR(cudaFree(d_missing_keys));
    CHECK_CUDA_ERROR(cudaFree(d_missing_index));
    CHECK_CUDA_ERROR(cudaFree(d_missing_len));
    CHECK_CUDA_ERROR(cudaFree(d_values));
    CHECK_CUDA_ERROR(cudaFreeHost(h_table));
    CHECK_CUDA_ERROR(cudaStreamDestroy(stream));
}

TEST(SentinelAlias, HostModifyZero)
{
    RunSentinelAliasTest<uint32_t, CacheSAHostModify>(0);
    RunSentinelAliasTest<int32_t, CacheSAHostModify>(0);
    RunSentinelAliasTest<int64_t, CacheSAHostModify>(0);
}

TEST(SentinelAlias, HostModifyMinusOne)
{
    RunSentinelAliasTest<int32_t, CacheSAHostModify>(-1);
    RunSentinelAliasTest<int64_t, CacheSAHostModify>(-1);
}

TEST(SentinelAlias, DeviceModifyZero)
{
    RunSentinelAliasTest<uint32_t, CacheSADeviceModify>(0);
    RunSentinelAliasTest<int32_t, CacheSADeviceModify>(0);
    RunSentinelAliasTest<int64_t, CacheSADeviceModify>(0);
}

TEST(SentinelAlias, DeviceModifyMinusOne)
{
    RunSentinelAliasTest<int32_t, CacheSADeviceModify>(-1);
    RunSentinelAliasTest<int64_t, CacheSADeviceModify>(-1);
}

// Erasing the sentinel key itself must not match the empty ways (which hold the sentinel as their
// tag). Each such way used to add a modify entry, so a batch of up to max_update_sz keys could write
// up to NUM_WAYS times as many entries as the context holds. Erase {sentinel, k} with k cached and
// check that exactly one entry was produced and k is gone.
template <typename IndexT, template <typename, typename> class CacheTmpl>
void RunSentinelInvalidateTest(IndexT sentinel)
{
    using CacheT = CacheTmpl<IndexT, IndexT>;
    constexpr bool device_modify = std::is_same_v<CacheT, CacheSADeviceModify<IndexT, IndexT>>;
    constexpr size_t row_size = 64;
    constexpr uint32_t max_update = 64;

    DefaultAllocator allocator(DefaultAllocator::DEFAULT_HOST_ALLOC_THRESHOLD);
    Logger logger;
    typename CacheT::CacheConfig config;
    config.embed_width_in_bytes = row_size;
    config.num_tables = 1;
    config.sentinel_key = sentinel;
    config.cache_sz_in_bytes = 64 * CacheT::NUM_WAYS * row_size;
    CacheT cache(&allocator, &logger, config);
    CHECK_EC(cache.init());

    cudaStream_t stream;
    CHECK_CUDA_ERROR(cudaStreamCreate(&stream));
    std::vector<cudaStream_t> streams = {stream};
    DefaultECEvent sync_event(streams);
    LookupContextHandle h_lookup;
    ModifyContextHandle h_modify;
    CHECK_EC(cache.lookup_context_create(h_lookup, nullptr, 0));
    CHECK_EC(cache.modify_context_create(h_modify, max_update));

    const IndexT key = static_cast<IndexT>(sentinel + 5);
    int8_t* h_table = nullptr;
    CHECK_CUDA_ERROR(cudaMallocHost(&h_table, row_size));
    DefaultHistogram hist(&key, 1, (const int8_t*)h_table, row_size, false);
    CHECK_EC(cache.insert(h_modify, hist.get_keys(), hist.get_priority(), hist.get_data(), hist.get_num_bins(), 0, &sync_event, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));

    const std::vector<IndexT> erase_keys = {sentinel, key};
    IndexT* d_keys = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&d_keys, erase_keys.size() * sizeof(IndexT)));
    CHECK_CUDA_ERROR(cudaMemcpy(d_keys, erase_keys.data(), erase_keys.size() * sizeof(IndexT), cudaMemcpyDefault));
    CHECK_EC(cache.invalidate(h_modify, device_modify ? d_keys : erase_keys.data(), erase_keys.size(), 0, &sync_event, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));

    auto* ctx = reinterpret_cast<typename CacheT::ModifyContext*>(h_modify.handle);
    uint32_t num_entries = 0;
    if constexpr (device_modify)
    {
        CHECK_CUDA_ERROR(cudaMemcpy(&num_entries, &ctx->d_list->num_entries, sizeof(uint32_t), cudaMemcpyDefault));
    }
    else
    {
        num_entries = ctx->list->num_entries;
    }
    EXPECT_EQ(num_entries, 1u) << "sentinel " << int64_t(sentinel);

    // the cached key must now miss
    IndexT* d_missing_keys = nullptr;
    uint64_t* d_missing_index = nullptr;
    size_t* d_missing_len = nullptr;
    int8_t* d_values = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&d_missing_keys, sizeof(IndexT)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_missing_index, sizeof(uint64_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_missing_len, sizeof(size_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_values, row_size));
    CHECK_EC(cache.lookup(h_lookup, d_keys + 1, 1, d_values, d_missing_index, d_missing_keys, d_missing_len, 0, row_size, stream));
    size_t missing_len = 0;
    CHECK_CUDA_ERROR(cudaMemcpyAsync(&missing_len, d_missing_len, sizeof(size_t), cudaMemcpyDefault, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    EXPECT_EQ(missing_len, 1u) << "erased key still cached, sentinel " << int64_t(sentinel);

    CHECK_EC(cache.lookup_context_destroy(h_lookup));
    CHECK_EC(cache.modify_context_destroy(h_modify));
    CHECK_CUDA_ERROR(cudaFree(d_keys));
    CHECK_CUDA_ERROR(cudaFree(d_missing_keys));
    CHECK_CUDA_ERROR(cudaFree(d_missing_index));
    CHECK_CUDA_ERROR(cudaFree(d_missing_len));
    CHECK_CUDA_ERROR(cudaFree(d_values));
    CHECK_CUDA_ERROR(cudaFreeHost(h_table));
    CHECK_CUDA_ERROR(cudaStreamDestroy(stream));
}

TEST(SentinelAlias, HostModifyInvalidateSentinelKey)
{
    RunSentinelInvalidateTest<uint32_t, CacheSAHostModify>(0);
    RunSentinelInvalidateTest<int64_t, CacheSAHostModify>(0);
    RunSentinelInvalidateTest<int64_t, CacheSAHostModify>(-1);
}

TEST(SentinelAlias, DeviceModifyInvalidateSentinelKey)
{
    RunSentinelInvalidateTest<uint32_t, CacheSADeviceModify>(0);
    RunSentinelInvalidateTest<int64_t, CacheSADeviceModify>(0);
    RunSentinelInvalidateTest<int64_t, CacheSADeviceModify>(-1);
}

using Test_UINT32_T_FLOAT = ApiTest<uint32_t, float>;
using Test_INT32_T_FLOAT = ApiTest<int32_t, float>;
using Test_INT64_T_FLOAT = ApiTest<int64_t, float>;
using Test_UINT64_T_FLOAT = ApiTest<uint64_t, float>;
using Test_UINT32_T_INT8 = ApiTest<uint32_t, int8_t>;

#define TEST_FORMAT(test_name, test_func) \
TEST_P(Test_UINT32_T_FLOAT, test_name)    \
{                                         \
    test_func();                          \
}                                         \
TEST_P(Test_INT32_T_FLOAT, test_name)     \
{                                         \
    test_func();                          \
}                                         \
TEST_P(Test_INT64_T_FLOAT, test_name)     \
{                                         \
    test_func();                          \
}                                         \
TEST_P(Test_UINT64_T_FLOAT, test_name)    \
{                                         \
    test_func();                          \
}

TEST_P(Test_UINT32_T_FLOAT, Initialization)
{
    // initialization should work here
    EXPECT_TRUE(true);
}

TEST_FORMAT(EmptyLookup, EmptyLookupInternal);
TEST_FORMAT(SimpleLookup, SimpleLookupInternal);
TEST_FORMAT(SimpleLookupUVM, SimpleLookupUVMInternal);
TEST_FORMAT(Insert, InsertInternal);

// Only registered for signed-key fixtures — negative literals are a no-op for unsigned types.
TEST_P(Test_INT32_T_FLOAT, NegativeKeyNoCrash) { NegativeKeyNoCrashInternal(); }
TEST_P(Test_INT64_T_FLOAT, NegativeKeyNoCrash) { NegativeKeyNoCrashInternal(); }
TEST_P(Test_INT32_T_FLOAT, NegativeKeyHits) { NegativeKeyHitsInternal(); }
TEST_P(Test_INT64_T_FLOAT, NegativeKeyHits) { NegativeKeyHitsInternal(); }

TEST_P(Test_UINT32_T_INT8, Initialization)
{
    // initialization should work here
    EXPECT_TRUE(true);
}

TEST_P(Test_UINT32_T_INT8, SimpleLookup)
{
    SimpleLookupInternal();
}

TEST_P(Test_UINT32_T_FLOAT, SimpleReplace)
{
    TestCase t = GetParam();
    auto sg = getSampleGenerator<uint32_t>(t.sample.alpha, static_cast<uint32_t>(t.table.numLines), static_cast<uint32_t>(t.sample.sampleSize), 3458760);
    auto f = [&](uint32_t i)
    {
        size_t missingLen = *m_hMissingLen[i];
        EXPECT_EQ(missingLen, 0);
    };
    Lookup(f, sg, true, false);
}

TEST_P(Test_UINT32_T_FLOAT, SimpleUpdate)
{
    TestCase t = GetParam();
    auto numIndices = t.sample.sampleSize * t.sample.numSamples;
    auto numElements = t.table.rowSizeInBytes / sizeof(DataType);
    DefaultECEvent syncEvent(m_streams);
    std::vector<DataType*> updateData(t.table.numTables);
    
    auto f = [&](uint32_t i)
    {
        auto numIndices = t.sample.sampleSize * t.sample.numSamples;
        size_t missingLen = *m_hMissingLen[i];
        for (size_t j = 0; j < numIndices; j++)
        {
            if (std::find(m_hMissingIndex[i], m_hMissingIndex[i] + missingLen, j) != m_hMissingIndex[i] + missingLen)
            {
                continue;
            }
            int8_t* pSrc = (int8_t*)m_hValues[i] + j * t.table.rowSizeInBytes;
            int8_t* pDst = (int8_t*)updateData[i] + m_hKeys[i][j] * t.table.rowSizeInBytes;
            EXPECT_TRUE(std::equal(pSrc, pSrc + t.table.rowSizeInBytes, pDst));
        }
    };

    for (uint32_t i = 0; i < t.table.numTables; i++)
    {
        IndexType* hIdx = m_hKeys[i];
        DataType* p = nullptr;
        CHECK_CUDA_ERROR(cudaMallocHost(&p, t.table.rowSizeInBytes * numIndices));
        updateData[i] = p;
        for (uint32_t j = 0; j < numIndices; j++)
        {
            hIdx[j] = j;
            for (uint32_t k = 0; k < numElements; k++)
            {
                *(p + numElements * j + k) = static_cast<DataType>(k * j + 5 * i);
            }
        }
        DefaultHistogram hist(m_hKeys[i], numIndices, (const int8_t*)m_pTable[i], t.table.rowStride, t.table.bLinearTable);
        CHECK_EC(m_pCache->insert(m_hModify[0], hist.get_keys(), hist.get_priority(), hist.get_data(), hist.get_num_bins(), i, &syncEvent, m_streams[0]));

        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));

        CHECK_CUDA_ERROR(cudaMemcpy(this->m_dValues[i], updateData[i], numIndices*t.table.rowSizeInBytes, cudaMemcpyDefault));
        if (t.cache.impl == CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_DEVICE_ONLY) {
            CHECK_CUDA_ERROR(cudaMemcpy(this->m_dKeys[i], m_hKeys[i], numIndices*sizeof(IndexType), cudaMemcpyDefault));
            CHECK_EC(m_pCache->update(m_hModify[0], m_dKeys[i], (const int8_t*)this->m_dValues[i], t.table.rowSizeInBytes, numIndices, i, &syncEvent, m_streams[0]));
        } else {
            CHECK_EC(m_pCache->update(m_hModify[0], m_hKeys[i], (const int8_t*)this->m_dValues[i], t.table.rowSizeInBytes, numIndices, i, &syncEvent, m_streams[0]));
        }
        CHECK_CUDA_ERROR(cudaStreamSynchronize(this->m_streams[0]));
    }

    Lookup(f, m_hKeys, false, false);

    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    for (auto p : updateData)
    {
        CHECK_CUDA_ERROR(cudaFreeHost(p));
    }
}

TEST_P(Test_UINT32_T_FLOAT, CheckKeyRetrival)
{
    CheckKeyRetrival();
}

TEST_P(Test_UINT32_T_FLOAT, SimpleInvalidate)
{
    SimpleInvalidate();
}

TEST_P(Test_UINT32_T_FLOAT, SimpleClear)
{
    SimpleClear();
}

TEST_P(Test_UINT32_T_FLOAT, Simpleupdate_accumulate)
{
    Simpleupdate_accumulate();
}

TEST_P(Test_UINT32_T_FLOAT, CheckMetric)
{
    CheckMetric();
}

TEST_P(Test_UINT32_T_FLOAT, PerformanceTest)
{
    TestCase t = GetParam();
    auto sg = getSampleGenerator<uint32_t>(t.sample.alpha, static_cast<uint32_t>(t.table.numLines), static_cast<uint32_t>(t.sample.sampleSize), 3458760);
    auto f = [&](uint32_t i)
    {
        size_t missingLen = *m_hMissingLen[i];
        int64_t val = 0;
        CHECK_EC(m_pCache->performance_metric_get_value(m_perfMetric[i][MERTIC_COUNT_MISSES], &val, 0));
        EXPECT_EQ(val, missingLen);
    };
    Lookup(f, sg, true, false);
}

static TestCase cases_int8[] =
{
    // CacheC                                                                       //TableC                //SampleC      //EnvC
    {{CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_HOST_METADATA, 32, false, 0.95f},  {1000, 7, 7, true, 1}, {32, 1, -1.0}, {1}, {0,0,0}},
    {{CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_HOST_METADATA, 32, true, 0.95f},  {1000, 7, 7, true, 1}, {32, 1, -1.0}, {1}, {0,0,0}},
    {{CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_DEVICE_ONLY, 32, false, 0.95f},  {1000, 7, 7, true, 1}, {32, 1, -1.0}, {1}, {0,0,0}},
    {{CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_DEVICE_ONLY, 32, true, 0.95f},  {1000, 7, 7, true, 1}, {32, 1, -1.0}, {1}, {0,0,0}},
    {{CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_DEVICE_ONLY, 31, true, 0.95f},  {1000, 1, 1, true, 1}, {32, 1, -1.0}, {1}, {0,0,0}},

};

static std::vector<CacheConfig> cc = 
{
    {CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_HOST_METADATA, 32, false, 0.55f},
    {CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_HOST_METADATA, 32, true, 0.75f},
    {CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_DEVICE_ONLY, 32, false, 0.85f},
    {CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_DEVICE_ONLY, 32, true, 0.95f},
    {CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_DEVICE_ONLY, 33, false, 0.95f},
    {CACHE_IMPLEMENTATION_TYPE::SET_ASSOCIATIVE_HOST_METADATA, 33, false, 0.95f},
};

static std::vector<TableConfig> tc_float =
{
    {1000, 512, 512, true, 1},
    {1000, 4, 4, true, 1},
};

static std::vector<SampleConfig> sc =
{
    {32, 1, -1.0}
};

static std::vector<EnvConfig> ec =
{
    {1}
};

#define INSTANTIATE_TEST_SUITE_P_FORMAT(name, values) \
INSTANTIATE_TEST_SUITE_P(name,                        \
                        Test_UINT32_T_FLOAT,          \
                        values);                      \
INSTANTIATE_TEST_SUITE_P(name,                        \
                        Test_INT32_T_FLOAT,           \
                        values);                      \
INSTANTIATE_TEST_SUITE_P(name,                        \
                        Test_INT64_T_FLOAT,           \
                        values);                      \
INSTANTIATE_TEST_SUITE_P(name,                        \
                        Test_UINT64_T_FLOAT,          \
                        values);                      
static std::vector<TestCase> genCase(const std::vector<CacheConfig>& _cc, const std::vector<TableConfig>& _tc, const std::vector<SampleConfig>& _sc, const std::vector<EnvConfig>& _ec) {
    std::vector<TestCase> ret;
    for (uint32_t c = 0; c < _cc.size(); c++)
    {
        for (uint32_t t = 0; t < _tc.size(); t++)
        {
            for (uint32_t s = 0; s < _sc.size(); s++)
            {
                for (uint32_t e = 0; e < _ec.size(); e++)
                {
                    TestIndex idx = {t, s, e};
                    ret.push_back(TestCase(_cc[c], _tc[t], _sc[s], _ec[e], idx));
                }
            }
        }
    }
    return ret;
}

INSTANTIATE_TEST_SUITE_P_FORMAT(OneTableFloat, testing::ValuesIn(genCase(cc, tc_float, sc, ec)));

INSTANTIATE_TEST_SUITE_P(OneTableInt8,
                        Test_UINT32_T_INT8,
                         testing::ValuesIn(
                            cases_int8
                         ));

TEST(ErrorMacros, BasicThrow) {
    int64_t caught_exceptions = 0;
    try {
        EC_THROW(ECERROR_INVALID_ARGUMENT);
    } catch (nve::ECException& e) {
        caught_exceptions++;
        NVE_DEBUG_PRINT_("Test Caught: " << e.what() << std::endl);
    }

    try {
        CACHE_CUDA_ERR_CHK_AND_THROW(cudaErrorInvalidValue);
    } catch (nve::ECException& e) {
        caught_exceptions++;
        NVE_DEBUG_PRINT_("Test Caught: " << e.what() << std::endl);
    }

    try {
        CHECK_ERR_AND_THROW(ECERROR_INVALID_ARGUMENT);
    } catch (nve::ECException& e) {
        caught_exceptions++;
        NVE_DEBUG_PRINT_("Test Caught: " << e.what() << std::endl);
    }
    EXPECT_EQ(caught_exceptions, 3);
}

// An event that fails to record: device-modify insert/invalidate must report the error instead of
// writing data and tags without having waited for in-flight lookups.
class FailingRecordEvent : public IECEvent
{
public:
    ECError event_record() override { return ECERROR_CUDA_ERROR; }
    ECError event_wait_stream(cudaStream_t /*stream*/) override { return ECERROR_SUCCESS; }
};

TEST(DeviceModify, SyncEventFailureIsReported)
{
    using IndexT = int64_t;
    using CacheT = CacheSADeviceModify<IndexT, IndexT>;
    constexpr size_t row_size = 64;

    DefaultAllocator allocator(DefaultAllocator::DEFAULT_HOST_ALLOC_THRESHOLD);
    Logger logger;
    typename CacheT::CacheConfig config;
    config.embed_width_in_bytes = row_size;
    config.num_tables = 1;
    config.cache_sz_in_bytes = 64 * CacheT::NUM_WAYS * row_size;
    CacheT cache(&allocator, &logger, config);
    CHECK_EC(cache.init());

    cudaStream_t stream;
    CHECK_CUDA_ERROR(cudaStreamCreate(&stream));
    ModifyContextHandle h_modify;
    CHECK_EC(cache.modify_context_create(h_modify, 1));

    const IndexT key = 5;
    int8_t* h_table = nullptr;
    IndexT* d_key = nullptr;
    CHECK_CUDA_ERROR(cudaMallocHost(&h_table, row_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_key, sizeof(IndexT)));
    CHECK_CUDA_ERROR(cudaMemcpy(d_key, &key, sizeof(IndexT), cudaMemcpyDefault));

    FailingRecordEvent failing_event;
    DefaultHistogram hist(&key, 1, (const int8_t*)h_table, row_size, false);
    EXPECT_NE(cache.insert(h_modify, hist.get_keys(), hist.get_priority(), hist.get_data(), hist.get_num_bins(), 0, &failing_event, stream), ECERROR_SUCCESS);
    EXPECT_NE(cache.invalidate(h_modify, d_key, 1, 0, &failing_event, stream), ECERROR_SUCCESS);
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));

    CHECK_EC(cache.modify_context_destroy(h_modify));
    CHECK_CUDA_ERROR(cudaFree(d_key));
    CHECK_CUDA_ERROR(cudaFreeHost(h_table));
    CHECK_CUDA_ERROR(cudaStreamDestroy(stream));
}
