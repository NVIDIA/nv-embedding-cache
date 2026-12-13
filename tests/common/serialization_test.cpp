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

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <serialization.hpp>
#include <common.hpp>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

// Build a numpy v1.0 file image: magic, version, uint16 header length, header dict, raw data.
std::string make_npy(const std::string& header_dict, const std::string& data)
{
    std::string out("\x93NUMPY\x01\x00", 8);
    // v1.0 stores header_len as uint16; a larger dict would silently wrap.
    EXPECT_LE(header_dict.size(), std::numeric_limits<uint16_t>::max());
    const uint16_t header_len = static_cast<uint16_t>(header_dict.size());
    out.append(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    out += header_dict;
    out += data;
    return out;
}

std::string write_npy(const std::string& name, const std::string& header_dict, const std::string& data)
{
    const std::string path = testing::TempDir() + name;
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    const std::string contents = make_npy(header_dict, data);
    file.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    EXPECT_TRUE(file.good());
    return path;
}

std::string header_for_shape(const std::string& shape, const std::string& descr = "<f4")
{
    return "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
}

nve::NumpyTensorFileFormat open_npy(const std::string& path)
{
    return nve::NumpyTensorFileFormat(std::make_shared<nve::InputFileStreamWrapper>(path));
}

TEST(NumpyTensorFileFormat, Loads2DFile)
{
    const std::vector<float> data = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f};
    const std::string path = write_npy("npy_2d.npy", header_for_shape("(2, 3)"),
                                       std::string(reinterpret_cast<const char*>(data.data()),
                                                   data.size() * sizeof(float)));
    auto reader = open_npy(path);
    EXPECT_EQ(reader.get_num_rows(), 2u);
    EXPECT_EQ(reader.get_row_size_in_bytes(), 3 * sizeof(float));
    EXPECT_TRUE(reader.holds_rows_of(nve::DataType_t::Float32));
    EXPECT_FALSE(reader.holds_rows_of(nve::DataType_t::Float16));
    EXPECT_FALSE(reader.holds_rows_of(nve::DataType_t::QUint8RowwiseF32));
    EXPECT_FALSE(reader.holds_rows_of(nve::DataType_t::QInt4Group32F16));
    EXPECT_FALSE(reader.holds_rows_of(nve::DataType_t::QInt4Group32F32));

    std::vector<float> loaded(6, -1.f);
    reader.reset();
    reader.load_batch(2, loaded.data());
    EXPECT_EQ(loaded, data);
}

// Raw byte rows (e.g. rowwise-quantized tables) load as uint8/int8 arrays.
TEST(NumpyTensorFileFormat, LoadsByteRows)
{
    for (const char* descr : {"|u1", "|i1"}) {
        const std::string data = {'\x01', '\x02', '\x03', '\xfd', '\xfe', '\xff'};
        const std::string path = write_npy("npy_bytes.npy", header_for_shape("(2, 3)", descr), data);
        auto reader = open_npy(path);
        EXPECT_EQ(reader.get_num_rows(), 2u) << descr;
        EXPECT_EQ(reader.get_row_size_in_bytes(), 3u) << descr;
        EXPECT_EQ(reader.get_descr(), descr);
        EXPECT_TRUE(reader.holds_rows_of(nve::DataType_t::QInt8RowwiseF16)) << descr;
        EXPECT_TRUE(reader.holds_rows_of(nve::DataType_t::QUint8RowwiseF32)) << descr;
        EXPECT_FALSE(reader.holds_rows_of(nve::DataType_t::Float32)) << descr;

        std::string loaded(6, '\0');
        reader.reset();
        reader.load_batch(2, loaded.data());
        EXPECT_EQ(loaded, data) << descr;
    }
}

TEST(NumpyTensorFileFormat, LoadsFloat16File)
{
    // fp16 bit patterns for 0.5, 1, 2, -1, 65504 (max half), 0.
    const std::vector<uint16_t> data = {0x3800, 0x3c00, 0x4000, 0xbc00, 0x7bff, 0x0000};
    const std::string path = write_npy("npy_f16.npy", header_for_shape("(2, 3)", "<f2"),
                                       std::string(reinterpret_cast<const char*>(data.data()),
                                                   data.size() * sizeof(uint16_t)));
    auto reader = open_npy(path);
    EXPECT_EQ(reader.get_num_rows(), 2u);
    EXPECT_EQ(reader.get_row_size_in_bytes(), 3 * sizeof(uint16_t));
    EXPECT_TRUE(reader.holds_rows_of(nve::DataType_t::Float16));
    EXPECT_TRUE(reader.holds_rows_of(nve::DataType_t::BFloat));  // no numpy equivalent: row bytes only
    EXPECT_FALSE(reader.holds_rows_of(nve::DataType_t::Float32));

    std::vector<uint16_t> loaded(6, 0xffff);
    reader.reset();
    reader.load_batch(2, loaded.data());
    EXPECT_EQ(loaded, data);
}

TEST(NumpyTensorFileFormat, Loads1DFile)
{
    const std::vector<int64_t> keys = {10, 20, 30};
    const std::string path = write_npy("npy_1d.npy", header_for_shape("(3,)", "<i8"),
                                       std::string(reinterpret_cast<const char*>(keys.data()),
                                                   keys.size() * sizeof(int64_t)));
    auto reader = open_npy(path);
    EXPECT_EQ(reader.get_num_rows(), 3u);
    EXPECT_EQ(reader.get_shape(), std::vector<uint64_t>{3});
    EXPECT_EQ(reader.get_row_size_in_bytes(), sizeof(int64_t));
}

TEST(NumpyTensorFileFormat, RejectsTruncatedData)
{
    // Header declares 4x3 floats (48 bytes) but the file only holds one row.
    const std::string path =
        write_npy("npy_truncated.npy", header_for_shape("(4, 3)"), std::string(12, '\0'));
    EXPECT_THROW(open_npy(path), nve::Exception);
}

TEST(NumpyTensorFileFormat, RejectsGarbageShape)
{
    const std::string path =
        write_npy("npy_bad_shape.npy", header_for_shape("(abc,)"), std::string(64, '\0'));
    EXPECT_THROW(open_npy(path), nve::Exception);
}

TEST(NumpyTensorFileFormat, RejectsNegativeShape)
{
    const std::string path =
        write_npy("npy_neg_shape.npy", header_for_shape("(-1,)"), std::string(64, '\0'));
    EXPECT_THROW(open_npy(path), nve::Exception);
}

TEST(NumpyTensorFileFormat, RejectsEmptyShape)
{
    const std::string path =
        write_npy("npy_empty_shape.npy", header_for_shape("()"), std::string(64, '\0'));
    EXPECT_THROW(open_npy(path), nve::Exception);
}

TEST(NumpyTensorFileFormat, RejectsFortranOrder2D)
{
    // np.save of an F-contiguous (2, 3) array: bytes are column-major.
    const std::string path = write_npy(
        "npy_fortran_2d.npy",
        "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 3), }", std::string(24, '\0'));
    EXPECT_THROW(open_npy(path), nve::Exception);
}

TEST(NumpyTensorFileFormat, AcceptsFortranOrder1D)
{
    // For 1D data both orders are the same layout.
    const std::vector<float> values{1.f, 2.f, 3.f};
    const std::string path = write_npy(
        "npy_fortran_1d.npy",
        "{'descr': '<f4', 'fortran_order': True, 'shape': (3,), }",
        std::string(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float)));
    auto npy = open_npy(path);
    std::vector<float> out(3);
    npy.reset();
    npy.load_batch(3, out.data());
    EXPECT_EQ(out, values);
}

TEST(NumpyTensorFileFormat, RejectsRowSizeOverflow)
{
    // 2^32 * 2^32 elements per row wraps a uint64 element count.
    const std::string path = write_npy(
        "npy_row_overflow.npy",
        header_for_shape("(2, 4294967296, 4294967296)", "<f8"), std::string(64, '\0'));
    EXPECT_THROW(open_npy(path), nve::Exception);
}

TEST(NumpyTensorFileFormat, RejectsDataSizeOverflow)
{
    // Row size is valid (2^35 bytes) but rows * row size wraps a uint64.
    const std::string path = write_npy(
        "npy_data_overflow.npy",
        header_for_shape("(4294967296, 4294967296)", "<f8"), std::string(64, '\0'));
    EXPECT_THROW(open_npy(path), nve::Exception);
}

// In-memory stream; like the Python file wrapper, read() returns 0 at EOF instead of throwing.
class MemoryStream : public nve::StreamWrapperBase {
public:
    void write(const void* data, size_t size) override
    {
        if (pos_ + size > buf_.size()) buf_.resize(pos_ + size);
        std::memcpy(buf_.data() + pos_, data, size);
        pos_ += size;
    }
    uint64_t seek(uint64_t offset) override { return pos_ = offset; }
    uint64_t tell() override { return pos_; }
    void flush() override {}
    uint64_t read(void* data, size_t size) override
    {
        const size_t start = pos_;
        const size_t n = std::min(size, buf_.size() - std::min(pos_, buf_.size()));
        std::memcpy(data, buf_.data() + pos_, n);
        pos_ += n;
        return std::min(n, eof_ - std::min(start, eof_));
    }
    uint64_t size() override { return buf_.size(); }
    // Report EOF at `end` but still copy the bytes past it, so a caller that ignores the
    // returned count compares valid-looking data instead of failing by chance.
    void report_eof_at(size_t end) { eof_ = end; }

private:
    std::vector<char> buf_;
    size_t pos_{0};
    size_t eof_{std::numeric_limits<size_t>::max()};
};

TEST(TensorFileFormat, LoadMissingNameThrows)
{
    std::vector<float> saved(8, 1.f);
    nve::TensorWrapper tensor{saved.data(), 2, 4, sizeof(float)};
    MemoryStream stream;
    nve::TensorFileFormat format;
    format.write_table_file_header(stream);
    format.write_tensor_to_stream(stream, 3, tensor);

    std::vector<float> loaded(8, 0.f);
    tensor.data = loaded.data();
    format.load_tensor_from_stream(stream, 3, tensor);
    EXPECT_EQ(loaded, saved);
    EXPECT_THROW(format.load_tensor_from_stream(stream, 7, tensor), nve::Exception);
}

bool has_cuda_device()
{
    int n = 0;
    const bool ok = cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
    cudaGetLastError();
    return ok;
}

struct DeviceBuffer {
    explicit DeviceBuffer(size_t bytes) { EXPECT_EQ(cudaMalloc(&ptr, bytes), cudaSuccess); }
    ~DeviceBuffer() { cudaFree(ptr); }
    void* ptr{nullptr};
};

// Device tensors are staged through the host; every host/device write/load pairing must give
// the same bytes. `rows` is chosen so one case crosses the staging-buffer size.
void check_device_roundtrip(uint64_t rows)
{
    constexpr uint64_t cols = 4;
    constexpr size_t header_bytes = 12;       // magic, major, minor
    constexpr size_t table_entry_bytes = 32;  // TableKey (16) + offset + length
    const size_t bytes = rows * cols * sizeof(float);
    std::vector<float> saved(rows * cols);
    for (size_t i = 0; i < saved.size(); ++i) saved[i] = static_cast<float>(i % 9973) + 0.5f;

    DeviceBuffer src(bytes), dst(bytes);
    ASSERT_EQ(cudaMemcpy(src.ptr, saved.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);

    nve::TensorFileFormat format;
    for (bool write_from_device : {false, true}) {
        for (bool load_to_device : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "rows=" << rows << " write_from_device="
                                              << write_from_device << " load_to_device=" << load_to_device);
            MemoryStream stream;
            format.write_table_file_header(stream);
            nve::TensorWrapper out{write_from_device ? src.ptr : saved.data(), rows, cols, sizeof(float)};
            format.write_tensor_to_stream(stream, 5, out);
            ASSERT_EQ(stream.size(), header_bytes + table_entry_bytes + bytes);

            std::vector<float> loaded(rows * cols, -1.f);
            ASSERT_EQ(cudaMemset(dst.ptr, 0xff, bytes), cudaSuccess);
            nve::TensorWrapper in{load_to_device ? dst.ptr : loaded.data(), rows, cols, sizeof(float)};
            format.load_tensor_from_stream(stream, 5, in);
            if (load_to_device) {
                ASSERT_EQ(cudaMemcpy(loaded.data(), dst.ptr, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
            }
            EXPECT_TRUE(loaded == saved);
        }
    }
}

TEST(TensorFileFormat, DeviceTensorRoundTrip)
{
    if (!has_cuda_device()) GTEST_SKIP() << "no CUDA device";
    check_device_roundtrip(8);
}

TEST(TensorFileFormat, DeviceTensorRoundTripMultiChunk)
{
    if (!has_cuda_device()) GTEST_SKIP() << "no CUDA device";
    // Two full staging buffers plus a partial one.
    const uint64_t row_bytes = 4 * sizeof(float);
    check_device_roundtrip((2 * nve::TensorFileFormat::DEVICE_STAGING_BYTES) / row_bytes + 3);
}

// A device load that comes up short must throw, not copy stale staging bytes to the GPU.
TEST(TensorFileFormat, DeviceLoadRejectsTruncatedData)
{
    if (!has_cuda_device()) GTEST_SKIP() << "no CUDA device";
    std::vector<float> saved(8, 2.f);
    nve::TensorWrapper tensor{saved.data(), 2, 4, sizeof(float)};
    MemoryStream stream;
    nve::TensorFileFormat format;
    format.write_table_file_header(stream);
    format.write_tensor_to_stream(stream, 3, tensor);
    stream.report_eof_at(stream.size() - 4);

    DeviceBuffer dst(saved.size() * sizeof(float));
    tensor.data = dst.ptr;
    EXPECT_THROW(format.load_tensor_from_stream(stream, 3, tensor), nve::Exception);
}

// The header is magic, major and minor (4 bytes each): cut it inside and between every field.
TEST(TensorFileFormat, RejectsTruncatedHeader)
{
    nve::TensorFileFormat format;
    MemoryStream full;
    format.write_table_file_header(full);
    ASSERT_EQ(full.size(), 12u);
    ASSERT_TRUE(format.verify_table_header(full));

    for (size_t len : {0u, 2u, 4u, 6u, 8u, 10u, 11u}) {
        MemoryStream stream;
        format.write_table_file_header(stream);
        stream.report_eof_at(len);
        EXPECT_FALSE(format.verify_table_header(stream)) << "header cut at byte " << len;
    }
}

TEST(NumpyTensorFileFormat, GroupInt4UsesRawByteRows)
{
    // A row of 32 values: its code bytes followed by its scales.
    for (const nve::DataType_t dtype :
         {nve::DataType_t::QInt4Group32F16, nve::DataType_t::QInt4Group32F32,
          nve::DataType_t::QInt4Group16F16, nve::DataType_t::QInt4Group16F32}) {
        const auto row_bytes = static_cast<size_t>(nve::row_size_in_bytes(dtype, 32));
        const std::string shape = "(2, " + std::to_string(row_bytes) + ")";
        for (const char* descr : {"|u1", "|i1"}) {
            const std::string path = write_npy("npy_int4_bytes.npy", header_for_shape(shape, descr),
                                               std::string(2 * row_bytes, '\0'));
            auto reader = open_npy(path);
            EXPECT_TRUE(reader.holds_rows_of(dtype)) << shape << descr;
            EXPECT_EQ(reader.get_row_size_in_bytes(), row_bytes);
            EXPECT_EQ(nve::row_num_elements(dtype, static_cast<int64_t>(row_bytes)), 32);
        }
    }
}

}  // namespace
