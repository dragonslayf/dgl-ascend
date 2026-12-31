#include <dgl/array.h>

#include "../array_op.h"

#ifdef DGL_USE_ASCEND
#include <acl/acl.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "../../runtime/workspace.h"
#include "aclrtlaunch_csr_slice_rows.h"
#include "csr_row_bounds.h"
#include "csr_slice_rows_tiling.h"
#endif

namespace dgl {
namespace aten {
namespace impl {

#ifdef DGL_USE_ASCEND
namespace {

#define ASCEND_CALL(func)                                       \
  {                                                             \
    aclError e = (func);                                        \
    CHECK(e == ACL_SUCCESS) << "Ascend Error, code: " << e;       \
  }

// Apply the DLPack byte offset to get the address of the first element.
void* TensorData(const IdArray& tensor) {
  return tensor->byte_offset == 0
             ? tensor->data
             : static_cast<char*>(tensor->data) + tensor->byte_offset;
}

// Same-device aclrtMemcpyAsync requires both effective addresses to be aligned.
bool IsD2DAligned(const void* ptr) {
  constexpr size_t kAlignment = 64;
  return reinterpret_cast<std::uintptr_t>(ptr) % kAlignment == 0;
}

// Use one AIV if the core count is unavailable.
uint32_t VectorCores(DGLContext ctx) {
  int64_t count = 0;
  if (aclrtGetDeviceInfo(ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &count) !=
          ACL_SUCCESS || count <= 0)
    return 1;
  return static_cast<uint32_t>(count);
}

// For items > 0, request one AIV per group of up to kCsrScanSize elements,
// capped by the available AIVs. Scan and AddOffsets must use the same grid.
uint32_t BlockDim(uint64_t items, uint32_t cores) {
  return static_cast<uint32_t>(
      std::min<uint64_t>(cores, (items - 1) / kCsrScanSize + 1));
}

// Match CoreSlice<int32_t> in units of 32 bytes. The last scan block owns
// the partial group, if any, including the final CSR pointer.
std::vector<int32_t> ExpandOffsets(
    const std::vector<int64_t>& offsets, uint32_t blocks, int64_t n) {
  const int64_t groups = (n + 1) / kCsrPointerGroup;
  const int64_t share = groups / blocks;
  const int64_t extra = groups % blocks;
  std::vector<int32_t> delta(n / kCsrPointerGroup + 1);
  auto first = delta.begin();
  for (uint32_t i = 0; i < blocks; ++i) {
    auto last = i + 1 == blocks ? delta.end() : first + share + (i < extra);
    std::fill(first, last, static_cast<int32_t>(offsets[i * kCsrOffsetStride]));
    first = last;
  }
  return delta;
}

}  // namespace
#endif

template <DGLDeviceType XPU, typename IdType>
CSRMatrix CSRSliceRows(CSRMatrix csr, int64_t start, int64_t end) {
#ifdef DGL_USE_ASCEND
  const auto ctx = csr.indptr->ctx;
  ASCEND_CALL(aclrtSetDevice(ctx.device_id));
  auto stream = runtime::getCurrentAscendStream();
  const int64_t n = end - start;
  auto* indptr = CheckedIndptr<IdType>(csr) + start * sizeof(IdType);

  // A full CSR starts at zero and spans all indices. Only partial slices
  // need to read the two device offsets to determine the output views.
  const bool full = start == 0 && end == csr.num_rows;
  IdType base = 0;
  int64_t nnz = csr.indices->shape[0];
  if (!full) {
    IdType limit;
    ASCEND_CALL(aclrtSynchronizeStream(stream));
    ASCEND_CALL(aclrtMemcpy(
        &base, sizeof(base), indptr, sizeof(base), ACL_MEMCPY_DEVICE_TO_HOST));
    ASCEND_CALL(aclrtMemcpy(
        &limit, sizeof(limit), indptr + n * sizeof(IdType), sizeof(limit),
        ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(base >= 0 && base <= limit && limit <= nnz)
        << "Invalid CSR slice boundaries";
    nnz = static_cast<int64_t>(limit) - base;
  }
  const int64_t byte_offset = base * sizeof(IdType);
  IdArray out_ptr = IdArray::Empty({n + 1}, csr.indptr->dtype, ctx);
  IdArray out_idx =
      csr.indices.CreateView({nnz}, csr.indices->dtype, byte_offset);
  const bool has_data = CSRHasData(csr);
  IdArray out_data = has_data
      ? csr.data.CreateView({nnz}, csr.data->dtype, byte_offset)
      : IdArray::Empty({nnz}, csr.indptr->dtype, ctx);

  // Keep indptr independent even when the shift is zero. Offset views may
  // lack the alignment required by the asynchronous device copy.
  void* dst = TensorData(out_ptr);
  const bool copy_ptr = full && IsD2DAligned(indptr) && IsD2DAligned(dst);
  const bool need_range = !has_data && nnz > 0;
  const uint32_t cores = copy_ptr && !need_range ? 0 : VectorCores(ctx);
  if (copy_ptr) {
    const size_t bytes = out_ptr.GetSize();
    ASCEND_CALL(aclrtMemcpyAsync(
        dst, bytes, indptr, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
  } else {
    ASCEND_CALL(aclrtlaunch_csr_slice_rows(
        BlockDim(n + 1, cores), stream, indptr, nullptr, nullptr, nullptr,
        dst, nullptr, nullptr, nullptr, n, n + 1, base, sizeof(IdType),
        static_cast<uint32_t>(CsrSlicePhase::Shift), 0));
  }
  if (need_range) {
    ASCEND_CALL(aclrtlaunch_csr_slice_rows(
        BlockDim(nnz, cores), stream, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, out_data->data, nullptr, n, nnz, base, sizeof(IdType),
        static_cast<uint32_t>(CsrSlicePhase::Range), 0));
  }
  ASCEND_CALL(aclrtSynchronizeStream(stream));
  return CSRMatrix(n, csr.num_cols, out_ptr, out_idx, out_data, csr.sorted);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}

template <DGLDeviceType XPU, typename IdType>
CSRMatrix CSRSliceRows(CSRMatrix csr, NDArray rows) {
#ifdef DGL_USE_ASCEND
  auto* indptr = CheckedIndptr<IdType>(csr);
  CHECK_SAME_CONTEXT(csr.indptr, rows);
  CHECK_SAME_DTYPE(csr.indptr, rows);
  CHECK_EQ(rows->ndim, 1);
  const auto ctx = csr.indptr->ctx;
  const int64_t n = rows->shape[0];
  CHECK_GE(n, 0);
  CHECK_LT(n, std::numeric_limits<int64_t>::max());  // n + 1 pointers
  CHECK(n == 0 || rows.IsContiguous());
  CHECK_NO_OVERFLOW(csr.indptr->dtype, n);
  ASCEND_CALL(aclrtSetDevice(ctx.device_id));
  const uint32_t cores = VectorCores(ctx);
  const uint32_t row_blocks = BlockDim(n + 1, cores);
  auto stream = runtime::getCurrentAscendStream();
  IdArray out_ptr = IdArray::Empty({n + 1}, csr.indptr->dtype, ctx);
  const bool has_data = CSRHasData(csr);
  void* data = has_data ? TensorData(csr.data) : nullptr;

  // Only multi-block vector scans with explicit int32 data can fuse.
  // Actual eligibility also depends on every block succeeding and on nnz.
  const bool try_fusion =
      sizeof(IdType) == sizeof(int32_t) && has_data && row_blocks > 1 &&
      csr.num_rows > 0 && csr.num_rows <= kCsrScanCacheRows &&
      n + 1 <= static_cast<int64_t>(row_blocks) * kCsrScanSize;

  // Layout in 64-byte lines: totals (later deltas), starts, local prefix.
  // The last pointer is n. Its delta is at n / kCsrPointerGroup.
  constexpr int64_t kIntsPerLine = 64 / sizeof(int32_t);
  const int64_t delta_lines = n / kCsrPointerGroup / kIntsPerLine + 1;
  const int64_t header_lines = try_fusion
      ? std::max<int64_t>(row_blocks, delta_lines)
      : row_blocks;
  const int64_t row_lines = try_fusion ? n / kIntsPerLine + 1 : 0;
  runtime::Workspace<int64_t> scratch(
      runtime::DeviceAPI::Get(ctx), ctx,
      (header_lines + 2 * row_lines) * kCsrOffsetStride);
  auto* offsets = scratch.get();
  void* starts =
      try_fusion ? offsets + header_lines * kCsrOffsetStride : nullptr;
  void* raw = try_fusion
      ? offsets + (header_lines + row_lines) * kCsrOffsetStride
      : out_ptr->data;

  // Scan uses out_idx for the optional source starts before edge allocation.
  // Keep the original row IDs available for the fallback copy.
  auto launch = [&](CsrSlicePhase phase, uint32_t blocks, int64_t num_rows,
                    int64_t items, void* out_idx, void* out_data) {
    ASCEND_CALL(aclrtlaunch_csr_slice_rows(
        blocks, stream, indptr, TensorData(csr.indices), data,
        TensorData(rows), phase == CsrSlicePhase::Scan ? raw : out_ptr->data,
        out_idx, out_data, offsets, num_rows, items, 0, sizeof(IdType),
        static_cast<uint32_t>(phase), has_data));
  };
  launch(CsrSlicePhase::Scan, row_blocks, csr.num_rows, n + 1, starts, nullptr);
  ASCEND_CALL(aclrtSynchronizeStream(stream));

  // Read one subtotal per AIV. Repeated rows can make the output larger than
  // the entire input, so allocate edge arrays after summing the subtotals.
  std::vector<int64_t> block_offsets(row_blocks * kCsrOffsetStride);
  const size_t bytes = block_offsets.size() * sizeof(int64_t);
  ASCEND_CALL(aclrtMemcpy(
      block_offsets.data(), bytes, offsets, bytes,
      ACL_MEMCPY_DEVICE_TO_HOST));
  int64_t nnz = 0;
  for (uint32_t i = 0; i < row_blocks; ++i) {
    int64_t& slot = block_offsets[i * kCsrOffsetStride];
    const int64_t count = slot;
    CHECK_GE(count, 0) << "Invalid row ID or prefix overflow in CSRSliceRows";
    CHECK_LE(count, std::numeric_limits<IdType>::max() - nnz)
        << "CSRSliceRows output nnz exceeds the CSR index type";
    // A single missing slice invalidates the entire table.
    if (!block_offsets[i * kCsrOffsetStride + 1]) starts = nullptr;
    slot = nnz;
    nnz += count;
  }

  IdArray out_idx = IdArray::Empty({nnz}, csr.indices->dtype, ctx);
  IdArray out_data = IdArray::Empty({nnz}, csr.indptr->dtype, ctx);
  const uint32_t copy_blocks = nnz > 0 ? BlockDim(nnz, cores) : 0;
  if (starts != nullptr && nnz > 0 && n >= copy_blocks &&
      nnz <= n * kCsrSimtMaxAverage) {
    // A group reads both ends of its row. Keep the local prefixes
    // read-only so a neighbor cannot observe an already shifted end.
    auto delta = ExpandOffsets(block_offsets, row_blocks, n);
    const size_t delta_bytes = delta.size() * sizeof(int32_t);
    ASCEND_CALL(aclrtMemcpy(
        offsets, delta_bytes, delta.data(), delta_bytes,
        ACL_MEMCPY_HOST_TO_DEVICE));
    // The fused phase consumes local prefixes and cached starts in place
    // of the input indptr and row IDs, respectively.
    ASCEND_CALL(aclrtlaunch_csr_slice_rows(
        copy_blocks, stream, raw, TensorData(csr.indices), data, starts,
        out_ptr->data, out_idx->data, out_data->data, offsets, n, nnz, 0,
        sizeof(IdType), static_cast<uint32_t>(CsrSlicePhase::CopyWithOffsets),
        has_data));
  } else {
    // Only a late fallback needs to move the local prefixes. This also
    // preserves the all-zero row pointers when every selected row is empty.
    if (try_fusion) {
      const size_t size = out_ptr.GetSize();
      ASCEND_CALL(aclrtMemcpy(
          out_ptr->data, size, raw, size, ACL_MEMCPY_DEVICE_TO_DEVICE));
    }
    if (nnz == 0) {
      return CSRMatrix(n, csr.num_cols, out_ptr, out_idx, out_data, csr.sorted);
    }
    if (row_blocks > 1) {
      ASCEND_CALL(aclrtMemcpy(
          offsets, bytes, block_offsets.data(), bytes,
          ACL_MEMCPY_HOST_TO_DEVICE));
      launch(CsrSlicePhase::AddOffsets, row_blocks, csr.num_rows, n + 1,
             nullptr, nullptr);
    }
    launch(CsrSlicePhase::Copy, copy_blocks, n, nnz, out_idx->data,
           out_data->data);
  }
  ASCEND_CALL(aclrtSynchronizeStream(stream));
  return CSRMatrix(n, csr.num_cols, out_ptr, out_idx, out_data, csr.sorted);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}

template CSRMatrix CSRSliceRows<kDGLAscend, int32_t>(
    CSRMatrix, int64_t, int64_t);
template CSRMatrix CSRSliceRows<kDGLAscend, int64_t>(
    CSRMatrix, int64_t, int64_t);
template CSRMatrix CSRSliceRows<kDGLAscend, int32_t>(CSRMatrix, NDArray);
template CSRMatrix CSRSliceRows<kDGLAscend, int64_t>(CSRMatrix, NDArray);

}  // namespace impl
}  // namespace aten
}  // namespace dgl
