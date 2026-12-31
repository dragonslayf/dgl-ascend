#ifndef DGL_ARRAY_ASCEND_CSR_SLICE_ROWS_TILING_H_
#define DGL_ARRAY_ASCEND_CSR_SLICE_ROWS_TILING_H_

#include <cstdint>

enum class CsrSlicePhase : uint32_t { Shift, Scan, AddOffsets, Copy, Range };

// Each AIV publishes {edge count, source starts written} in its own line.
constexpr uint32_t kCsrOffsetStride = 64 / sizeof(int64_t);
constexpr uint32_t kCsrScanSize = 256;
constexpr uint32_t kCsrScanMin = 64;
constexpr uint32_t kCsrScanCacheRows = 16384;

#endif  // DGL_ARRAY_ASCEND_CSR_SLICE_ROWS_TILING_H_
