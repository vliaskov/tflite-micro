/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef TENSORFLOW_LITE_MICRO_KERNELS_INTERNAL_REFERENCE_SCATTER_ND_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_INTERNAL_REFERENCE_SCATTER_ND_H_

#include <cstdint>

#include "tensorflow/lite/micro/c/common.h"
#include "tensorflow/lite/micro/kernels/internal/common.h"
#include "tensorflow/lite/micro/kernels/internal/types.h"

namespace tflite {
namespace micro {
namespace reference_ops {

// Maximum supported length of the innermost dimension of `indices`
// (i.e. the number of output dimensions addressed by each index tuple).
constexpr int kScatterNdMaxIndicesNd = RuntimeShape::kMaxSmallSize;

// Ported from LiteRT tflite/kernels/internal/reference/reference_ops.h.
// Differences from LiteRT: no heap allocation (fixed-size stride array), no
// profiler label.
template <typename IndicesT, typename UpdatesT>
inline TfLiteStatus ScatterNd(const RuntimeShape& indices_shape,
                              const IndicesT* indices_data,
                              const RuntimeShape& updates_shape,
                              const UpdatesT* updates_data,
                              const RuntimeShape& output_shape,
                              UpdatesT* output_data,
                              UpdatesT zero_point = UpdatesT()) {
  int64_t n_slices = 1;
  int64_t slice_size = 1;
  const int outer_dims = indices_shape.DimensionsCount() - 1;
  const int indices_nd = indices_shape.Dims(outer_dims);
  const int updates_dims = updates_shape.DimensionsCount();
  if (indices_nd < 0 || indices_nd > kScatterNdMaxIndicesNd ||
      indices_nd > output_shape.DimensionsCount()) {
    return kTfLiteError;
  }
  for (int i = 0; i < outer_dims; ++i) {
    n_slices *= indices_shape.Dims(i);
  }
  for (int i = outer_dims; i < updates_dims; ++i) {
    slice_size *= updates_shape.Dims(i);
  }

  const int output_flat_size = output_shape.FlatSize();
  int remain_flat_size = output_flat_size;
  int dims_to_count[kScatterNdMaxIndicesNd] = {};
  for (int i = 0; i < indices_nd; ++i) {
    const int dim = output_shape.Dims(i);
    dims_to_count[i] = (dim == 0) ? 0 : remain_flat_size / dim;
    remain_flat_size = dims_to_count[i];
  }

  if (n_slices * slice_size > updates_shape.FlatSize()) {
    return kTfLiteError;
  }
  // Elements that no update writes hold the real value zero. For quantized
  // tensors that is `zero_point`, which `updates` and `output` share.
  for (int i = 0; i < output_flat_size; ++i) {
    output_data[i] = zero_point;
  }
  for (int64_t i = 0; i < n_slices; ++i) {
    int64_t to_pos = 0;
    for (int j = 0; j < indices_nd; ++j) {
      const IndicesT idx = indices_data[i * indices_nd + j];
      if (static_cast<int64_t>(idx) < 0 ||
          static_cast<int64_t>(idx) >= output_shape.Dims(j)) {
        return kTfLiteError;
      }
      to_pos += static_cast<int64_t>(idx) * dims_to_count[j];
    }
    if (to_pos < 0 || to_pos + slice_size > output_flat_size) {
      return kTfLiteError;
    }
    for (int64_t j = 0; j < slice_size; ++j) {
      // Duplicate indices accumulate as real values:
      // zero_point + sum(update - zero_point).
      output_data[to_pos + j] = WrappingAdd<UpdatesT>(
          output_data[to_pos + j],
          WrappingSub<UpdatesT>(updates_data[i * slice_size + j], zero_point));
    }
  }
  return kTfLiteOk;
}

}  // namespace reference_ops
}  // namespace micro
}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_INTERNAL_REFERENCE_SCATTER_ND_H_
