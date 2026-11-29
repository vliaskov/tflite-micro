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

// Ported from LiteRT tflite/kernels/scatter_nd.cc.
//
// Differences from LiteRT:
// - TFLM cannot resize tensors at runtime, so the output tensor must have a
//   static shape in the model. The `shape` input is validated against it: in
//   Prepare when `shape` is constant, otherwise on every Eval.
// - The output zero point is cached in Prepare because TfLiteEvalTensor
//   carries no quantization parameters.

#include "tensorflow/lite/micro/kernels/internal/reference/scatter_nd.h"

#include <stdint.h>

#include "tensorflow/lite/micro/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace micro {
namespace {

constexpr int kIndices = 0;
constexpr int kUpdates = 1;
constexpr int kShape = 2;
constexpr int kOutputTensor = 0;

struct OpData {
  int32_t zero_point;
  bool shape_is_constant;
};

void* ScatterNdInit(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

// Validates indices/updates against the requested output shape. Mirrors
// LiteRT's CheckShapes().
template <typename ShapeT>
TfLiteStatus CheckShapes(TfLiteContext* context, const TfLiteIntArray* indices,
                         const TfLiteIntArray* updates, int shape_rank,
                         const ShapeT* shape_data) {
  TF_LITE_ENSURE(context, indices->size >= 1);
  TF_LITE_ENSURE(context, updates->size >= 1);

  const int outer_dims = indices->size - 1;
  TF_LITE_ENSURE(context, updates->size >= outer_dims);
  for (int i = 0; i < outer_dims; ++i) {
    TF_LITE_ENSURE_EQ(context, indices->data[i], updates->data[i]);
  }

  const int ix = indices->data[outer_dims];
  TF_LITE_ENSURE(context, ix >= 0 && ix <= shape_rank);
  if (ix > reference_ops::kScatterNdMaxIndicesNd) {
    MicroPrintf("Index innermost dimension length must not exceed %d.",
                reference_ops::kScatterNdMaxIndicesNd);
    return kTfLiteError;
  }
  TF_LITE_ENSURE_EQ(context, updates->size - outer_dims, shape_rank - ix);
  for (int i = 0; i + outer_dims < updates->size; ++i) {
    TF_LITE_ENSURE_EQ(context, updates->data[i + outer_dims],
                      static_cast<int>(shape_data[ix + i]));
  }
  return kTfLiteOk;
}

// Ensures the `shape` input values equal the (static) output tensor dims.
template <typename ShapeT>
TfLiteStatus CheckShapeMatchesOutput(TfLiteContext* context,
                                     const ShapeT* shape_data, int shape_rank,
                                     const TfLiteIntArray* output_dims) {
  if (output_dims->size != shape_rank) {
    MicroPrintf("scatter_nd: output rank %d does not match shape length %d.",
                output_dims->size, shape_rank);
    return kTfLiteError;
  }
  for (int i = 0; i < shape_rank; ++i) {
    if (output_dims->data[i] != static_cast<int>(shape_data[i])) {
      MicroPrintf(
          "scatter_nd: output dim %d is %d but shape input requests %d. "
          "Dynamic output shapes are not supported.",
          i, output_dims->data[i], static_cast<int>(shape_data[i]));
      return kTfLiteError;
    }
  }
  return kTfLiteOk;
}

TfLiteStatus ScatterNdPrepare(TfLiteContext* context, TfLiteNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  TF_LITE_ENSURE_EQ(context, NumInputs(node), 3);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  TfLiteTensor* indices =
      micro_context->AllocateTempInputTensor(node, kIndices);
  TF_LITE_ENSURE(context, indices != nullptr);
  TfLiteTensor* updates =
      micro_context->AllocateTempInputTensor(node, kUpdates);
  TF_LITE_ENSURE(context, updates != nullptr);
  TfLiteTensor* shape = micro_context->AllocateTempInputTensor(node, kShape);
  TF_LITE_ENSURE(context, shape != nullptr);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);

  switch (updates->type) {
    case kTfLiteFloat32:
    case kTfLiteUInt8:
    case kTfLiteBool:
    case kTfLiteInt8:
    case kTfLiteInt64:
    case kTfLiteInt32:
      break;
    default:
      MicroPrintf("Updates of type '%s' are not supported by scatter_nd.",
                  TfLiteTypeGetName(updates->type));
      return kTfLiteError;
  }
  if (indices->type != kTfLiteInt32) {
    MicroPrintf("Indices of type '%s' are not supported by scatter_nd.",
                TfLiteTypeGetName(indices->type));
    return kTfLiteError;
  }
  if (indices->type != shape->type) {
    MicroPrintf("Indices and shape must have the same type.");
    return kTfLiteError;
  }
  TF_LITE_ENSURE_TYPES_EQ(context, output->type, updates->type);
  TF_LITE_ENSURE_EQ(context, NumDimensions(shape), 1);

  // Updates and output share quantization parameters.
  if (updates->type == kTfLiteInt8 || updates->type == kTfLiteUInt8) {
    TF_LITE_ENSURE_EQ(context, output->params.zero_point,
                      updates->params.zero_point);
  }

  TFLITE_DCHECK(node->user_data != nullptr);
  OpData* data = static_cast<OpData*>(node->user_data);
  data->zero_point = output->params.zero_point;
  data->shape_is_constant = IsConstantOrPersistentTensor(shape);

  const int shape_rank = SizeOfDimension(shape, 0);
  if (data->shape_is_constant) {
    const int32_t* shape_data = GetTensorData<int32_t>(shape);
    TF_LITE_ENSURE_OK(
        context, CheckShapes(context, indices->dims, updates->dims, shape_rank,
                             shape_data));
    TF_LITE_ENSURE_OK(
        context,
        CheckShapeMatchesOutput(context, shape_data, shape_rank, output->dims));
  } else {
    // The shape values are only known at Eval time, but the output dims are
    // static, so validate indices/updates against those now.
    TF_LITE_ENSURE_EQ(context, output->dims->size, shape_rank);
    TF_LITE_ENSURE_OK(context,
                      CheckShapes(context, indices->dims, updates->dims,
                                  output->dims->size, output->dims->data));
  }

  micro_context->DeallocateTempTfLiteTensor(indices);
  micro_context->DeallocateTempTfLiteTensor(updates);
  micro_context->DeallocateTempTfLiteTensor(shape);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

template <typename IndicesT, typename UpdatesT>
TfLiteStatus ScatterNd(const TfLiteEvalTensor* indices,
                       const TfLiteEvalTensor* updates,
                       TfLiteEvalTensor* output, int32_t zero_point) {
  // The zero point is 0 unless the output is quantized.
  return reference_ops::ScatterNd(
      GetTensorShape(indices), GetTensorData<IndicesT>(indices),
      GetTensorShape(updates), GetTensorData<UpdatesT>(updates),
      GetTensorShape(output), GetTensorData<UpdatesT>(output),
      static_cast<UpdatesT>(zero_point));
}

template <typename IndicesT>
TfLiteStatus EvalScatterNd(TfLiteContext* context, const OpData& data,
                           const TfLiteEvalTensor* indices,
                           const TfLiteEvalTensor* updates,
                           const TfLiteEvalTensor* shape,
                           TfLiteEvalTensor* output) {
  if (!data.shape_is_constant) {
    TF_LITE_ENSURE_OK(context, CheckShapeMatchesOutput(
                                   context, GetTensorData<IndicesT>(shape),
                                   shape->dims->data[0], output->dims));
  }

  TfLiteStatus status = kTfLiteError;
  switch (updates->type) {
    case kTfLiteFloat32:
      status =
          ScatterNd<IndicesT, float>(indices, updates, output, data.zero_point);
      break;
    case kTfLiteUInt8:
      status = ScatterNd<IndicesT, uint8_t>(indices, updates, output,
                                            data.zero_point);
      break;
    case kTfLiteBool:
      status =
          ScatterNd<IndicesT, bool>(indices, updates, output, data.zero_point);
      break;
    case kTfLiteInt8:
      status = ScatterNd<IndicesT, int8_t>(indices, updates, output,
                                           data.zero_point);
      break;
    case kTfLiteInt32:
      status = ScatterNd<IndicesT, int32_t>(indices, updates, output,
                                            data.zero_point);
      break;
    case kTfLiteInt64:
      status = ScatterNd<IndicesT, int64_t>(indices, updates, output,
                                            data.zero_point);
      break;
    default:
      MicroPrintf("Updates of type '%s' are not supported by scatter_nd.",
                  TfLiteTypeGetName(updates->type));
      return kTfLiteError;
  }
  if (status != kTfLiteOk) {
    MicroPrintf("scatter_nd index out of bounds");
  }
  return status;
}

TfLiteStatus ScatterNdEval(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  const OpData& data = *static_cast<const OpData*>(node->user_data);

  const TfLiteEvalTensor* indices = GetEvalInput(context, node, kIndices);
  const TfLiteEvalTensor* updates = GetEvalInput(context, node, kUpdates);
  const TfLiteEvalTensor* shape = GetEvalInput(context, node, kShape);
  TfLiteEvalTensor* output = GetEvalOutput(context, node, kOutputTensor);

  switch (indices->type) {
    case kTfLiteInt32:
      return EvalScatterNd<int32_t>(context, data, indices, updates, shape,
                                    output);
    default:
      MicroPrintf("Indices of type '%s' are not supported by scatter_nd.",
                  TfLiteTypeGetName(indices->type));
      return kTfLiteError;
  }
}

}  // namespace

TFLMRegistration Register_SCATTER_ND() {
  return tflite::micro::RegisterOp(ScatterNdInit, ScatterNdPrepare,
                                   ScatterNdEval);
}

}  // namespace micro
}  // namespace tflite
