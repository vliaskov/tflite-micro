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

// Test cases ported from LiteRT tflite/kernels/scatter_nd_test.cc.

#include <cstdint>

#include "tensorflow/lite/micro/kernels/kernel_runner.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/test_helpers.h"
#include "tensorflow/lite/micro/testing/micro_test_v2.h"

namespace tflite {
namespace testing {
namespace {

struct ScatterNdTestOptions {
  // Mark the shape tensor constant (kTfLiteMmapRo), exercising the
  // Prepare-time validation path. Otherwise it is validated on each Invoke.
  bool constant_shape = false;
  // Quantization of updates and output. scale == 0 means not quantized.
  float scale = 0.0f;
  int zero_point = 0;
  TfLiteStatus expected_prepare_status = kTfLiteOk;
  TfLiteStatus expected_invoke_status = kTfLiteOk;
};

// For *_dims arrays, element 0 is the number of dimensions.
template <typename IndicesT, typename UpdatesT>
void TestScatterNd(int* indices_dims, const IndicesT* indices_data,
                   int* updates_dims, const UpdatesT* updates_data,
                   int* shape_dims, const IndicesT* shape_data,
                   int* output_dims, UpdatesT* output_data,
                   const UpdatesT* expected_output_data,
                   const ScatterNdTestOptions& options = {}) {
  TfLiteIntArray* idims = IntArrayFromInts(indices_dims);
  TfLiteIntArray* udims = IntArrayFromInts(updates_dims);
  TfLiteIntArray* sdims = IntArrayFromInts(shape_dims);
  TfLiteIntArray* odims = IntArrayFromInts(output_dims);

  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[tensors_size] = {
      CreateTensor(indices_data, idims),
      options.scale != 0.0f
          ? CreateQuantizedTensor(updates_data, udims, options.scale,
                                  options.zero_point)
          : CreateTensor(updates_data, udims),
      CreateTensor(shape_data, sdims),
      options.scale != 0.0f
          ? CreateQuantizedTensor(output_data, odims, options.scale,
                                  options.zero_point)
          : CreateTensor(output_data, odims),
  };
  if (options.constant_shape) {
    tensors[2].allocation_type = kTfLiteMmapRo;
  }

  int inputs_array_data[] = {3, 0, 1, 2};
  TfLiteIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 3};
  TfLiteIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const TFLMRegistration registration = Register_SCATTER_ND();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, /*builtin_data=*/nullptr);
  EXPECT_EQ(options.expected_prepare_status, runner.InitAndPrepare());
  if (options.expected_prepare_status != kTfLiteOk) {
    return;
  }
  EXPECT_EQ(options.expected_invoke_status, runner.Invoke());
  if (options.expected_invoke_status != kTfLiteOk) {
    return;
  }

  const int output_size = ElementCount(*odims);
  for (int i = 0; i < output_size; ++i) {
    EXPECT_EQ(expected_output_data[i], output_data[i]);
  }
}

// Runs a test with both a runtime and a constant shape tensor.
template <typename IndicesT, typename UpdatesT>
void TestScatterNdBothShapeKinds(int* indices_dims, const IndicesT* indices,
                                 int* updates_dims, const UpdatesT* updates,
                                 int* shape_dims, const IndicesT* shape,
                                 int* output_dims, UpdatesT* output,
                                 const UpdatesT* expected,
                                 ScatterNdTestOptions options = {}) {
  options.constant_shape = false;
  TestScatterNd(indices_dims, indices, updates_dims, updates, shape_dims, shape,
                output_dims, output, expected, options);
  options.constant_shape = true;
  TestScatterNd(indices_dims, indices, updates_dims, updates, shape_dims, shape,
                output_dims, output, expected, options);
}

}  // namespace
}  // namespace testing
}  // namespace tflite

using tflite::testing::ScatterNdTestOptions;
using tflite::testing::TestScatterNd;
using tflite::testing::TestScatterNdBothShapeKinds;

TEST(ScatterNdTest, ScatterElementIntoVector) {
  int indices_dims[] = {2, 4, 1};
  const int32_t indices[] = {4, 3, 1, 7};
  int updates_dims[] = {1, 4};
  const float updates[] = {9, 10, 11, 12};
  int shape_dims[] = {1, 1};
  const int32_t shape[] = {8};
  int output_dims[] = {1, 8};
  float output[8];
  const float expected[] = {0, 11, 0, 10, 9, 0, 0, 12};
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected);
}

TEST(ScatterNdTest, ScatterMatrixIntoRank3Tensor) {
  int indices_dims[] = {2, 2, 1};
  const int32_t indices[] = {0, 2};
  int updates_dims[] = {3, 2, 4, 4};
  const float updates[] = {5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8,
                           5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8};
  int shape_dims[] = {1, 3};
  const int32_t shape[] = {4, 4, 4};
  int output_dims[] = {3, 4, 4, 4};
  float output[64];
  const float expected[] = {5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8,  //
                            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  //
                            5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8,  //
                            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected);
}

TEST(ScatterNdTest, ScatterVectorIntoMatrix) {
  int indices_dims[] = {2, 4, 1};
  const int32_t indices[] = {9, 8, 0, 1};
  int updates_dims[] = {2, 4, 4};
  const float updates[] = {1, 2,  3,  4,  5,  6,  7,  8,
                           9, 10, 11, 12, 13, 14, 15, 16};
  int shape_dims[] = {1, 2};
  const int32_t shape[] = {10, 4};
  int output_dims[] = {2, 10, 4};
  float output[40];
  const float expected[] = {9,  10, 11, 12,  //
                            13, 14, 15, 16,  //
                            0,  0,  0,  0,   //
                            0,  0,  0,  0,   //
                            0,  0,  0,  0,   //
                            0,  0,  0,  0,   //
                            0,  0,  0,  0,   //
                            0,  0,  0,  0,   //
                            5,  6,  7,  8,   //
                            1,  2,  3,  4};
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected);
}

TEST(ScatterNdTest, ScatterMatricesIntoRank4Tensor) {
  int indices_dims[] = {3, 2, 2, 2};
  const int32_t indices[] = {1, 1, 0, 1, 0, 0, 1, 0};
  int updates_dims[] = {4, 2, 2, 2, 2};
  const float updates[] = {1, 2,  3,  4,  5,  6,  7,  8,
                           9, 10, 11, 12, 13, 14, 15, 16};
  int shape_dims[] = {1, 4};
  const int32_t shape[] = {2, 2, 2, 2};
  int output_dims[] = {4, 2, 2, 2, 2};
  float output[16];
  const float expected[] = {9,  10, 11, 12, 5, 6, 7, 8,
                            13, 14, 15, 16, 1, 2, 3, 4};
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected);
}

TEST(ScatterNdTest, ScatterVectorIntoRank4Tensor) {
  int indices_dims[] = {3, 2, 2, 3};
  const int32_t indices[] = {2, 2, 2, 1, 0, 1, 0, 2, 0, 2, 2, 0};
  int updates_dims[] = {3, 2, 2, 5};
  const float updates[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                           11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  int shape_dims[] = {1, 4};
  const int32_t shape[] = {3, 3, 3, 5};
  int output_dims[] = {4, 3, 3, 3, 5};
  float output[135];
  float expected[135] = {};
  // Rows of 5 at flat row index (a*9 + b*3 + c).
  const int rows[] = {/*2,2,2*/ 26, /*1,0,1*/ 10, /*0,2,0*/ 6, /*2,2,0*/ 24};
  for (int s = 0; s < 4; ++s) {
    for (int k = 0; k < 5; ++k) {
      expected[rows[s] * 5 + k] = updates[s * 5 + k];
    }
  }
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected);
}

TEST(ScatterNdTest, ScatterVectorIntoRank3Tensor) {
  int indices_dims[] = {2, 4, 2};
  const int32_t indices[] = {0, 0, 1, 0, 0, 2, 1, 2};
  int updates_dims[] = {2, 4, 5};
  const float updates[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                           11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  int shape_dims[] = {1, 3};
  const int32_t shape[] = {2, 3, 5};
  int output_dims[] = {3, 2, 3, 5};
  float output[30];
  const float expected[] = {1,  2,  3,  4,  5,   //
                            0,  0,  0,  0,  0,   //
                            11, 12, 13, 14, 15,  //
                            6,  7,  8,  9,  10,  //
                            0,  0,  0,  0,  0,   //
                            16, 17, 18, 19, 20};
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected);
}

TEST(ScatterNdTest, OverlappedIndicesSummed) {
  int indices_dims[] = {2, 4, 2};
  const int32_t indices[] = {1, 0, 0, 2, 0, 2, 1, 0};
  int updates_dims[] = {2, 4, 5};
  const float updates[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                           11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  int shape_dims[] = {1, 3};
  const int32_t shape[] = {2, 3, 5};
  int output_dims[] = {3, 2, 3, 5};
  float output[30];
  const float expected[] = {0,  0,  0,  0,  0,   //
                            0,  0,  0,  0,  0,   //
                            17, 19, 21, 23, 25,  //
                            17, 19, 21, 23, 25,  //
                            0,  0,  0,  0,  0,   //
                            0,  0,  0,  0,  0};
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected);
}

// Shared layout for the integer-type tests below.
namespace {
int kTypedIndicesDims[] = {2, 4, 2};
const int32_t kTypedIndices[] = {0, 0, 1, 0, 0, 2, 1, 2};
int kTypedUpdatesDims[] = {2, 4, 5};
int kTypedShapeDims[] = {1, 3};
const int32_t kTypedShape[] = {2, 3, 5};
int kTypedOutputDims[] = {3, 2, 3, 5};

template <typename T>
void TestTypedUpdates() {
  const T updates[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                       11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  T output[30];
  const T expected[] = {1,  2,  3,  4,  5,   //
                        0,  0,  0,  0,  0,   //
                        11, 12, 13, 14, 15,  //
                        6,  7,  8,  9,  10,  //
                        0,  0,  0,  0,  0,   //
                        16, 17, 18, 19, 20};
  TestScatterNdBothShapeKinds(kTypedIndicesDims, kTypedIndices,
                              kTypedUpdatesDims, updates, kTypedShapeDims,
                              kTypedShape, kTypedOutputDims, output, expected);
}
}  // namespace

TEST(ScatterNdTest, Int32IndicesUint8Updates) { TestTypedUpdates<uint8_t>(); }
TEST(ScatterNdTest, Int32IndicesInt8Updates) { TestTypedUpdates<int8_t>(); }
TEST(ScatterNdTest, Int32IndicesInt32Updates) { TestTypedUpdates<int32_t>(); }
TEST(ScatterNdTest, Int32IndicesInt64Updates) { TestTypedUpdates<int64_t>(); }

TEST(ScatterNdTest, QuantizedInt8UnwrittenElementsAreZeroPoint) {
  int indices_dims[] = {2, 2, 1};
  const int32_t indices[] = {1, 3};
  int updates_dims[] = {2, 2, 4};
  const int8_t updates[] = {-64, -64, -64, -64, 127, 127, 127, 127};
  int shape_dims[] = {1, 2};
  const int32_t shape[] = {4, 4};
  int output_dims[] = {2, 4, 4};
  int8_t output[16];
  const int8_t expected[] = {-128, -128, -128, -128, -64, -64, -64, -64,
                             -128, -128, -128, -128, 127, 127, 127, 127};
  ScatterNdTestOptions options;
  options.scale = 1.0f / 255;
  options.zero_point = -128;
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected,
                              options);
}

TEST(ScatterNdTest, QuantizedUint8UnwrittenElementsAreZeroPoint) {
  int indices_dims[] = {2, 2, 1};
  const int32_t indices[] = {1, 3};
  int updates_dims[] = {2, 2, 4};
  const uint8_t updates[] = {0, 50, 100, 150, 200, 250, 255, 1};
  int shape_dims[] = {1, 2};
  const int32_t shape[] = {4, 4};
  int output_dims[] = {2, 4, 4};
  uint8_t output[16];
  const uint8_t expected[] = {100, 100, 100, 100, 0,   50,  100, 150,
                              100, 100, 100, 100, 200, 250, 255, 1};
  ScatterNdTestOptions options;
  options.scale = 0.5f;
  options.zero_point = 100;
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected,
                              options);
}

TEST(ScatterNdTest, QuantizedInt8OverlappedIndicesSummed) {
  int indices_dims[] = {2, 3, 1};
  const int32_t indices[] = {2, 0, 2};
  int updates_dims[] = {2, 3, 2};
  // With zero point -128, -118 is 10 steps above zero and -108 is 20.
  const int8_t updates[] = {-118, -108, -128, 127, -108, -128};
  int shape_dims[] = {1, 2};
  const int32_t shape[] = {3, 2};
  int output_dims[] = {2, 3, 2};
  int8_t output[6];
  const int8_t expected[] = {-128, 127, -128, -128, -98, -108};
  ScatterNdTestOptions options;
  options.scale = 0.5f;
  options.zero_point = -128;
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected,
                              options);
}

TEST(ScatterNdTest, Int32IndicesBoolUpdates) {
  int indices_dims[] = {2, 4, 1};
  const int32_t indices[] = {4, 3, 1, 7};
  int updates_dims[] = {1, 4};
  const bool updates[] = {true, false, true, false};
  int shape_dims[] = {1, 1};
  const int32_t shape[] = {8};
  int output_dims[] = {1, 8};
  bool output[8];
  const bool expected[] = {false, true,  false, false,
                           true,  false, false, false};
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected);
}

TEST(ScatterNdTest, ReadAndWriteArrayLimits) {
  int indices_dims[] = {2, 5, 1};
  const int32_t indices[] = {4, 3, 1, 0, 2};
  int updates_dims[] = {1, 5};
  const int32_t updates[] = {1, 2, 3, 7, 9};
  int shape_dims[] = {1, 1};
  const int32_t shape[] = {5};
  int output_dims[] = {1, 5};
  int32_t output[5];
  const int32_t expected[] = {7, 3, 9, 2, 1};
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output, expected);
}

TEST(ScatterNdTest, OOBRead) {
  int indices_dims[] = {2, 1, 1};
  const int32_t indices[] = {4};
  int updates_dims[] = {1, 1};
  const int32_t updates[] = {1};
  int shape_dims[] = {1, 1};
  const int32_t shape[] = {1};
  int output_dims[] = {1, 1};
  int32_t output[1];
  ScatterNdTestOptions options;
  options.expected_invoke_status = kTfLiteError;
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output,
                              static_cast<const int32_t*>(nullptr), options);
}

TEST(ScatterNdTest, OOBWrites) {
  int indices_dims[] = {2, 5, 1};
  const int32_t indices[] = {4, 3, 1, -0x38, 0x38};
  int updates_dims[] = {1, 5};
  const int32_t updates[] = {1, 2, 3, 0x44444444, 0x55555555};
  int shape_dims[] = {1, 1};
  const int32_t shape[] = {1};
  int output_dims[] = {1, 1};
  int32_t output[1];
  ScatterNdTestOptions options;
  options.expected_invoke_status = kTfLiteError;
  TestScatterNdBothShapeKinds(indices_dims, indices, updates_dims, updates,
                              shape_dims, shape, output_dims, output,
                              static_cast<const int32_t*>(nullptr), options);
}

// TFLM-specific: LiteRT's DynamicShape test resizes the output at runtime,
// which TFLM does not support. Instead verify that a shape input disagreeing
// with the static output dims is rejected.
TEST(ScatterNdTest, ConstantShapeMismatchFailsPrepare) {
  int indices_dims[] = {2, 4, 2};
  const int32_t indices[] = {0, 0, 1, 0, 0, 2, 1, 2};
  int updates_dims[] = {2, 4, 5};
  const int64_t updates[20] = {};
  int shape_dims[] = {1, 3};
  const int32_t shape[] = {3, 4, 5};
  int output_dims[] = {3, 2, 3, 5};
  int64_t output[30];
  ScatterNdTestOptions options;
  options.constant_shape = true;
  options.expected_prepare_status = kTfLiteError;
  TestScatterNd(indices_dims, indices, updates_dims, updates, shape_dims, shape,
                output_dims, output, static_cast<const int64_t*>(nullptr),
                options);
}

TEST(ScatterNdTest, RuntimeShapeMismatchFailsInvoke) {
  int indices_dims[] = {2, 4, 2};
  const int32_t indices[] = {0, 0, 1, 0, 0, 2, 1, 2};
  int updates_dims[] = {2, 4, 5};
  const int64_t updates[20] = {};
  int shape_dims[] = {1, 3};
  const int32_t shape[] = {3, 4, 5};
  int output_dims[] = {3, 2, 3, 5};
  int64_t output[30];
  ScatterNdTestOptions options;
  options.constant_shape = false;
  options.expected_invoke_status = kTfLiteError;
  TestScatterNd(indices_dims, indices, updates_dims, updates, shape_dims, shape,
                output_dims, output, static_cast<const int64_t*>(nullptr),
                options);
}

TEST(ScatterNdTest, UpdatesShapeMismatchFailsPrepare) {
  int indices_dims[] = {2, 4, 1};
  const int32_t indices[] = {0, 1, 2, 3};
  int updates_dims[] = {2, 4, 3};  // Trailing dim must be 4.
  const float updates[12] = {};
  int shape_dims[] = {1, 2};
  const int32_t shape[] = {4, 4};
  int output_dims[] = {2, 4, 4};
  float output[16];
  ScatterNdTestOptions options;
  options.expected_prepare_status = kTfLiteError;
  TestScatterNd(indices_dims, indices, updates_dims, updates, shape_dims, shape,
                output_dims, output, static_cast<const float*>(nullptr),
                options);
}

TF_LITE_MICRO_TESTS_MAIN
