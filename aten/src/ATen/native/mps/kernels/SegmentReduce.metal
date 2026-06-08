#include <c10/metal/reduction_utils.h>
#include <metal_stdlib>

using namespace metal;
using c10::metal::get_initial_value;
using c10::metal::ReductionType;

template <typename T, typename index_t>
kernel void segment_reduce_forward(
    device T* output_data [[buffer(0)]],
    constant T* values_data [[buffer(1)]],
    constant index_t* lengths_cumsum_data [[buffer(2)]],
    constant index_t* lengths_data [[buffer(3)]],
    constant long& segment_count [[buffer(4)]],
    constant long& outer_offset [[buffer(5)]],
    constant long& inner_offset [[buffer(6)]],
    constant long& data_size_axis [[buffer(7)]],
    constant ReductionType& reduction_type [[buffer(8)]],
    constant T& initial_value [[buffer(9)]],
    constant bool& is_initial_set [[buffer(10)]],
    uint idx [[thread_position_in_grid]]) {
  if ((index_t)idx >=
      (index_t)outer_offset * (index_t)segment_count * (index_t)inner_offset) {
    return;
  }

  index_t lane_id = (index_t)idx % (index_t)inner_offset;
  index_t row_id = (index_t)idx / (index_t)inner_offset;
  index_t dim_idx = row_id % (index_t)segment_count;
  index_t outer_idx = row_id / (index_t)segment_count;

  index_t offset_idx = outer_idx * (index_t)(segment_count + 1) + dim_idx;
  index_t offset_start = lengths_cumsum_data[offset_idx];
  index_t offset_end = lengths_cumsum_data[offset_idx + 1];

  T accumulator =
      is_initial_set ? initial_value : get_initial_value<T>(reduction_type);

  for (index_t i = offset_start; i < offset_end; i++) {
    index_t data_index =
        outer_idx * (index_t)data_size_axis * (index_t)inner_offset +
        i * (index_t)inner_offset + lane_id;
    T val = values_data[data_index];
    switch (reduction_type) {
      case ReductionType::SUM:
      case ReductionType::MEAN:
        accumulator += val;
        break;
      case ReductionType::MAX:
        accumulator = (isnan(val) || val > accumulator) ? val : accumulator;
        break;
      case ReductionType::MIN:
        accumulator = (isnan(val) || val < accumulator) ? val : accumulator;
        break;
      case ReductionType::PROD:
        accumulator *= val;
        break;
      default:
        break;
    }
  }

  if (reduction_type == ReductionType::MEAN) {
    index_t seg_length = offset_end - offset_start;
    if (seg_length > 0 || !is_initial_set) {
      accumulator /= T(seg_length);
    }
  }

  index_t output_idx =
      outer_idx * (index_t)segment_count * (index_t)inner_offset +
      dim_idx * (index_t)inner_offset + lane_id;
  output_data[output_idx] = accumulator;
}

template <typename T, typename index_t>
kernel void segment_reduce_backward(
    device T* grad_input_data [[buffer(0)]],
    constant T* grad_output_data [[buffer(1)]],
    constant T* output_data [[buffer(2)]],
    constant T* values_data [[buffer(3)]],
    constant index_t* lengths_cumsum_data [[buffer(4)]],
    constant index_t* lengths_data [[buffer(5)]],
    constant long& segment_count [[buffer(6)]],
    constant long& outer_offset [[buffer(7)]],
    constant long& inner_offset [[buffer(8)]],
    constant long& data_size_axis [[buffer(9)]],
    constant ReductionType& reduction_type [[buffer(10)]],
    constant T& initial_prod_value [[buffer(11)]],
    uint idx [[thread_position_in_grid]]) {
  if ((index_t)idx >=
      (index_t)outer_offset * (index_t)segment_count * (index_t)inner_offset) {
    return;
  }

  index_t lane_id = (index_t)idx % (index_t)inner_offset;
  index_t row_id = (index_t)idx / (index_t)inner_offset;
  index_t dim_idx = row_id % (index_t)segment_count;
  index_t outer_idx = row_id / (index_t)segment_count;

  index_t offset_idx = outer_idx * (index_t)(segment_count + 1) + dim_idx;
  index_t offset_start = lengths_cumsum_data[offset_idx];
  index_t offset_end = lengths_cumsum_data[offset_idx + 1];

  index_t output_idx =
      outer_idx * (index_t)segment_count * (index_t)inner_offset +
      dim_idx * (index_t)inner_offset + lane_id;
  T grad_val = grad_output_data[output_idx];
  T output_val = output_data[output_idx];

  index_t data_base_idx =
      outer_idx * (index_t)data_size_axis * (index_t)inner_offset + lane_id;

  if (reduction_type == ReductionType::SUM ||
      reduction_type == ReductionType::MEAN) {
    if (reduction_type == ReductionType::MEAN && offset_end > offset_start) {
      grad_val /= T(offset_end - offset_start);
    }

    for (index_t i = offset_start; i < offset_end; i++) {
      index_t data_index = data_base_idx + i * (index_t)inner_offset;
      grad_input_data[data_index] = grad_val;
    }
  } else if (
      reduction_type == ReductionType::MIN ||
      reduction_type == ReductionType::MAX) {
    index_t tied_count = 0;
    for (index_t i = offset_start; i < offset_end; i++) {
      index_t data_index = data_base_idx + i * (index_t)inner_offset;
      T val = values_data[data_index];
      if (isnan(val) || val == output_val) {
        tied_count++;
      }
    }

    if (tied_count > 0) {
      T grad_per_tied = grad_val / T(tied_count);
      for (index_t i = offset_start; i < offset_end; i++) {
        index_t data_index = data_base_idx + i * (index_t)inner_offset;
        T val = values_data[data_index];
        if (isnan(val) || val == output_val) {
          grad_input_data[data_index] = grad_per_tied;
        }
      }
    }
  } else if (reduction_type == ReductionType::PROD) {
    for (index_t i = offset_start; i < offset_end; i++) {
      index_t data_index = data_base_idx + i * (index_t)inner_offset;
      T val = values_data[data_index];
      if (isnan(val) || val == T(0)) {
        T exclusive_prod = initial_prod_value;
        for (index_t k = offset_start; k < offset_end; k++) {
          if (k != i) {
            index_t k_data_index = data_base_idx + k * (index_t)inner_offset;
            exclusive_prod *= values_data[k_data_index];
          }
        }
        grad_input_data[data_index] = grad_val * exclusive_prod;
      } else {
        grad_input_data[data_index] = grad_val * output_val / val;
      }
    }
  }
}

#define REGISTER_SEGMENT_REDUCE(T, IDX_T)                         \
  template [[host_name("segment_reduce_forward_" #T "_" #IDX_T)]] \
  kernel void segment_reduce_forward<T, IDX_T>(                   \
      device T*,                                                  \
      constant T*,                                                \
      constant IDX_T*,                                            \
      constant IDX_T*,                                            \
      constant long&,                                             \
      constant long&,                                             \
      constant long&,                                             \
      constant long&,                                             \
      constant ReductionType&,                                    \
      constant T&,                                                \
      constant bool&,                                             \
      uint);

#define REGISTER_SEGMENT_REDUCE_BACKWARD(T, IDX_T)                 \
  template [[host_name("segment_reduce_backward_" #T "_" #IDX_T)]] \
  kernel void segment_reduce_backward<T, IDX_T>(                   \
      device T*,                                                   \
      constant T*,                                                 \
      constant T*,                                                 \
      constant T*,                                                 \
      constant IDX_T*,                                             \
      constant IDX_T*,                                             \
      constant long&,                                              \
      constant long&,                                              \
      constant long&,                                              \
      constant long&,                                              \
      constant ReductionType&,                                     \
      constant T&,                                                 \
      uint);

REGISTER_SEGMENT_REDUCE(float, int)
REGISTER_SEGMENT_REDUCE(float, long)
REGISTER_SEGMENT_REDUCE(half, int)
REGISTER_SEGMENT_REDUCE(half, long)
REGISTER_SEGMENT_REDUCE(bfloat, int)
REGISTER_SEGMENT_REDUCE(bfloat, long)

REGISTER_SEGMENT_REDUCE_BACKWARD(float, int)
REGISTER_SEGMENT_REDUCE_BACKWARD(float, long)
REGISTER_SEGMENT_REDUCE_BACKWARD(half, int)
REGISTER_SEGMENT_REDUCE_BACKWARD(half, long)
REGISTER_SEGMENT_REDUCE_BACKWARD(bfloat, int)
REGISTER_SEGMENT_REDUCE_BACKWARD(bfloat, long)
