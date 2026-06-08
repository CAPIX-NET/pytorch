#pragma once

namespace c10 {
namespace metal {

// Must keep in sync with at::native::ReductionType
// (aten/src/ATen/native/ReductionType.h). Integer values matter: they are
// passed by value to Metal kernels.
enum class ReductionType { MAX, MEAN, MIN, SUM, PROD };

} // namespace metal
} // namespace c10
