#pragma once

#include "optimizer/adamw_optimizer.h"

#include <optional>
#include <vector>

namespace deeplearning {

// In-place Adam / AdamW updater for a single parameter tensor (a weight matrix
// or a bias / LayerNorm-scale vector).
//
// It wraps the shared AdamWOptimizer used by the MLP path so the Transformer
// trains with the exact same optimizer implementation. When weight_decay == 0
// and beta2 == 0.999 (defaults), updates are identical to plain Adam. Matrix
// weights receive decoupled weight decay; 1D bias/scale vectors pass
// weight_pos == -1 so weight decay is never applied to biases or LayerNorm
// scales.
class TensorOptimizer {
public:
  void SetHyperParams(double weight_decay, double beta1 = 0.9,
                      double beta2 = 0.999) {
    weight_decay_ = weight_decay < 0.0 ? 0.0 : weight_decay;
    beta1_ = beta1;
    beta2_ = beta2;
    if (matrix_adam_) {
      matrix_adam_->set_weight_decay(weight_decay_);
    }
  }

  void set_weight_decay(double weight_decay) {
    weight_decay_ = weight_decay < 0.0 ? 0.0 : weight_decay;
    if (matrix_adam_) {
      matrix_adam_->set_weight_decay(weight_decay_);
    }
  }

  double weight_decay() const { return weight_decay_; }
  double beta1() const { return beta1_; }
  double beta2() const { return beta2_; }

  // Updates a [rows x cols] weight matrix in place: param -= AdamW(grad).
  void Apply(std::vector<std::vector<double>> &param,
             const std::vector<std::vector<double>> &grad,
             double learning_rate) {
    Apply(param, grad, learning_rate, 1.0);
  }

  // Updates a [rows x cols] weight matrix after scaling the supplied gradient.
  void Apply(std::vector<std::vector<double>> &param,
             const std::vector<std::vector<double>> &grad,
             double learning_rate, double gradient_scale) {
    if (param.empty() || param[0].empty()) {
      return;
    }
    const int rows = static_cast<int>(param.size());
    const int cols = static_cast<int>(param[0].size());
    if (!matrix_adam_) {
      matrix_adam_.emplace(std::vector<int>{cols, rows}, beta1_, beta2_);
      matrix_adam_->set_weight_decay(weight_decay_);
    }
    matrix_adam_->BeforeStep();
    for (int row = 0; row < rows; row++) {
      for (int col = 0; col < cols; col++) {
        param[row][col] -= matrix_adam_->CalcChangeValue(
            grad[row][col] * gradient_scale, learning_rate, {1, row}, col,
            param[row][col]);
      }
    }
  }

  // Updates a length-D vector (bias / LayerNorm scale) in place.
  void Apply(std::vector<double> &param, const std::vector<double> &grad,
             double learning_rate) {
    Apply(param, grad, learning_rate, 1.0);
  }

  // Updates a length-D vector after scaling the supplied gradient.
  void Apply(std::vector<double> &param, const std::vector<double> &grad,
             double learning_rate, double gradient_scale) {
    if (param.empty()) {
      return;
    }
    const int size = static_cast<int>(param.size());
    if (!vector_adam_) {
      vector_adam_.emplace(std::vector<int>{size}, beta1_, beta2_);
    }
    vector_adam_->BeforeStep();
    for (int i = 0; i < size; i++) {
      param[i] -= vector_adam_->CalcChangeValue(grad[i] * gradient_scale,
                                                learning_rate, {0, i}, -1,
                                                param[i]);
    }
  }

private:
  double weight_decay_ = 0.0;
  double beta1_ = 0.9;
  double beta2_ = 0.999;
  std::optional<AdamWOptimizer> matrix_adam_;
  std::optional<AdamWOptimizer> vector_adam_;
};

} // namespace deeplearning
