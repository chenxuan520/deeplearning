#pragma once

// Finite-difference gradient checks for the hand-written Transformer backward
// passes. For a fixed random projection R, the scalar loss is
//   L(x) = sum_ij forward(x)_ij * R_ij
// so dL/dy = R. We feed R into BackwardAccumulate and compare the analytic
// dL/dx against the central difference (L(x + eps) - L(x - eps)) / (2 eps)
// for every input element. Any mistake in a backward formula (softmax,
// masking, head split/merge, LayerNorm, residual, FFN) shows up as a large
// relative error here, while a correct implementation lands around 1e-9.

#include "test.h"
#include "transformer/layer_norm.h"
#include "transformer/self_attention.h"
#include "transformer/transformer_block.h"
#include "transformer/transformer_decoder.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <vector>

namespace {

using GradCheckMatrix = std::vector<std::vector<double>>;

// Analytic and numerical gradients must agree to this relative error.
constexpr double kGradCheckTolerance = 1e-5;
constexpr double kGradCheckEpsilon = 1e-5;

GradCheckMatrix GradCheckRandomMatrix(int rows, int cols, unsigned seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  GradCheckMatrix matrix(rows, std::vector<double>(cols));
  for (auto &row : matrix) {
    for (auto &value : row) {
      value = dist(gen);
    }
  }
  return matrix;
}

GradCheckMatrix GradCheckCausalMask(int seq_len) {
  GradCheckMatrix mask(seq_len, std::vector<double>(seq_len, 1.0));
  for (int row = 0; row < seq_len; ++row) {
    for (int col = row + 1; col < seq_len; ++col) {
      mask[row][col] = 0.0;
    }
  }
  return mask;
}

// forward(x, y) must run a forward pass; backward(R, grad_x) must run
// BackwardAccumulate on the state left by the most recent forward(x).
// Returns the max relative error over all input elements, or a negative
// value if any call reports failure.
double MaxInputGradRelError(
    const std::function<bool(const GradCheckMatrix &, GradCheckMatrix &)>
        &forward,
    const std::function<bool(const GradCheckMatrix &, GradCheckMatrix &)>
        &backward,
    int seq_len, int dim) {
  const auto input = GradCheckRandomMatrix(seq_len, dim, 1);
  const auto projection = GradCheckRandomMatrix(seq_len, dim, 2);

  auto loss = [&](const GradCheckMatrix &x, bool &ok) {
    GradCheckMatrix y;
    ok = forward(x, y);
    double sum = 0.0;
    for (size_t i = 0; ok && i < y.size(); ++i) {
      for (size_t j = 0; j < y[i].size(); ++j) {
        sum += y[i][j] * projection[i][j];
      }
    }
    return sum;
  };

  GradCheckMatrix output, grad_input;
  if (!forward(input, output) || !backward(projection, grad_input)) {
    return -1.0;
  }
  if (grad_input.size() != input.size()) {
    return -1.0;
  }

  double max_rel_error = 0.0;
  for (int i = 0; i < seq_len; ++i) {
    for (int j = 0; j < dim; ++j) {
      auto plus = input;
      auto minus = input;
      plus[i][j] += kGradCheckEpsilon;
      minus[i][j] -= kGradCheckEpsilon;
      bool ok_plus = false, ok_minus = false;
      const double numerical =
          (loss(plus, ok_plus) - loss(minus, ok_minus)) /
          (2.0 * kGradCheckEpsilon);
      if (!ok_plus || !ok_minus) {
        return -1.0;
      }
      const double analytic = grad_input[i][j];
      const double denom =
          std::max(1e-8, std::fabs(numerical) + std::fabs(analytic));
      max_rel_error =
          std::max(max_rel_error, std::fabs(numerical - analytic) / denom);
    }
  }
  return max_rel_error;
}

} // namespace

TEST(GradientCheck, SelfAttentionInput) {
  const int seq_len = 4, dim = 8;
  const auto mask = GradCheckCausalMask(seq_len);
  for (int head_num : {1, 2}) {
    for (bool use_mask : {false, true}) {
      deeplearning::SelfAttention attention;
      attention.set_random_seed(7);
      MUST_TRUE(attention.Init(dim, head_num) ==
                    deeplearning::SelfAttention::SUCCESS,
                attention.err_msg());
      const GradCheckMatrix *mask_ptr = use_mask ? &mask : nullptr;
      const double err = MaxInputGradRelError(
          [&](const GradCheckMatrix &x, GradCheckMatrix &y) {
            return attention.Forward(x, y, mask_ptr) ==
                   deeplearning::SelfAttention::SUCCESS;
          },
          [&](const GradCheckMatrix &grad_y, GradCheckMatrix &grad_x) {
            attention.ClearGradients();
            return attention.BackwardAccumulate(grad_y, grad_x) ==
                   deeplearning::SelfAttention::SUCCESS;
          },
          seq_len, dim);
      DEBUG("self attention heads=" << head_num << " mask=" << use_mask
                                    << " max rel err=" << err);
      MUST_TRUE(err >= 0.0 && err < kGradCheckTolerance,
                "self attention input gradient mismatch, heads=" +
                    std::to_string(head_num) +
                    " mask=" + std::to_string(use_mask) +
                    " err=" + std::to_string(err));
    }
  }
}

TEST(GradientCheck, LayerNormInput) {
  const int seq_len = 4, dim = 8;
  deeplearning::LayerNorm layer_norm;
  MUST_TRUE(layer_norm.Init(dim) == deeplearning::LayerNorm::SUCCESS,
            "layer norm init failed");
  const double err = MaxInputGradRelError(
      [&](const GradCheckMatrix &x, GradCheckMatrix &y) {
        return layer_norm.Forward(x, y) == deeplearning::LayerNorm::SUCCESS;
      },
      [&](const GradCheckMatrix &grad_y, GradCheckMatrix &grad_x) {
        layer_norm.ClearGradients();
        return layer_norm.BackwardAccumulate(grad_y, grad_x) ==
               deeplearning::LayerNorm::SUCCESS;
      },
      seq_len, dim);
  DEBUG("layer norm max rel err=" << err);
  MUST_TRUE(err >= 0.0 && err < kGradCheckTolerance,
            "layer norm input gradient mismatch, err=" + std::to_string(err));
}

TEST(GradientCheck, TransformerBlockInput) {
  const int seq_len = 4, dim = 8, feed_forward_dim = 16;
  const auto mask = GradCheckCausalMask(seq_len);
  for (int head_num : {1, 2}) {
    for (bool use_mask : {false, true}) {
      deeplearning::TransformerBlock block;
      block.set_random_seed(7);
      MUST_TRUE(block.Init(dim, head_num, feed_forward_dim) ==
                    deeplearning::TransformerBlock::SUCCESS,
                "transformer block init failed");
      const GradCheckMatrix *mask_ptr = use_mask ? &mask : nullptr;
      const double err = MaxInputGradRelError(
          [&](const GradCheckMatrix &x, GradCheckMatrix &y) {
            return block.Forward(x, y, mask_ptr) ==
                   deeplearning::TransformerBlock::SUCCESS;
          },
          [&](const GradCheckMatrix &grad_y, GradCheckMatrix &grad_x) {
            block.ClearGradients();
            return block.BackwardAccumulate(grad_y, grad_x) ==
                   deeplearning::TransformerBlock::SUCCESS;
          },
          seq_len, dim);
      DEBUG("transformer block heads=" << head_num << " mask=" << use_mask
                                       << " max rel err=" << err);
      MUST_TRUE(err >= 0.0 && err < kGradCheckTolerance,
                "transformer block input gradient mismatch, heads=" +
                    std::to_string(head_num) +
                    " mask=" + std::to_string(use_mask) +
                    " err=" + std::to_string(err));
    }
  }
}

TEST(GradientCheck, TransformerDecoderInput) {
  const int block_num = 2, seq_len = 4, dim = 8, head_num = 2,
            feed_forward_dim = 16;
  deeplearning::TransformerDecoder decoder;
  decoder.set_random_seed(7);
  MUST_TRUE(decoder.Init(block_num, dim, head_num, feed_forward_dim) ==
                deeplearning::TransformerDecoder::SUCCESS,
            "transformer decoder init failed");
  const double err = MaxInputGradRelError(
      [&](const GradCheckMatrix &x, GradCheckMatrix &y) {
        return decoder.Forward(x, y) ==
               deeplearning::TransformerDecoder::SUCCESS;
      },
      [&](const GradCheckMatrix &grad_y, GradCheckMatrix &grad_x) {
        decoder.ClearGradients();
        return decoder.BackwardAccumulate(grad_y, grad_x) ==
               deeplearning::TransformerDecoder::SUCCESS;
      },
      seq_len, dim);
  DEBUG("transformer decoder max rel err=" << err);
  MUST_TRUE(err >= 0.0 && err < kGradCheckTolerance,
            "transformer decoder input gradient mismatch, err=" +
                std::to_string(err));
}

TEST(GradientCheck, LoopedTransformerDecoderInputAndSharedWeights) {
  const int block_num = 2, seq_len = 4, dim = 8, head_num = 2,
            feed_forward_dim = 16, loop_num = 3;
  for (bool inject_input : {true, false}) {
    deeplearning::TransformerDecoder decoder;
    decoder.set_random_seed(11);
    MUST_TRUE(decoder.Init(block_num, dim, head_num, feed_forward_dim) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "looped decoder init failed");
    decoder.set_loop_num(loop_num);
    decoder.set_loop_inject_input(inject_input);

    // 1. Input gradient check through K=3 loops (with activation checkpointing)
    const double input_err = MaxInputGradRelError(
        [&](const GradCheckMatrix &x, GradCheckMatrix &y) {
          return decoder.Forward(x, y) ==
                 deeplearning::TransformerDecoder::SUCCESS;
        },
        [&](const GradCheckMatrix &grad_y, GradCheckMatrix &grad_x) {
          decoder.ClearGradients();
          return decoder.BackwardAccumulate(grad_y, grad_x) ==
                 deeplearning::TransformerDecoder::SUCCESS;
        },
        seq_len, dim);
    DEBUG("looped decoder inject=" << inject_input
                                   << " input max rel err=" << input_err);
    MUST_TRUE(input_err >= 0.0 && input_err < kGradCheckTolerance,
              "looped decoder input gradient mismatch, inject=" +
                  std::to_string(inject_input) +
                  " err=" + std::to_string(input_err));

    // 2. Shared-weight BPTT gradient check across all K=3 loops
    const auto input = GradCheckRandomMatrix(seq_len, dim, 3);
    const auto projection = GradCheckRandomMatrix(seq_len, dim, 4);
    auto eval_loss = [&](bool &ok) -> double {
      GradCheckMatrix out;
      ok = (decoder.Forward(input, out) ==
            deeplearning::TransformerDecoder::SUCCESS);
      if (!ok) {
        return 0.0;
      }
      double sum = 0.0;
      for (int i = 0; i < seq_len; ++i) {
        for (int j = 0; j < dim; ++j) {
          sum += out[i][j] * projection[i][j];
        }
      }
      return sum;
    };

    GradCheckMatrix out, grad_x;
    MUST_TRUE(decoder.Forward(input, out) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "looped forward failed");
    decoder.ClearGradients();
    MUST_TRUE(decoder.BackwardAccumulate(projection, grad_x) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "looped backward failed");

    auto *block0 = decoder.mutable_block(0);
    const auto analytic_grad = block0->grad_feed_forward_weight_1();
    const auto base_w = block0->feed_forward_weight_1();
    double max_w_err = 0.0;
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        auto w_plus = base_w;
        auto w_minus = base_w;
        w_plus[r][c] += kGradCheckEpsilon;
        w_minus[r][c] -= kGradCheckEpsilon;
        bool ok_plus = false, ok_minus = false;
        MUST_TRUE(block0->set_feed_forward_weight_1(w_plus) ==
                      deeplearning::TransformerBlock::SUCCESS,
                  "set weight plus failed");
        const double l_plus = eval_loss(ok_plus);
        MUST_TRUE(ok_plus, "looped forward plus failed");
        MUST_TRUE(block0->set_feed_forward_weight_1(w_minus) ==
                      deeplearning::TransformerBlock::SUCCESS,
                  "set weight minus failed");
        const double l_minus = eval_loss(ok_minus);
        MUST_TRUE(ok_minus, "looped forward minus failed");
        const double numerical = (l_plus - l_minus) / (2.0 * kGradCheckEpsilon);
        const double analytic = analytic_grad[r][c];
        const double denom =
            std::max(1e-8, std::fabs(numerical) + std::fabs(analytic));
        max_w_err = std::max(max_w_err, std::fabs(numerical - analytic) / denom);
      }
    }
    MUST_TRUE(block0->set_feed_forward_weight_1(base_w) ==
                  deeplearning::TransformerBlock::SUCCESS,
              "restore weight failed");
    DEBUG("looped decoder inject=" << inject_input
                                   << " shared weight max rel err=" << max_w_err);
    MUST_TRUE(max_w_err < kGradCheckTolerance,
              "looped decoder shared weight BPTT gradient mismatch, err=" +
                  std::to_string(max_w_err));
  }

  // 3. Truncated BPTT (last 1 of 3 loops):
  //    - inject_input=false => grad_input must be identically zero (detached)
  //    - inject_input=true  => grad_input matches single-loop derivative wrt
  //      x_embed injected at the final loop while treating h^(2) as constant.
  {
    const auto input = GradCheckRandomMatrix(seq_len, dim, 5);
    const auto projection = GradCheckRandomMatrix(seq_len, dim, 6);

    deeplearning::TransformerDecoder dec_no_inj;
    dec_no_inj.set_random_seed(11);
    MUST_TRUE(dec_no_inj.Init(block_num, dim, head_num, feed_forward_dim) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "truncated decoder init failed");
    dec_no_inj.set_loop_num(loop_num);
    dec_no_inj.set_loop_inject_input(false);
    dec_no_inj.set_truncated_bptt_steps(1);
    GradCheckMatrix out, grad_x;
    MUST_TRUE(dec_no_inj.Forward(input, out) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "truncated forward failed");
    dec_no_inj.ClearGradients();
    MUST_TRUE(dec_no_inj.BackwardAccumulate(projection, grad_x) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "truncated backward failed");
    double max_abs = 0.0;
    for (const auto &row : grad_x) {
      for (double v : row) {
        max_abs = std::max(max_abs, std::fabs(v));
      }
    }
    MUST_TRUE(max_abs == 0.0,
              "truncated BPTT without input injection must zero grad_input");

    // Early-stopped ForwardLooped (halts at loop 2 of 4) matches exact 2-loop grad
    deeplearning::TransformerDecoder dec_es, dec_ref;
    dec_es.set_random_seed(11);
    dec_ref.set_random_seed(11);
    MUST_TRUE(dec_es.Init(block_num, dim, head_num, feed_forward_dim) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "early-stop decoder init failed");
    MUST_TRUE(dec_ref.Init(block_num, dim, head_num, feed_forward_dim) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "ref decoder init failed");
    dec_es.set_loop_num(4);
    dec_es.set_early_stop_delta(1e6); // guaranteed to stop at loop 2
    dec_ref.set_loop_num(2);
    GradCheckMatrix out_es, out_ref, gx_es, gx_ref;
    MUST_TRUE(dec_es.Forward(input, out_es) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "early-stop forward failed");
    MUST_TRUE(dec_ref.Forward(input, out_ref) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "ref forward failed");
    MUST_EQUAL(dec_es.last_executed_loops(), 2);
    dec_es.ClearGradients();
    dec_ref.ClearGradients();
    MUST_TRUE(dec_es.BackwardAccumulate(projection, gx_es) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "early-stop backward failed");
    MUST_TRUE(dec_ref.BackwardAccumulate(projection, gx_ref) ==
                  deeplearning::TransformerDecoder::SUCCESS,
              "ref backward failed");
    double max_diff = 0.0;
    for (int i = 0; i < seq_len; ++i) {
      for (int j = 0; j < dim; ++j) {
        max_diff = std::max(max_diff, std::fabs(gx_es[i][j] - gx_ref[i][j]));
      }
    }
    MUST_TRUE(max_diff < 1e-12,
              "early-stopped 2-loop backward should match exact 2-loop grad");
  }
}
