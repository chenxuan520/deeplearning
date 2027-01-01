#include "transformer_decoder.h"

#include <algorithm>
#include <cmath>

namespace deeplearning {
namespace {

TransformerDecoder::Matrix CreateCausalMask(int sequence_length) {
  TransformerDecoder::Matrix mask(sequence_length,
                                  std::vector<double>(sequence_length, 0));
  for (int i = 0; i < sequence_length; i++) {
    for (int j = 0; j <= i; j++) {
      mask[i][j] = 1.0;
    }
  }
  return mask;
}

double CalcRmsDelta(const TransformerDecoder::Matrix &a,
                    const TransformerDecoder::Matrix &b) {
  if (a.empty() || a.size() != b.size()) {
    return 0.0;
  }
  double sum_sq = 0.0;
  long long count = 0;
  for (size_t i = 0; i < a.size(); i++) {
    for (size_t j = 0; j < a[i].size(); j++) {
      const double diff = a[i][j] - b[i][j];
      sum_sq += diff * diff;
      count++;
    }
  }
  return count > 0 ? std::sqrt(sum_sq / static_cast<double>(count)) : 0.0;
}

void AddMatrixInPlace(TransformerDecoder::Matrix &target,
                      const TransformerDecoder::Matrix &source) {
  for (size_t i = 0; i < target.size(); i++) {
    for (size_t j = 0; j < target[i].size(); j++) {
      target[i][j] += source[i][j];
    }
  }
}

} // namespace

TransformerDecoder::RC TransformerDecoder::Init(int block_num, int model_dim,
                                                int head_num,
                                                int feed_forward_dim) {
  if (is_init_) {
    err_msg_ = "[TransformerDecoder::Init] TransformerDecoder has init";
    return ALREADY_INIT;
  }
  if (block_num < 0 || model_dim <= 0 || head_num <= 0 ||
      feed_forward_dim <= 0) {
    err_msg_ = "[TransformerDecoder::Init] Invalid config";
    return INVALID_DATA;
  }

  block_num_ = block_num;
  model_dim_ = model_dim;
  head_num_ = head_num;
  feed_forward_dim_ = feed_forward_dim;
  blocks_.reserve(block_num_);
  for (int i = 0; i < block_num_; i++) {
    TransformerBlock block;
    block.set_random_seed(rand_seed_ + i);
    if (block.Init(model_dim_, head_num_, feed_forward_dim_) !=
        TransformerBlock::SUCCESS) {
      err_msg_ = block.err_msg();
      return INVALID_DATA;
    }
    blocks_.push_back(block);
  }

  is_init_ = true;
  return SUCCESS;
}

TransformerDecoder::RC
TransformerDecoder::RunBlocksForward(const Matrix &input, Matrix &output,
                                     const Matrix &mask) {
  output = input;
  for (auto &block : blocks_) {
    Matrix block_output;
    if (block.Forward(output, block_output, &mask) !=
        TransformerBlock::SUCCESS) {
      err_msg_ = block.err_msg();
      return INVALID_DATA;
    }
    output = std::move(block_output);
  }
  return SUCCESS;
}

TransformerDecoder::RC
TransformerDecoder::RunBlocksBackwardAccumulate(const Matrix &grad_output,
                                                Matrix &grad_input) {
  grad_input = grad_output;
  for (int i = block_num_ - 1; i >= 0; i--) {
    Matrix block_grad_input;
    if (blocks_[i].BackwardAccumulate(grad_input, block_grad_input) !=
        TransformerBlock::SUCCESS) {
      err_msg_ = blocks_[i].err_msg();
      return INVALID_DATA;
    }
    grad_input = std::move(block_grad_input);
  }
  return SUCCESS;
}

TransformerDecoder::RC TransformerDecoder::Forward(const Matrix &input,
                                                   Matrix &output) {
  return ForwardLooped(input, output, loop_num_, early_stop_delta_);
}

TransformerDecoder::RC TransformerDecoder::ForwardLooped(
    const Matrix &input, Matrix &output, int max_loops,
    double early_stop_delta) {
  if (!is_init_) {
    err_msg_ = "[TransformerDecoder::Forward] TransformerDecoder not init";
    return NOT_INIT;
  }
  if (input.empty() || max_loops < 1) {
    err_msg_ = "[TransformerDecoder::Forward] Invalid data input";
    return INVALID_DATA;
  }
  for (const auto &token : input) {
    if (token.size() != static_cast<size_t>(model_dim_)) {
      err_msg_ = "[TransformerDecoder::Forward] Invalid data input";
      return INVALID_DATA;
    }
  }

  last_executed_loops_ = 0;
  last_loop_inputs_.clear();
  last_loop_outputs_.clear();
  last_loop_deltas_.clear();

  if (block_num_ == 0) {
    output = input;
    last_executed_loops_ = 1;
    last_loop_outputs_.push_back(output);
    last_loop_deltas_.push_back(0.0);
    return SUCCESS;
  }

  const Matrix mask = CreateCausalMask(static_cast<int>(input.size()));
  if (max_loops == 1) {
    auto rc = RunBlocksForward(input, output, mask);
    if (rc != SUCCESS) {
      return rc;
    }
    last_executed_loops_ = 1;
    last_loop_inputs_.push_back(input);
    last_loop_outputs_.push_back(output);
    last_loop_deltas_.push_back(CalcRmsDelta(output, input));
    return SUCCESS;
  }

  last_loop_inputs_.reserve(max_loops);
  last_loop_outputs_.reserve(max_loops);
  last_loop_deltas_.reserve(max_loops);

  Matrix prev_state = input;
  Matrix current_state(input.size(), std::vector<double>(model_dim_, 0.0));
  if (!loop_inject_input_) {
    current_state = input;
  }

  for (int loop = 0; loop < max_loops; loop++) {
    Matrix step_in = current_state;
    if (loop_inject_input_) {
      AddMatrixInPlace(step_in, input);
    }
    Matrix next_state;
    auto rc = RunBlocksForward(step_in, next_state, mask);
    if (rc != SUCCESS) {
      return rc;
    }

    const double delta =
        (loop == 0) ? CalcRmsDelta(next_state, input)
                    : CalcRmsDelta(next_state, prev_state);
    last_loop_inputs_.push_back(std::move(step_in));
    last_loop_outputs_.push_back(next_state);
    last_loop_deltas_.push_back(delta);

    prev_state = next_state;
    current_state = std::move(next_state);

    if (loop >= 1 && early_stop_delta > 0.0 && delta < early_stop_delta) {
      break;
    }
  }

  last_executed_loops_ = static_cast<int>(last_loop_outputs_.size());
  output = last_loop_outputs_.back();
  return SUCCESS;
}

TransformerDecoder::RC
TransformerDecoder::Backward(const Matrix &grad_output, Matrix &grad_input,
                             double learning_rate) {
  ClearGradients();
  auto rc = BackwardAccumulate(grad_output, grad_input);
  if (rc != SUCCESS) {
    return rc;
  }
  ApplyGradient(learning_rate);
  return SUCCESS;
}

TransformerDecoder::RC
TransformerDecoder::BackwardAccumulate(const Matrix &grad_output,
                                       Matrix &grad_input) {
  if (!is_init_) {
    err_msg_ =
        "[TransformerDecoder::BackwardAccumulate] TransformerDecoder not init";
    return NOT_INIT;
  }
  if (grad_output.empty()) {
    err_msg_ = "[TransformerDecoder::BackwardAccumulate] Invalid data input";
    return INVALID_DATA;
  }
  if (block_num_ == 0) {
    grad_input = grad_output;
    return SUCCESS;
  }
  if (last_executed_loops_ <= 1) {
    return RunBlocksBackwardAccumulate(grad_output, grad_input);
  }
  if (static_cast<int>(last_loop_inputs_.size()) != last_executed_loops_) {
    err_msg_ = "[TransformerDecoder::BackwardAccumulate] Missing cached loop "
               "inputs";
    return INVALID_DATA;
  }

  const int seq_len = static_cast<int>(grad_output.size());
  const Matrix mask = CreateCausalMask(seq_len);
  const int stop_loop =
      (truncated_bptt_steps_ > 0 &&
       truncated_bptt_steps_ < last_executed_loops_)
          ? (last_executed_loops_ - truncated_bptt_steps_)
          : 0;

  Matrix grad_h = grad_output;
  Matrix grad_x_embed(seq_len, std::vector<double>(model_dim_, 0.0));

  for (int loop = last_executed_loops_ - 1; loop >= stop_loop; loop--) {
    // Recompute internal activations for earlier loops (activation
    // checkpointing). The final loop's activations are already cached in
    // blocks_ from ForwardLooped.
    if (loop != last_executed_loops_ - 1) {
      Matrix recomputed;
      auto fwd_rc = RunBlocksForward(last_loop_inputs_[loop], recomputed, mask);
      if (fwd_rc != SUCCESS) {
        return fwd_rc;
      }
    }

    Matrix grad_step_in;
    auto bwd_rc = RunBlocksBackwardAccumulate(grad_h, grad_step_in);
    if (bwd_rc != SUCCESS) {
      return bwd_rc;
    }

    if (loop_inject_input_) {
      AddMatrixInPlace(grad_x_embed, grad_step_in);
      grad_h = std::move(grad_step_in);
    } else {
      grad_h = std::move(grad_step_in);
    }
  }

  if (loop_inject_input_) {
    grad_input = std::move(grad_x_embed);
  } else if (stop_loop == 0) {
    grad_input = std::move(grad_h);
  } else {
    grad_input = std::move(grad_x_embed); // zeros when truncated before loop 0
  }
  return SUCCESS;
}

void TransformerDecoder::ApplyGradient(double learning_rate,
                                       double gradient_scale) {
  for (auto &block : blocks_) {
    block.ApplyGradient(learning_rate, gradient_scale);
  }
}

void TransformerDecoder::ClearGradients() {
  for (auto &block : blocks_) {
    block.ClearGradients();
  }
}

void TransformerDecoder::ClearLoopCache() {
  last_executed_loops_ = 0;
  last_loop_inputs_.clear();
  last_loop_outputs_.clear();
  last_loop_deltas_.clear();
}

void TransformerDecoder::AddGradientsFrom(const TransformerDecoder &source) {
  for (int i = 0; i < block_num_; i++) {
    blocks_[i].AddGradientsFrom(source.blocks_[i]);
  }
}

void TransformerDecoder::set_random_seed(int seed) { rand_seed_ = seed; }

void TransformerDecoder::set_use_layer_norm(bool use_layer_norm) {
  for (auto &block : blocks_) {
    block.set_use_layer_norm(use_layer_norm);
  }
}

void TransformerDecoder::set_loop_num(int loop_num) {
  loop_num_ = loop_num < 1 ? 1 : loop_num;
}

void TransformerDecoder::set_loop_inject_input(bool inject_input) {
  loop_inject_input_ = inject_input;
}

void TransformerDecoder::set_truncated_bptt_steps(int steps) {
  truncated_bptt_steps_ = steps < 0 ? 0 : steps;
}

void TransformerDecoder::set_early_stop_delta(double delta) {
  early_stop_delta_ = (!std::isfinite(delta) || delta < 0.0) ? 0.0 : delta;
}

int TransformerDecoder::loop_num() const { return loop_num_; }

bool TransformerDecoder::loop_inject_input() const {
  return loop_inject_input_;
}

int TransformerDecoder::truncated_bptt_steps() const {
  return truncated_bptt_steps_;
}

double TransformerDecoder::early_stop_delta() const {
  return early_stop_delta_;
}

int TransformerDecoder::last_executed_loops() const {
  return last_executed_loops_;
}

const std::vector<TransformerDecoder::Matrix> &
TransformerDecoder::last_loop_outputs() const {
  return last_loop_outputs_;
}

const std::vector<double> &TransformerDecoder::last_loop_deltas() const {
  return last_loop_deltas_;
}

void TransformerDecoder::SetOptimizerHyperParams(double weight_decay,
                                                 double beta1, double beta2) {
  for (auto &block : blocks_) {
    block.SetOptimizerHyperParams(weight_decay, beta1, beta2);
  }
}

TransformerBlock *TransformerDecoder::mutable_block(int index) {
  if (!is_init_ || index < 0 ||
      index >= static_cast<int>(blocks_.size())) {
    return nullptr;
  }
  return &blocks_[index];
}

const std::vector<TransformerBlock> &TransformerDecoder::blocks() const {
  return blocks_;
}

std::string TransformerDecoder::err_msg() { return err_msg_; }

} // namespace deeplearning
