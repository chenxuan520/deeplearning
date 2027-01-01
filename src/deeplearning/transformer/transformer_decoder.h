#pragma once

#include "transformer_block.h"

#include <string>
#include <vector>

namespace deeplearning {

class MiniTransformerLM;

class TransformerDecoder {
public:
  using Matrix = std::vector<std::vector<double>>;

  enum RC {
    SUCCESS,
    INVALID_DATA,
    NOT_INIT,
    ALREADY_INIT,
  };

public:
  RC Init(int block_num, int model_dim, int head_num, int feed_forward_dim);
  RC Forward(const Matrix &input, Matrix &output);
  // Runs up to max_loops recurrent iterations through the shared block stack
  // (using early_stop_delta > 0 to stop early once RMS(h^(k) - h^(k-1)) drops
  // below the threshold). Records per-loop hidden states and deltas.
  RC ForwardLooped(const Matrix &input, Matrix &output, int max_loops,
                   double early_stop_delta = 0.0);
  RC Backward(const Matrix &grad_output, Matrix &grad_input,
              double learning_rate);
  RC BackwardAccumulate(const Matrix &grad_output, Matrix &grad_input);
  void ApplyGradient(double learning_rate, double gradient_scale = 1.0);
  void ClearGradients();
  void ClearLoopCache();

  void set_random_seed(int seed);
  void set_use_layer_norm(bool use_layer_norm);
  // Looped Transformer settings:
  // - loop_num >= 1: number of recurrent passes through the shared blocks_
  //   (1 = standard TransformerDecoder, >1 = Looped Transformer).
  // - loop_inject_input: if true, each loop computes
  //   h^(k+1) = Blocks(h^(k) + x_embed) with h^(0) = 0; if false,
  //   h^(k+1) = Blocks(h^(k)) with h^(0) = x_embed.
  // - truncated_bptt_steps: 0 = full BPTT over all executed loops; m > 0 =
  //   only backpropagate through the last m loops.
  // - early_stop_delta: > 0 enables convergence early stopping in Forward once
  //   k >= 1 and RMS(h^(k+1) - h^(k)) < early_stop_delta.
  void set_loop_num(int loop_num);
  void set_loop_inject_input(bool inject_input);
  void set_truncated_bptt_steps(int steps);
  void set_early_stop_delta(double delta);
  int loop_num() const;
  bool loop_inject_input() const;
  int truncated_bptt_steps() const;
  double early_stop_delta() const;
  int last_executed_loops() const;
  const std::vector<Matrix> &last_loop_outputs() const;
  const std::vector<double> &last_loop_deltas() const;
  void SetOptimizerHyperParams(double weight_decay, double beta1 = 0.9,
                               double beta2 = 0.999);
  TransformerBlock *mutable_block(int index);
  const std::vector<TransformerBlock> &blocks() const;
  std::string err_msg();

private:
  RC RunBlocksForward(const Matrix &input, Matrix &output, const Matrix &mask);
  RC RunBlocksBackwardAccumulate(const Matrix &grad_output, Matrix &grad_input);
  void AddGradientsFrom(const TransformerDecoder &source);

  friend class MiniTransformerLM;

  int block_num_ = 0;
  int model_dim_ = 0;
  int head_num_ = 0;
  int feed_forward_dim_ = 0;
  int rand_seed_ = 0;
  int loop_num_ = 1;
  bool loop_inject_input_ = true;
  int truncated_bptt_steps_ = 0;
  double early_stop_delta_ = 0.0;
  int last_executed_loops_ = 0;
  std::vector<Matrix> last_loop_inputs_;
  std::vector<Matrix> last_loop_outputs_;
  std::vector<double> last_loop_deltas_;
  std::vector<TransformerBlock> blocks_;
  std::string err_msg_;
  bool is_init_ = false;
};

} // namespace deeplearning
