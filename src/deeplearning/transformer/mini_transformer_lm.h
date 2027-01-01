#pragma once

#include "lr_scheduler/lr_scheduler_base.h"
#include "tensor_optimizer.h"
#include "token_embedding.h"
#include "transformer_decoder.h"
#include "transformer_encoder.h"

#include <functional>
#include <random>
#include <string>
#include <vector>

namespace deeplearning {

class MiniTransformerLM {
public:
  using Matrix = std::vector<std::vector<double>>;

  enum BackboneType {
    BACKBONE_ENCODER,
    BACKBONE_DECODER,
  };
  enum AppendBlockMode {
    APPEND_COPY_LAST,
    APPEND_COPY_INDEX,
    APPEND_ZERO_RESIDUAL,
  };

  struct SamplingOption {
    double temperature_ = 1.0;
    int top_k_ = 0;
    double top_p_ = 1.0;
  };

  struct Config {
    int vocab_size_ = 0;
    int model_dim_ = 0;
    int head_num_ = 1;
    int feed_forward_dim_ = 0;
    int block_num_ = 0;
    int rand_seed_ = 0;
    // Maximum number of most-recent tokens fed to the model when predicting the
    // next token during generation. 0 means "no limit". Keeping this aligned
    // with the training window keeps positional encodings in-distribution.
    int max_context_size_ = 0;
    BackboneType backbone_type_ = BACKBONE_ENCODER;
    bool use_positional_encoding_ = true;
    bool scale_embedding_ = true;
    bool use_layer_norm_ = true;
    // Looped Transformer (Decoder-only): loop_num_ == 1 is a standard
    // Transformer; loop_num_ > 1 runs the shared block stack K times in latent
    // space before LM Head.
    int loop_num_ = 1;
    bool loop_inject_input_ = true;
    int truncated_bptt_steps_ = 0; // 0 = full BPTT over all executed loops
    int min_train_loops_ = 0;      // 0 = fixed loop_num_; >0 = random K in [min, loop_num_]
    double early_stop_delta_ = 0.0;
    double block_learning_rate_scale_ = 0.1;
    double weight_decay_ = 0.0;
    double adam_beta2_ = 0.999;
  };

  enum RC {
    SUCCESS,
    INVALID_DATA,
    NOT_INIT,
    ALREADY_INIT,
  };

public:
  RC Init(const Config &config);
  RC Init(int vocab_size, int model_dim, int head_num, int feed_forward_dim,
          int block_num);
  // old_to_new_token_id must contain one unique destination for every old id.
  RC ExpandVocabulary(int new_vocab_size,
                      const std::vector<int> &old_to_new_token_id);
  RC AppendBlock(AppendBlockMode mode, int copy_index = -1);
  // use_causal_mask only applies to the encoder backbone; the decoder backbone
  // is always causal and ignores this flag.
  RC Forward(const std::vector<int> &token_ids, Matrix &logits,
             bool use_causal_mask = true);
  // Looped Transformer Logit Lens: runs up to max_loops recurrent iterations
  // through the shared decoder block stack (stopping early if early_stop_delta
  // > 0 and RMS(h^(k) - h^(k-1)) < early_stop_delta), projecting every loop's
  // hidden state through the LM Head.
  RC ForwardWithLoopTrace(const std::vector<int> &token_ids, int max_loops,
                          std::vector<Matrix> &per_loop_logits,
                          std::vector<double> &per_loop_delta_h,
                          double early_stop_delta = 0.0);
  RC PredictNextToken(const std::vector<int> &token_ids, int &token_id,
                      bool use_causal_mask = true);
  RC SampleNextToken(const std::vector<int> &token_ids, int &token_id,
                     const SamplingOption &option,
                     bool use_causal_mask = true);
  RC Generate(const std::vector<int> &prompt_token_ids, int generate_num,
              std::vector<int> &generated_token_ids,
              bool use_causal_mask = true);
  RC GenerateSample(const std::vector<int> &prompt_token_ids, int generate_num,
                    std::vector<int> &generated_token_ids,
                    const SamplingOption &option,
                    bool use_causal_mask = true);
  // ignore_prefix (optional) holds one entry per sample: the first
  // ignore_prefix[i] positions of sample i contribute neither loss nor
  // gradient (used for answer-only SFT). An empty vector keeps the default
  // behavior where every position is counted.
  RC CalcNextTokenLoss(const std::vector<std::vector<int>> &input_samples,
                       const std::vector<int> &target_tokens,
                       double &average_loss,
                       const std::vector<int> &ignore_prefix = {});
  RC CalcPerplexity(const std::vector<std::vector<int>> &input_samples,
                    const std::vector<int> &target_tokens,
                    double &perplexity,
                    const std::vector<int> &ignore_prefix = {});
  // Trains the model with per-position next-token cross-entropy using Adam
  // (shared with the MLP path). When lr_scheduler != nullptr the base learning
  // rate is taken from lr_scheduler->GetLR(epoch) at the start of each epoch.
  // ignore_prefix (optional): one entry per sample, the first ignore_prefix[i]
  // positions contribute neither loss nor gradient; the remaining positions
  // are averaged (answer-only SFT). Empty vector counts every position.
  RC TrainNextToken(
      const std::vector<std::vector<int>> &input_samples,
      const std::vector<int> &target_tokens,
      std::function<void(int epoch_num, double average_loss, bool &early_stop)>
          each_epoch_call = nullptr,
      int epoch_num = 1, double learning_rate = 0.1,
      LRScheduler *lr_scheduler = nullptr,
      std::function<void(int epoch_num, int finished_sample_num,
                         int sample_num, double average_loss,
                         bool &early_stop)>
          each_sample_call = nullptr,
      const std::vector<int> &ignore_prefix = {});
  RC TrainNextTokenBatch(
      const std::vector<std::vector<int>> &input_samples,
      const std::vector<int> &target_tokens, int batch_size,
      std::function<void(int epoch_num, double average_loss, bool &early_stop)>
          each_epoch_call = nullptr,
      int epoch_num = 1, double learning_rate = 0.1,
      LRScheduler *lr_scheduler = nullptr,
      std::function<void(int epoch_num, int finished_sample_num,
                         int sample_num, double average_loss,
                         bool &early_stop)>
          each_sample_call = nullptr,
      const std::vector<int> &ignore_prefix = {});
  RC TrainNextTokenBatchParallel(
      const std::vector<std::vector<int>> &input_samples,
      const std::vector<int> &target_tokens, int batch_size, int thread_num,
      std::function<void(int epoch_num, double average_loss, bool &early_stop)>
          each_epoch_call = nullptr,
      int epoch_num = 1, double learning_rate = 0.1,
      LRScheduler *lr_scheduler = nullptr,
      std::function<void(int epoch_num, int finished_sample_num,
                         int sample_num, double average_loss,
                         bool &early_stop)>
          each_sample_call = nullptr,
      const std::vector<int> &ignore_prefix = {});

  void set_random_seed(int seed);
  void set_backbone_type(BackboneType backbone_type);
  void set_use_positional_encoding(bool use_positional_encoding);
  void set_scale_embedding(bool scale_embedding);
  void set_use_layer_norm(bool use_layer_norm);
  void set_loop_num(int loop_num);
  void set_loop_inject_input(bool inject_input);
  void set_truncated_bptt_steps(int steps);
  void set_min_train_loops(int min_loops);
  void set_early_stop_delta(double delta);
  void set_max_context_size(int max_context_size);
  void set_block_learning_rate_scale(double scale);
  void set_weight_decay(double weight_decay);
  void set_adam_beta2(double beta2);
  RC set_output_weight(const Matrix &weight);
  RC set_output_bias(const std::vector<double> &bias);

  TokenEmbedding &token_embedding();
  TransformerEncoder &encoder();
  TransformerDecoder &decoder();
  const TokenEmbedding &token_embedding() const;
  const TransformerEncoder &encoder() const;
  const TransformerDecoder &decoder() const;
  int vocab_size() const;
  int model_dim() const;
  int head_num() const;
  int feed_forward_dim() const;
  int block_num() const;
  int rand_seed() const;
  BackboneType backbone_type() const;
  bool use_positional_encoding() const;
  bool scale_embedding() const;
  bool use_layer_norm() const;
  int loop_num() const;
  bool loop_inject_input() const;
  int truncated_bptt_steps() const;
  int min_train_loops() const;
  double early_stop_delta() const;
  int max_context_size() const;
  double block_learning_rate_scale() const;
  double weight_decay() const;
  double adam_beta2() const;
  Config config() const;
  const Matrix &output_weight() const;
  const std::vector<double> &output_bias() const;
  std::string err_msg();

private:
  int SampleActiveTrainLoops();
  RC EmbedSequence(const std::vector<int> &token_ids, Matrix &hidden);
  void ProjectHiddenToLogits(const Matrix &encoded, Matrix &logits) const;
  RC EncodeSequence(const std::vector<int> &token_ids, Matrix &encoded,
                    bool use_causal_mask = true, int active_loops = 0,
                    bool enable_early_stop = true);
  RC CalcNextTokenLogits(const std::vector<int> &token_ids,
                         std::vector<double> &logits,
                         bool use_causal_mask = true);
  RC ValidateOutputWeight(const Matrix &weight, const char *func_name);
  RC BackwardSample(const std::vector<int> &sample, int target_token,
                    int ignore_prefix, double learning_rate,
                    double block_learning_rate, bool accumulate_gradient,
                    int active_loops, double &loss_sum, long long &loss_count);
  void ApplyAccumulatedGradients(double learning_rate,
                                 double block_learning_rate,
                                 double gradient_scale);
  void ClearAccumulatedGradients();
  void AddAccumulatedGradientsFrom(const MiniTransformerLM &source);
  RC BackwardBatchParallel(const std::vector<std::vector<int>> &input_samples,
                           const std::vector<int> &target_tokens,
                           const std::vector<int> &order, int begin, int end,
                           int thread_num, double learning_rate,
                           double block_learning_rate, int active_loops,
                           double &loss_sum, long long &loss_count,
                           const std::vector<int> &ignore_prefix);

private:
  int vocab_size_ = 0;
  int model_dim_ = 0;
  int head_num_ = 0;
  int feed_forward_dim_ = 0;
  int block_num_ = 0;
  int rand_seed_ = 0;
  int max_context_size_ = 0;
  BackboneType backbone_type_ = BACKBONE_ENCODER;
  bool use_positional_encoding_ = true;
  bool scale_embedding_ = true;
  bool use_layer_norm_ = true;
  int loop_num_ = 1;
  bool loop_inject_input_ = true;
  int truncated_bptt_steps_ = 0;
  int min_train_loops_ = 0;
  double early_stop_delta_ = 0.0;
  // Extra learning-rate multiplier for the Transformer blocks. Adam already
  // normalizes per-parameter step sizes, so this defaults to 1.0 (off); it is
  // kept only as an optional knob and is still persisted for compatibility.
  double block_learning_rate_scale_ = 1.0;
  double weight_decay_ = 0.0;
  double adam_beta2_ = 0.999;
  Matrix output_weight_;
  std::vector<double> output_bias_;
  Matrix grad_output_weight_;
  std::vector<double> grad_output_bias_;
  Matrix grad_embedding_;
  TokenEmbedding token_embedding_;
  TransformerEncoder encoder_;
  TransformerDecoder decoder_;
  TensorOptimizer output_weight_optimizer_;
  TensorOptimizer output_bias_optimizer_;
  TensorOptimizer embedding_optimizer_;
  std::mt19937 train_rng_;
  std::mt19937 sample_rng_;
  std::string err_msg_;
  bool is_init_ = false;
};

} // namespace deeplearning
