#pragma once

#include "test.h"
#include "transformer/character_tokenizer.h"
#include "transformer/character_dataset.h"
#include "transformer/layer_norm.h"
#include "transformer/mini_transformer_lm.h"
#include "transformer/mini_transformer_lm_loader.h"
#include "transformer/positional_encoding.h"
#include "transformer/self_attention.h"
#include "transformer/token_embedding.h"
#include "transformer/transformer_block.h"
#include "transformer/transformer_decoder.h"
#include "transformer/transformer_encoder.h"
#include "transformer/utf8_char_tokenizer.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <vector>

using namespace std;
using namespace deeplearning;

namespace {

bool NearlyEqual(double lhs, double rhs, double eps = 1e-6) {
  return std::fabs(lhs - rhs) <= eps;
}

vector<vector<double>> IdentityMatrix(int dim) {
  vector<vector<double>> matrix(dim, vector<double>(dim, 0));
  for (int i = 0; i < dim; i++) {
    matrix[i][i] = 1.0;
  }
  return matrix;
}

double RowMean(const vector<double> &row) {
  double sum = 0;
  for (double value : row) {
    sum += value;
  }
  return sum / row.size();
}

double RowVariance(const vector<double> &row) {
  double mean = RowMean(row);
  double variance = 0;
  for (double value : row) {
    double diff = value - mean;
    variance += diff * diff;
  }
  return variance / row.size();
}

} // namespace

TEST(PositionalEncoding, ApplySinusoidalEncoding) {
  vector<vector<double>> sequence = {{0.0, 0.0, 0.0, 0.0},
                                     {0.0, 0.0, 0.0, 0.0}};
  MUST_TRUE(PositionalEncoding::Apply(sequence), "apply encoding failed");

  MUST_TRUE(NearlyEqual(sequence[0][0], 0.0), "position 0 dim 0 mismatch");
  MUST_TRUE(NearlyEqual(sequence[0][1], 1.0), "position 0 dim 1 mismatch");
  MUST_TRUE(NearlyEqual(sequence[0][2], 0.0), "position 0 dim 2 mismatch");
  MUST_TRUE(NearlyEqual(sequence[0][3], 1.0), "position 0 dim 3 mismatch");

  MUST_TRUE(NearlyEqual(sequence[1][0], std::sin(1.0)),
            "position 1 dim 0 mismatch");
  MUST_TRUE(NearlyEqual(sequence[1][1], std::cos(1.0)),
            "position 1 dim 1 mismatch");
}

TEST(LayerNorm, NormalizeEachToken) {
  LayerNorm layer_norm;
  MUST_EQUAL(layer_norm.Init(3), LayerNorm::SUCCESS);

  vector<vector<double>> input = {{1.0, 2.0, 3.0}, {2.0, 4.0, 6.0}};
  vector<vector<double>> output;
  MUST_EQUAL(layer_norm.Forward(input, output), LayerNorm::SUCCESS);

  MUST_TRUE(NearlyEqual(RowMean(output[0]), 0.0, 1e-5), "row 0 mean mismatch");
  MUST_TRUE(NearlyEqual(RowMean(output[1]), 0.0, 1e-5), "row 1 mean mismatch");
  MUST_TRUE(NearlyEqual(RowVariance(output[0]), 1.0, 1e-4),
            "row 0 variance mismatch");
  MUST_TRUE(NearlyEqual(RowVariance(output[1]), 1.0, 1e-4),
            "row 1 variance mismatch");
}

TEST(SelfAttention, ForwardWithCausalMask) {
  SelfAttention attention;
  attention.set_random_seed(0);
  MUST_EQUAL(attention.Init(2, 1), SelfAttention::SUCCESS);
  MUST_EQUAL(attention.set_query_weight(IdentityMatrix(2)),
             SelfAttention::SUCCESS);
  MUST_EQUAL(attention.set_key_weight(IdentityMatrix(2)),
             SelfAttention::SUCCESS);
  MUST_EQUAL(attention.set_value_weight(IdentityMatrix(2)),
             SelfAttention::SUCCESS);
  MUST_EQUAL(attention.set_output_weight(IdentityMatrix(2)),
             SelfAttention::SUCCESS);

  vector<vector<double>> input = {{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}};
  vector<vector<double>> mask = {{1.0, 0.0, 0.0},
                                 {1.0, 1.0, 0.0},
                                 {1.0, 1.0, 1.0}};
  vector<vector<double>> output;
  MUST_EQUAL(attention.Forward(input, output, &mask), SelfAttention::SUCCESS);

  const double scale = std::sqrt(2.0);
  const double expected_w0 = std::exp(0.0);
  const double expected_w1 = std::exp(1.0 / scale);
  const double expected_sum = expected_w0 + expected_w1;

  MUST_TRUE(NearlyEqual(output[0][0], 1.0), "token 0 dim 0 mismatch");
  MUST_TRUE(NearlyEqual(output[0][1], 0.0), "token 0 dim 1 mismatch");
  MUST_TRUE(NearlyEqual(output[1][0], expected_w0 / expected_sum, 1e-6),
            "token 1 dim 0 mismatch");
  MUST_TRUE(NearlyEqual(output[1][1], expected_w1 / expected_sum, 1e-6),
            "token 1 dim 1 mismatch");
}

TEST(TransformerBlock, ForwardSingleTokenSequence) {
  TransformerBlock block;
  block.set_random_seed(0);
  MUST_EQUAL(block.Init(2, 1, 4), TransformerBlock::SUCCESS);
  MUST_EQUAL(block.self_attention().set_query_weight(IdentityMatrix(2)),
             SelfAttention::SUCCESS);
  MUST_EQUAL(block.self_attention().set_key_weight(IdentityMatrix(2)),
             SelfAttention::SUCCESS);
  MUST_EQUAL(block.self_attention().set_value_weight(IdentityMatrix(2)),
             SelfAttention::SUCCESS);
  MUST_EQUAL(block.self_attention().set_output_weight(IdentityMatrix(2)),
             SelfAttention::SUCCESS);

  MUST_EQUAL(block.set_feed_forward_weight_1(vector<vector<double>>(4, vector<double>(2, 0.0))),
             TransformerBlock::SUCCESS);
  MUST_EQUAL(block.set_feed_forward_bias_1(vector<double>(4, 0.0)),
             TransformerBlock::SUCCESS);
  MUST_EQUAL(block.set_feed_forward_weight_2(vector<vector<double>>(2, vector<double>(4, 0.0))),
             TransformerBlock::SUCCESS);
  MUST_EQUAL(block.set_feed_forward_bias_2(vector<double>(2, 0.0)),
             TransformerBlock::SUCCESS);

  vector<vector<double>> input = {{1.0, 2.0}};
  vector<vector<double>> output;
  MUST_EQUAL(block.Forward(input, output), TransformerBlock::SUCCESS);

  MUST_EQUAL(output.size(), 1);
  MUST_EQUAL(output[0].size(), 2);
  MUST_TRUE(std::isfinite(output[0][0]), "output[0][0] not finite");
  MUST_TRUE(std::isfinite(output[0][1]), "output[0][1] not finite");
  MUST_TRUE(NearlyEqual(output[0][0], -1.0, 1e-3), "output dim 0 mismatch");
  MUST_TRUE(NearlyEqual(output[0][1], 1.0, 1e-3), "output dim 1 mismatch");
}

TEST(TokenEmbedding, EncodeTokenIds) {
  TokenEmbedding embedding;
  embedding.set_random_seed(0);
  MUST_EQUAL(embedding.Init(3, 2), TokenEmbedding::SUCCESS);
  MUST_EQUAL(embedding.set_embedding_table({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}),
             TokenEmbedding::SUCCESS);

  vector<vector<double>> output;
  MUST_EQUAL(embedding.Encode({2, 0, 1}, output), TokenEmbedding::SUCCESS);
  MUST_EQUAL(output.size(), 3);
  MUST_TRUE(NearlyEqual(output[0][0], 1.0), "token 2 dim 0 mismatch");
  MUST_TRUE(NearlyEqual(output[0][1], 1.0), "token 2 dim 1 mismatch");
  MUST_TRUE(NearlyEqual(output[1][0], 1.0), "token 0 dim 0 mismatch");
  MUST_TRUE(NearlyEqual(output[1][1], 0.0), "token 0 dim 1 mismatch");
}

TEST(TransformerEncoder, ZeroBlockIsPassThrough) {
  TransformerEncoder encoder;
  MUST_EQUAL(encoder.Init(0, 2, 1, 4), TransformerEncoder::SUCCESS);

  vector<vector<double>> input = {{1.0, 2.0}, {3.0, 4.0}};
  vector<vector<double>> output;
  MUST_EQUAL(encoder.Forward(input, output), TransformerEncoder::SUCCESS);
  MUST_EQUAL(output.size(), input.size());
  MUST_TRUE(NearlyEqual(output[1][0], 3.0), "pass through mismatch");
  MUST_TRUE(NearlyEqual(output[1][1], 4.0), "pass through mismatch");
}

TEST(TransformerDecoder, ZeroBlockIsPassThrough) {
  TransformerDecoder decoder;
  MUST_EQUAL(decoder.Init(0, 2, 1, 4), TransformerDecoder::SUCCESS);

  vector<vector<double>> input = {{1.0, 2.0}, {3.0, 4.0}};
  vector<vector<double>> output;
  MUST_EQUAL(decoder.Forward(input, output), TransformerDecoder::SUCCESS);
  MUST_EQUAL(output.size(), input.size());
  MUST_TRUE(NearlyEqual(output[0][0], 1.0), "pass through mismatch");
  MUST_TRUE(NearlyEqual(output[1][1], 4.0), "pass through mismatch");
}

TEST(CharacterTokenizer, EncodeDecodeRoundTrip) {
  CharacterTokenizer tokenizer;
  MUST_EQUAL(tokenizer.Init("abc "), CharacterTokenizer::SUCCESS);

  vector<int> token_ids;
  MUST_EQUAL(tokenizer.Encode("cab", token_ids), CharacterTokenizer::SUCCESS);
  MUST_EQUAL(token_ids.size(), 3);
  MUST_EQUAL(token_ids[0], 2);
  MUST_EQUAL(token_ids[1], 0);
  MUST_EQUAL(token_ids[2], 1);

  string decoded;
  MUST_EQUAL(tokenizer.Decode(token_ids, decoded), CharacterTokenizer::SUCCESS);
  MUST_TRUE(decoded == "cab", "decode mismatch");
}

TEST(Utf8CharTokenizer, EncodeDecodeUnicodeRoundTrip) {
  const string ni("\xE4\xBD\xA0");
  const string hao("\xE5\xA5\xBD");
  const string text = ni + hao + "a" + ni;
  auto vocabulary = Utf8CharTokenizer::BuildVocabularyFromText(text);
  MUST_EQUAL(vocabulary.size(), 3);
  MUST_TRUE(vocabulary[0] == ni, "first utf8 token mismatch");
  MUST_TRUE(vocabulary[1] == hao, "second utf8 token mismatch");
  MUST_TRUE(vocabulary[2] == "a", "third utf8 token mismatch");

  Utf8CharTokenizer tokenizer;
  MUST_EQUAL(tokenizer.Init(vocabulary), Utf8CharTokenizer::SUCCESS);

  vector<int> token_ids;
  MUST_EQUAL(tokenizer.Encode(text, token_ids), Utf8CharTokenizer::SUCCESS);
  MUST_EQUAL(token_ids.size(), 4);
  MUST_EQUAL(token_ids[0], 0);
  MUST_EQUAL(token_ids[1], 1);
  MUST_EQUAL(token_ids[2], 2);
  MUST_EQUAL(token_ids[3], 0);

  string decoded;
  MUST_EQUAL(tokenizer.Decode(token_ids, decoded), Utf8CharTokenizer::SUCCESS);
  MUST_TRUE(decoded == text, "utf8 decode mismatch");
  MUST_EQUAL(tokenizer.Lookup(hao), 1);
}

TEST(Utf8CharTokenizer, RejectInvalidUtf8) {
  vector<string> tokens;
  MUST_TRUE(!Utf8CharTokenizer::SplitUtf8(string("\xE4\xBD", 2), tokens),
            "truncated utf8 should fail");

  Utf8CharTokenizer tokenizer;
  MUST_EQUAL(tokenizer.Init({string("\xE4\xBD\xA0")}),
             Utf8CharTokenizer::SUCCESS);
  vector<int> token_ids;
  MUST_EQUAL(tokenizer.Encode(string("\xE4\xBD", 2), token_ids),
             Utf8CharTokenizer::INVALID_DATA);
}

TEST(CharacterDataset, BuildNextTokenSamples) {
  CharacterDataset dataset;
  MUST_EQUAL(dataset.Init({0, 1, 2, 0, 1}, 3), CharacterDataset::SUCCESS);

  vector<vector<int>> input_samples;
  vector<int> target_tokens;
  MUST_EQUAL(dataset.BuildNextTokenSamples(input_samples, target_tokens),
             CharacterDataset::SUCCESS);
  MUST_EQUAL(dataset.sample_size(), 2);
  MUST_EQUAL(input_samples.size(), 2);
  MUST_EQUAL(target_tokens.size(), 2);
  MUST_EQUAL(input_samples[0][0], 0);
  MUST_EQUAL(input_samples[0][1], 1);
  MUST_EQUAL(input_samples[0][2], 2);
  MUST_EQUAL(target_tokens[0], 0);
  MUST_EQUAL(target_tokens[1], 1);
}

TEST(MiniTransformerLM, PredictConfiguredNextToken) {
  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(false);
  MUST_EQUAL(model.Init(3, 3, 1, 6, 0), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.token_embedding().set_embedding_table(IdentityMatrix(3)),
             TokenEmbedding::SUCCESS);
  MUST_EQUAL(model.set_output_weight({{0.0, 0.0, 1.0},
                                      {1.0, 0.0, 0.0},
                                      {0.0, 1.0, 0.0}}),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.set_output_bias(vector<double>(3, 0.0)),
             MiniTransformerLM::SUCCESS);

  int next_token_id = -1;
  MUST_EQUAL(model.PredictNextToken({0, 1}, next_token_id),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(next_token_id, 2);

  MiniTransformerLM::Matrix logits;
  MUST_EQUAL(model.Forward({0, 1, 2}, logits), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(logits.size(), 3);
  MUST_EQUAL(logits[2].size(), 3);
  MUST_TRUE(logits[2][0] > logits[2][1], "logit order mismatch");
  MUST_TRUE(logits[2][0] > logits[2][2], "logit order mismatch");
}

TEST(MiniTransformerLM, GenerateConfiguredSequence) {
  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(false);
  MUST_EQUAL(model.Init(3, 3, 1, 6, 0), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.token_embedding().set_embedding_table(IdentityMatrix(3)),
             TokenEmbedding::SUCCESS);
  MUST_EQUAL(model.set_output_weight({{0.0, 0.0, 1.0},
                                      {1.0, 0.0, 0.0},
                                      {0.0, 1.0, 0.0}}),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.set_output_bias(vector<double>(3, 0.0)),
             MiniTransformerLM::SUCCESS);

  vector<int> generated_token_ids;
  MUST_EQUAL(model.Generate({0, 1}, 6, generated_token_ids),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(generated_token_ids.size(), 8);
  MUST_EQUAL(generated_token_ids[0], 0);
  MUST_EQUAL(generated_token_ids[1], 1);
  MUST_EQUAL(generated_token_ids[2], 2);
  MUST_EQUAL(generated_token_ids[3], 0);
  MUST_EQUAL(generated_token_ids[4], 1);
  MUST_EQUAL(generated_token_ids[5], 2);
  MUST_EQUAL(generated_token_ids[6], 0);
  MUST_EQUAL(generated_token_ids[7], 1);
}

TEST(MiniTransformerLM, SampleTopKOneMatchesGreedy) {
  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(false);
  MUST_EQUAL(model.Init(3, 3, 1, 6, 0), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.token_embedding().set_embedding_table(IdentityMatrix(3)),
             TokenEmbedding::SUCCESS);
  MUST_EQUAL(model.set_output_weight({{0.0, 0.0, 1.0},
                                      {1.0, 0.0, 0.0},
                                      {0.0, 1.0, 0.0}}),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.set_output_bias(vector<double>(3, 0.0)),
             MiniTransformerLM::SUCCESS);

  MiniTransformerLM::SamplingOption option;
  option.top_k_ = 1;

  vector<int> greedy_generated_token_ids;
  MUST_EQUAL(model.Generate({0, 1}, 6, greedy_generated_token_ids),
             MiniTransformerLM::SUCCESS);
  vector<int> sampled_generated_token_ids;
  MUST_EQUAL(model.GenerateSample({0, 1}, 6, sampled_generated_token_ids, option),
             MiniTransformerLM::SUCCESS);

  MUST_EQUAL(sampled_generated_token_ids.size(), greedy_generated_token_ids.size());
  for (int i = 0; i < static_cast<int>(greedy_generated_token_ids.size());
       i++) {
    MUST_EQUAL(sampled_generated_token_ids[i], greedy_generated_token_ids[i]);
  }
}

TEST(MiniTransformerLM, RejectInvalidSamplingOption) {
  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(false);
  MUST_EQUAL(model.Init(3, 3, 1, 6, 0), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.token_embedding().set_embedding_table(IdentityMatrix(3)),
             TokenEmbedding::SUCCESS);

  MiniTransformerLM::SamplingOption option;
  option.temperature_ = 0;

  int token_id = -1;
  MUST_EQUAL(model.SampleNextToken({0, 1}, token_id, option),
             MiniTransformerLM::INVALID_DATA);
}

TEST(MiniTransformerLM, CalcNextTokenLossUsesEveryPosition) {
  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(false);
  MUST_EQUAL(model.Init(3, 3, 1, 6, 0), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.token_embedding().set_embedding_table(IdentityMatrix(3)),
             TokenEmbedding::SUCCESS);
  MUST_EQUAL(model.set_output_weight(IdentityMatrix(3)),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.set_output_bias({0.0, 1.0, 2.0}),
             MiniTransformerLM::SUCCESS);

  double average_loss = 0.0;
  MUST_EQUAL(model.CalcNextTokenLoss({{0, 1}}, {2}, average_loss),
             MiniTransformerLM::SUCCESS);

  const double pos0_loss =
      std::log(std::exp(1.0) + std::exp(1.0) + std::exp(2.0)) - 1.0;
  const double pos1_loss =
      std::log(std::exp(0.0) + std::exp(2.0) + std::exp(2.0)) - 2.0;
  MUST_TRUE(NearlyEqual(average_loss, (pos0_loss + pos1_loss) / 2.0, 1e-9),
            "loss should average every next-token position");
}

TEST(MiniTransformerLM, CalcNextTokenLossIgnoresPrefix) {
  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(false);
  MUST_EQUAL(model.Init(3, 3, 1, 6, 0), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.token_embedding().set_embedding_table(IdentityMatrix(3)),
             TokenEmbedding::SUCCESS);
  MUST_EQUAL(model.set_output_weight(IdentityMatrix(3)),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.set_output_bias({0.0, 1.0, 2.0}),
             MiniTransformerLM::SUCCESS);

  // Same setup as CalcNextTokenLossUsesEveryPosition: ignoring the first
  // position must leave exactly the position-1 cross-entropy.
  double masked_loss = 0.0;
  MUST_EQUAL(model.CalcNextTokenLoss({{0, 1}}, {2}, masked_loss, {1}),
             MiniTransformerLM::SUCCESS);
  const double pos1_loss =
      std::log(std::exp(0.0) + std::exp(2.0) + std::exp(2.0)) - 2.0;
  MUST_TRUE(NearlyEqual(masked_loss, pos1_loss, 1e-9),
            "masked loss should only count unmasked positions");

  double explicit_zero_loss = 0.0;
  MUST_EQUAL(model.CalcNextTokenLoss({{0, 1}}, {2}, explicit_zero_loss, {0}),
             MiniTransformerLM::SUCCESS);
  double default_loss = 0.0;
  MUST_EQUAL(model.CalcNextTokenLoss({{0, 1}}, {2}, default_loss),
             MiniTransformerLM::SUCCESS);
  MUST_TRUE(NearlyEqual(explicit_zero_loss, default_loss, 1e-12),
            "prefix 0 should match the unmasked default");
}

TEST(MiniTransformerLM, RejectInvalidIgnorePrefix) {
  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(false);
  MUST_EQUAL(model.Init(3, 3, 1, 6, 0), MiniTransformerLM::SUCCESS);

  double average_loss = 0.0;
  MUST_EQUAL(model.CalcNextTokenLoss({{0, 1}}, {2}, average_loss, {1, 0}),
             MiniTransformerLM::INVALID_DATA);
  // prefix == sample length would leave no counted position.
  MUST_EQUAL(model.CalcNextTokenLoss({{0, 1}}, {2}, average_loss, {2}),
             MiniTransformerLM::INVALID_DATA);
  MUST_EQUAL(model.TrainNextToken({{0, 1}}, {2}, nullptr, 1, 0.1, nullptr,
                                  nullptr, {2}),
             MiniTransformerLM::INVALID_DATA);
}

TEST(MiniTransformerLM, IgnoredPrefixContributesNoGradient) {
  // A masked 2-token sample and a 1-token sample holding only the counted
  // position must produce the same parameter update. With block_num == 0,
  // identity embeddings and no positional encoding, position 1 of the first
  // sample is exactly the single position of the second, so any gradient
  // leaked from the masked position would desynchronize the two models.
  MiniTransformerLM masked_model;
  masked_model.set_random_seed(0);
  masked_model.set_use_positional_encoding(false);
  masked_model.set_scale_embedding(false);
  MUST_EQUAL(masked_model.Init(3, 3, 1, 6, 0), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(masked_model.token_embedding().set_embedding_table(
                 IdentityMatrix(3)),
             TokenEmbedding::SUCCESS);
  MUST_EQUAL(masked_model.set_output_weight(IdentityMatrix(3)),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(masked_model.set_output_bias({0.0, 1.0, 2.0}),
             MiniTransformerLM::SUCCESS);

  MiniTransformerLM counted_model;
  counted_model.set_random_seed(0);
  counted_model.set_use_positional_encoding(false);
  counted_model.set_scale_embedding(false);
  MUST_EQUAL(counted_model.Init(3, 3, 1, 6, 0), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(counted_model.token_embedding().set_embedding_table(
                 IdentityMatrix(3)),
             TokenEmbedding::SUCCESS);
  MUST_EQUAL(counted_model.set_output_weight(IdentityMatrix(3)),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(counted_model.set_output_bias({0.0, 1.0, 2.0}),
             MiniTransformerLM::SUCCESS);

  MUST_EQUAL(masked_model.TrainNextToken({{0, 1}}, {2}, nullptr, 1, 0.1,
                                         nullptr, nullptr, {1}),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(counted_model.TrainNextToken({{1}}, {2}, nullptr, 1, 0.1),
             MiniTransformerLM::SUCCESS);

  // Probe both models on a sample exercising the masked position's token;
  // identical updates imply identical losses everywhere.
  double masked_probe = 0.0;
  double counted_probe = 0.0;
  MUST_EQUAL(masked_model.CalcNextTokenLoss({{0, 1, 0}}, {1}, masked_probe),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(counted_model.CalcNextTokenLoss({{0, 1, 0}}, {1}, counted_probe),
             MiniTransformerLM::SUCCESS);
  MUST_TRUE(NearlyEqual(masked_probe, counted_probe, 1e-9),
            "ignored prefix should contribute no gradient to the update");
}

TEST(MiniTransformerLM, TrainReportsMaskedLoss) {
  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(false);
  MUST_EQUAL(model.Init(3, 3, 1, 6, 0), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.token_embedding().set_embedding_table(IdentityMatrix(3)),
             TokenEmbedding::SUCCESS);
  MUST_EQUAL(model.set_output_weight(IdentityMatrix(3)),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.set_output_bias({0.0, 1.0, 2.0}),
             MiniTransformerLM::SUCCESS);

  // The first sample callback fires before any other update, so its reported
  // average loss must equal the masked cross-entropy of the initial model.
  double first_reported_loss = -1.0;
  auto sample_call = [&](int, int finished, int, double average_loss,
                         bool &) {
    if (finished == 1) {
      first_reported_loss = average_loss;
    }
  };
  MUST_EQUAL(model.TrainNextToken({{0, 1}}, {2}, nullptr, 1, 0.001, nullptr,
                                  sample_call, {1}),
             MiniTransformerLM::SUCCESS);
  const double pos1_loss =
      std::log(std::exp(0.0) + std::exp(2.0) + std::exp(2.0)) - 2.0;
  MUST_TRUE(NearlyEqual(first_reported_loss, pos1_loss, 1e-9),
            "training should report the masked loss");
}

TEST(MiniTransformerLM, TrainAndReloadCharacterModel) {
  const string corpus = "abcabcabcabcabcabc";
  CharacterTokenizer tokenizer;
  MUST_EQUAL(tokenizer.Init(CharacterTokenizer::BuildVocabularyFromText(corpus)),
             CharacterTokenizer::SUCCESS);

  vector<int> corpus_token_ids;
  MUST_EQUAL(tokenizer.Encode(corpus, corpus_token_ids),
             CharacterTokenizer::SUCCESS);

  CharacterDataset dataset;
  MUST_EQUAL(dataset.Init(corpus_token_ids, 2), CharacterDataset::SUCCESS);

  vector<vector<int>> input_samples;
  vector<int> target_tokens;
  MUST_EQUAL(dataset.BuildNextTokenSamples(input_samples, target_tokens),
             CharacterDataset::SUCCESS);

  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(true);
  MUST_EQUAL(model.Init(tokenizer.vocab_size(), 6, 1, 12, 0),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.TrainNextToken(input_samples, target_tokens, nullptr, 250, 0.1),
             MiniTransformerLM::SUCCESS);

  vector<int> prompt_token_ids;
  MUST_EQUAL(tokenizer.Encode("ab", prompt_token_ids),
             CharacterTokenizer::SUCCESS);

  vector<int> generated_token_ids;
  MUST_EQUAL(model.Generate(prompt_token_ids, 6, generated_token_ids),
             MiniTransformerLM::SUCCESS);
  string generated_text;
  MUST_EQUAL(tokenizer.Decode(generated_token_ids, generated_text),
             CharacterTokenizer::SUCCESS);
  MUST_TRUE(generated_text == "abcabcab", "trained generation mismatch");

  const string filename = "mini_transformer_lm_test.param";
  DEFER([=]() { remove(filename.c_str()); });
  MUST_EQUAL(MiniTransformerLMLoader::ExportModelToFile(model, filename),
             MiniTransformerLMLoader::SUCCESS);

  MiniTransformerLM loaded_model;
  MUST_EQUAL(MiniTransformerLMLoader::ImportModelFromFile(loaded_model, filename),
             MiniTransformerLMLoader::SUCCESS);

  vector<int> loaded_generated_token_ids;
  MUST_EQUAL(loaded_model.Generate(prompt_token_ids, 6, loaded_generated_token_ids),
             MiniTransformerLM::SUCCESS);
  string loaded_generated_text;
  MUST_EQUAL(tokenizer.Decode(loaded_generated_token_ids, loaded_generated_text),
             CharacterTokenizer::SUCCESS);
  MUST_TRUE(loaded_generated_text == generated_text,
            "reload generation mismatch");
}

TEST(MiniTransformerLM, TrainBatchCharacterModel) {
  const string corpus = "abcabcabcabcabcabc";
  CharacterTokenizer tokenizer;
  MUST_EQUAL(tokenizer.Init(CharacterTokenizer::BuildVocabularyFromText(corpus)),
             CharacterTokenizer::SUCCESS);

  vector<int> corpus_token_ids;
  MUST_EQUAL(tokenizer.Encode(corpus, corpus_token_ids),
             CharacterTokenizer::SUCCESS);

  CharacterDataset dataset;
  MUST_EQUAL(dataset.Init(corpus_token_ids, 2), CharacterDataset::SUCCESS);

  vector<vector<int>> input_samples;
  vector<int> target_tokens;
  MUST_EQUAL(dataset.BuildNextTokenSamples(input_samples, target_tokens),
             CharacterDataset::SUCCESS);

  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(true);
  MUST_EQUAL(model.Init(tokenizer.vocab_size(), 6, 1, 12, 0),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.TrainNextTokenBatch(input_samples, target_tokens, 4, nullptr,
                                       250, 0.1),
             MiniTransformerLM::SUCCESS);

  double average_loss = 0.0;
  MUST_EQUAL(model.CalcNextTokenLoss(input_samples, target_tokens, average_loss),
             MiniTransformerLM::SUCCESS);
  MUST_TRUE(average_loss < 0.1, "batch trained loss too high");

  vector<int> prompt_token_ids;
  MUST_EQUAL(tokenizer.Encode("ab", prompt_token_ids),
             CharacterTokenizer::SUCCESS);

  vector<int> generated_token_ids;
  MUST_EQUAL(model.Generate(prompt_token_ids, 6, generated_token_ids),
             MiniTransformerLM::SUCCESS);
  string generated_text;
  MUST_EQUAL(tokenizer.Decode(generated_token_ids, generated_text),
             CharacterTokenizer::SUCCESS);
  MUST_TRUE(generated_text == "abcabcab", "batch generation mismatch");
}

TEST(MiniTransformerLM, TrainBatchParallelCharacterModel) {
  const string corpus = "abcabcabcabcabcabc";
  CharacterTokenizer tokenizer;
  MUST_EQUAL(tokenizer.Init(CharacterTokenizer::BuildVocabularyFromText(corpus)),
             CharacterTokenizer::SUCCESS);

  vector<int> corpus_token_ids;
  MUST_EQUAL(tokenizer.Encode(corpus, corpus_token_ids),
             CharacterTokenizer::SUCCESS);

  CharacterDataset dataset;
  MUST_EQUAL(dataset.Init(corpus_token_ids, 2), CharacterDataset::SUCCESS);

  vector<vector<int>> input_samples;
  vector<int> target_tokens;
  MUST_EQUAL(dataset.BuildNextTokenSamples(input_samples, target_tokens),
             CharacterDataset::SUCCESS);

  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(true);
  MUST_EQUAL(model.Init(tokenizer.vocab_size(), 6, 1, 12, 0),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.TrainNextTokenBatchParallel(input_samples, target_tokens, 4,
                                               2, nullptr, 250, 0.1),
             MiniTransformerLM::SUCCESS);

  double average_loss = 0.0;
  MUST_EQUAL(model.CalcNextTokenLoss(input_samples, target_tokens, average_loss),
             MiniTransformerLM::SUCCESS);
  MUST_TRUE(average_loss < 0.1, "parallel batch trained loss too high");

  vector<int> prompt_token_ids;
  MUST_EQUAL(tokenizer.Encode("ab", prompt_token_ids),
             CharacterTokenizer::SUCCESS);

  vector<int> generated_token_ids;
  MUST_EQUAL(model.Generate(prompt_token_ids, 6, generated_token_ids),
             MiniTransformerLM::SUCCESS);
  string generated_text;
  MUST_EQUAL(tokenizer.Decode(generated_token_ids, generated_text),
             CharacterTokenizer::SUCCESS);
  MUST_TRUE(generated_text == "abcabcab",
            "parallel batch generation mismatch");
}

TEST(MiniTransformerLM, TrainBatchParallelThreadOneFallsBack) {
  const string corpus = "abcabcabcabcabcabc";
  CharacterTokenizer tokenizer;
  MUST_EQUAL(tokenizer.Init(CharacterTokenizer::BuildVocabularyFromText(corpus)),
             CharacterTokenizer::SUCCESS);

  vector<int> corpus_token_ids;
  MUST_EQUAL(tokenizer.Encode(corpus, corpus_token_ids),
             CharacterTokenizer::SUCCESS);

  CharacterDataset dataset;
  MUST_EQUAL(dataset.Init(corpus_token_ids, 2), CharacterDataset::SUCCESS);

  vector<vector<int>> input_samples;
  vector<int> target_tokens;
  MUST_EQUAL(dataset.BuildNextTokenSamples(input_samples, target_tokens),
             CharacterDataset::SUCCESS);

  MiniTransformerLM batch_model;
  batch_model.set_random_seed(3);
  batch_model.set_use_positional_encoding(false);
  batch_model.set_scale_embedding(true);
  MUST_EQUAL(batch_model.Init(tokenizer.vocab_size(), 6, 1, 12, 0),
             MiniTransformerLM::SUCCESS);

  MiniTransformerLM fallback_model = batch_model;
  MUST_EQUAL(batch_model.TrainNextTokenBatch(input_samples, target_tokens, 4,
                                             nullptr, 20, 0.05),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(fallback_model.TrainNextTokenBatchParallel(
                 input_samples, target_tokens, 4, 1, nullptr, 20, 0.05),
             MiniTransformerLM::SUCCESS);

  const auto &batch_weight = batch_model.output_weight();
  const auto &fallback_weight = fallback_model.output_weight();
  for (int row = 0; row < static_cast<int>(batch_weight.size()); row++) {
    for (int col = 0; col < static_cast<int>(batch_weight[row].size()); col++) {
      MUST_TRUE(NearlyEqual(batch_weight[row][col], fallback_weight[row][col]),
                "thread-one fallback output weight mismatch");
    }
  }
}

TEST(MiniTransformerLM, TrainBatchSingleBlockDecoderCharacterModel) {
  const string corpus = "abcabcabcabcabcabc";
  CharacterTokenizer tokenizer;
  MUST_EQUAL(tokenizer.Init(CharacterTokenizer::BuildVocabularyFromText(corpus)),
             CharacterTokenizer::SUCCESS);

  vector<int> corpus_token_ids;
  MUST_EQUAL(tokenizer.Encode(corpus, corpus_token_ids),
             CharacterTokenizer::SUCCESS);

  CharacterDataset dataset;
  MUST_EQUAL(dataset.Init(corpus_token_ids, 2), CharacterDataset::SUCCESS);

  vector<vector<int>> input_samples;
  vector<int> target_tokens;
  MUST_EQUAL(dataset.BuildNextTokenSamples(input_samples, target_tokens),
             CharacterDataset::SUCCESS);

  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_backbone_type(MiniTransformerLM::BACKBONE_DECODER);
  model.set_use_positional_encoding(true);
  model.set_scale_embedding(true);
  model.set_max_context_size(2);
  MUST_EQUAL(model.Init(tokenizer.vocab_size(), 6, 1, 12, 1),
             MiniTransformerLM::SUCCESS);
  auto query_weight_before =
      model.decoder().blocks()[0].self_attention().query_weight();
  MUST_EQUAL(model.TrainNextTokenBatch(input_samples, target_tokens, 4, nullptr,
                                       1200, 0.01),
             MiniTransformerLM::SUCCESS);

  auto query_weight_after =
      model.decoder().blocks()[0].self_attention().query_weight();
  bool has_query_weight_change = false;
  for (int i = 0; i < static_cast<int>(query_weight_before.size()); i++) {
    for (int j = 0; j < static_cast<int>(query_weight_before[i].size()); j++) {
      if (!NearlyEqual(query_weight_before[i][j], query_weight_after[i][j],
                       1e-9)) {
        has_query_weight_change = true;
      }
    }
  }
  MUST_TRUE(has_query_weight_change,
            "batch single block attention weight did not update");

  vector<int> prompt_token_ids;
  MUST_EQUAL(tokenizer.Encode("ab", prompt_token_ids),
             CharacterTokenizer::SUCCESS);

  vector<int> generated_token_ids;
  MUST_EQUAL(model.Generate(prompt_token_ids, 6, generated_token_ids),
             MiniTransformerLM::SUCCESS);
  string generated_text;
  MUST_EQUAL(tokenizer.Decode(generated_token_ids, generated_text),
             CharacterTokenizer::SUCCESS);
  MUST_TRUE(generated_text == "abcabcab",
            "batch single block generation mismatch");
}

TEST(MiniTransformerLM, CalcPerplexityAfterTraining) {
  const string corpus = "abcabcabcabcabcabc";
  CharacterTokenizer tokenizer;
  MUST_EQUAL(tokenizer.Init(CharacterTokenizer::BuildVocabularyFromText(corpus)),
             CharacterTokenizer::SUCCESS);

  vector<int> corpus_token_ids;
  MUST_EQUAL(tokenizer.Encode(corpus, corpus_token_ids),
             CharacterTokenizer::SUCCESS);

  CharacterDataset dataset;
  MUST_EQUAL(dataset.Init(corpus_token_ids, 2), CharacterDataset::SUCCESS);

  vector<vector<int>> input_samples;
  vector<int> target_tokens;
  MUST_EQUAL(dataset.BuildNextTokenSamples(input_samples, target_tokens),
             CharacterDataset::SUCCESS);

  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_use_positional_encoding(false);
  model.set_scale_embedding(true);
  MUST_EQUAL(model.Init(tokenizer.vocab_size(), 6, 1, 12, 0),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(model.TrainNextToken(input_samples, target_tokens, nullptr, 250, 0.1),
             MiniTransformerLM::SUCCESS);

  double average_loss = 0;
  MUST_EQUAL(model.CalcNextTokenLoss(input_samples, target_tokens, average_loss),
             MiniTransformerLM::SUCCESS);
  double perplexity = 0;
  MUST_EQUAL(model.CalcPerplexity(input_samples, target_tokens, perplexity),
             MiniTransformerLM::SUCCESS);
  MUST_TRUE(average_loss < 0.1, "trained loss too high");
  MUST_TRUE(perplexity < 1.2, "trained perplexity too high");
  MUST_TRUE(NearlyEqual(perplexity, std::exp(average_loss), 1e-9),
            "perplexity formula mismatch");
}

TEST(MiniTransformerLM, TrainSingleBlockCharacterModel) {
  const string corpus = "abcabcabcabcabcabc";
  CharacterTokenizer tokenizer;
  MUST_EQUAL(tokenizer.Init(CharacterTokenizer::BuildVocabularyFromText(corpus)),
             CharacterTokenizer::SUCCESS);

  vector<int> corpus_token_ids;
  MUST_EQUAL(tokenizer.Encode(corpus, corpus_token_ids),
             CharacterTokenizer::SUCCESS);

  CharacterDataset dataset;
  MUST_EQUAL(dataset.Init(corpus_token_ids, 2), CharacterDataset::SUCCESS);

  vector<vector<int>> input_samples;
  vector<int> target_tokens;
  MUST_EQUAL(dataset.BuildNextTokenSamples(input_samples, target_tokens),
             CharacterDataset::SUCCESS);

  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_backbone_type(MiniTransformerLM::BACKBONE_DECODER);
  model.set_use_positional_encoding(true);
  model.set_scale_embedding(true);
  model.set_max_context_size(2);
  MUST_EQUAL(model.Init(tokenizer.vocab_size(), 6, 1, 12, 1),
             MiniTransformerLM::SUCCESS);
  auto query_weight_before = model.decoder().blocks()[0].self_attention().query_weight();
  MUST_EQUAL(model.TrainNextToken(input_samples, target_tokens, nullptr, 1000, 0.01),
             MiniTransformerLM::SUCCESS);
  auto query_weight_after = model.decoder().blocks()[0].self_attention().query_weight();
  bool has_query_weight_change = false;
  for (int i = 0; i < static_cast<int>(query_weight_before.size()); i++) {
    for (int j = 0; j < static_cast<int>(query_weight_before[i].size()); j++) {
      if (!NearlyEqual(query_weight_before[i][j], query_weight_after[i][j], 1e-9)) {
        has_query_weight_change = true;
      }
    }
  }
  MUST_TRUE(has_query_weight_change, "single block attention weight did not update");

  vector<int> prompt_token_ids;
  MUST_EQUAL(tokenizer.Encode("ab", prompt_token_ids),
             CharacterTokenizer::SUCCESS);

  vector<int> generated_token_ids;
  MUST_EQUAL(model.Generate(prompt_token_ids, 6, generated_token_ids),
             MiniTransformerLM::SUCCESS);
  string generated_text;
  MUST_EQUAL(tokenizer.Decode(generated_token_ids, generated_text),
             CharacterTokenizer::SUCCESS);
  MUST_TRUE(generated_text == "abcabcab", "single block generation mismatch");

  const string filename = "mini_transformer_lm_block_test.param";
  DEFER([=]() { remove(filename.c_str()); });
  MUST_EQUAL(MiniTransformerLMLoader::ExportModelToFile(model, filename),
             MiniTransformerLMLoader::SUCCESS);

  MiniTransformerLM loaded_model;
  MUST_EQUAL(MiniTransformerLMLoader::ImportModelFromFile(loaded_model, filename),
             MiniTransformerLMLoader::SUCCESS);
  vector<int> loaded_generated_token_ids;
  MUST_EQUAL(loaded_model.Generate(prompt_token_ids, 6, loaded_generated_token_ids),
             MiniTransformerLM::SUCCESS);
  string loaded_generated_text;
  MUST_EQUAL(tokenizer.Decode(loaded_generated_token_ids, loaded_generated_text),
             CharacterTokenizer::SUCCESS);
  MUST_TRUE(loaded_generated_text == generated_text,
            "single block reload generation mismatch");
}

TEST(MiniTransformerLM, TrainTwoBlockDecoderCharacterModel) {
  const string corpus = "abcabcabcabcabcabc";
  CharacterTokenizer tokenizer;
  MUST_EQUAL(tokenizer.Init(CharacterTokenizer::BuildVocabularyFromText(corpus)),
             CharacterTokenizer::SUCCESS);

  vector<int> corpus_token_ids;
  MUST_EQUAL(tokenizer.Encode(corpus, corpus_token_ids),
             CharacterTokenizer::SUCCESS);

  CharacterDataset dataset;
  MUST_EQUAL(dataset.Init(corpus_token_ids, 2), CharacterDataset::SUCCESS);

  vector<vector<int>> input_samples;
  vector<int> target_tokens;
  MUST_EQUAL(dataset.BuildNextTokenSamples(input_samples, target_tokens),
             CharacterDataset::SUCCESS);

  MiniTransformerLM model;
  model.set_random_seed(0);
  model.set_backbone_type(MiniTransformerLM::BACKBONE_DECODER);
  model.set_use_positional_encoding(true);
  model.set_scale_embedding(true);
  model.set_max_context_size(2);
  MUST_EQUAL(model.Init(tokenizer.vocab_size(), 6, 1, 12, 2),
             MiniTransformerLM::SUCCESS);
  auto train_callback = [](int, double average_loss, bool &early_stop) {
    if (average_loss < 0.02) {
      early_stop = true;
    }
  };
  MUST_EQUAL(model.TrainNextToken(input_samples, target_tokens, train_callback, 1500,
                                  0.01),
             MiniTransformerLM::SUCCESS);

  vector<int> prompt_token_ids;
  MUST_EQUAL(tokenizer.Encode("ab", prompt_token_ids),
             CharacterTokenizer::SUCCESS);

  const string filename = "mini_transformer_lm_two_block_test.param";
  DEFER([=]() { remove(filename.c_str()); });
  MUST_EQUAL(MiniTransformerLMLoader::ExportModelToFile(model, filename),
             MiniTransformerLMLoader::SUCCESS);

  MiniTransformerLM loaded_model;
  MUST_EQUAL(MiniTransformerLMLoader::ImportModelFromFile(loaded_model, filename),
             MiniTransformerLMLoader::SUCCESS);

  vector<int> generated_token_ids;
  MUST_EQUAL(loaded_model.Generate(prompt_token_ids, 6, generated_token_ids),
             MiniTransformerLM::SUCCESS);
  string generated_text;
  MUST_EQUAL(tokenizer.Decode(generated_token_ids, generated_text),
             CharacterTokenizer::SUCCESS);
  MUST_TRUE(generated_text == "abcabcab", "two block decoder generation mismatch");
}

TEST(TransformerTest, MiniTransformerLMAdamWWeightDecayAndNoLayerNorm) {
  auto matrix_norm_sq = [](const vector<vector<double>> &mat) {
    double s = 0.0;
    for (const auto &row : mat) {
      for (double v : row) {
        s += v * v;
      }
    }
    return s;
  };
  auto total_weight_l2 = [&](const MiniTransformerLM &lm) {
    double s = matrix_norm_sq(lm.token_embedding().embedding_table()) +
               matrix_norm_sq(lm.output_weight());
    for (const auto &b : lm.decoder().blocks()) {
      s += matrix_norm_sq(b.self_attention().query_weight()) +
           matrix_norm_sq(b.self_attention().key_weight()) +
           matrix_norm_sq(b.self_attention().value_weight()) +
           matrix_norm_sq(b.self_attention().output_weight()) +
           matrix_norm_sq(b.feed_forward_weight_1()) +
           matrix_norm_sq(b.feed_forward_weight_2());
    }
    return sqrt(s);
  };

  // Tiny mod-5 addition dataset: [a, +, b, =] -> (a + b) mod 5
  const int P = 5;
  vector<vector<int>> inputs;
  vector<int> targets;
  for (int a = 0; a < P; a++) {
    for (int b = 0; b < P; b++) {
      inputs.push_back({a, P, b, P + 1});
      targets.push_back((a + b) % P);
    }
  }
  vector<int> ignore_prefix(inputs.size(), 3);

  auto make_cfg = [&](double wd) {
    MiniTransformerLM::Config cfg;
    cfg.vocab_size_ = P + 2;
    cfg.model_dim_ = 8;
    cfg.head_num_ = 2;
    cfg.feed_forward_dim_ = 16;
    cfg.block_num_ = 1;
    cfg.rand_seed_ = 7;
    cfg.max_context_size_ = 4;
    cfg.backbone_type_ = MiniTransformerLM::BACKBONE_DECODER;
    cfg.use_positional_encoding_ = true;
    cfg.scale_embedding_ = true;
    cfg.use_layer_norm_ = false;
    cfg.block_learning_rate_scale_ = 1.0;
    cfg.weight_decay_ = wd;
    cfg.adam_beta2_ = 0.98;
    return cfg;
  };

  MiniTransformerLM lm_no_wd;
  MUST_EQUAL(lm_no_wd.Init(make_cfg(0.0)), MiniTransformerLM::SUCCESS);
  MUST_TRUE(!lm_no_wd.use_layer_norm(), "use_layer_norm should be false");
  MUST_EQUAL(lm_no_wd.TrainNextTokenBatch(inputs, targets, inputs.size(),
                                          nullptr, 100, 0.005, nullptr, nullptr,
                                          ignore_prefix),
             MiniTransformerLM::SUCCESS);

  MiniTransformerLM lm_wd;
  MUST_EQUAL(lm_wd.Init(make_cfg(0.5)), MiniTransformerLM::SUCCESS);
  double loss_before = 0.0, loss_after = 0.0;
  MUST_EQUAL(lm_wd.CalcNextTokenLoss(inputs, targets, loss_before, ignore_prefix),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(lm_wd.TrainNextTokenBatch(inputs, targets, inputs.size(), nullptr,
                                       100, 0.005, nullptr, nullptr,
                                       ignore_prefix),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(lm_wd.CalcNextTokenLoss(inputs, targets, loss_after, ignore_prefix),
             MiniTransformerLM::SUCCESS);
  MUST_TRUE(loss_after < loss_before * 0.5,
            "no-LN AdamW transformer loss should decrease");
  MUST_TRUE(total_weight_l2(lm_wd) < total_weight_l2(lm_no_wd),
            "decoupled weight decay should reduce total weight L2 norm");

  // Parallel training with no-LN and AdamW must match single-threaded path
  MiniTransformerLM lm_par;
  MUST_EQUAL(lm_par.Init(make_cfg(0.5)), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(lm_par.TrainNextTokenBatchParallel(
                 inputs, targets, inputs.size(), 2, nullptr, 100, 0.005,
                 nullptr, nullptr, ignore_prefix),
             MiniTransformerLM::SUCCESS);
  double loss_par = 0.0;
  MUST_EQUAL(lm_par.CalcNextTokenLoss(inputs, targets, loss_par, ignore_prefix),
             MiniTransformerLM::SUCCESS);
  MUST_TRUE(fabs(loss_par - loss_after) < 1e-6,
            "parallel no-LN AdamW loss should match single-threaded");
}

TEST(TransformerTest, LoopedTransformerLMTrainingTraceAndEarlyStop) {
  using namespace deeplearning;
  using namespace std;

  // Tiny 2-hop pointer chasing over 4 nodes: [p0, p1, p2, p3, start] -> p[p[start]]
  vector<vector<int>> inputs;
  vector<int> targets;
  int perms[][4] = {{1, 2, 3, 0}, {2, 0, 3, 1}, {3, 2, 0, 1}, {1, 3, 0, 2}};
  for (auto &p : perms) {
    for (int s = 0; s < 4; s++) {
      inputs.push_back({p[0], p[1], p[2], p[3], s});
      targets.push_back(p[p[s]]);
    }
  }
  vector<int> ignore_prefix(inputs.size(), 4);

  auto make_cfg = [&](int loops, int min_loops, int trunc_bptt) {
    MiniTransformerLM::Config cfg;
    cfg.vocab_size_ = 4;
    cfg.model_dim_ = 8;
    cfg.head_num_ = 2;
    cfg.feed_forward_dim_ = 16;
    cfg.block_num_ = 1;
    cfg.rand_seed_ = 19;
    cfg.max_context_size_ = 5;
    cfg.backbone_type_ = MiniTransformerLM::BACKBONE_DECODER;
    cfg.use_positional_encoding_ = true;
    cfg.scale_embedding_ = true;
    cfg.use_layer_norm_ = true;
    cfg.loop_num_ = loops;
    cfg.loop_inject_input_ = true;
    cfg.min_train_loops_ = min_loops;
    cfg.truncated_bptt_steps_ = trunc_bptt;
    cfg.block_learning_rate_scale_ = 1.0;
    cfg.weight_decay_ = 0.01;
    return cfg;
  };

  // 1. Fixed K=3 looped LM training + parallel determinism
  MiniTransformerLM lm_seq;
  MUST_EQUAL(lm_seq.Init(make_cfg(3, 2, 0)), MiniTransformerLM::SUCCESS);
  double loss_before = 0.0, loss_after = 0.0;
  MUST_EQUAL(lm_seq.CalcNextTokenLoss(inputs, targets, loss_before, ignore_prefix),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(lm_seq.TrainNextTokenBatch(inputs, targets, 8, nullptr, 40, 0.01,
                                        nullptr, nullptr, ignore_prefix),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(lm_seq.CalcNextTokenLoss(inputs, targets, loss_after, ignore_prefix),
             MiniTransformerLM::SUCCESS);
  MUST_TRUE(loss_after < loss_before * 0.7,
            "looped LM loss should decrease with random recurrence training");

  MiniTransformerLM lm_par;
  MUST_EQUAL(lm_par.Init(make_cfg(3, 2, 0)), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(lm_par.TrainNextTokenBatchParallel(inputs, targets, 8, 2, nullptr,
                                                40, 0.01, nullptr, nullptr,
                                                ignore_prefix),
             MiniTransformerLM::SUCCESS);
  double loss_par = 0.0;
  MUST_EQUAL(lm_par.CalcNextTokenLoss(inputs, targets, loss_par, ignore_prefix),
             MiniTransformerLM::SUCCESS);
  MUST_TRUE(fabs(loss_par - loss_after) < 1e-6,
            "parallel looped LM training should match single-threaded");

  // 2. Logit Lens trace and convergence early stopping
  vector<MiniTransformerLM::Matrix> per_loop_logits;
  vector<double> per_loop_deltas;
  MUST_EQUAL(lm_seq.ForwardWithLoopTrace(inputs[0], 5, per_loop_logits,
                                         per_loop_deltas, 0.0),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(per_loop_logits.size(), static_cast<size_t>(5));
  MUST_EQUAL(per_loop_deltas.size(), static_cast<size_t>(5));

  // Very loose early_stop_delta should halt at loop 2 (index 1 is first check)
  vector<MiniTransformerLM::Matrix> early_logits;
  vector<double> early_deltas;
  MUST_EQUAL(lm_seq.ForwardWithLoopTrace(inputs[0], 5, early_logits,
                                         early_deltas, 1e6),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(early_logits.size(), static_cast<size_t>(2));

  // 3. Truncated BPTT trains cleanly without error
  MiniTransformerLM lm_trunc;
  MUST_EQUAL(lm_trunc.Init(make_cfg(4, 0, 2)), MiniTransformerLM::SUCCESS);
  double trunc_before = 0.0, trunc_after = 0.0;
  MUST_EQUAL(
      lm_trunc.CalcNextTokenLoss(inputs, targets, trunc_before, ignore_prefix),
      MiniTransformerLM::SUCCESS);
  MUST_EQUAL(lm_trunc.TrainNextTokenBatch(inputs, targets, 8, nullptr, 30, 0.01,
                                          nullptr, nullptr, ignore_prefix),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(
      lm_trunc.CalcNextTokenLoss(inputs, targets, trunc_after, ignore_prefix),
      MiniTransformerLM::SUCCESS);
  MUST_TRUE(trunc_after < trunc_before,
            "truncated BPTT looped LM should reduce loss");

  // 4. Save / load roundtrip preserves non-default loop config and predictions
  const string loop_param_path = "looped_lm_roundtrip.test.param";
  DEFER([=]() { remove(loop_param_path.c_str()); });
  MiniTransformerLM lm_nondef;
  auto nondef_cfg = make_cfg(4, 2, 2);
  nondef_cfg.loop_inject_input_ = false;
  nondef_cfg.early_stop_delta_ = 0.05;
  MUST_EQUAL(lm_nondef.Init(nondef_cfg), MiniTransformerLM::SUCCESS);
  MUST_EQUAL(
      MiniTransformerLMLoader::ExportModelToFile(lm_nondef, loop_param_path),
      MiniTransformerLMLoader::SUCCESS);
  MiniTransformerLM lm_loaded;
  MUST_EQUAL(
      MiniTransformerLMLoader::ImportModelFromFile(lm_loaded, loop_param_path),
      MiniTransformerLMLoader::SUCCESS);
  MUST_EQUAL(lm_loaded.loop_num(), 4);
  MUST_EQUAL(lm_loaded.loop_inject_input(), false);
  MUST_EQUAL(lm_loaded.truncated_bptt_steps(), 2);
  MUST_EQUAL(lm_loaded.min_train_loops(), 2);
  MUST_TRUE(fabs(lm_loaded.early_stop_delta() - 0.05) < 1e-12,
            "loaded early_stop_delta should match exported model");
  double loss_nondef = 0.0, loss_loaded = 0.0;
  MUST_EQUAL(lm_nondef.CalcNextTokenLoss(inputs, targets, loss_nondef,
                                         ignore_prefix),
             MiniTransformerLM::SUCCESS);
  MUST_EQUAL(lm_loaded.CalcNextTokenLoss(inputs, targets, loss_loaded,
                                         ignore_prefix),
             MiniTransformerLM::SUCCESS);
  MUST_TRUE(fabs(loss_loaded - loss_nondef) < 1e-12,
            "loaded looped LM loss should match exported model");

  // 5. Validation rejects invalid loop configs without leaving half-mutated state
  {
    auto bad_enc = make_cfg(3, 0, 0);
    bad_enc.backbone_type_ = MiniTransformerLM::BACKBONE_ENCODER;
    MiniTransformerLM lm_bad;
    MUST_EQUAL(lm_bad.Init(bad_enc), MiniTransformerLM::INVALID_DATA);
    MUST_EQUAL(lm_bad.vocab_size(), 0);
  }
  {
    auto bad_min = make_cfg(2, 3, 0);
    MiniTransformerLM lm_bad;
    MUST_EQUAL(lm_bad.Init(bad_min), MiniTransformerLM::INVALID_DATA);
    MUST_EQUAL(lm_bad.vocab_size(), 0);
  }
  {
    auto bad_k = make_cfg(0, 0, 0);
    MiniTransformerLM lm_bad;
    MUST_EQUAL(lm_bad.Init(bad_k), MiniTransformerLM::INVALID_DATA);
    MUST_EQUAL(lm_bad.vocab_size(), 0);
  }
  // Post-init setters maintain min_train_loops <= loop_num and finite delta
  {
    MiniTransformerLM lm_set;
    MUST_EQUAL(lm_set.Init(make_cfg(4, 3, 0)), MiniTransformerLM::SUCCESS);
    lm_set.set_loop_num(2);
    MUST_EQUAL(lm_set.min_train_loops(), 2);
    lm_set.set_min_train_loops(9);
    MUST_EQUAL(lm_set.min_train_loops(), 2);
    lm_set.set_early_stop_delta(std::numeric_limits<double>::quiet_NaN());
    MUST_TRUE(lm_set.early_stop_delta() == 0.0, "NaN delta must clamp to 0");
  }
  // Truncated/malformed MTLMLP1 trailer must be rejected by loader
  {
    const string bad_param_path = "looped_lm_bad_trailer.test.param";
    DEFER([=]() { remove(bad_param_path.c_str()); });
    MUST_EQUAL(
        MiniTransformerLMLoader::ExportModelToFile(lm_nondef, bad_param_path),
        MiniTransformerLMLoader::SUCCESS);
    std::ofstream ofs(bad_param_path, std::ios::binary | std::ios::app);
    ofs.put('X');
    ofs.close();
    MiniTransformerLM lm_bad_load;
    MUST_EQUAL(MiniTransformerLMLoader::ImportModelFromFile(lm_bad_load,
                                                            bad_param_path),
               MiniTransformerLMLoader::INPORT_ERROR);
  }

  // 6. Inference early_stop_delta must not interfere with training
  {
    MiniTransformerLM lm_no_es, lm_with_es;
    auto cfg_no_es = make_cfg(3, 2, 0);
    auto cfg_with_es = cfg_no_es;
    cfg_with_es.early_stop_delta_ = 1e6;
    MUST_EQUAL(lm_no_es.Init(cfg_no_es), MiniTransformerLM::SUCCESS);
    MUST_EQUAL(lm_with_es.Init(cfg_with_es), MiniTransformerLM::SUCCESS);
    MUST_EQUAL(lm_no_es.TrainNextTokenBatch(inputs, targets, 8, nullptr, 5,
                                            0.01, nullptr, nullptr,
                                            ignore_prefix),
               MiniTransformerLM::SUCCESS);
    MUST_EQUAL(lm_with_es.TrainNextTokenBatch(inputs, targets, 8, nullptr, 5,
                                              0.01, nullptr, nullptr,
                                              ignore_prefix),
               MiniTransformerLM::SUCCESS);
    lm_with_es.set_early_stop_delta(0.0);
    double l1 = 0.0, l2 = 0.0;
    MUST_EQUAL(lm_no_es.CalcNextTokenLoss(inputs, targets, l1, ignore_prefix),
               MiniTransformerLM::SUCCESS);
    MUST_EQUAL(lm_with_es.CalcNextTokenLoss(inputs, targets, l2, ignore_prefix),
               MiniTransformerLM::SUCCESS);
    MUST_TRUE(fabs(l1 - l2) < 1e-12,
              "early_stop_delta must not alter training updates");
  }

  // 7. block_num == 0 with loop_num > 1 and AppendBlock inherits use_layer_norm
  {
    auto zero_b = make_cfg(3, 0, 0);
    zero_b.block_num_ = 0;
    zero_b.use_layer_norm_ = false;
    MiniTransformerLM lm_zero;
    MUST_EQUAL(lm_zero.Init(zero_b), MiniTransformerLM::SUCCESS);
    double l0 = 0.0;
    MUST_EQUAL(lm_zero.CalcNextTokenLoss(inputs, targets, l0, ignore_prefix),
               MiniTransformerLM::SUCCESS);
    MUST_EQUAL(lm_zero.AppendBlock(MiniTransformerLM::APPEND_ZERO_RESIDUAL),
               MiniTransformerLM::SUCCESS);
    MUST_TRUE(!lm_zero.decoder().blocks()[0].use_layer_norm(),
              "AppendBlock should inherit use_layer_norm=false");
  }
}
