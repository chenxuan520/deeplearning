#include "transformer/mini_transformer_lm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Options {
  int prime = 31;
  double train_ratio = 0.6;
  int model_dim = 24;
  int head_num = 4;
  int feed_forward_dim = 128;
  int block_num = 1;
  bool use_layer_norm = false;
  bool use_pos_enc = true;
  bool scale_embedding = true;
  int epochs = 700;
  int batch_size = 0; // 0 => full batch
  double learning_rate = 0.004;
  double weight_decay = 2.5;
  double beta2 = 0.98;
  int threads = 0; // 0 => auto
  int rand_seed = 42;
  int log_every = 100;
  int ungrok_epochs = 0;
  int ungrok_samples = 40;
  double ungrok_weight_decay = -1.0; // <0 => reuse weight_decay
  std::string log_csv;
};

void PrintUsage(const char *prog) {
  std::cout
      << "Usage: " << prog << " [options]\n"
      << "  Modular addition Grokking demo on MiniTransformerLM (Decoder-only)\n"
      << "  Sequence format: [a, b, =] -> (a + b) mod P (loss only on '=', Nanda 2023)\n\n"
      << "Options:\n"
      << "  --prime <int>             Modulus P (default: 31; OpenAI/Nanda papers use 97/113)\n"
      << "  --train-ratio <double>    Fraction of P*P pairs used for training (default: 0.6)\n"
      << "  --model-dim <int>         Transformer model_dim (default: 24; paper: 128)\n"
      << "  --head-num <int>          Attention heads (default: 4)\n"
      << "  --feed-forward-dim <int>  FFN hidden dim (default: 128; paper: 512)\n"
      << "  --block-num <int>         Decoder block count (default: 1; paper: 1 or 2)\n"
      << "  --use-layer-norm <0|1>    Enable LayerNorm in blocks (default: 0, Nanda 2023)\n"
      << "  --use-pos-enc <0|1>       Enable fixed sin/cos positional encoding (default: 1)\n"
      << "  --scale-embedding <0|1>   Scale token embedding by sqrt(d) (default: 1)\n"
      << "  --epochs <int>            Training epochs (default: 700)\n"
      << "  --batch-size <int>        Minibatch size, 0=full-batch (default: 0)\n"
      << "  --learning-rate <double>  AdamW learning rate (default: 0.004)\n"
      << "  --weight-decay <double>   AdamW decoupled weight decay (default: 2.5)\n"
      << "  --beta2 <double>          AdamW beta2 (default: 0.98)\n"
      << "  --threads <int>           Worker threads, 0=auto (default: 0)\n"
      << "  --rand-seed <int>         Random seed (default: 42)\n"
      << "  --log-every <int>         Evaluation interval in epochs (default: 100)\n"
      << "  --ungrok-epochs <int>     Extra epochs after shrinking train set (default: 0=off)\n"
      << "  --ungrok-samples <int>    Train samples kept during ungrokking (default: 40)\n"
      << "  --ungrok-wd <double>      Weight decay during ungrokking (default: same)\n"
      << "  --log-csv <path>          Optional CSV log output path\n"
      << "  --help                    Show this message\n";
}

bool ParseArgs(int argc, char **argv, Options &opt) {
  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    auto need_val = [&](const char *name) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        return "";
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return false;
    } else if (arg == "--prime") {
      opt.prime = std::stoi(need_val("--prime"));
    } else if (arg == "--train-ratio") {
      opt.train_ratio = std::stod(need_val("--train-ratio"));
    } else if (arg == "--model-dim") {
      opt.model_dim = std::stoi(need_val("--model-dim"));
    } else if (arg == "--head-num") {
      opt.head_num = std::stoi(need_val("--head-num"));
    } else if (arg == "--feed-forward-dim") {
      opt.feed_forward_dim = std::stoi(need_val("--feed-forward-dim"));
    } else if (arg == "--block-num") {
      opt.block_num = std::stoi(need_val("--block-num"));
    } else if (arg == "--use-layer-norm") {
      opt.use_layer_norm = (std::stoi(need_val("--use-layer-norm")) != 0);
    } else if (arg == "--use-pos-enc") {
      opt.use_pos_enc = (std::stoi(need_val("--use-pos-enc")) != 0);
    } else if (arg == "--scale-embedding") {
      opt.scale_embedding = (std::stoi(need_val("--scale-embedding")) != 0);
    } else if (arg == "--epochs") {
      opt.epochs = std::stoi(need_val("--epochs"));
    } else if (arg == "--batch-size") {
      opt.batch_size = std::stoi(need_val("--batch-size"));
    } else if (arg == "--learning-rate") {
      opt.learning_rate = std::stod(need_val("--learning-rate"));
    } else if (arg == "--weight-decay") {
      opt.weight_decay = std::stod(need_val("--weight-decay"));
    } else if (arg == "--beta2") {
      opt.beta2 = std::stod(need_val("--beta2"));
    } else if (arg == "--threads") {
      opt.threads = std::stoi(need_val("--threads"));
    } else if (arg == "--rand-seed") {
      opt.rand_seed = std::stoi(need_val("--rand-seed"));
    } else if (arg == "--log-every") {
      opt.log_every = std::stoi(need_val("--log-every"));
    } else if (arg == "--ungrok-epochs") {
      opt.ungrok_epochs = std::stoi(need_val("--ungrok-epochs"));
    } else if (arg == "--ungrok-samples") {
      opt.ungrok_samples = std::stoi(need_val("--ungrok-samples"));
    } else if (arg == "--ungrok-wd") {
      opt.ungrok_weight_decay = std::stod(need_val("--ungrok-wd"));
    } else if (arg == "--log-csv") {
      opt.log_csv = need_val("--log-csv");
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      PrintUsage(argv[0]);
      return false;
    }
  }
  return true;
}

double SumSquares(const std::vector<std::vector<double>> &mat) {
  double s = 0.0;
  for (const auto &row : mat) {
    for (double v : row) {
      s += v * v;
    }
  }
  return s;
}

double CalcWeightL2(const deeplearning::MiniTransformerLM &lm) {
  double s = 0.0;
  s += SumSquares(lm.token_embedding().embedding_table());
  s += SumSquares(lm.output_weight());
  const auto &blocks = (lm.backbone_type() ==
                        deeplearning::MiniTransformerLM::BACKBONE_DECODER)
                           ? lm.decoder().blocks()
                           : lm.encoder().blocks();
  for (const auto &b : blocks) {
    s += SumSquares(b.self_attention().query_weight());
    s += SumSquares(b.self_attention().key_weight());
    s += SumSquares(b.self_attention().value_weight());
    s += SumSquares(b.self_attention().output_weight());
    s += SumSquares(b.feed_forward_weight_1());
    s += SumSquares(b.feed_forward_weight_2());
  }
  return std::sqrt(s);
}

struct EvalResult {
  double accuracy = 0.0;
  double loss = 0.0;
};

EvalResult Evaluate(deeplearning::MiniTransformerLM &lm,
                    const std::vector<std::vector<int>> &inputs,
                    const std::vector<int> &targets) {
  EvalResult res;
  if (inputs.empty()) {
    return res;
  }
  int correct = 0;
  double loss_sum = 0.0;
  for (size_t i = 0; i < inputs.size(); i++) {
    deeplearning::MiniTransformerLM::Matrix logits;
    if (lm.Forward(inputs[i], logits, true) !=
        deeplearning::MiniTransformerLM::SUCCESS) {
      continue;
    }
    const auto &last = logits.back();
    int best_id = 0;
    double max_logit = last[0];
    for (int j = 1; j < static_cast<int>(last.size()); j++) {
      if (last[j] > max_logit) {
        max_logit = last[j];
        best_id = j;
      }
    }
    if (best_id == targets[i]) {
      correct++;
    }
    double denom = 0.0;
    for (double v : last) {
      denom += std::exp(v - max_logit);
    }
    double log_prob = (last[targets[i]] - max_logit) - std::log(denom);
    loss_sum += -log_prob;
  }
  res.accuracy = static_cast<double>(correct) / static_cast<double>(inputs.size());
  res.loss = loss_sum / static_cast<double>(inputs.size());
  return res;
}

// Compute DFT energy of the token embedding rows [0 .. prime-1] over
// non-DC frequencies k = 1 .. (prime - 1) / 2.
struct FourierSummary {
  std::vector<std::pair<int, double>> top_freqs; // (k, energy_fraction)
  double top5_share = 0.0;
};

FourierSummary AnalyzeEmbeddingFourier(const deeplearning::MiniTransformerLM &lm,
                                       int prime) {
  const auto &emb = lm.token_embedding().embedding_table();
  const int dim = lm.model_dim();
  const int max_k = (prime - 1) / 2;
  std::vector<std::pair<int, double>> energies;
  energies.reserve(max_k);
  double total_energy = 0.0;

  for (int k = 1; k <= max_k; k++) {
    double e_k = 0.0;
    for (int d = 0; d < dim; d++) {
      double re = 0.0, im = 0.0;
      for (int n = 0; n < prime; n++) {
        double angle = 2.0 * kPi * k * n / prime;
        re += emb[n][d] * std::cos(angle);
        im += emb[n][d] * std::sin(angle);
      }
      e_k += re * re + im * im;
    }
    energies.push_back({k, e_k});
    total_energy += e_k;
  }

  std::sort(energies.begin(), energies.end(),
            [](const auto &a, const auto &b) { return a.second > b.second; });

  FourierSummary out;
  const int show = std::min(5, static_cast<int>(energies.size()));
  for (int i = 0; i < show; i++) {
    double share = total_energy > 1e-12 ? energies[i].second / total_energy : 0.0;
    out.top_freqs.push_back({energies[i].first, share});
    out.top5_share += share;
  }
  return out;
}

} // namespace

int main(int argc, char **argv) {
  Options opt;
  if (!ParseArgs(argc, argv, opt)) {
    return 0;
  }
  if (opt.prime < 5 || opt.train_ratio <= 0.0 || opt.train_ratio >= 1.0) {
    std::cerr << "Invalid prime or train-ratio\n";
    return 1;
  }

  const int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
  const int thread_num =
      opt.threads > 0 ? opt.threads : std::max(1, std::min(hw_threads > 0 ? hw_threads : 4, 16));

  // Build all P * P modular addition pairs: [a, b, =] -> (a + b) mod P
  // (Exact Neel Nanda 2023 format: 3 tokens, loss only on '=' position.)
  const int eq_token = opt.prime;
  const int vocab_size = opt.prime + 1;

  std::vector<std::pair<int, int>> pairs;
  pairs.reserve(opt.prime * opt.prime);
  for (int a = 0; a < opt.prime; a++) {
    for (int b = 0; b < opt.prime; b++) {
      pairs.push_back({a, b});
    }
  }
  std::mt19937 split_rng(static_cast<std::mt19937::result_type>(opt.rand_seed));
  std::shuffle(pairs.begin(), pairs.end(), split_rng);

  const int train_num =
      std::max(1, static_cast<int>(std::round(pairs.size() * opt.train_ratio)));
  std::vector<std::vector<int>> train_inputs, test_inputs;
  std::vector<int> train_targets, test_targets;
  for (int i = 0; i < static_cast<int>(pairs.size()); i++) {
    int a = pairs[i].first;
    int b = pairs[i].second;
    int c = (a + b) % opt.prime;
    std::vector<int> seq = {a, b, eq_token};
    if (i < train_num) {
      train_inputs.push_back(std::move(seq));
      train_targets.push_back(c);
    } else {
      test_inputs.push_back(std::move(seq));
      test_targets.push_back(c);
    }
  }
  // Ignore positions 0, 1 (a, b); only supervise position 2 ('=' -> c).
  std::vector<int> train_ignore(train_inputs.size(), 2);

  deeplearning::MiniTransformerLM::Config cfg;
  cfg.vocab_size_ = vocab_size;
  cfg.model_dim_ = opt.model_dim;
  cfg.head_num_ = opt.head_num;
  cfg.feed_forward_dim_ = opt.feed_forward_dim;
  cfg.block_num_ = opt.block_num;
  cfg.rand_seed_ = opt.rand_seed;
  cfg.max_context_size_ = 3;
  cfg.backbone_type_ = deeplearning::MiniTransformerLM::BACKBONE_DECODER;
  cfg.use_positional_encoding_ = opt.use_pos_enc;
  cfg.scale_embedding_ = opt.scale_embedding;
  cfg.use_layer_norm_ = opt.use_layer_norm;
  cfg.block_learning_rate_scale_ = 1.0;
  cfg.weight_decay_ = opt.weight_decay;
  cfg.adam_beta2_ = opt.beta2;

  deeplearning::MiniTransformerLM lm;
  if (lm.Init(cfg) != deeplearning::MiniTransformerLM::SUCCESS) {
    std::cerr << "Init failed: " << lm.err_msg() << "\n";
    return 1;
  }

  const int batch_size =
      opt.batch_size > 0 ? opt.batch_size : static_cast<int>(train_inputs.size());

  std::cout << "=== Grokking Transformer Demo: (a + b) mod " << opt.prime
            << " ===\n"
            << "  Dataset   : " << train_inputs.size() << " train / "
            << test_inputs.size() << " test (total " << pairs.size() << ")\n"
            << "  Model     : Decoder-only Transformer (" << opt.block_num
            << " block, d=" << opt.model_dim << ", h=" << opt.head_num
            << ", ff=" << opt.feed_forward_dim
            << ", LN=" << (opt.use_layer_norm ? "on" : "off") << ")\n"
            << "  Optimizer : AdamW (lr=" << opt.learning_rate
            << ", wd=" << opt.weight_decay << ", beta2=" << opt.beta2
            << ", batch=" << batch_size << ", threads=" << thread_num << ")\n\n";

  std::ofstream csv;
  if (!opt.log_csv.empty()) {
    csv.open(opt.log_csv);
    csv << "phase,epoch,train_acc,test_acc,train_loss,test_loss,weight_l2,top5_fourier\n";
  }

  auto t_start = std::chrono::steady_clock::now();
  auto log_row = [&](const char *phase, int epoch) {
    auto tr = Evaluate(lm, train_inputs, train_targets);
    auto te = Evaluate(lm, test_inputs, test_targets);
    double l2 = CalcWeightL2(lm);
    auto fs = AnalyzeEmbeddingFourier(lm, opt.prime);
    double elapsed = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t_start)
                         .count();
    std::cout << std::left << std::setw(8) << phase << " epoch " << std::right
              << std::setw(5) << epoch << " | train_acc " << std::fixed
              << std::setprecision(1) << std::setw(5) << (tr.accuracy * 100.0)
              << "% | test_acc " << std::setw(5) << (te.accuracy * 100.0)
              << "% | train_loss " << std::setprecision(4) << std::setw(7)
              << tr.loss << " | test_loss " << std::setw(7) << te.loss
              << " | L2 " << std::setprecision(2) << std::setw(6) << l2
              << " | top5_DFT " << std::setprecision(1) << std::setw(4)
              << (fs.top5_share * 100.0) << "% | " << std::setprecision(1)
              << elapsed << "s\n"
              << std::flush;
    if (csv.is_open()) {
      csv << phase << "," << epoch << "," << tr.accuracy << "," << te.accuracy
          << "," << tr.loss << "," << te.loss << "," << l2 << ","
          << fs.top5_share << "\n";
    }
  };

  log_row("grok", 0);

  auto rc = lm.TrainNextTokenBatchParallel(
      train_inputs, train_targets, batch_size, thread_num,
      [&](int epoch_num, double /*avg_loss*/, bool & /*early_stop*/) {
        int step = epoch_num + 1;
        if (step % opt.log_every == 0 || step == opt.epochs) {
          log_row("grok", step);
        }
      },
      opt.epochs, opt.learning_rate, nullptr, nullptr, train_ignore);
  if (rc != deeplearning::MiniTransformerLM::SUCCESS) {
    std::cerr << "Training failed: " << lm.err_msg() << "\n";
    return 1;
  }

  auto fs = AnalyzeEmbeddingFourier(lm, opt.prime);
  std::cout << "\nEmbedding Fourier spectrum (top 5 frequencies, total "
            << std::fixed << std::setprecision(1) << (fs.top5_share * 100.0)
            << "% of non-DC energy):\n ";
  for (const auto &kv : fs.top_freqs) {
    std::cout << " k=" << kv.first << "(" << std::setprecision(1)
              << (kv.second * 100.0) << "%)";
  }
  std::cout << "\n";

  // Show a few unseen test predictions
  std::cout << "\nSample unseen test equations:\n";
  const int show_n = std::min(6, static_cast<int>(test_inputs.size()));
  for (int i = 0; i < show_n; i++) {
    int pred = -1;
    lm.PredictNextToken(test_inputs[i], pred, true);
    int a = test_inputs[i][0], b = test_inputs[i][1], c = test_targets[i];
    std::cout << "  (" << std::setw(2) << a << " + " << std::setw(2) << b
              << ") mod " << opt.prime << " = " << std::setw(2) << c
              << " | pred = " << std::setw(2) << pred
              << (pred == c ? "  OK" : "  WRONG") << "\n";
  }

  // Optional DeepMind Ungrokking phase: shrink train set below D_crit and keep training
  if (opt.ungrok_epochs > 0) {
    const int keep =
        std::max(1, std::min(opt.ungrok_samples,
                             static_cast<int>(train_inputs.size()) - 1));
    std::cout << "\n--- Ungrokking phase: shrinking train set from "
              << train_inputs.size() << " to " << keep << " samples ---\n";
    for (int i = keep; i < static_cast<int>(train_inputs.size()); i++) {
      test_inputs.push_back(train_inputs[i]);
      test_targets.push_back(train_targets[i]);
    }
    train_inputs.resize(keep);
    train_targets.resize(keep);
    train_ignore.assign(keep, 2);
    if (opt.ungrok_weight_decay >= 0.0) {
      lm.set_weight_decay(opt.ungrok_weight_decay);
    }
    const int ungrok_batch =
        opt.batch_size > 0
            ? std::min(opt.batch_size, static_cast<int>(train_inputs.size()))
            : static_cast<int>(train_inputs.size());
    rc = lm.TrainNextTokenBatchParallel(
        train_inputs, train_targets, ungrok_batch, thread_num,
        [&](int epoch_num, double /*avg_loss*/, bool & /*early_stop*/) {
          int step = epoch_num + 1;
          if (step % opt.log_every == 0 || step == opt.ungrok_epochs) {
            log_row("ungrok", opt.epochs + step);
          }
        },
        opt.ungrok_epochs, opt.learning_rate, nullptr, nullptr, train_ignore);
    if (rc != deeplearning::MiniTransformerLM::SUCCESS) {
      std::cerr << "Ungrokking failed: " << lm.err_msg() << "\n";
      return 1;
    }
  }

  return 0;
}
