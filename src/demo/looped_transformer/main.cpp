#include "transformer/mini_transformer_lm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

struct Options {
  int nodes = 6;
  int hops = 3;
  int train_samples = 600;
  int test_samples = 200;
  int model_dim = 24;
  int head_num = 4;
  int feed_forward_dim = 64;
  int block_num = 1;
  int loops = 4;
  int min_train_loops = 0; // 0 => fixed loops; >0 => random K in [min, loops]
  int truncated_bptt = 0;  // 0 => full BPTT; >0 => last m loops only
  bool inject_input = true;
  int epochs = 100;
  int batch_size = 32;
  double learning_rate = 0.008;
  double weight_decay = 0.01;
  int threads = 0; // 0 => auto
  int trace_loops = 6;
  double early_stop_delta = 0.05;
  bool skip_baseline = false;
  int rand_seed = 42;
  int log_every = 20;
};

void PrintUsage(const char *prog) {
  std::cout
      << "Usage: " << prog << " [options]\n"
      << "  Looped Transformer demo on multi-hop pointer chasing:\n"
      << "  Input:  [p_0, p_1, ..., p_{N-1}, start] (random permutation graph)\n"
      << "  Target: node reached after H hops along u -> p[u]\n"
      << "  Compares 1-layer Standard (K=1) vs 1-layer Looped (same params, K loops)\n"
      << "  and prints a per-loop Logit Lens trace with delta_h convergence.\n\n"
      << "Options:\n"
      << "  --nodes <int>             Number of graph nodes N (default: 6)\n"
      << "  --hops <int>              Pointer hops H to chase (default: 3)\n"
      << "  --train-samples <int>     Training sample count (default: 600)\n"
      << "  --test-samples <int>      Unseen-graph test samples (default: 200)\n"
      << "  --model-dim <int>         Transformer model_dim (default: 24)\n"
      << "  --head-num <int>          Attention heads (default: 4)\n"
      << "  --ffn-dim <int>           FFN hidden dim (default: 64)\n"
      << "  --block-num <int>         Shared decoder blocks (default: 1)\n"
      << "  --loops <int>             Recurrent loop count K (default: 4)\n"
      << "  --min-train-loops <int>   Random recurrence lower bound, 0=fixed (default: 0)\n"
      << "  --truncated-bptt <int>    Truncated BPTT window m, 0=full BPTT (default: 0)\n"
      << "  --inject-input <0|1>      Inject x_embed each loop (default: 1)\n"
      << "  --epochs <int>            Training epochs (default: 100)\n"
      << "  --batch-size <int>        Minibatch size (default: 32)\n"
      << "  --learning-rate <double>  AdamW learning rate (default: 0.008)\n"
      << "  --weight-decay <double>   AdamW weight decay (default: 0.01)\n"
      << "  --threads <int>           Worker threads, 0=auto (default: 0)\n"
      << "  --trace-loops <int>       Max loops shown in Logit Lens trace (default: 6)\n"
      << "  --early-stop-delta <dbl>  delta_h threshold for early-stop demo (default: 0.05)\n"
      << "  --skip-baseline <0|1>     Skip K=1 baseline comparison (default: 0)\n"
      << "  --log-every <int>         Log interval in epochs (default: 20)\n"
      << "  --rand-seed <int>         Random seed (default: 42)\n"
      << "  --help                    Show this message\n";
}

enum ParseStatus {
  PARSE_OK,
  PARSE_HELP,
  PARSE_ERROR,
};

ParseStatus ParseArgs(int argc, char **argv, Options &opt) {
  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    auto need_val = [&](const char *name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string("Missing value for ") + name);
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return PARSE_HELP;
    } else if (arg == "--nodes") {
      opt.nodes = std::stoi(need_val("--nodes"));
    } else if (arg == "--hops") {
      opt.hops = std::stoi(need_val("--hops"));
    } else if (arg == "--train-samples") {
      opt.train_samples = std::stoi(need_val("--train-samples"));
    } else if (arg == "--test-samples") {
      opt.test_samples = std::stoi(need_val("--test-samples"));
    } else if (arg == "--model-dim") {
      opt.model_dim = std::stoi(need_val("--model-dim"));
    } else if (arg == "--head-num") {
      opt.head_num = std::stoi(need_val("--head-num"));
    } else if (arg == "--ffn-dim") {
      opt.feed_forward_dim = std::stoi(need_val("--ffn-dim"));
    } else if (arg == "--block-num") {
      opt.block_num = std::stoi(need_val("--block-num"));
    } else if (arg == "--loops") {
      opt.loops = std::stoi(need_val("--loops"));
    } else if (arg == "--min-train-loops") {
      opt.min_train_loops = std::stoi(need_val("--min-train-loops"));
    } else if (arg == "--truncated-bptt") {
      opt.truncated_bptt = std::stoi(need_val("--truncated-bptt"));
    } else if (arg == "--inject-input") {
      opt.inject_input = (std::stoi(need_val("--inject-input")) != 0);
    } else if (arg == "--epochs") {
      opt.epochs = std::stoi(need_val("--epochs"));
    } else if (arg == "--batch-size") {
      opt.batch_size = std::stoi(need_val("--batch-size"));
    } else if (arg == "--learning-rate") {
      opt.learning_rate = std::stod(need_val("--learning-rate"));
    } else if (arg == "--weight-decay") {
      opt.weight_decay = std::stod(need_val("--weight-decay"));
    } else if (arg == "--threads") {
      opt.threads = std::stoi(need_val("--threads"));
    } else if (arg == "--trace-loops") {
      opt.trace_loops = std::stoi(need_val("--trace-loops"));
    } else if (arg == "--early-stop-delta") {
      opt.early_stop_delta = std::stod(need_val("--early-stop-delta"));
    } else if (arg == "--skip-baseline") {
      opt.skip_baseline = (std::stoi(need_val("--skip-baseline")) != 0);
    } else if (arg == "--log-every") {
      opt.log_every = std::stoi(need_val("--log-every"));
    } else if (arg == "--rand-seed") {
      opt.rand_seed = std::stoi(need_val("--rand-seed"));
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      PrintUsage(argv[0]);
      return PARSE_ERROR;
    }
  }
  return PARSE_OK;
}

long long CountParams(const deeplearning::MiniTransformerLM &lm) {
  long long total = 0;
  total += static_cast<long long>(lm.vocab_size()) * lm.model_dim(); // embedding
  total += static_cast<long long>(lm.vocab_size()) * lm.model_dim(); // lm head W
  total += lm.vocab_size();                                          // lm head b
  for (const auto &b : lm.decoder().blocks()) {
    const long long d = lm.model_dim();
    const long long f = lm.feed_forward_dim();
    total += 4 * d * d;       // Q, K, V, O
    total += d * f + f;       // FFN 1
    total += f * d + d;       // FFN 2
    if (b.use_layer_norm()) {
      total += 4 * d;         // 2 LayerNorms (gamma + beta)
    }
  }
  return total;
}

std::vector<double> SoftmaxVec(const std::vector<double> &logits) {
  double max_v = *std::max_element(logits.begin(), logits.end());
  std::vector<double> p(logits.size(), 0.0);
  double sum = 0.0;
  for (size_t i = 0; i < logits.size(); i++) {
    p[i] = std::exp(logits[i] - max_v);
    sum += p[i];
  }
  for (double &v : p) {
    v /= sum;
  }
  return p;
}

struct Dataset {
  std::vector<std::vector<int>> train_x;
  std::vector<int> train_y;
  std::vector<int> train_ignore;
  std::vector<std::vector<int>> test_x;
  std::vector<int> test_y;
  std::vector<int> test_ignore;
};

Dataset BuildPointerDataset(const Options &opt) {
  // Enumerate or sample distinct permutations and split at permutation level
  // so test graphs are strictly unseen during training.
  std::vector<std::vector<int>> all_perms;
  const int req_train_perms = (opt.train_samples + opt.nodes - 1) / opt.nodes;
  const int req_test_perms = (opt.test_samples + opt.nodes - 1) / opt.nodes;
  if (opt.nodes <= 7) {
    std::vector<int> p(opt.nodes);
    std::iota(p.begin(), p.end(), 0);
    do {
      all_perms.push_back(p);
    } while (std::next_permutation(p.begin(), p.end()));
    std::mt19937 rng(opt.rand_seed);
    std::shuffle(all_perms.begin(), all_perms.end(), rng);
  } else {
    std::mt19937 rng(opt.rand_seed);
    long long max_unique = 1;
    const long long target_needed =
        static_cast<long long>(req_train_perms) + req_test_perms + 16;
    for (int k = 2; k <= opt.nodes && max_unique < target_needed; k++) {
      max_unique *= k;
    }
    const int needed =
        static_cast<int>(std::min(target_needed, max_unique));
    std::set<std::vector<int>> seen;
    int consecutive_dups = 0;
    while (static_cast<int>(all_perms.size()) < needed &&
           consecutive_dups < 1000) {
      std::vector<int> p(opt.nodes);
      std::iota(p.begin(), p.end(), 0);
      std::shuffle(p.begin(), p.end(), rng);
      if (seen.insert(p).second) {
        all_perms.push_back(std::move(p));
        consecutive_dups = 0;
      } else {
        consecutive_dups++;
      }
    }
  }

  const int total_perms = static_cast<int>(all_perms.size());
  int train_perm_count = std::min(req_train_perms, total_perms);
  if (opt.test_samples > 0 && total_perms >= 2 &&
      total_perms - train_perm_count < req_test_perms) {
    const int reserved_test = std::min(req_test_perms, std::max(1, total_perms / 2));
    train_perm_count = std::max(1, total_perms - reserved_test);
  }

  auto chase = [&](const std::vector<int> &perm, int start) {
    int cur = start;
    for (int h = 0; h < opt.hops; h++) {
      cur = perm[cur];
    }
    return cur;
  };

  Dataset ds;
  std::mt19937 rng(opt.rand_seed + 101);
  auto fill_split = [&](int perm_begin, int perm_end, int max_samples,
                        std::vector<std::vector<int>> &xs,
                        std::vector<int> &ys, std::vector<int> &ignores) {
    std::vector<std::pair<std::vector<int>, int>> pairs;
    for (int idx = perm_begin; idx < perm_end; idx++) {
      const auto &perm = all_perms[idx];
      for (int s = 0; s < opt.nodes; s++) {
        std::vector<int> seq = perm;
        seq.push_back(s);
        pairs.push_back({std::move(seq), chase(perm, s)});
      }
    }
    std::shuffle(pairs.begin(), pairs.end(), rng);
    const int take = std::min(max_samples, static_cast<int>(pairs.size()));
    xs.reserve(take);
    ys.reserve(take);
    ignores.assign(take, opt.nodes); // loss only on final 'start' position
    for (int i = 0; i < take; i++) {
      xs.push_back(std::move(pairs[i].first));
      ys.push_back(pairs[i].second);
    }
  };

  fill_split(0, train_perm_count, opt.train_samples, ds.train_x, ds.train_y,
             ds.train_ignore);
  fill_split(train_perm_count, static_cast<int>(all_perms.size()),
             opt.test_samples, ds.test_x, ds.test_y, ds.test_ignore);
  return ds;
}

double EvalAccuracy(deeplearning::MiniTransformerLM &lm,
                    const std::vector<std::vector<int>> &xs,
                    const std::vector<int> &ys) {
  int correct = 0;
  for (size_t i = 0; i < xs.size(); i++) {
    int pred = -1;
    if (lm.PredictNextToken(xs[i], pred, true) ==
            deeplearning::MiniTransformerLM::SUCCESS &&
        pred == ys[i]) {
      correct++;
    }
  }
  return xs.empty() ? 0.0 : static_cast<double>(correct) / xs.size();
}

bool TrainAndReport(const std::string &label,
                    deeplearning::MiniTransformerLM &lm, const Dataset &ds,
                    const Options &opt, int threads, double &final_te) {
  final_te = 0.0;
  std::cout << "\n=== " << label << " ===\n";
  std::cout << "blocks=" << lm.block_num() << ", loops=" << lm.loop_num()
            << ", min_train_loops=" << lm.min_train_loops()
            << ", trunc_bptt=" << lm.truncated_bptt_steps()
            << ", inject_input=" << (lm.loop_inject_input() ? "on" : "off")
            << ", params=" << CountParams(lm) << "\n";

  const auto t0 = std::chrono::steady_clock::now();
  auto rc = lm.TrainNextTokenBatchParallel(
      ds.train_x, ds.train_y, opt.batch_size, threads,
      [&](int epoch, double avg_loss, bool & /*early_stop*/) {
        const int ep = epoch + 1;
        if (ep == 1 || ep == opt.epochs ||
            (opt.log_every > 0 && ep % opt.log_every == 0)) {
          const double tr_acc = EvalAccuracy(lm, ds.train_x, ds.train_y);
          const double te_acc = EvalAccuracy(lm, ds.test_x, ds.test_y);
          std::cout << "  epoch " << std::setw(4) << ep
                    << " | loss=" << std::fixed << std::setprecision(4)
                    << avg_loss << " | train_acc=" << std::setprecision(1)
                    << tr_acc * 100.0 << "% | test_acc=" << te_acc * 100.0
                    << "%\n";
        }
      },
      opt.epochs, opt.learning_rate, nullptr, nullptr, ds.train_ignore);
  if (rc != deeplearning::MiniTransformerLM::SUCCESS) {
    std::cerr << "Training failed: " << lm.err_msg() << "\n";
    return false;
  }
  const double sec = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
  final_te = EvalAccuracy(lm, ds.test_x, ds.test_y);
  std::cout << "  done in " << std::fixed << std::setprecision(2) << sec
            << "s | final test_acc=" << std::setprecision(1)
            << final_te * 100.0 << "%\n";
  return true;
}

void PrintLogitLensTrace(deeplearning::MiniTransformerLM &lm,
                         const std::vector<int> &sample, int target,
                         const Options &opt) {
  std::cout << "\n=== Logit Lens Trace (unseen test graph) ===\n";
  std::cout << "Permutation p = [";
  for (int i = 0; i < opt.nodes; i++) {
    std::cout << sample[i] << (i + 1 < opt.nodes ? ", " : "");
  }
  std::cout << "], start = " << sample.back() << ", chain: ";
  int cur = sample.back();
  std::cout << cur;
  for (int h = 0; h < opt.hops; h++) {
    cur = sample[cur];
    std::cout << " -> " << cur;
  }
  std::cout << " (target=" << target << ")\n";

  std::vector<deeplearning::MiniTransformerLM::Matrix> per_loop_logits;
  std::vector<double> per_loop_deltas;
  const int max_k = std::max(opt.trace_loops, opt.loops);
  if (lm.ForwardWithLoopTrace(sample, max_k, per_loop_logits, per_loop_deltas,
                              0.0) !=
      deeplearning::MiniTransformerLM::SUCCESS) {
    std::cerr << "ForwardWithLoopTrace failed: " << lm.err_msg() << "\n";
    return;
  }

  std::cout << "  loop k |  delta_h  | pred | P(pred) | P(target)\n";
  std::cout << "  -------+-----------+------+---------+----------\n";
  for (size_t k = 0; k < per_loop_logits.size(); k++) {
    const auto probs = SoftmaxVec(per_loop_logits[k].back());
    int pred = static_cast<int>(
        std::max_element(probs.begin(), probs.end()) - probs.begin());
    std::cout << "  " << std::setw(6) << (k + 1) << " | " << std::setw(9)
              << std::fixed << std::setprecision(4) << per_loop_deltas[k]
              << " | " << std::setw(4) << pred << " | " << std::setw(6)
              << std::setprecision(1) << probs[pred] * 100.0 << "% | "
              << std::setw(7) << probs[target] * 100.0 << "%"
              << (pred == target ? "  OK" : "") << "\n";
  }

  // Show convergence early-stopping behavior on the same sample
  std::vector<deeplearning::MiniTransformerLM::Matrix> early_logits;
  std::vector<double> early_deltas;
  if (lm.ForwardWithLoopTrace(sample, max_k, early_logits, early_deltas,
                              opt.early_stop_delta) ==
      deeplearning::MiniTransformerLM::SUCCESS) {
    std::cout << "  Early-stop check (threshold delta_h < " << std::fixed
              << std::setprecision(3) << opt.early_stop_delta << "): ran "
              << early_logits.size() << " / " << max_k << " loops.\n";
  }
}

} // namespace

int main(int argc, char **argv) {
  Options opt;
  try {
    const ParseStatus status = ParseArgs(argc, argv, opt);
    if (status == PARSE_HELP) {
      return 0;
    }
    if (status == PARSE_ERROR) {
      return 1;
    }
  } catch (const std::exception &ex) {
    std::cerr << "Argument error: " << ex.what() << "\n";
    PrintUsage(argv[0]);
    return 1;
  }
  if (opt.nodes < 3 || opt.hops < 1 || opt.train_samples < 1 ||
      opt.test_samples < 0 || opt.model_dim <= 0 || opt.head_num <= 0 ||
      opt.model_dim % opt.head_num != 0 || opt.feed_forward_dim <= 0 ||
      opt.block_num < 0 || opt.loops < 1 || opt.min_train_loops < 0 ||
      opt.min_train_loops > opt.loops || opt.truncated_bptt < 0 ||
      opt.epochs <= 0 || opt.batch_size <= 0 ||
      !std::isfinite(opt.learning_rate) || opt.learning_rate <= 0.0 ||
      !std::isfinite(opt.weight_decay) || opt.weight_decay < 0.0 ||
      opt.trace_loops < 1 || !std::isfinite(opt.early_stop_delta) ||
      opt.early_stop_delta < 0.0) {
    std::cerr << "Invalid option values. Run with --help for usage.\n";
    return 1;
  }

  int threads = opt.threads;
  if (threads <= 0) {
    threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) {
      threads = 1;
    }
    threads = std::min(threads, 8);
  }

  Dataset ds = BuildPointerDataset(opt);
  std::cout << "Looped Transformer Pointer-Chasing Demo\n"
            << "  nodes=" << opt.nodes << ", hops=" << opt.hops
            << ", train=" << ds.train_x.size()
            << ", test(unseen graphs)=" << ds.test_x.size()
            << ", threads=" << threads << "\n";

  auto make_cfg = [&](int loops, int min_loops, int trunc_bptt) {
    deeplearning::MiniTransformerLM::Config cfg;
    cfg.vocab_size_ = opt.nodes;
    cfg.model_dim_ = opt.model_dim;
    cfg.head_num_ = opt.head_num;
    cfg.feed_forward_dim_ = opt.feed_forward_dim;
    cfg.block_num_ = opt.block_num;
    cfg.rand_seed_ = opt.rand_seed;
    cfg.max_context_size_ = opt.nodes + 1;
    cfg.backbone_type_ = deeplearning::MiniTransformerLM::BACKBONE_DECODER;
    cfg.use_positional_encoding_ = true;
    cfg.scale_embedding_ = true;
    cfg.use_layer_norm_ = true;
    cfg.loop_num_ = loops;
    cfg.loop_inject_input_ = opt.inject_input;
    cfg.min_train_loops_ = min_loops;
    cfg.truncated_bptt_steps_ = trunc_bptt;
    cfg.block_learning_rate_scale_ = 1.0;
    cfg.weight_decay_ = opt.weight_decay;
    return cfg;
  };

  double base_acc = -1.0;
  if (!opt.skip_baseline) {
    deeplearning::MiniTransformerLM baseline;
    if (baseline.Init(make_cfg(1, 0, 0)) !=
        deeplearning::MiniTransformerLM::SUCCESS) {
      std::cerr << "Baseline init failed: " << baseline.err_msg() << "\n";
      return 1;
    }
    if (!TrainAndReport("Baseline: Standard Transformer (K=1)", baseline, ds,
                        opt, threads, base_acc)) {
      return 1;
    }
  }

  deeplearning::MiniTransformerLM looped;
  if (looped.Init(make_cfg(opt.loops, opt.min_train_loops, opt.truncated_bptt)) !=
      deeplearning::MiniTransformerLM::SUCCESS) {
    std::cerr << "Looped init failed: " << looped.err_msg() << "\n";
    return 1;
  }
  double looped_acc = 0.0;
  if (!TrainAndReport("Looped Transformer (same params, K=" +
                          std::to_string(opt.loops) + ")",
                      looped, ds, opt, threads, looped_acc)) {
    return 1;
  }

  if (!opt.skip_baseline) {
    std::cout << "\nSummary: same parameter budget (" << CountParams(looped)
              << " params) | Standard(K=1) test_acc=" << std::fixed
              << std::setprecision(1) << base_acc * 100.0
              << "% vs Looped(K=" << opt.loops
              << ") test_acc=" << looped_acc * 100.0 << "%\n";
  }

  if (!ds.test_x.empty()) {
    PrintLogitLensTrace(looped, ds.test_x[0], ds.test_y[0], opt);
  }
  return 0;
}
