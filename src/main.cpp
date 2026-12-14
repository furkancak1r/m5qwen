#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <random>
#include <map>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "gpu.hpp"
#include "gpu_graph.hpp"
#include "gpu_ops.hpp"
#include "quant.hpp"
#include "model.hpp"
#include "monitor.hpp"
#include "ops.hpp"
#include "qwen4.hpp"
#include "tokenizer.hpp"

namespace {

const char* kUsage =
    "kullanım:\n"
    "  m5qwen inspect <model.gguf>   GGUF başlığını ve tensör tablosunu özetle\n"
    "  m5qwen meta <model.gguf>      Tüm metadata anahtarlarını dök\n"
    "  m5qwen verify <model.gguf>    Tüm tensörlerin dosya sınırlarını doğrula\n"
    "  m5qwen devices               Metal cihazını ve donanım durumunu göster\n"
    "  m5qwen guard                 Termal/bellek/swap durumunu tek satırda göster\n";

std::string human_bytes(uint64_t b) {
  char buf[64];
  if (b >= (1ull << 30)) std::snprintf(buf, sizeof(buf), "%.2f GiB", b / double(1ull << 30));
  else if (b >= (1ull << 20)) std::snprintf(buf, sizeof(buf), "%.1f MiB", b / double(1ull << 20));
  else std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(b));
  return buf;
}

int meta(const std::string& path) {
  m5qwen::GGUF g(path);
  for (const auto& [k, v] : g.metadata()) {
    std::printf("%s = ", k.c_str());
    if (v.type == m5qwen::GGUFType::STRING) {
      std::printf("%s", std::get<std::string>(v.value).c_str());
    } else if (v.type == m5qwen::GGUFType::ARRAY) {
      const auto& arr = std::get<m5qwen::GGUFArray>(v.value);
      std::printf("[");
      for (size_t i = 0; i < arr.size(); i++) {
        if (i) std::printf(", ");
        const auto& e = arr[i];
        if (e.type == m5qwen::GGUFType::STRING) std::printf("%s", std::get<std::string>(e.value).c_str());
        else if (e.type == m5qwen::GGUFType::UINT32) std::printf("%u", std::get<uint32_t>(e.value));
        else if (e.type == m5qwen::GGUFType::INT32) std::printf("%d", std::get<int32_t>(e.value));
        else if (e.type == m5qwen::GGUFType::UINT64) std::printf("%llu", (unsigned long long)std::get<uint64_t>(e.value));
        else if (e.type == m5qwen::GGUFType::FLOAT32) std::printf("%g", std::get<float>(e.value));
        else if (e.type == m5qwen::GGUFType::BOOL) std::printf("%s", std::get<bool>(e.value) ? "true" : "false");
        else std::printf("?");
      }
      std::printf("]");
    } else if (v.type == m5qwen::GGUFType::UINT32) {
      std::printf("%u", std::get<uint32_t>(v.value));
    } else if (v.type == m5qwen::GGUFType::INT32) {
      std::printf("%d", std::get<int32_t>(v.value));
    } else if (v.type == m5qwen::GGUFType::UINT64) {
      std::printf("%llu", (unsigned long long)std::get<uint64_t>(v.value));
    } else if (v.type == m5qwen::GGUFType::FLOAT32) {
      std::printf("%g", std::get<float>(v.value));
    } else if (v.type == m5qwen::GGUFType::BOOL) {
      std::printf("%s", std::get<bool>(v.value) ? "true" : "false");
    } else {
      std::printf("<%s>", m5qwen::GGUF::type_name(v.type).c_str());
    }
    std::printf("\n");
  }
  return 0;
}

int tensors(const std::string& path) {
  m5qwen::GGUF g(path);
  for (const auto& t : g.tensors()) {
    std::printf("%-44s tip=%-6s [", t.name.c_str(), m5qwen::GGUF::tensor_type_name(t.type).c_str());
    for (size_t d = 0; d < t.dims.size(); d++)
      std::printf("%s%llu", d ? "," : "", static_cast<unsigned long long>(t.dims[d]));
    std::printf("]\n");
  }
  return 0;
}

int tokenize(const std::string& path, const std::string& text) {
  std::string file = path;
  if (std::filesystem::is_directory(path)) {
    for (const auto& e : std::filesystem::directory_iterator(path)) {
      const std::string n = e.path().filename().string();
      if (e.is_regular_file() && e.path().extension() == ".gguf" && n.find("mmproj") == std::string::npos) {
        file = e.path().string();
        break;
      }
    }
  }
  m5qwen::GGUF g(file);
  m5qwen::Tokenizer t(g);
  std::vector<uint32_t> ids = t.encode(text);
  std::printf("token sayısı: %zu\n", ids.size());
  for (size_t i = 0; i < ids.size(); i++) std::printf("%s%u", i ? " " : "", ids[i]);
  std::printf("\ngeri çözüm: %s\n", t.decode(ids).c_str());
  return 0;
}

int probe(const std::string& path, const std::string& name, int groups) {
  m5qwen::TensorStore store;
  store.add_file(path);
  const m5qwen::TensorRef& t = store.at(name);
  const uint64_t in = t.info->dims.size() >= 1 ? t.ne(0) : 1;
  const uint64_t out = t.info->dims.size() >= 2 ? t.ne(1) : 1;
  std::vector<float> row(in);
  std::printf("%s  tip=%s  [%llu%s]\n", name.c_str(), m5qwen::GGUF::tensor_type_name(t.type()).c_str(),
              (unsigned long long)in, t.info->dims.size() >= 2 ? ("x" + std::to_string(out)).c_str() : "");
  if (t.info->dims.size() == 1) {
    m5qwen::dequant_row(t, 0, row.data());
    double sum = 0, sq = 0; float mn = row[0], mx = row[0];
    for (uint64_t i = 0; i < in; i++) { sum += row[i]; sq += double(row[i]) * row[i]; mn = std::min(mn, row[i]); mx = std::max(mx, row[i]); }
    std::printf("min=%g max=%g ort=%g std=%g\n", mn, mx, sum / in, std::sqrt(sq / in - (sum / in) * (sum / in)));
    return 0;
  }
  const uint64_t step = std::max<uint64_t>(1, out / groups);
  for (uint64_t g = 0; g < out; g += step) {
    double sum = 0, sq = 0; float mn = 1e30f, mx = -1e30f;
    // grup içindeki tüm satırların birleşik istatistiği
    for (uint64_t o = g; o < std::min<uint64_t>(out, g + step); o++) {
      m5qwen::dequant_row(t, o, row.data());
      for (uint64_t i = 0; i < in; i++) { sum += row[i]; sq += double(row[i]) * row[i]; mn = std::min(mn, row[i]); mx = std::max(mx, row[i]); }
    }
    const uint64_t n = in * std::min<uint64_t>(out - g, step);
    const double mean = sum / n, var = sq / n - mean * mean;
    std::printf("satır %5llu..%-5llu  min=%9.5f max=%9.5f ort=%9.6f std=%9.6f\n", (unsigned long long)g,
                (unsigned long long)(std::min<uint64_t>(out, g + step) - 1), mn, mx, mean, std::sqrt(std::max(0.0, var)));
  }
  return 0;
}

int dump_tensor(const std::string& path, const std::string& name, uint64_t row0, uint64_t count, const std::string& out_path) {
  m5qwen::TensorStore store;
  store.add_file(path);
  const m5qwen::TensorRef& t = store.at(name);
  const uint64_t in = t.ne(0);
  std::vector<float> buf(in);
  FILE* f = std::fopen(out_path.c_str(), "wb");
  if (f == nullptr) { std::fprintf(stderr, "yazılamadı: %s\n", out_path.c_str()); return 1; }
  const uint64_t total_rows = t.elements() / in;
  for (uint64_t r = row0; r < row0 + count && r < total_rows; r++) {
    m5qwen::dequant_row(t, r, buf.data());
    std::fwrite(buf.data(), sizeof(float), in, f);
  }
  std::fclose(f);
  std::printf("%s satır %llu..%llu -> %s (%llu float)\n", name.c_str(), (unsigned long long)row0,
              (unsigned long long)(row0 + count - 1), out_path.c_str(), (unsigned long long)(count * in));
  return 0;
}

int mv_test(const std::string& path, const std::string& name, const std::string& in_path, const std::string& out_path) {
  m5qwen::TensorStore store;
  store.add_file(path);
  const m5qwen::TensorRef& t = store.at(name);
  std::vector<float> x(t.ne(0)), y(t.ne(1));
  FILE* fi = std::fopen(in_path.c_str(), "rb");
  if (fi == nullptr) { std::fprintf(stderr, "açılamadı: %s\n", in_path.c_str()); return 1; }
  if (std::fread(x.data(), sizeof(float), x.size(), fi) != x.size()) { std::fprintf(stderr, "eksik girdi\n"); std::fclose(fi); return 1; }
  std::fclose(fi);
  m5qwen::matvec(t, x.data(), y.data());
  FILE* fo = std::fopen(out_path.c_str(), "wb");
  std::fwrite(y.data(), sizeof(float), y.size(), fo);
  std::fclose(fo);
  std::printf("matvec %s: %zu -> %zu\n", name.c_str(), x.size(), y.size());
  return 0;
}

int verify(const std::string& path) {
  m5qwen::GGUF g(path);
  uint64_t checked = 0, bad = 0;
  for (const auto& t : g.tensors()) {
    uint64_t elems = 1;
    for (auto d : t.dims) elems *= d;
    uint64_t nb = m5qwen::tensor_bytes(t.type, elems);
    if (nb == 0) { std::printf("BILINMEYEN TIP: %s tip=%u\n", t.name.c_str(), t.type); bad++; continue; }
    uint64_t end = g.data_offset() + t.offset + nb;
    if (end > g.file_size()) { std::printf("DOSYA SONUNU ASIYOR: %s bitis=%llu boyut=%llu\n", t.name.c_str(), (unsigned long long)end, (unsigned long long)g.file_size()); bad++; }
    checked++;
  }
  std::printf("doğrulanan tensör: %llu, hatalı: %llu, veri ofseti: %llu\n", (unsigned long long)checked, (unsigned long long)bad, (unsigned long long)g.data_offset());
  return bad == 0 ? 0 : 1;
}

int inspect(const std::string& path) {
  m5qwen::GGUF g(path);
  std::printf("dosya:      %s\n", path.c_str());
  std::printf("boyut:      %s (şu anki)\n", human_bytes(g.file_size()).c_str());
  std::printf("GGUF sürüm: %u\n", g.version());
  std::printf("tensör:     %llu\n", static_cast<unsigned long long>(g.tensor_count()));
  std::printf("veri ofs.:  %llu\n", static_cast<unsigned long long>(g.data_offset()));
  std::printf("mimari:     %s\n", g.get_string("general.architecture", "?").c_str());
  std::printf("ad:         %s\n", g.get_string("general.name", "?").c_str());

  static const char* kKeys[] = {
      "block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
      "expert_count", "expert_used_count", "context_length", "feed_forward_length",
      "attention.key_length", "attention.value_length",
  };
  const std::string arch = g.get_string("general.architecture", "");
  std::printf("--- mimari parametreleri ---\n");
  for (const char* k : kKeys) {
    const std::string full = arch + "." + k;
    if (g.find(full) != nullptr) std::printf("%-32s %llu\n", full.c_str(), static_cast<unsigned long long>(g.get_uint(full)));
  }

  std::map<std::string, int> type_hist;
  std::map<std::string, uint64_t> type_bytes;
  uint64_t total = 0;
  for (const auto& t : g.tensors()) {
    uint64_t elems = 1;
    for (auto d : t.dims) elems *= d;
    std::string tn = m5qwen::GGUF::tensor_type_name(t.type);
    type_hist[tn]++;
    uint64_t nb = m5qwen::tensor_bytes(t.type, elems);
    type_bytes[tn] += nb;
    total += nb;
  }
  std::printf("--- tensör tür dağılımı ---\n");
  for (auto& [name, count] : type_hist) {
    std::printf("%-8s %4d tensör  %s\n", name.c_str(), count, human_bytes(type_bytes[name]).c_str());
  }
  std::printf("toplam tensor verisi: %s\n", human_bytes(total).c_str());
  std::printf("--- ilk 5 tensör ---\n");
  for (size_t i = 0; i < g.tensors().size() && i < 5; i++) {
    const auto& t = g.tensors()[i];
    std::printf("%-48s tip=%-6s boyut=[", t.name.c_str(), m5qwen::GGUF::tensor_type_name(t.type).c_str());
    for (size_t d = 0; d < t.dims.size(); d++) std::printf("%s%llu", d ? "," : "", static_cast<unsigned long long>(t.dims[d]));
    std::printf("]\n");
  }
  return 0;
}

// Model yolundan GGUF parçalarını çöz: dizin ise mmproj hariç tüm .gguf'lar.
std::vector<std::string> resolve_model_files(const std::string& path) {
  std::vector<std::string> files;
  if (std::filesystem::is_directory(path)) {
    for (const auto& e : std::filesystem::directory_iterator(path)) {
      if (!e.is_regular_file()) continue;
      const std::string n = e.path().filename().string();
      if (e.path().extension() != ".gguf") continue;
      if (n.find("mmproj") != std::string::npos) continue;
      files.push_back(e.path().string());
    }
    std::sort(files.begin(), files.end());
  } else {
    files.push_back(path);
  }
  if (files.empty()) throw std::runtime_error("model dosyası bulunamadı: " + path);
  return files;
}

// Sohbet şablonu (Qwen4, yalnız metin): sistem + kullanıcı + üretim istemi.
std::vector<uint32_t> chat_prompt(const m5qwen::Tokenizer& tok, const std::string& user,
                                  const std::string& effort = "xhigh") {
  std::vector<uint32_t> ids;
  auto emit = [&](const std::string& s) {
    auto t = tok.encode(s);
    ids.insert(ids.end(), t.begin(), t.end());
  };
  const uint32_t im_start = tok.special("<|im_start|>");
  const uint32_t im_end = tok.special("<|im_end|>");
  auto msg = [&](const std::string& role, const std::string& body) {
    ids.push_back(im_start);
    emit(role + "\n" + body);
    ids.push_back(im_end);
  };
  msg("system", "Reasoning effort is set to " + effort + ".");
  msg("user", user);
  ids.push_back(im_start);
  emit("assistant\n");
  emit(" thinking");
  return ids;
}

int forward_ids(const std::string& path, const std::string& id_list, const std::string& out_path) {
  auto files = resolve_model_files(path);
  m5qwen::Qwen4Model model(files);
  std::vector<uint32_t> ids;
  size_t i = 0;
  while (i < id_list.size()) {
    size_t j = id_list.find(',', i);
    if (j == std::string::npos) j = id_list.size();
    ids.push_back(uint32_t(std::stoul(id_list.substr(i, j - i))));
    i = j + 1;
  }
  model.reset();
  const auto& logits = model.prefill(ids);
  if (!out_path.empty()) {
    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (f == nullptr) { std::fprintf(stderr, "yazılamadı: %s\n", out_path.c_str()); return 1; }
    std::fwrite(logits.data(), sizeof(float), logits.size(), f);
    std::fclose(f);
  }
  uint32_t best = model.argmax();
  std::printf("token sayısı: %zu  logit: %zu  argmax: %u (%g)\n", ids.size(), logits.size(), best, logits[best]);
  return 0;
}

int score_ids(const std::string& path, const std::string& id_list) {
  auto files = resolve_model_files(path);
  m5qwen::Qwen4Model model(files);
  std::vector<uint32_t> ids;
  size_t i = 0;
  while (i < id_list.size()) {
    size_t j = id_list.find(',', i);
    if (j == std::string::npos) j = id_list.size();
    ids.push_back(uint32_t(std::stoul(id_list.substr(i, j - i))));
    i = j + 1;
  }
  if (ids.size() < 2) { std::fprintf(stderr, "en az 2 token gerekli\n"); return 1; }
  model.reset();
  double logprob_sum = 0;
  for (size_t t = 0; t + 1 < ids.size(); t++) {
    const auto& lg = model.forward(ids[t], uint32_t(t));
    // log-softmax içinden hedef token
    float maxv = lg[0];
    for (float v : lg) maxv = std::max(maxv, v);
    double z = 0;
    for (float v : lg) z += std::exp(double(v - maxv));
    const double logp = double(lg[ids[t + 1]]) - maxv - std::log(z);
    uint32_t rank = 1;
    for (float v : lg) rank += v > lg[ids[t + 1]];
    logprob_sum += logp;
    std::printf("t=%zu hedef=%u rank=%u logp=%.4f\n", t, ids[t + 1], rank, logp);
  }
  std::printf("ortalama logp: %.4f\n", logprob_sum / double(ids.size() - 1));
  return 0;
}

int gputest(const std::string& path, const std::string& metallib) {
  auto files = resolve_model_files(path);
  m5qwen::TensorStore store;
  for (const auto& f : files) store.add_file(f);
  m5qwen::gpu_init(metallib);
  std::printf("GPU: %s\n", m5qwen::Gpu::get().device_name().c_str());

  // her nicem türünden bir örnek tensör (2-B veya 3-B uzman; en büyük çıktılı)
  std::map<uint32_t, const m5qwen::TensorRef*> samples;
  for (const auto& [name, t] : store.all()) {
    if (t.info->dims.size() < 2) continue;
    if (t.type() == 20) continue;  // IQ4_NL yalnız dev PLE tablosunda; matvec değil satır-gather kullanılır
    auto it = samples.find(t.type());
    if (it == samples.end() || t.ne(1) > it->second->ne(1)) samples[t.type()] = &t;
  }
  int fails = 0;
  // dev tensörlerde yalnız ilk satırları karşılaştır
  std::vector<m5qwen::GGUFTensorInfo> trimmed;
  trimmed.reserve(samples.size());
  for (const auto& [type, t] : samples) {
    trimmed.push_back(*t->info);
    if (trimmed.back().dims.at(1) > 65536) trimmed.back().dims[1] = 65536;
  }
  size_t si = 0;
  for (const auto& [type, t0] : samples) {
    const m5qwen::TensorRef t{ t0->file, &trimmed[si++], t0->data };
    std::vector<float> x(t.ne(0)), y_cpu(t.ne(1)), y_gpu(t.ne(1));
    uint32_t seed = 12345;
    for (auto& v : x) { seed = seed * 1664525u + 1013904223u; v = float(seed >> 8) / float(1u << 24) - 0.5f; }
    m5qwen::gpu_matvec(t, x.data(), y_gpu.data());  // ısınma
    auto ta = std::chrono::steady_clock::now();
    for (uint64_t o = 0; o < t.ne(1); o++) y_cpu[o] = m5qwen::dot_row(t.data + o * m5qwen::tensor_bytes(type, t.ne(0)), type, x.data(), int64_t(t.ne(0)));
    auto tb = std::chrono::steady_clock::now();
    if (!m5qwen::gpu_matvec(t, x.data(), y_gpu.data())) { std::printf("tür %u: GPU başarısız\n", type); fails++; continue; }
    auto tc = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(tb - ta).count();
    const double gpu_ms = std::chrono::duration<double, std::milli>(tc - tb).count();
    float maxd = 0;
    for (uint64_t o = 0; o < t.ne(1); o++) maxd = std::max(maxd, std::fabs(y_cpu[o] - y_gpu[o]));
    float rms = 0;
    for (float v : y_cpu) rms += v * v;
    rms = std::sqrt(rms / float(y_cpu.size()));
    const bool ok = maxd <= 1e-3f * std::max(rms, 1e-6f) + 1e-5f;
    std::printf("%-8s %-40s [%llu x %llu] max|fark|=%.3e rms=%.5f %s  cpu=%.1fms gpu=%.1fms (%.1fx)\n",
                m5qwen::GGUF::tensor_type_name(type).c_str(), t0->name().c_str(),
                (unsigned long long)t.ne(0), (unsigned long long)t.ne(1), maxd, rms, ok ? "OK" : "FARK",
                cpu_ms, gpu_ms, cpu_ms / std::max(gpu_ms, 1e-6));
    fails += ok ? 0 : 1;
  }
  return fails == 0 ? 0 : 1;
}

bool write_snapshot(const std::string& path, const m5qwen::Qwen4Model::StateSnapshot& sn,
                    const std::vector<uint32_t>& ids);
bool read_snapshot(const std::string& path, m5qwen::Qwen4Model::StateSnapshot& sn,
                   std::vector<uint32_t>& ids);

int run_model(const std::string& path, const std::string& prompt, int max_tokens, bool raw,
              bool greedy = true, float temp = 1.0f, int top_k = 20, float top_p = 0.95f, uint32_t seed = 0,
              bool use_pcache = false) {
  auto files = resolve_model_files(path);
  m5qwen::Qwen4Model model(files);
  std::printf("%s\n", model.config().text().c_str());
  m5qwen::GGUF g(files.front());
  m5qwen::Tokenizer tok(g);

  std::vector<uint32_t> ids = raw ? tok.encode(prompt) : chat_prompt(tok, prompt);
  std::printf("istem tokenı: %zu\n---\n", ids.size());
  model.reset();
  std::string pcfile;
  bool pc_hit = false;
  if (use_pcache) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t id : ids) { h ^= id; h *= 1099511628211ull; }
    const char* home = std::getenv("HOME");
    pcfile = std::string(home ? home : ".") + "/.cache/m5qwen/prefix-" + std::to_string(h) + ".bin";
    m5qwen::Qwen4Model::StateSnapshot sn;
    std::vector<uint32_t> stored;
    if (read_snapshot(pcfile, sn, stored) && stored == ids && sn.pos == ids.size()) {
      model.restore_state(sn);
      pc_hit = true;
      std::printf("[prefix-cache hit]\n");
    }
  }

  const uint32_t eos = model.config().eos_token_id;
  const uint32_t im_end = tok.special("<|im_end|>");
  std::mt19937 rng(seed);
  std::vector<std::pair<float, uint32_t>> cand;
  auto sample = [&](const std::vector<float>& logits) -> uint32_t {
    if (greedy) {
      uint32_t best = 0;
      for (uint32_t i = 1; i < logits.size(); i++)
        if (logits[i] > logits[best]) best = i;
      return best;
    }
    cand.clear();
    for (uint32_t i = 0; i < logits.size(); i++) cand.push_back({logits[i] / temp, i});
    const size_t k = std::min<size_t>(top_k > 0 ? top_k : cand.size(), cand.size());
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](auto& a, auto& b) { return a.first > b.first; });
    cand.resize(k);
    float maxv = cand[0].first;
    double sum = 0;
    for (auto& c : cand) { c.first = std::exp(c.first - maxv); sum += c.first; }
    // top-p (nucleus)
    if (top_p < 1.0f) {
      double acc = 0;
      size_t n = 0;
      for (; n < cand.size(); n++) {
        acc += cand[n].first / sum;
        if (acc >= top_p) { n++; break; }
      }
      cand.resize(std::max<size_t>(1, n));
      double s2 = 0;
      for (auto& c : cand) s2 += c.first;
      sum = s2;
    }
    std::uniform_real_distribution<double> dist(0.0, sum);
    double r = dist(rng);
    for (auto& c : cand) { r -= c.first; if (r <= 0) return c.second; }
    return cand.back().second;
  };
  uint32_t token = 0;
  for (int i = 0; i <= max_tokens; i++) {
    const auto& logits = (i == 0 && pc_hit) ? model.prefill({})
                                            : model.prefill(i == 0 ? ids : std::vector<uint32_t>{token},
                                                            i == 0 ? 0 : uint32_t(ids.size() + i - 1));
    token = sample(logits);
    if (i == 0 && use_pcache && !pc_hit) {
      auto sn = model.save_state(uint32_t(ids.size()));
      // dizini oluştur
      std::string dir = pcfile.substr(0, pcfile.find_last_of('/'));
      std::filesystem::create_directories(dir);
      write_snapshot(pcfile, sn, ids);
    }
    if (i == max_tokens) break;
    if (token == eos || token == im_end) { std::printf("\n[dur: %u]\n", token); break; }
    std::printf("%s", tok.decode({token}).c_str());
    std::fflush(stdout);
    (void)logits;
  }
  std::printf("\n---\nbitti\n");
  return 0;
}

int logits_dump(const std::string& path, const std::string& text, int top) {
  auto files = resolve_model_files(path);
  m5qwen::Qwen4Model model(files);
  m5qwen::GGUF g(files.front());
  m5qwen::Tokenizer tok(g);
  std::vector<uint32_t> ids = tok.encode(text);
  model.reset();
  const auto& logits = model.prefill(ids);
  std::vector<uint32_t> order(logits.size());
  for (uint32_t i = 0; i < order.size(); i++) order[i] = i;
  std::partial_sort(order.begin(), order.begin() + top, order.end(),
                    [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
  for (int i = 0; i < top; i++)
    std::printf("%2d  %9.4f  %5u  %s\n", i, logits[order[i]], order[i], tok.token(order[i]).c_str());
  return 0;
}

}  // namespace

// --gpu verilmişse Metal'i başlat ve matvec kancalarını bağla.
bool setup_gpu(int argc, char** argv) {
  for (int i = 0; i < argc; i++) {
    if (std::string(argv[i]) != "--gpu") continue;
    const char* ml = std::getenv("M5Q_METALLIB");
    const std::string path = ml != nullptr ? ml : "build/m5qwen.metallib";
    m5qwen::gpu_init(path);
    setenv("M5Q_GPU", "1", 1);  // Qwen4Model bunu görüp forward_gpu kullanır
    return true;
  }
  return false;
}

int gmmtest(const std::string& path, const std::string& metallib) {
  auto files = resolve_model_files(path);
  m5qwen::TensorStore store;
  for (const auto& f : files) store.add_file(f);
  m5qwen::gpu_init(metallib);
  const m5qwen::TensorRef* tp = nullptr;
  for (const auto& [name, t] : store.all()) {
    if (t.info->dims.size() == 2 && t.ne(0) >= 64 && t.ne(1) >= 16) { tp = &t; break; }
  }
  if (tp == nullptr) { std::printf("uygun tensor yok\n"); return 1; }
  const m5qwen::TensorRef& w = *tp;
  const int T = 4;
  const uint64_t in = w.ne(0), out = w.ne(1);
  std::vector<float> X(in * T), Yref(out * T);
  uint32_t seed = 777;
  for (auto& v : X) { seed = seed * 1664525u + 1013904223u; v = float(seed >> 8) / float(1u << 24) - 0.5f; }
  for (uint64_t o = 0; o < out; o++)
    for (int t = 0; t < T; t++)
      Yref[t * out + o] = m5qwen::dot_row(w.data + o * m5qwen::tensor_bytes(w.type(), in), w.type(), X.data() + t * in, int64_t(in));
  m5qwen::GpuBuffer xb(in * T * sizeof(float)), yb(out * T * sizeof(float));
  std::memcpy(xb.contents(), X.data(), in * T * sizeof(float));
  m5qwen::GpuGraph G;
  auto ta = std::chrono::steady_clock::now();
  G.begin();
  G.matmul(w, xb, yb, T);
  G.submit();
  auto tb = std::chrono::steady_clock::now();
  std::vector<float> Y(out * T);
  std::memcpy(Y.data(), yb.contents(), out * T * sizeof(float));
  float maxd = 0;
  for (size_t i = 0; i < Y.size(); i++) maxd = std::max(maxd, std::fabs(Y[i] - Yref[i]));
  const double ms = std::chrono::duration<double, std::milli>(tb - ta).count();
  std::printf("matmul %s [%llu x %llu] T=%d max|fark|=%.3e sure=%.2fms\n", w.name().c_str(),
              (unsigned long long)in, (unsigned long long)out, T, maxd, ms);
  int rc = maxd < 1e-3f ? 0 : 1;

  // up füzyonu: blk.0.hc_attn_up (varsa)
  const m5qwen::TensorRef* up = nullptr;
  for (const auto& [name, t] : store.all()) {
    if (name == "blk.0.hc_attn_up.weight") up = &t;
  }
  for (const auto& [name, t] : store.all()) {
    if (name.find("hc_attn_up.weight") != std::string::npos && t.type() == 13) { up = &t; break; }
  }
  if (up != nullptr) {
    const uint64_t uin = up->ne(0), uout = up->ne(1), hc = 4, lr = uin;
    std::vector<float> lo(lr + hc), ref(uout), silo(lr), iw(hc);
    uint32_t sd2 = 999;
    for (auto& v : lo) { sd2 = sd2 * 1664525u + 1013904223u; v = float(sd2 >> 8) / float(1u << 24) - 0.5f; }
    for (uint64_t j = 0; j < lr; j++) { const float x = lo[j] / float(hc); silo[j] = x / (1.0f + std::exp(-x)); }
    for (uint64_t o = 0; o < uout; o++)
      ref[o] = m5qwen::dot_row(up->data + o * m5qwen::tensor_bytes(up->type(), uin), up->type(), silo.data(), int64_t(uin));
    for (uint64_t k = 0; k < hc; k++) iw[k] = 2.0f / (1.0f + std::exp(-lo[lr + k] / float(hc)));
    m5qwen::GpuBuffer lob((lr + hc) * sizeof(float)), ob(uout * sizeof(float)), iwb(hc * sizeof(float));
    std::memcpy(lob.contents(), lo.data(), lo.size() * sizeof(float));
    m5qwen::GpuGraph G;
    G.begin();
    G.matvec_up_fused(*up, lob, ob, iwb, uint32_t(hc));
    G.submit();
    std::vector<float> got(uout), giw(hc);
    std::memcpy(got.data(), ob.contents(), uout * sizeof(float));
    std::memcpy(giw.data(), iwb.contents(), hc * sizeof(float));
    float md = 0, mi = 0;
    for (uint64_t o = 0; o < uout; o++) md = std::max(md, std::fabs(got[o] - ref[o]));
    for (uint64_t k = 0; k < hc; k++) mi = std::max(mi, std::fabs(giw[k] - iw[k]));
    std::printf("up_fused %s tip=%u max|fark|=%.3e inject=%.3e %s\n", up->name().c_str(), up->type(), md, mi,
                (md < 1e-3f && mi < 1e-5f) ? "OK" : "FARK");
    if (md >= 1e-3f || mi >= 1e-5f) rc = 1;
  }

  // gdnout füzyonu: blk.0.ssm_out (varsa)
  const m5qwen::TensorRef* so = nullptr;
  const m5qwen::TensorRef* snw = nullptr;
  for (const auto& [name, t] : store.all()) {
    if (name == "blk.0.ssm_out.weight") so = &t;
    if (name == "blk.0.ssm_norm.weight") snw = &t;
  }
  if (so != nullptr && snw != nullptr && (so->type() == 0 || so->type() == 8)) {
    const uint64_t in = so->ne(0), out = so->ne(1), vd = 128, nv = in / vd;
    std::vector<float> xo(in), zo(in), ref(out), gam(vd);
    uint32_t sd3 = 4242;
    for (auto& v : xo) { sd3 = sd3 * 1664525u + 1013904223u; v = float(sd3 >> 8) / float(1u << 24) - 0.5f; }
    for (auto& v : zo) { sd3 = sd3 * 1664525u + 1013904223u; v = float(sd3 >> 8) / float(1u << 24) - 0.5f; }
    std::memcpy(gam.data(), snw->data, vd * sizeof(float));
    std::vector<float> xh = xo;
    for (uint64_t h = 0; h < nv; h++) {
      double ss = 0;
      for (uint64_t i = 0; i < vd; i++) { const float v = xo[h * vd + i]; ss += double(v) * v; }
      const float sc = 1.0f / std::sqrt(float(ss / double(vd)) + 1e-6f);
      for (uint64_t i = 0; i < vd; i++)
        xh[h * vd + i] = xo[h * vd + i] * sc * gam[i] / (1.0f + std::exp(-zo[h * vd + i]));
    }
    for (uint64_t o = 0; o < out; o++)
      ref[o] = m5qwen::dot_row(so->data + o * m5qwen::tensor_bytes(so->type(), in), so->type(), xh.data(), int64_t(in));
    m5qwen::GpuBuffer xb(in * sizeof(float)), zb(in * sizeof(float)), ob(out * sizeof(float));
    std::memcpy(xb.contents(), xo.data(), in * sizeof(float));
    std::memcpy(zb.contents(), zo.data(), in * sizeof(float));
    m5qwen::GpuGraph G;
    G.begin();
    G.matvec_gdnout(*so, xb, zb, 0, *snw, ob, uint32_t(vd), uint32_t(nv), 1e-6f);
    G.submit();
    std::vector<float> got(out);
    std::memcpy(got.data(), ob.contents(), out * sizeof(float));
    float md = 0;
    for (uint64_t o = 0; o < out; o++) md = std::max(md, std::fabs(got[o] - ref[o]));
    std::printf("gdnout %s tip=%u max|fark|=%.3e %s\n", so->name().c_str(), so->type(), md,
                md < 1e-3f ? "OK" : "FARK");
    if (md >= 1e-3f) rc = 1;
  }
  return rc;
}

int spec_run(const std::string& path, const std::string& prompt, int max_tokens) {
  // GPU yolu --gpu ile açılırsa kullanılır; yoksa CPU.
  auto files = resolve_model_files(path);
  m5qwen::Qwen4Model model(files);
  if (!model.has_mtp()) { std::printf("MTP yok\n"); return 1; }
  m5qwen::GGUF g(files.front());
  m5qwen::Tokenizer tok(g);
  std::vector<uint32_t> ids = chat_prompt(tok, prompt);
  model.reset();
  auto t0 = std::chrono::steady_clock::now();
  const std::vector<float>* logits = &model.prefill(ids);
  uint32_t pos = uint32_t(ids.size());
  std::vector<float> h_draft = model.hidden();
  std::vector<uint32_t> out;
  int accepted = 0, drafted = 0;
  auto argmax = [&](const std::vector<float>& lg) {
    uint32_t b = 0;
    for (uint32_t i = 1; i < lg.size(); i++) if (lg[i] > lg[b]) b = i;
    return b;
  };
  // Derinlik-2: [t, d1] tek batched doğrulamayla. Kabulde iki token birden,
  // redde GDN durumu d1 öncesine geri alınıp modelin kendi tokenı işlenir.
  auto argmax_row = [&](const std::vector<float>& v, size_t off, size_t n) {
    size_t b = 0;
    for (size_t i = 1; i < n; i++) if (v[off + i] > v[off + b]) b = i;
    return uint32_t(b);
  };
  std::vector<float> logits_row;
  while (int(out.size()) < max_tokens) {
    const uint32_t t = argmax(*logits);
    if (t == model.config().eos_token_id) break;
    std::vector<float> h_next;
    const std::vector<float>& dlogits = model.mtp_step(t, pos, h_draft, h_next);
    const uint32_t td = argmax(dlogits);
    model.spec_snapshot_begin(2);
    model.prefill({t, td}, pos);
    const std::vector<float>& bl = model.batch_logits();
    if (bl.size() % 2 != 0 || bl.empty()) {
      model.spec_snapshot_end();
      std::printf("toplu doğrulama logitleri yok\n");
      break;
    }
    const size_t V = bl.size() / 2;
    const uint32_t m0 = argmax_row(bl, 0, V);
    drafted++;
    out.push_back(t);
    if (m0 == td && td != model.config().eos_token_id) {
      accepted++;
      out.push_back(td);
      logits_row.assign(bl.begin() + long(V), bl.end());
      logits = &logits_row;
      h_draft = h_next;
    } else {
      model.spec_snapshot_restore(0);
      out.push_back(m0);
      if (m0 == model.config().eos_token_id) { model.spec_snapshot_end(); break; }
      logits = &model.forward(m0, pos + 1);
      h_draft = model.hidden();
    }
    model.spec_snapshot_end();
    pos += 2;
  }
  auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  std::printf("---\n%s\n---\n", tok.decode(out).c_str());
  std::printf("token: %zu kabul: %d/%d (%.0f%%) sure: %.1fs (%.1f tok/s)\n", out.size(),
              accepted, drafted, drafted ? 100.0 * accepted / drafted : 0.0, sec,
              out.size() / sec);
  return 0;
}

int snaptest(const std::string& path, const std::string& id_list) {
  // --gpu verildiyse GPU yolu da sınanır
  auto files = resolve_model_files(path);
  m5qwen::Qwen4Model model(files);
  std::vector<uint32_t> ids;
  size_t i = 0;
  while (i < id_list.size()) {
    size_t j = id_list.find(',', i);
    if (j == std::string::npos) j = id_list.size();
    ids.push_back(uint32_t(std::stoul(id_list.substr(i, j - i))));
    i = j + 1;
  }
  const uint32_t split = uint32_t(ids.size() / 2);
  // yol A: kesintisiz
  model.reset();
  model.prefill(ids);
  std::vector<float> a = model.prefill({});
  // yol B: yarısında snapshot al, sıfırla, geri yükle, devam et
  model.reset();
  model.prefill(std::vector<uint32_t>(ids.begin(), ids.begin() + long(split)));
  auto snap = model.save_state(split);
  model.reset();
  model.restore_state(snap);

  model.prefill(std::vector<uint32_t>(ids.begin() + long(split), ids.end()), split);

  std::vector<float> b = model.prefill({});
  float md = 0;
  for (size_t k = 0; k < a.size(); k++) md = std::max(md, std::fabs(a[k] - b[k]));
  std::printf("snapshot testi: max|fark|=%.3e %s\n", md, md == 0.0f ? "OK (bit-aynı)" : "(küçük fark)");
  return md < 1e-4f ? 0 : 1;
}

// Toplu prefill'in konum-başına logitleri tek-token forward'larla tutarlı mı?
// MTP spekülatif doğrulaması bu tutarlılığa dayanır. GPU toplu yolu gerekir.
int batchtest(const std::string& path, const std::string& id_list) {
  auto files = resolve_model_files(path);
  m5qwen::Qwen4Model model(files);
  std::vector<uint32_t> ids;
  size_t i = 0;
  while (i < id_list.size()) {
    size_t j = id_list.find(',', i);
    if (j == std::string::npos) j = id_list.size();
    ids.push_back(uint32_t(std::stoul(id_list.substr(i, j - i))));
    i = j + 1;
  }
  model.reset();
  model.prefill(ids, 0);
  const std::vector<float> bl = model.batch_logits();
  if (bl.empty() || ids.empty() || bl.size() % ids.size() != 0) {
    std::printf("toplu logitler yok (GPU toplu yolu gerekli: --gpu)\n");
    return 1;
  }
  const size_t vocab = bl.size() / ids.size();
  int bad = 0;
  for (size_t r = 0; r < ids.size(); r++) {
    model.reset();
    const std::vector<float>* lg = nullptr;
    for (size_t j = 0; j <= r; j++) lg = &model.forward(ids[j], uint32_t(j));
    float md = 0;
    size_t am = 0, bm = 0;
    for (size_t k = 0; k < vocab; k++) {
      md = std::max(md, std::fabs((*lg)[k] - bl[r * vocab + k]));
      if ((*lg)[k] > (*lg)[am]) am = k;
      if (bl[r * vocab + k] > bl[r * vocab + bm]) bm = k;
    }
    const bool ok = md < 1e-4f && am == bm;
    std::printf("satir %zu: max|fark|=%.3e argmax toplu=%zu tek=%zu %s\n", r, md, bm, am,
                ok ? "OK" : "FARK");
    if (!ok) bad++;
  }
  return bad ? 1 : 0;
}

// GDN snapshot/geri yükleme: aynı token yeniden işlenince logits bit-aynı mı?
int gdntest(const std::string& path, const std::string& id_list) {
  auto files = resolve_model_files(path);
  m5qwen::Qwen4Model model(files);
  std::vector<uint32_t> ids;
  size_t i = 0;
  while (i < id_list.size()) {
    size_t j = id_list.find(',', i);
    if (j == std::string::npos) j = id_list.size();
    ids.push_back(uint32_t(std::stoul(id_list.substr(i, j - i))));
    i = j + 1;
  }
  if (ids.size() < 2) { std::printf("en az 2 id gerekli\n"); return 2; }
  const uint32_t last = ids.back();
  const uint32_t pos = uint32_t(ids.size() - 1);
  model.reset();
  model.prefill(std::vector<uint32_t>(ids.begin(), ids.end() - 1), 0);
  const auto snap = model.gdn_snapshot();
  const std::vector<float> a = model.forward(last, pos);
  model.gdn_restore(snap);
  const std::vector<float> b = model.forward(last, pos);
  float md = 0;
  for (size_t k = 0; k < a.size(); k++) md = std::max(md, std::fabs(a[k] - b[k]));
  std::printf("gdn snapshot testi: max|fark|=%.3e %s\n", md, md == 0.0f ? "OK (bit-aynı)" : "(fark)");
  return md == 0.0f ? 0 : 1;
}


namespace {

void wr_u32(FILE* f, uint32_t v) { std::fwrite(&v, 4, 1, f); }
void wr_vec(FILE* f, const std::vector<float>& v) {
  wr_u32(f, uint32_t(v.size()));
  if (!v.empty()) std::fwrite(v.data(), sizeof(float), v.size(), f);
}
bool rd_u32(FILE* f, uint32_t& v) { return std::fread(&v, 4, 1, f) == 1; }
bool rd_vec(FILE* f, std::vector<float>& v) {
  uint32_t n = 0;
  if (!rd_u32(f, n)) return false;
  v.resize(n);
  return n == 0 || std::fread(v.data(), sizeof(float), n, f) == n;
}

bool write_snapshot(const std::string& path, const m5qwen::Qwen4Model::StateSnapshot& sn,
                    const std::vector<uint32_t>& ids) {
  // Atomik yaz: önce geçici dosyaya, sonra rename. Yazım yarıda kalırsa (zaman aşımı)
  // eski geçerli snapshot korunur.
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (f == nullptr) return false;
  std::fwrite("M5QPC1", 1, 6, f);
  wr_u32(f, sn.pos);
  wr_u32(f, uint32_t(ids.size()));
  for (uint32_t id : ids) wr_u32(f, id);
  wr_u32(f, sn.ple_prev[0]);
  wr_u32(f, sn.ple_prev[1]);
  wr_vec(f, sn.ple_conv);
  wr_vec(f, sn.logits);
  wr_vec(f, sn.h);
  wr_u32(f, uint32_t(sn.gdn_s.size()));
  for (const auto& v : sn.gdn_s) wr_vec(f, v);
  for (const auto& v : sn.gdn_conv) wr_vec(f, v);
  wr_u32(f, uint32_t(sn.kv_k.size()));
  for (uint32_t il = 0; il < sn.kv_k.size(); il++) {
    wr_vec(f, sn.kv_k[il]);
    wr_vec(f, sn.kv_v[il]);
    wr_vec(f, sn.idx_kv[il]);
    wr_vec(f, sn.idx_pool[il]);
  }
  std::fclose(f);
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

bool read_snapshot(const std::string& path, m5qwen::Qwen4Model::StateSnapshot& sn,
                   std::vector<uint32_t>& ids) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  char magic[6];
  if (std::fread(magic, 1, 6, f) != 6 || std::string(magic, 6) != "M5QPC1") { std::fclose(f); return false; }
  uint32_t nids = 0;
  if (!rd_u32(f, sn.pos) || !rd_u32(f, nids)) { std::fclose(f); return false; }
  ids.resize(nids);
  for (uint32_t i = 0; i < nids; i++) if (!rd_u32(f, ids[i])) { std::fclose(f); return false; }
  if (!rd_u32(f, sn.ple_prev[0]) || !rd_u32(f, sn.ple_prev[1])) { std::fclose(f); return false; }
  if (!rd_vec(f, sn.ple_conv) || !rd_vec(f, sn.logits) || !rd_vec(f, sn.h)) { std::fclose(f); return false; }
  uint32_t ng = 0, nkv = 0;
  if (!rd_u32(f, ng)) { std::fclose(f); return false; }
  sn.gdn_s.resize(ng);
  for (auto& v : sn.gdn_s) if (!rd_vec(f, v)) { std::fclose(f); return false; }
  sn.gdn_conv.resize(ng);
  for (auto& v : sn.gdn_conv) if (!rd_vec(f, v)) { std::fclose(f); return false; }
  if (!rd_u32(f, nkv)) { std::fclose(f); return false; }
  sn.kv_k.resize(nkv); sn.kv_v.resize(nkv); sn.idx_kv.resize(nkv); sn.idx_pool.resize(nkv);
  for (uint32_t il = 0; il < nkv; il++) {
    if (!rd_vec(f, sn.kv_k[il]) || !rd_vec(f, sn.kv_v[il]) || !rd_vec(f, sn.idx_kv[il]) ||
        !rd_vec(f, sn.idx_pool[il])) { std::fclose(f); return false; }
  }
  sn.valid = true;
  std::fclose(f);
  return true;
}

}  // namespace

int pcache_run(const std::string& path, const std::string& id_list, const std::string& cachefile) {
  auto files = resolve_model_files(path);
  m5qwen::Qwen4Model model(files);
  std::vector<uint32_t> ids;
  size_t i = 0;
  while (i < id_list.size()) {
    size_t j = id_list.find(',', i);
    if (j == std::string::npos) j = id_list.size();
    ids.push_back(uint32_t(std::stoul(id_list.substr(i, j - i))));
    i = j + 1;
  }
  m5qwen::Qwen4Model::StateSnapshot sn;
  std::vector<uint32_t> stored;
  const bool hit = read_snapshot(cachefile, sn, stored) && stored == ids && sn.pos == ids.size();
  if (hit) {
    model.reset();
    model.restore_state(sn);
    std::printf("cache-hit pos=%u argmax=%u logit=%.4f\\n", sn.pos, model.argmax(),
                model.prefill({})[model.argmax()]);
    return 0;
  }
  model.reset();
  const auto& lg = model.prefill(ids);
  sn = model.save_state(uint32_t(ids.size()));
  write_snapshot(cachefile, sn, ids);
  std::printf("cache-miss pos=%zu argmax=%u logit=%.4f (kaydedildi)\\n", ids.size(), model.argmax(), lg[model.argmax()]);
  return 0;
}

int stats_run(const std::string& path, const std::string& prompt, const std::string& savefile = "") {
  unsetenv("M5Q_GPU");
  auto files = resolve_model_files(path);
  m5qwen::Qwen4Model model(files);
  model.reset();
  try {
    m5qwen::GGUF g(files.front());
    m5qwen::Tokenizer tok(g);
    model.prefill(tok.encode(prompt));
  } catch (...) {
    // tokenizer yoksa virgüllü id listesi dene
    std::vector<uint32_t> ids;
    size_t i = 0;
    while (i < prompt.size()) {
      size_t j = prompt.find(',', i);
      if (j == std::string::npos) j = prompt.size();
      ids.push_back(uint32_t(std::stoul(prompt.substr(i, j - i))));
      i = j + 1;
    }
    model.prefill(ids);
  }
  const auto& cnt = model.expert_counts();
  const auto& cfg = model.config();
  std::vector<std::pair<uint64_t, uint32_t>> all;
  for (uint32_t i = 0; i < cnt.size(); i++)
    if (cnt[i] > 0) all.push_back({cnt[i], i});
  std::sort(all.begin(), all.end(), std::greater<>());
  uint64_t tot = 0;
  for (auto& pr : all) tot += pr.first;
  std::printf("toplam secim: %llu (katman x uzman cifti: %zu)\n", (unsigned long long)tot, all.size());
  if (!savefile.empty()) {
    FILE* f = std::fopen(savefile.c_str(), "w");
    if (f != nullptr) {
      for (auto& pr : all)
        std::fprintf(f, "%u %u %llu\n", pr.second / cfg.expert_count, pr.second % cfg.expert_count,
                     (unsigned long long)pr.first);
      std::fclose(f);
      std::printf("kaydedildi: %s\n", savefile.c_str());
    }
  }
  size_t show = std::min<size_t>(16, all.size());
  for (size_t i = 0; i < show; i++)
    std::printf("katman %2u uzman %3u: %llu (%.1f%%)\n", all[i].second / cfg.expert_count,
                all[i].second % cfg.expert_count, (unsigned long long)all[i].first,
                100.0 * double(all[i].first) / double(std::max<uint64_t>(tot, 1)));
  return 0;
}


int benchlong(const std::string& path, const std::string& cachefile, int build_tokens, int decode_tokens) {
  auto files = resolve_model_files(path);
  const uint32_t cap = uint32_t(std::max(build_tokens + 64, 8192));
  m5qwen::Qwen4Model model(files, cap);
  std::vector<uint32_t> ids;
  for (int i = 0; i < build_tokens; i++) ids.push_back(10);
  std::vector<uint32_t> stored;
  uint32_t pos = 0;
  uint32_t stored_pos = 0;
  // Akışlı restore: tam snapshot kopyası RAM'de tutulmaz (büyük konumlarda swap şişmesi yok).
  const bool have_file = model.restore_state_file(cachefile, stored, stored_pos);
  // Güvenlik: hedef, kayıtlı konumdan küçükse dosyayı EZME (geçmişte zincir kaybına yol açtı).
  if (have_file && stored_pos > uint32_t(build_tokens)) {
    std::printf("hedef (%d) kayıtlı konumdan (%u) küçük; dosya korunuyor, çıkılıyor\n",
                build_tokens, stored_pos);
    return 2;
  }
  const bool prefix_ok = have_file && stored.size() <= ids.size() &&
                         std::equal(stored.begin(), stored.end(), ids.begin());
  // 1024'er ara kayıt: aşama zaman aşımına uğrarsa ilerleme silinmez (atomik yazım).
  auto extend_to = [&](uint32_t from) -> uint32_t {
    std::string dir = cachefile.substr(0, cachefile.find_last_of('/'));
    if (!dir.empty()) std::filesystem::create_directories(dir);
    uint32_t done = from;
    while (done < uint32_t(ids.size())) {
      const uint32_t step = std::min<uint32_t>(1024, uint32_t(ids.size()) - done);
      model.prefill(std::vector<uint32_t>(ids.begin() + long(done), ids.begin() + long(done + step)),
                    done);
      done += step;
      if (!model.save_state_file(cachefile, done,
                                 std::vector<uint32_t>(ids.begin(), ids.begin() + long(done)))) {
        std::printf("cache ara kayıt yazılamadı\n");
        std::fflush(stdout);
        break;
      }
      std::printf("cache ara kayıt: pos=%u\n", done);
      std::fflush(stdout);
    }
    return done;
  };
  if (prefix_ok && stored_pos == stored.size()) {
    pos = stored_pos;
    std::printf("cache yüklendi: pos=%u\n", pos);
    if (pos < uint32_t(ids.size())) {
      pos = extend_to(pos);
      std::printf("cache tamamlandı: pos=%u\n", pos);
      std::fflush(stdout);
    }
  } else {
    model.reset();
    pos = extend_to(0);
    if (pos < uint32_t(ids.size())) { std::printf("cache kurulamadı: pos=%u\n", pos); return 1; }
    std::printf("cache kuruldu: pos=%u\n", pos);
    std::fflush(stdout);
  }
  auto argmax = [&](const std::vector<float>& lg) {
    uint32_t b = 0;
    for (uint32_t i = 1; i < lg.size(); i++) if (lg[i] > lg[b]) b = i;
    return b;
  };
  const int err0 = m5qwen::gpu_error_count();
  uint32_t tok = argmax(model.prefill({}));
  // İlk token sayfa hatalarını yutar; zamanlama dışında bir ısınma adımı at.
  tok = argmax(model.forward(tok, pos));
  pos += 1;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < decode_tokens; i++) {
    const auto& lg = model.forward(tok, pos + uint32_t(i));
    tok = argmax(lg);
  }
  auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const int errs = m5qwen::gpu_error_count() - err0;
  if (errs > 0) {
    // GPU komut tamponu hata verince logits bayat kalır; süre anlamsızdır.
    std::printf("decode@%u: GEÇERSİZ — %d GPU komut tamponu hatası (olası bellek yetersizliği); "
                "süre kaydedilmez\n", pos, errs);
    return 3;
  }
  std::printf("decode@%u: %d token, %.1f ms (%.1f tok/s) indexer=%s\n", pos, decode_tokens, ms,
              decode_tokens / (ms / 1000.0), std::getenv("M5Q_NOIDX") ? "kapalı" : "açık");
  return 0;
}

int bench(const std::string& path, int prefill_tokens, int decode_tokens) {
  auto files = resolve_model_files(path);
  m5qwen::Qwen4Model model(files);
  model.reset();
  std::vector<uint32_t> prompt;
  for (int i = 0; i < prefill_tokens; i++) prompt.push_back(10);
  auto t0 = std::chrono::steady_clock::now();
  model.prefill(prompt);
  auto t1 = std::chrono::steady_clock::now();
  model.reset();
  auto t1b = std::chrono::steady_clock::now();
  model.prefill(prompt);
  auto t1c = std::chrono::steady_clock::now();
  std::printf("prefill(sıcak 2. geçiş): %d token, %.1f ms (%.1f tok/s)\n", prefill_tokens,
              std::chrono::duration<double, std::milli>(t1c - t1b).count(),
              prefill_tokens / (std::chrono::duration<double>(t1c - t1b).count()));
  uint32_t tok = model.argmax();
  for (int i = 0; i < decode_tokens; i++) {
    model.forward(tok, uint32_t(prefill_tokens + i));
    tok = model.argmax();
  }
  auto t2 = std::chrono::steady_clock::now();
  const double pre_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double dec_ms = std::chrono::duration<double, std::milli>(t2 - t1c).count();  // yalnız decode döngüsü
  std::printf("prefill: %d token, %.1f ms (%.1f tok/s)\n", prefill_tokens, pre_ms,
              prefill_tokens / (pre_ms / 1000.0));
  std::printf("decode:  %d token, %.1f ms (%.1f tok/s)\n", decode_tokens, dec_ms,
              decode_tokens / (dec_ms / 1000.0));
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fputs(kUsage, stderr);
    return 2;
  }
  std::string cmd = argv[1];
  try {
    setup_gpu(argc, argv);
    if (cmd == "inspect" && argc == 3) return inspect(argv[2]);
    if (cmd == "meta" && argc == 3) return meta(argv[2]);
    if (cmd == "tensors" && argc == 3) return tensors(argv[2]);
    if (cmd == "probe" && argc >= 4) return probe(argv[2], argv[3], argc >= 5 ? std::atoi(argv[4]) : 8);
    if (cmd == "tokenize" && argc >= 4) {
      std::string text = argv[3];
      for (int i = 4; i < argc; i++) { text += " "; text += argv[i]; }
      return tokenize(argv[2], text);
    }
    if (cmd == "verify" && argc == 3) return verify(argv[2]);
    if (cmd == "gputest" && argc >= 4) return gputest(argv[2], argv[3]);
    if (cmd == "gmmtest" && argc >= 4) return gmmtest(argv[2], argv[3]);
    if (cmd == "stats" && argc >= 4) return stats_run(argv[2], argv[3], argc >= 5 ? argv[4] : "");
    if (cmd == "snaptest" && argc >= 4) return snaptest(argv[2], argv[3]);
    if (cmd == "batchtest" && argc >= 4) return batchtest(argv[2], argv[3]);
    if (cmd == "gdntest" && argc >= 4) return gdntest(argv[2], argv[3]);
    if (cmd == "pcache" && argc >= 5) return pcache_run(argv[2], argv[4], argv[3]);
    if (cmd == "spec" && argc >= 4) return spec_run(argv[2], argv[3], argc >= 5 ? std::atoi(argv[4]) : 32);
    if (cmd == "benchlong" && argc >= 6) return benchlong(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]));
    if (cmd == "bench" && argc >= 4)
      return bench(argv[2], argc >= 4 ? std::atoi(argv[3]) : 32, argc >= 5 ? std::atoi(argv[4]) : 32);
    if (cmd == "run" && argc >= 4) {
      int max_tokens = argc >= 5 ? std::atoi(argv[4]) : 128;
      bool raw = false, greedy = true, use_pcache = false;
      float temp = 1.0f, top_p = 0.95f;
      int top_k = 20;
      uint32_t seed = 0;
      for (int i = 5; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--raw") raw = true;
        else if (a == "--sample") greedy = false;
        else if (a == "--temp" && i + 1 < argc) { temp = std::stof(argv[++i]); greedy = false; }
        else if (a == "--top-k" && i + 1 < argc) top_k = std::atoi(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = uint32_t(std::stoul(argv[++i]));
        else if (a == "--pcache") use_pcache = true;
      }
      return run_model(argv[2], argv[3], max_tokens, raw, greedy, temp, top_k, top_p, seed, use_pcache);
    }
    if (cmd == "score" && argc >= 4) return score_ids(argv[2], argv[3]);
    if (cmd == "mv" && argc >= 6) return mv_test(argv[2], argv[3], argv[4], argv[5]);
    if (cmd == "dump" && argc >= 7) return dump_tensor(argv[2], argv[3], std::stoull(argv[4]), std::stoull(argv[5]), argv[6]);
    if (cmd == "forward-ids" && argc >= 4)
      return forward_ids(argv[2], argv[3], argc >= 5 ? argv[4] : "");
    if (cmd == "logits" && argc >= 4)
      return logits_dump(argv[2], argv[3], argc >= 5 ? std::atoi(argv[4]) : 10);
    if (cmd == "devices") {
      std::printf("%s\n", m5qwen::metal_device_summary().c_str());
      std::printf("donanım: %s\n", m5qwen::hardware_state_text(m5qwen::read_hardware_state()).c_str());
      return 0;
    }
    if (cmd == "guard") {
      std::printf("%s\n", m5qwen::hardware_state_text(m5qwen::read_hardware_state()).c_str());
      return 0;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "hata: %s\n", e.what());
    return 1;
  }
  std::fputs(kUsage, stderr);
  return 2;
}
