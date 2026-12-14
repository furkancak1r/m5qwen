#pragma once
// qwen4exp (Qwen3.8-Flash-Next) CPU referans ileri geçişi.
// Tek token adımı; istem (prompt) işleme token token yapılır.
#include <cstdint>
#include <string>
#include <vector>

#include "model.hpp"

namespace m5qwen {

class Qwen4Model {
 public:
  // files: GGUF parçaları. ctx_capacity: KV önbelleği kapasitesi (token).
  explicit Qwen4Model(const std::vector<std::string>& files, uint32_t ctx_capacity = 8192);
  ~Qwen4Model();

  const ModelConfig& config() const { return cfg_; }
  void reset();

  // Tek token ilerlet; logits (kelime dağarcığı boyu) döner.
  const std::vector<float>& forward(uint32_t token, uint32_t pos);

  // Toplu prefill sonrası son parçanın konum-başına logitleri (T*vocab,
  // satır satır). Yalnız GPU toplu yolunda doludur; tek-token forward temizler.
  const std::vector<float>& batch_logits() const;

  // Aynı işlemleri Metal üzerinde tek komut tamponunda yapar (gpu_init gerekir).
  const std::vector<float>& forward_gpu(uint32_t token, uint32_t pos);

  // Son ana katmanın hc artığı (MTP taslak girdisi).
  std::vector<float> hidden() const;
  // MTP taslak adımı: token + h_in -> sonraki token logitleri; h_out güncellenir.
  const std::vector<float>& mtp_step(uint32_t token, uint32_t pos, const std::vector<float>& h_in,
                                     std::vector<float>& h_out);
  // Yinelemeli durumun (GDN s/conv + PLE conv) hafif anlık kopyası: spekülatif
  // doğrulamada geri alma için. KV dahil değildir (konum sayacıyla ezilir).
  struct GdnSnapshot {
    std::vector<std::vector<float>> s, conv;
    std::vector<float> ple_conv;  // CPU yolu
    std::vector<float> ple_hist;  // GPU yolu (g.ple_conv_hist)
    uint32_t ple_prev[2] = {0, 0};
  };
  GdnSnapshot gdn_snapshot() const;
  void gdn_restore(const GdnSnapshot& snap);
  // Spekülatif doğrulama için token-başına yinelemeli durum snapshot'ları
  // (GDN s/conv + PLE). begin'den sonraki toplu prefill snapshot yazar;
  // restore(k), k token kabul edilmiş gibi durumu geri yükler.
  void spec_snapshot_begin(uint32_t tokens);
  void spec_snapshot_restore(uint32_t accepted);
  void spec_snapshot_end();
  bool has_mtp() const;
  // Prefix-cache anlık görüntüsü (CPU durumu; GPU tamponları ayrı adımda).
  struct StateSnapshot {
    std::vector<std::vector<float>> gdn_s, gdn_conv, kv_k, kv_v, idx_kv, idx_pool;
    std::vector<float> ple_conv;
    std::vector<float> logits;  // anlık görüntüdeki son logitler
    std::vector<float> h;       // hc artığı (8192)
    uint32_t ple_prev[2] = {0, 0};
    uint32_t pos = 0;
    bool valid = false;
  };
  StateSnapshot save_state(uint32_t pos) const;
  void restore_state(const StateSnapshot& snap);
  // Akışlı snapshot (büyük konumlarda tam kopya yok): atomik yazım; okuma GPU/CPU tamponlarına doğrudan.
  bool save_state_file(const std::string& path, uint32_t pos, const std::vector<uint32_t>& ids) const;
  bool restore_state_file(const std::string& path, std::vector<uint32_t>& ids, uint32_t& pos);

  // Uzman seçim sayaçları [katman][uzman] (yalnız CPU yolu besler).
  const std::vector<uint64_t>& expert_counts() const;

  // İstem tokenlarını işler, son logits'i döner.
  const std::vector<float>& prefill(const std::vector<uint32_t>& tokens, uint32_t start_pos = 0);

  uint32_t argmax() const;

 private:
  struct Layer;
  struct Impl;
  Impl* impl_;
  ModelConfig cfg_;
};

}  // namespace m5qwen
