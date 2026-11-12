// Stand-alone driver around the NeurStore authors' compression classes.
//
// LinearQuantization, DeltaQuantCompress, BitUtil, QuantizedHNSWIndexHNSWLIB, StandardNBitsStrategy
// and the authors' modified hnswlib are compiled unchanged from github.com/neurdb/neurstore at
// commit 7f16d75; only this file is ours. It replaces the parts that need PostgreSQL and ONNX
// (model parsing, tensor pages, index cache) with a loop that follows Compressor::compressTensor():
// 1. quantizes the tensor to 8 bits,
// 2. asks the HNSW index of that size for the nearest stored base tensor,
// 3. decides whether to reuse that base or add this tensor as a new base,
// 4. delta-quantizes the tensor against the chosen base.
// New bases are inserted after all tensors of a model are processed, as in Compressor::compress().
//
// Input: the tensor file written by crosscheck_authors_core.py.
// Output: one CSV line per tensor on stdout and a JSON summary on stderr.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "neurstore/compress/index/quantized_hnsw_hnswlib.h"
#include "neurstore/compress/method/delta_quant_compress.h"
#include "neurstore/compress/method/linear_quantization.h"
#include "neurstore/compress/strategy/standard_nbits_strategy.h"
#include "neurstore/compress/utils/bit_utils.h"

// A new base tensor waiting to be inserted once its model is done
struct Pending {
    int dim;
    TensorType::VectorUInt8 q;
    double scale, zero_point;
    size_t record;
};

// Compresses every tensor of every model with the authors' classes and prints per-tensor results
int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s tensors.bin tolerance rule(paper|code) tau [seed]\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    const double tolerance = std::stod(argv[2]);
    const std::string rule = argv[3];
    const double tau = std::stod(argv[4]);
    const unsigned seed = argc > 5 ? std::stoul(argv[5]) : 0;

    // Opens the tensor file and checks its magic
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return 2; }
    char magic[4];
    uint32_t n_models;
    in.read(magic, 4);
    in.read(reinterpret_cast<char *>(&n_models), 4);
    if (std::memcmp(magic, "G33T", 4) != 0) { std::fprintf(stderr, "bad magic\n"); return 2; }

    // Keeps one HNSW index of base tensors per tensor size, as NeurStore does
    std::map<int, std::unique_ptr<QuantizedHNSWIndexHNSWLIB>> indexes;
    DeltaQuantCompress delta_quant(tolerance, true, 8);
    StandardNBitsStrategy strategy(tolerance, 8);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::printf("model,tensor,dim,new_base,base_id,delta_range,nbit,packet_bytes,max_abs_err\n");
    double seconds = 0.0;
    uint64_t raw_bytes = 0, packet_bytes = 0;
    for (uint32_t m = 0; m < n_models; ++m) {
        uint32_t n_tensors;
        in.read(reinterpret_cast<char *>(&n_tensors), 4);
        std::vector<Pending> pending;
        struct Rec { int dim; int new_base; int64_t base_id; double range; int nbit; size_t bytes; double err; };
        std::vector<Rec> recs;
        for (uint32_t t = 0; t < n_tensors; ++t) {
            // Reads one tensor and widens it to float64, the authors' tensor type
            uint64_t n;
            in.read(reinterpret_cast<char *>(&n), 8);
            std::vector<float> buf(n);
            in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(n * 4));
            TensorType::VectorFloat64 tensor(static_cast<Eigen::Index>(n));
            for (uint64_t i = 0; i < n; ++i) tensor[static_cast<Eigen::Index>(i)] = buf[i];
            const int dim = static_cast<int>(n);
            raw_bytes += n * 4;

            // Quantizes to 8 bits and asks the index of this size for the nearest base
            auto t0 = std::chrono::steady_clock::now();
            TensorType::VectorUInt8 q8;
            double scale, zero_point;
            LinearQuantization::linearAsymmetricQuantize(tensor, 8, q8, scale, zero_point);
            auto &index = indexes[dim];
            if (!index) index = std::make_unique<QuantizedHNSWIndexHNSWLIB>(dim);

            int64_t rep = -1;
            if (dim > 1 && index->size() > 0) {
                auto hits = index->query(q8, 1, scale, zero_point);
                if (!hits.empty()) rep = hits[0];
            }
            // Reuses that base unless the paper's threshold or the code's random rule asks for a new one
            TensorType::VectorFloat64 base;
            bool new_base = rep == -1;
            if (!new_base) {
                base = index->retrieve(rep);
                if (rule == "paper") {
                    const TensorType::VectorFloat64 d = tensor - base;
                    new_base = (d.maxCoeff() - d.minCoeff()) > tau;
                } else {
                    new_base = uni(gen) < strategy.getProbability(base, tensor);
                }
            }
            if (new_base) {
                LinearQuantization::linearAsymmetricDequantize(q8, scale, zero_point, base);
                pending.push_back({dim, q8, scale, zero_point, recs.size()});
                rep = -1;
            }
            // Delta-quantizes against the chosen base and times only the compression path
            auto packet = delta_quant.compress(base, tensor, {dim});
            seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            // Records the delta range, bit width, packet size and the reconstruction error
            const TensorType::VectorFloat64 d = tensor - base;
            const double range = d.maxCoeff() - d.minCoeff();
            const auto restored = delta_quant.decompress(base, packet);
            const double err = (restored->getTensor() - tensor).cwiseAbs().maxCoeff();
            const size_t bytes = packet->serialize().size();
            packet_bytes += bytes;
            recs.push_back({dim, new_base ? 1 : 0, rep, range, BitUtil::computeBitWidth(range, tolerance), bytes, err});
        }
        // Inserts the model's new bases, then prints its records with the final base ids
        auto t0 = std::chrono::steady_clock::now();
        for (auto &p : pending) recs[p.record].base_id = indexes[p.dim]->insert(p.q, p.scale, p.zero_point);
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (size_t t = 0; t < recs.size(); ++t) {
            const auto &r = recs[t];
            std::printf("%u,%zu,%d,%d,%lld,%.17g,%d,%zu,%.17g\n", m, t, r.dim, r.new_base,
                        static_cast<long long>(r.base_id), r.range, r.nbit, r.bytes, r.err);
        }
    }
    // Sums base tensors and their payload (one byte per value plus scale and zero point)
    uint64_t index_payload = 0, n_bases = 0;
    for (auto &kv : indexes) {
        n_bases += static_cast<uint64_t>(kv.second->size());
        index_payload += static_cast<uint64_t>(kv.second->size()) * (static_cast<uint64_t>(kv.first) + 16);
    }
    std::fprintf(stderr,
                 "{\"models\": %u, \"raw_bytes\": %llu, \"packet_bytes\": %llu, \"base_tensors\": %llu, "
                 "\"base_payload_bytes\": %llu, \"compress_seconds\": %.6f}\n",
                 n_models, static_cast<unsigned long long>(raw_bytes), static_cast<unsigned long long>(packet_bytes),
                 static_cast<unsigned long long>(n_bases), static_cast<unsigned long long>(index_payload), seconds);
    return 0;
}
