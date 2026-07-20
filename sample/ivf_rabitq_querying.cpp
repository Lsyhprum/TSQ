#include <iostream>
#include <vector>
#include <cstdio>

#include "rabitqlib/defines.hpp"
#include "rabitqlib/index/ivf/ivf.hpp"
#include "rabitqlib/utils/io.hpp"
#include "rabitqlib/utils/stopw.hpp"
#include "rabitqlib/utils/tools.hpp"

using PID = rabitqlib::PID;
using index_type = rabitqlib::ivf::IVF;
using data_type = rabitqlib::RowMajorArray<float>;
using gt_type = rabitqlib::RowMajorArray<uint32_t>;

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0] << " <arg1> <arg2> <arg3> <arg4> <arg5> [arg6] [arg7] [arg8] [arg9]\n"
                  << "arg1: path for index \n"
                  << "arg2: path for base file, format .fvecs (for re-ranking)\n"
                  << "arg3: path for query file, format .fvecs\n"
                  << "arg4: path for groundtruth file format .ivecs\n"
                  << "arg5: whether use high accuracy fastscan, (\"true\" or \"false\"), "
                     "true by default\n"
                  << "arg6: nprobe list (comma-separated, e.g. \"100,200,300\")\n"
                  << "arg7: topk value (default 100)\n"
                  << "arg8: number of test rounds (default 5)\n"
                  << "arg9: whether use re-ranking with original vectors (\"true\" or \"false\"), "
                     "false by default\n";
        exit(1);
    }

    char* index_file = argv[1];
    char* base_file = argv[2];
    char* query_file = argv[3];
    char* gt_file = argv[4];
    bool use_hacc = true;

    if (argc > 5) {
        std::string hacc_str(argv[5]);
        if (hacc_str == "false") {
            use_hacc = false;
            std::cout << "Do not use Hacc FastScan\n";
        }
    }

    data_type query;
    data_type base;
    gt_type gt;
    rabitqlib::load_vecs<float, data_type>(query_file, query);
    rabitqlib::load_vecs<float, data_type>(base_file, base);
    rabitqlib::load_vecs<uint32_t, gt_type>(gt_file, gt);
    size_t nq = query.rows();

    size_t topk = 100;
    if (argc > 7) {
        topk = std::stoul(argv[7]);
    }

    size_t test_round = 5;
    if (argc > 8) {
        test_round = std::stoul(argv[8]);
    }

    bool use_rerank = false;
    if (argc > 9) {
        std::string rerank_str(argv[9]);
        if (rerank_str == "true") {
            use_rerank = true;
            std::cout << "Using re-ranking with original vectors\n";
        }
    }

    size_t total_count = nq * topk;

    index_type ivf;
    ivf.load(index_file);

    // If using re-ranking, use the already loaded base data directly
    if (use_rerank) {
        std::cout << "Using pre-loaded base data for re-ranking\n";
        ivf.set_orig_data(base.data(), base.rows(), base.cols());
    }

    std::vector<size_t> nprobes;

    // Parse nprobe list from command line (comma-separated)
    std::string nprobe_str(argv[6]);
    std::string current;
    for (char c : nprobe_str) {
        if (c == ',' || c == ' ' || c == '\t') {
            if (!current.empty()) {
                try {
                    nprobes.push_back(std::stoul(current));
                } catch (...) {}
                current.clear();
            }
        } else {
            current += c;
        }
    }
    if (!current.empty()) {
        try {
            nprobes.push_back(std::stoul(current));
        } catch (...) {}
    }

    rabitqlib::StopW stopw;

    for (size_t r = 0; r < test_round; r++) {
        for (size_t l = 0; l < nprobes.size(); ++l) {
            std::cout << "test_round: " << r << ", nprobe: " << nprobes[l];
            if (use_rerank) {
                std::cout << " [rerank]";
            }
            std::cout << std::endl;
            size_t nprobe = nprobes[l];
            if (nprobe > ivf.num_clusters()) {
                std::cout << "nprobe " << nprobe << " is larger than number of clusters, ";
                std::cout << "will use nprobe = num_cluster (" << ivf.num_clusters() << ").\n";
            }
            size_t total_correct = 0;
            float total_time = 0;
            std::vector<PID> results(topk);
            for (size_t i = 0; i < nq; i++) {
                stopw.reset();
                if (use_rerank) {
                    ivf.search_with_rerank(&query(i, 0), topk, nprobe, results.data(), use_hacc);
                } else {
                    ivf.search(&query(i, 0), topk, nprobe, results.data(), use_hacc);
                }
                total_time += stopw.get_elapsed_micro();
                for (size_t j = 0; j < topk; j++) {
                    for (size_t k = 0; k < topk; k++) {
                        if (gt(i, k) == results[j]) {
                            total_correct++;
                            break;
                        }
                    }
                }
            }
            float qps = static_cast<float>(nq) / (total_time / 1e6F);
            float recall =
                static_cast<float>(total_correct) / static_cast<float>(total_count);
            float time_s = (qps > 0) ? (static_cast<float>(nq) / qps) : 0.0f;
            float time_ms = time_s * 1000.0f;

            printf("nprobe: %4zu, Recall@%3zu: %.6f, QPS: %.2f, time=%.4fs, per_query=%.4fms (%zu queries [%s], repeat=%zu/%zu)\n",
                   nprobe, topk, recall, qps, time_s, time_ms, nq,
                   use_rerank ? "rerank" : "single", r + 1, test_round);
        }
    }

    return 0;
}