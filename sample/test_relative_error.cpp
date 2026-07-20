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

struct ErrorStats {
    size_t count{0};
    double max{0.0};
    double sum{0.0};

    void add(double value) {
        if (std::isfinite(value)) {
            sum += value;
            max = std::max(max, value);
            ++count;
        }
    }

    double avg() const {
        // std::cout << sum << std::endl;
        // std::cout << count << std::endl;
        // std::cout << static_cast<double>(count) << std::endl;
        // std::cout << sum / static_cast<double>(count) << std::endl;
        return count ? (sum / static_cast<double>(count)) : 0.0;
    }
};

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
    const size_t dim = query.cols();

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

            double total_time_us = 0.0;
            ErrorStats relative_error;

            for (size_t i = 0; i < nq; ++i) {
                stopw.reset();
                ivf.search_with_estimate_callback(
                    &query(i, 0),
                    1,
                    nprobe,
                    [&](PID pid, float est_dist) {
                        if (pid >= base.rows()) {
                            return;
                        }

                        const float* q = &query(i, 0);
                        const float* x = &base(pid, 0);
                        float real_dist = 0.0f;
                        for (size_t d = 0; d < dim; ++d) {
                            const float diff = q[d] - x[d];
                            real_dist += diff * diff;
                        }

                        const double abs_diff = std::abs(static_cast<double>(est_dist) -
                                                         static_cast<double>(real_dist));
                        // std::printf(
                        //     "pid=%u est_dist=%.12e real_dist=%.12e abs_diff=%.12e\n",
                        //     static_cast<unsigned>(pid),
                        //     static_cast<double>(est_dist),
                        //     static_cast<double>(real_dist),
                        //     abs_diff
                        // );
                        if (real_dist > 0.0f) {
                            const double re = abs_diff / static_cast<double>(real_dist);
                            relative_error.add(re);
                        }
                    },
                    1
                );
                total_time_us += stopw.get_elapsed_micro();
            }

            const double qps = (total_time_us > 0.0)
                                   ? (static_cast<double>(nq) / (total_time_us / 1e6))
                                   : 0.0;
            const double per_query_ms = total_time_us / 1000.0 / static_cast<double>(nq);

            std::printf(
                "round=%zu nprobe=%zu qps=%.2f per_query=%.4fms relative_error_avg=%.6e relative_error_max=%.6e\n",
                r + 1,
                nprobe,
                qps,
                per_query_ms,
                relative_error.avg(),
                relative_error.max
            );
        }
    }

    return 0;
}