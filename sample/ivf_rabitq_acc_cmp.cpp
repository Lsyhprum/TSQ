#include <iostream>
#include <vector>
#include <cstdio>
#include <string>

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
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0] << " <arg1> <arg2> <arg3> <arg4> <arg5> [arg6]\n"
                  << "arg1: path for index \n"
                  << "arg2: path for query file, format .fvecs\n"
                  << "arg3: path for groundtruth file format .ivecs\n"
                  << "arg4: nprobe list (comma-separated, e.g. \"100,200,300\")\n"
                  << "arg5: max topk value (default 100)\n"
                  << "arg6: number of test rounds (default 5)";
        exit(1);
    }

    char* index_file = argv[1];
    char* query_file = argv[2];
    char* gt_file = argv[3];

    // 提取查询文件名用于格式化输出
    std::string qfile_str(query_file);
    std::string base_name = qfile_str.substr(qfile_str.find_last_of("/\\") + 1);

    data_type query;
    gt_type gt;
    rabitqlib::load_vecs<float, data_type>(query_file, query);
    rabitqlib::load_vecs<uint32_t, gt_type>(gt_file, gt);
    size_t nq = query.rows();

    std::string nprobe_str(argv[4]);

    size_t topk = 100;
    if (argc > 5) {
        topk = std::stoul(argv[5]);
    }

    size_t test_round = 5;
    if (argc > 6) {
        test_round = std::stoul(argv[6]);
    }

    // 生成需要统计的 k 值序列 (1, 2, 4, 8, 16, 32, 64 ... up to topk)
    std::vector<size_t> ks;
    for (size_t k = 1; k <= topk; k *= 2) {
        ks.push_back(k);
    }
    if (ks.empty() || ks.back() != topk) {
        ks.push_back(topk);
    }

    index_type ivf;
    ivf.load(index_file);

    std::vector<size_t> nprobes;

    // Parse nprobe list from command line (comma-separated)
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
            size_t nprobe = nprobes[l];
            if (nprobe > ivf.num_clusters()) {
                std::cout << "nprobe " << nprobe << " is larger than number of clusters, ";
                std::cout << "will use nprobe = num_cluster (" << ivf.num_clusters() << ").\n";
            }

            // 用来保存每个 k 对应的命中次数
            std::vector<size_t> corrects(ks.size(), 0);
            float total_time = 0;
            std::vector<PID> results(topk);

            for (size_t i = 0; i < nq; i++) {
                stopw.reset();
                ivf.search(&query(i, 0), topk, nprobe, results.data(), false);
                total_time += stopw.get_elapsed_micro();
                
                // 找 Top-1 真值在结果中的排名 (0-indexed)
                size_t rank = topk; // 如果没找到，排名置为 topk
                for (size_t j = 0; j < topk; j++) {
                    if (gt(i, 0) == results[j]) {
                        rank = j;
                        break; // 找到后直接跳出
                    }
                }

                // 如果找到的排名小于目标 k，则该目标 k 计入一次命中
                for (size_t idx = 0; idx < ks.size(); ++idx) {
                    if (rank < ks[idx]) {
                        corrects[idx]++;
                    }
                }
            }

            float qps = static_cast<float>(nq) / (total_time / 1e6F);
            float time_s = (qps > 0) ? (static_cast<float>(nq) / qps) : 0.0f;
            float time_ms = time_s * 1000.0f;

            // 打印符合要求的输出格式
            printf("------------------------------------------------------------\n");
            printf("Running IVF-RabitQ Recall@1@K for nprobe=%zu on %s (Round %zu/%zu)\n", 
                   nprobe, base_name.c_str(), r + 1, test_round);
            
            for (size_t idx = 0; idx < ks.size(); ++idx) {
                float recall = static_cast<float>(corrects[idx]) / static_cast<float>(nq);
                printf("Recall@%-2zu: %.4f\n", ks[idx], recall);
            }
            
            // 补充打印性能指标
            printf(">> QPS: %.2f, time=%.4fs, per_query=%.4fms\n", qps, time_s, time_ms);
            printf("------------------------------------------------------------\n\n");
        }
    }

    return 0;
}