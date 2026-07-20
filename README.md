# TQ: Enhancing RaBitQ for Vector Quantization with Ternary Sparse Codes

## 1. Introduction

As a core technique for vector similarity search, vector quantization (VQ) compresses the vectors at index time to reduce space consumption and accelerate distance computation at search time. Recently, RaBitQ has emerged as a state-of-the-art VQ method, and its key idea is to project each vector with a random orthogonal matrix and then quantize each dimension of the vector to binary $\{-1, +1\}$ values. However, after the random orthogonal projection, each vector dimension follows a zero-mean Gaussian distribution, where the probability density concentrates around zero. As such, the binary quantization of RaBitQ hinders distance estimation accuracy since it does not model zero values. To tackle this problem, we propose \textit{ternary quantization} (i.e., TQ), which is radically simple and uses ternary $\{-1, 0, +1\}$ values to quantize each dimension of the projected vector. Another advantage of TQ 
is that most of the vector dimensions are zero after ternary quantization and can be skipped during distance computation (via inner product). We derive an unbiased distance estimator for TQ, design a compact data layout that uses only 1.25 bits for each vector dimension, and develop SIMD-friendly implementations for efficient distance computation. Experiments on eight datasets show that TQ consistently accelerates distance estimation and reduces the estimation errors even when RaBitQ is extended to use 2 bits for each dimension.

<img src="./figures/fig1.png" alt="intro" width="100%" />

## 2. Baselines

We compare our TQ variants with the following state-of-the-art vector quantization methods:

1. **RaBitQ** is a binary quantization baseline. It uses normalization, random projection, and 1-bit compression to produce compact codes, and estimates distances with an unbiased estimator.

2. **RaBitQ+** is an enhanced variant of RaBitQ with a multi-bit quantization scheme to improve approximate distance estimation.

4. **PQ** is a widely used quantization method with strong compression ability. We report results with $k = 4$ bits per sub-vector, since this setting supports FastScan \cite{10.5555/3524938.3525302} and gives a better space-accuracy trade-off than $k = 8$ in our evaluation setting.

5. **OPQ** improves PQ by optimizing the space decomposition to reduce quantization distortion. As with PQ, we evaluate OPQ using $k = 4$ bits per sub-vector for consistency and FastScan compatibility.

6. **TurboQuant** is a data-oblivious online quantization framework based on random orthogonal rotation and scalar Lloyd-Max quantization. We use **TurboQuant-MSE** as the evaluation variant, since it achieves stronger quantization accuracy and higher recall than TurboQuant-InnerProduct in recent empirical studies \cite{gao2026revisiting}.



## Supported Datasets

The paper evaluates TQ on eight datasets:

| Dataset | Dim | # Database | # Query | Data Type |
| --- | ---: | ---: | ---: | --- |
| SIFT | 128 | 1,000,000 | 10,000 | Image |
| GIST | 960 | 1,000,000 | 1,000 | Image |
| DEEP | 256 | 1,000,000 | 1,000 | Image |
| OpenAI-1536 | 1536 | 999,000 | 1,000 | Text |
| DBpedia | 1024 | 990,000 | 10,000 | Text |
| MSong | 420 | 994,185 | 1,000 | Audio |
| MSMARC | 1024 | 1,000,000 | 1,000 | Text |
| Word2Vec | 300 | 1,000,000 | 1,000 | Text |

## Repository Layout

- `include/` - public headers and core implementation
- `sample/` - executable entry points for indexing, querying, and accuracy comparison
- `tests/` - unit and integration tests
- `python/` - auxiliary Python scripts for IVF clustering
- `run.sh` - end-to-end build, indexing, and search script
- `config.cfg` - default runtime configuration

## Requirements

The project is built with CMake and requires a modern C++ toolchain.

Recommended environment:

- CMake 3.10+
- C++17 compiler
- GCC with OpenMP support
- Linux environment

The build flags in `CMakeLists.txt` enable aggressive optimization and OpenMP.

## Build

Manual build with CMake:

```bash
mkdir -p build
cd build
cmake ..
make -j
```

Or use the provided script, which also handles clustering, indexing, and search:

```bash
./run.sh --build-only
```

## Configuration

Runtime defaults are defined in `config.cfg`.

Important options:

- `INDEX_DIR` - where generated indexes are stored
- `NLIST` - IVF cluster count
- `TOTAL_BITS` - quantization bit budget used by the index
- `DATASET` - dataset name
- `K_LIST` - values of `k` to evaluate
- `N_REPEAT` - number of repeated search runs
- `NPROBE_LIST` - list of `nprobe` values
- `DATASET_SOURCE` - root directory of the dataset files
- `FASTER_QUANT` - enable faster quantization during indexing
- `USE_HACC` - enable high-accuracy fast scan at search time
- `METRIC` - distance metric, `l2` or `ip`
- `USE_RERANK` - whether to store original vectors for reranking

## Data Format

The script expects dataset files to follow this naming convention:

- `<dataset>_base.fvecs`
- `<dataset>_query.fvecs`
- `<dataset>_groundtruth.ivecs`
- `<dataset>_centroid_<NLIST>.fvecs`
- `<dataset>_cluster_id_<NLIST>.ivecs`

By default, datasets are loaded from:

```bash
$DATASET_SOURCE/$DATASET
```

## Usage

### 1. Build only

```bash
./run.sh --build-only
```

### 2. Run with default configuration

```bash
./run.sh
```

### 3. Run on a specific dataset

```bash
./run.sh --dataset SIFT
```

### 4. Override key parameters

```bash
./run.sh --dataset OpenAI-1536 --nlist 8192 --total-bits 2 --nprobe "20 50 100"
```

## Run Script Workflow

`run.sh` performs the following steps:

1. Load settings from `config.cfg`
2. Build the project with CMake
3. Run IVF clustering if needed
4. Build the TQ/RaBitQ index
5. Run search and report results

## Outputs

The script creates or uses:

- `build/` - CMake build directory
- `bin/` - generated binaries
- `INDEX_DIR` - index files for each dataset
- log files under `/home/ubuntu/_log`

## Executables

The main binaries defined in `sample/CMakeLists.txt` are:

- `ivf_rabitq_indexing`
- `ivf_rabitq_querying`
- `ivf_rabitq_acc_cmp`
- `test_relative_error`

## Acknowledgements

This repository builds on the RaBitQ-Library vector quantization and indexing workflow, and extends it with ternary sparse codes for improved distance estimation and faster computation.
