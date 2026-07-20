#!/bin/bash

# Script to run RaBitQ-Library index and search
# Usage: ./run.sh [options]

set -e  # Exit on error

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Load configuration from config.cfg
CONFIG_FILE="$SCRIPT_DIR/config.cfg"
load_config() {
    local config_file="$1"
    if [ -f "$config_file" ]; then
        echo "Loading configuration from $config_file..."
        while IFS= read -r line || [ -n "$line" ]; do
            if [[ "$line" =~ ^[[:space:]]*# ]] || [[ -z "${line// }" ]]; then
                continue
            fi
            if [[ "$line" =~ ^[[:space:]]*([A-Z_]+)=([^#]*) ]]; then
                local key="${BASH_REMATCH[1]}"
                local value="${BASH_REMATCH[2]}"
                value=$(echo "$value" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/")
                export "${key}=${value}"
            fi
        done < "$config_file"
    else
        echo "Warning: Config file $config_file not found, using defaults"
    fi
}

load_config "$CONFIG_FILE"

# Default values
NLIST="${NLIST:-4096}"
TOTAL_BITS="${TOTAL_BITS:-256}"
DATASET="${DATASET:-deep1M}"
K_LIST="${K_LIST:-100}"
N_REPEAT="${N_REPEAT:-5}"
NPROBE_LIST="${NPROBE_LIST:-20 30 40 50 60 70 80 90 100 120 150 200 400 600 800 1000}"
DATASET_SOURCE="${DATASET_SOURCE:-/home/ubuntu2025/v267/Datasets}"
INDEX_DIR="${INDEX_DIR:-/home/ubuntu2025/v267/_indices}"
FASTER_QUANT="${FASTER_QUANT:-false}"
USE_HACC="${USE_HACC:-true}"
METRIC="${METRIC:-l2}"
USE_RERANK="${USE_RERANK:-false}"

# Parse command line arguments
BUILD_ONLY=false
SKIP_SEARCH=false
SKIP_BUILD_INDEX=false
INTERACTIVE=true
while [[ $# -gt 0 ]]; do
    case $1 in
        --dataset|-d)
            DATASET="$2"
            shift 2
            ;;
        --nlist)
            NLIST="$2"
            shift 2
            ;;
        --total-bits|-b)
            TOTAL_BITS="$2"
            shift 2
            ;;
        --index-dir)
            INDEX_DIR="$2"
            shift 2
            ;;
        --k-list)
            K_LIST="$2"
            shift 2
            ;;
        --n-repeat)
            N_REPEAT="$2"
            shift 2
            ;;
        --nprobe)
            NPROBE_LIST="$2"
            shift 2
            ;;
        --source|-s)
            DATASET_SOURCE="$2"
            shift 2
            ;;
        --faster-quant)
            FASTER_QUANT="$2"
            shift 2
            ;;
        --use-hacc)
            USE_HACC="$2"
            shift 2
            ;;
        --metric)
            METRIC="$2"
            shift 2
            ;;
        --use-rerank)
            USE_RERANK="$2"
            shift 2
            ;;
        --build-only)
            BUILD_ONLY=true
            shift
            ;;
        --skip-search)
            SKIP_SEARCH=true
            shift
            ;;
        --skip-index)
            SKIP_BUILD_INDEX=true
            shift
            ;;
        --non-interactive)
            INTERACTIVE=false
            shift
            ;;
        --config)
            CONFIG_FILE="$2"
            shift 2
            load_config "$CONFIG_FILE"
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --config FILE        Configuration file (default: config.cfg)"
            echo "  --dataset, -d       Dataset name (from config or default: deep1M)"
            echo "  --nlist NLIST       Number of IVF clusters (from config or default: 4096)"
            echo "  --total-bits, -b    Total bits for quantization (from config or default: 256)"
            echo "  --index-dir DIR     Index directory (from config or default)"
            echo "  --k-list LIST       K values to test (space-separated, from config or default: 100)"
            echo "  --n-repeat N        Number of times to repeat search (from config or default: 5)"
            echo "  --nprobe LIST       Nprobe values (space-separated, from config or default)"
            echo "  --source, -s DIR    Dataset source directory (from config or default)"
            echo "  --faster-quant      Use faster quantization (\"true\" or \"false\")"
            echo "  --use-hacc          Use high accuracy fastscan (\"true\" or \"false\")"
            echo "  --metric            Metric type (\"l2\" or \"ip\")"
            echo "  --use-rerank        Store/use original vectors for re-ranking (\"true\" or \"false\")"
            echo "  --build-only        Only build project, skip indexing and search"
            echo "  --skip-search       Skip search step"
            echo "  --skip-index        Skip index building step"
            echo "  --non-interactive   Run without interactive prompts"
            echo "  --help, -h          Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0                              # Use config.cfg defaults"
            echo "  $0 --dataset openai1536"
            echo "  $0 --dataset deep1M --nlist 8192 --total-bits 512"
            echo "  $0 --build-only                # Only build, no indexing"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Create necessary directories
mkdir -p "$INDEX_DIR"
mkdir -p "build" "bin"

# Create log directory
LOG_DIR="/home/ubuntu/_log"
mkdir -p "${LOG_DIR}"

REL_ERR_LOG_FILE="/home/ubuntu/0.exp_log/relative_error/${DATASET}_tribitq${TOTAL_BITS}_relative_error.log"

# Generate log file path
# LOG_FILE="${LOG_DIR}/${DATASET}_terbitq${TOTAL_BITS}_rerank${K_LIST}.log"

echo "=========================================="
echo "Running RaBitQ-Library"
echo "=========================================="
echo "Config File: ${CONFIG_FILE:-none}"
echo "Dataset: $DATASET"
echo "Nlist (Clusters): $NLIST"
echo "Total Bits: $TOTAL_BITS"
echo "Index Dir: $INDEX_DIR"
echo "Dataset Source: $DATASET_SOURCE"
echo "K List: $K_LIST"
echo "N Repeat: $N_REPEAT"
echo "Nprobe List: $NPROBE_LIST"
echo "Faster Quant: $FASTER_QUANT"
echo "Use Hacc: $USE_HACC"
echo "Metric: $METRIC"
echo "Use Rerank: $USE_RERANK"
echo "Log Dir: $LOG_DIR"
echo "Relative Error Log File: $REL_ERR_LOG_FILE"
echo "=========================================="
echo ""

# Define data paths
DATA_PATH="${DATASET_SOURCE}/${DATASET}"
BASE_FILE="${DATA_PATH}/${DATASET}_base.fvecs"
QUERY_FILE="${DATA_PATH}/${DATASET}_query.fvecs"
GT_FILE="${DATA_PATH}/${DATASET}_groundtruth.ivecs"
CENTROIDS_FILE="${DATA_PATH}/${DATASET}_centroid_${NLIST}.fvecs"
CLUSTER_ID_FILE="${DATA_PATH}/${DATASET}_cluster_id_${NLIST}.ivecs"

# Index file name
INDEX_FILE="${INDEX_DIR}/${DATASET}/IVF${NLIST},TriBitQ${TOTAL_BITS}fs.index"

# Check if data files exist
if [ ! -f "$BASE_FILE" ]; then
    echo "ERROR: Base data file not found: $BASE_FILE"
    exit 1
fi

if [ ! -f "$QUERY_FILE" ]; then
    echo "ERROR: Query file not found: $QUERY_FILE"
    exit 1
fi

if [ ! -f "$GT_FILE" ]; then
    echo "ERROR: Groundtruth file not found: $GT_FILE"
    exit 1
fi

# Function to build the project
build_project() {
    echo "Building TriBitQ..."
    pushd build
    cmake ..
    make -j
    popd
    echo "Build completed."
}

# Function to run IVF clustering
run_ivf_clustering() {
    echo "" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
    echo "Step 1: IVF Clustering" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
    
    # Check in local data/ directory first
    LOCAL_DATA_DIR="$SCRIPT_DIR/data/$DATASET"
    if \[ -f "$LOCAL_DATA_DIR/${DATASET}_centroid_${NLIST}.fvecs" \] && \[ -f "$LOCAL_DATA_DIR/${DATASET}_cluster_id_${NLIST}.ivecs" \]; then
        CENTROIDS_FILE="$LOCAL_DATA_DIR/${DATASET}_centroid_${NLIST}.fvecs"
        CLUSTER_ID_FILE="$LOCAL_DATA_DIR/${DATASET}_cluster_id_${NLIST}.ivecs"
        echo "IVF clustering data found in local data directory:" | tee -a "$LOG_FILE"
        echo "  Centroids: $CENTROIDS_FILE" | tee -a "$LOG_FILE"
        echo "  Cluster IDs: $CLUSTER_ID_FILE" | tee -a "$LOG_FILE"
    elif \[ -f "$CENTROIDS_FILE" \] && \[ -f "$CLUSTER_ID_FILE" \]; then
        echo "IVF clustering data already exists at:" | tee -a "$LOG_FILE"
        echo "  Centroids: $CENTROIDS_FILE" | tee -a "$LOG_FILE"
        echo "  Cluster IDs: $CLUSTER_ID_FILE" | tee -a "$LOG_FILE"
    else
        echo "Running IVF clustering with nlist=$NLIST..." | tee -a "$LOG_FILE"
        # python 标准输出+错误全部写入日志，同时打印终端
        python -u ./python/ivf.py "$BASE_FILE" "$NLIST" "$CENTROIDS_FILE" "$CLUSTER_ID_FILE" "$METRIC" 2>&1 | tee -a "$LOG_FILE"
        echo "IVF clustering completed." | tee -a "$LOG_FILE"
    fi
}

# Function to build index
build_index() {
    echo ""
    echo "=========================================="
    echo "Step 2: Building RaBitQ Index"
    echo "=========================================="
    
    if [ -f "$INDEX_FILE" ]; then
        echo "Index already exists at: $INDEX_FILE"
        if [ "$INTERACTIVE" = true ] && [ -t 0 ]; then
            read -p "Rebuild index? (y/N): " -n 1 -r
            echo
            if [[ ! $REPLY =~ ^[Yy]$ ]]; then
                echo "Skipping index building."
                return 0
            fi
        else
            echo "Skipping index building (non-interactive mode)."
            return 0
        fi
    fi
    
    echo "Building index with total_bits=$TOTAL_BITS..."
    echo "Command: ./bin/ivf_rabitq_indexing $BASE_FILE $CENTROIDS_FILE $CLUSTER_ID_FILE $TOTAL_BITS $INDEX_FILE $METRIC $FASTER_QUANT"
    ./bin/ivf_rabitq_indexing "$BASE_FILE" "$CENTROIDS_FILE" "$CLUSTER_ID_FILE" "$TOTAL_BITS" "$INDEX_FILE" "$METRIC" "$FASTER_QUANT" 2>&1 | tee -a "$LOG_FILE"
    echo "Index building completed."
}

# Function to run search
run_search() {
    echo ""
    echo "=========================================="
    echo "Step 3: Running Search (OS Auto-Scheduling)"
    echo "=========================================="
    
    if [ ! -f "$INDEX_FILE" ]; then
        echo "ERROR: Index file not found: $INDEX_FILE"
        echo "Please build the index first."
        exit 1
    fi
    
    echo "Running search with nprobes: $NPROBE_LIST"
    echo "Repeating $N_REPEAT time(s)..."
    
    echo ""
    echo "----------------------------------------"
    echo "Search Results (nprobe, QPS, recall)"
    echo "----------------------------------------"
    
    # Build nprobe string for the binary (comma-separated)
    NPROBE_ARG=$(echo "$NPROBE_LIST" | tr ' ' ',')
    
    # 直接调用二进制文件，将多核调度权交还给 Linux 系统
    echo "Command: ./bin/ivf_rabitq_querying \"$INDEX_FILE\" \"$BASE_FILE\" \"$QUERY_FILE\" \"$GT_FILE\" \"$USE_HACC\" \"$NPROBE_ARG\" \"$K_LIST\" \"$N_REPEAT\" \"$USE_RERANK\""
    eval "./bin/ivf_rabitq_querying \"$INDEX_FILE\" \"$BASE_FILE\" \"$QUERY_FILE\" \"$GT_FILE\" \"$USE_HACC\" \"$NPROBE_ARG\" \"$K_LIST\" \"$N_REPEAT\" \"$USE_RERANK\"" 2>&1 | tee -a "$LOG_FILE"
    # eval "./bin/ivf_rabitq_acc_cmp \"$INDEX_FILE\" \"$QUERY_FILE\" \"$GT_FILE\" \"$NPROBE_ARG\" \"$K_LIST\" \"$N_REPEAT\"" 2>&1 | tee -a "$LOG_FILE"
    # sudo nice -n -10 ./bin/ivf_rabitq_querying "$INDEX_FILE" "$BASE_FILE" "$QUERY_FILE" "$GT_FILE" "$USE_HACC" "$NPROBE_ARG" "$K_LIST" "$N_REPEAT" "$USE_RERANK" 2>&1 | tee -a "$LOG_FILE"
    SEARCH_EXIT=${PIPESTATUS[0]}

    echo "----------------------------------------" | tee -a "$LOG_FILE"
    
    if [ ${SEARCH_EXIT} -ne 0 ]; then
        echo "ERROR: Search failed with exit code ${SEARCH_EXIT}"
        exit 1
    fi
}

# Main execution
echo "Starting RaBitQ-Library execution..."
echo ""

# Build project
build_project

# Exit if only build is requested
if [ "$BUILD_ONLY" = true ]; then
    echo ""
    echo "=========================================="
    echo "Build completed (--build-only mode)"
    echo "=========================================="
    exit 0
fi

# Run IVF clustering
run_ivf_clustering

# Build index
if [ "$SKIP_BUILD_INDEX" = false ]; then
    build_index
fi

# Run search
if [ "$SKIP_SEARCH" = false ]; then
    run_search
fi

echo ""
echo "=========================================="
echo "TriBitQ-Library execution completed!"
echo "=========================================="
echo "Index file: $INDEX_FILE"
echo "Log file: $LOG_FILE"
