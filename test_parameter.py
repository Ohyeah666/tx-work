from glob import glob

from parameter import (
    EMBEDDING_DIM,
    FOLDER_NAME,
    INPUT_DIM,
    K_SIZE,
    ACTION_FEATURE_DIM,
    PADDING_NODE_INDEX,
    USE_ACTION_FEATURES,
    USE_ACTION_FEATURE_BRANCH_GAIN,
    USE_ACTION_FEATURE_BRANCH_MEMORY,
    USE_ACTION_FEATURE_BRANCH_UTILITY,
    USE_ACTION_FEATURE_EDGE_DIST,
    USE_ACTION_FEATURE_FRONTIER_PROGRESS,
    USE_ACTION_FEATURE_IMMEDIATE_REVERSE,
    USE_ACTION_FEATURE_NEXT_NODE_MEMORY,
    USE_ACTION_FEATURE_PATH_REPETITION,
    USE_ACTION_FEATURE_REDUNDANCY,
    USE_DIRECTIONAL_BRANCH_FEATURES,
    USE_NODE_FEATURE_GRAPH_DIST_TO_CURRENT,
    USE_NODE_FEATURE_UTILITY_OVER_DIST,
    USE_NODE_FEATURE_VISIT_COUNT,
    USE_NODE_FEATURE_TRAJECTORY_MEMORY,
)

USE_GPU = False  # do you want to use GPUS?
NUM_GPU = 0  # the number of GPUs
NUM_META_AGENT = 16  # the number of processes
# Follow the latest run of this configuration across the driver's elapsed-time rename.
model_path = max(glob(f'model/{FOLDER_NAME}/run_*__elapsed_*'), default=f'model/{FOLDER_NAME}')

TEST_SET_NAME = 'test'  # choose from 'complex', 'medium', 'easy', and 'test'
gifs_path = f'gifs/test'
trajectory_path = f'results/trajectory'
length_path = f'results/length'

NUM_TEST = 100
NUM_RUN = 1
SAVE_GIFS = True  # do you want to save GIFs
SAVE_TRAJECTORY = False  # do you want to save per-step metrics
SAVE_LENGTH = False  # do you want to save per-episode metrics
