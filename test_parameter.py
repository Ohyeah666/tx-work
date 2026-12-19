from parameter import FOLDER_NAME, TOPOLOGY_DEBUG, TOTAL_TRAIN_EPISODE


INPUT_DIM = 4
EMBEDDING_DIM = 128
K_SIZE = 20  # the number of neighbors

USE_GPU = False  # do you want to use GPUS?
NUM_GPU = 0  # the number of GPUs
NUM_META_AGENT = 16  # the number of processes
model_path = f'model/{FOLDER_NAME}'
TEST_CHECKPOINT = None  # explicit file, or the latest completed run of this variant
ACTION_CHANGE_DIAGNOSTICS = False  # four forwards per decision, only Full acts


TEST_SET_NAME = 'complex'  # choose from 'complex', 'medium', 'easy', and 'test'
gifs_path = f'gifs/test/{FOLDER_NAME}'
trajectory_path = f'results/trajectory/{FOLDER_NAME}'
length_path = f'results/length/{FOLDER_NAME}'
metrics_path = f'results/metrics/{FOLDER_NAME}'

NUM_TEST = 100
NUM_RUN = 1
SAVE_GIFS = False  # do you want to save GIFs
SAVE_TRAJECTORY = False  # do you want to save per-step metrics
SAVE_LENGTH = False  # do you want to save per-episode metrics
