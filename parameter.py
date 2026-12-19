REPLAY_SIZE = 10000
MINIMUM_BUFFER_SIZE = 2000
BATCH_SIZE = 128
INPUT_DIM = 4
EMBEDDING_DIM = 128
NODE_PADDING_SIZE = 360  # the number of nodes will be padded to this value
K_SIZE = 20  # the number of neighboring nodes

USE_GPU = False  # do you want to collect training data using GPUs
USE_GPU_GLOBAL = True  # do you want to train the network using GPUs
NUM_GPU = 1
NUM_META_AGENT = 32
LR = 1e-5
GAMMA = 1
DECAY_STEP = 256  # not use
SUMMARY_WINDOW = 32

# Shared by training and evaluation. Head 7 and head 8 can be ablated independently.
USE_BOTTLENECK = True       # 编码器第六层的 head 7 是否使用 bottleneck loss
USE_LONG_RANGE = True       # 编码器第六层的 head 8 是否使用 long-range loss
TOPOLOGY_DEBUG = False
FOLDER_NAME = 'hopformer_' + {
    (False, False): 'baseline',
    (True, False): 'bottleneck',
    (False, True): 'long_range',
    (True, True): 'full',
}[USE_BOTTLENECK, USE_LONG_RANGE]
model_path = f'model/{FOLDER_NAME}'
LOAD_MODEL_PATH = None  # set an explicit checkpoint file when resuming
train_path = f'train/{FOLDER_NAME}'
gifs_path = f'gifs/{FOLDER_NAME}'
LOAD_MODEL = False
SAVE_IMG_GAP = 100
ARCHIVE_CHECKPOINT_START_EPISODE = 14400
ARCHIVE_CHECKPOINT_GAP = 400
# Total 17600 episodes; archive every 800 from 12000, then every 320 after 16000.
ARCHIVE_CHECKPOINT_FREQUENT_START_EPISODE = 16000
ARCHIVE_CHECKPOINT_FREQUENT_GAP = 160
TOTAL_TRAIN_EPISODE = 17600
USE_WANDB = True  # do you want to log training metrics to Weights & Biases
WANDB_PROJECT = 'ARiADNE'
WANDB_ENTITY = None
WANDB_MODE = 'online'  # use 'offline' when training without network access
