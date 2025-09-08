# import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.configs.policies import PreTrainedConfig


from lerobot.common.policies.pi0.configuration_pi0 import PI0Config
from lerobot.common.policies.pretrained import PreTrainedPolicy


# from .paligemma_with_expert import PaliGemmaWithExpertConfig, PaliGemmaWithExpertModel
# from .utils import (
#     create_sinusoidal_pos_embedding,
#     make_att_2d_masks,
#     resize_with_pad,
#     sample_beta,
# )

# IMAGE_KEYS = (
#     "base_0_rgb",
#     "left_wrist_0_rgb",
#     "right_wrist_0_rgb",
# )

# from utils.normalizers import Normalizer
config = PreTrainedConfig.from_pretrained("lerobot/pi0")
print(config)
print(config.image_features)