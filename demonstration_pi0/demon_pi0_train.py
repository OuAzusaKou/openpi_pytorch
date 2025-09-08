import lightning as L
import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.configs.policies import PreTrainedConfig
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.optim.lr_scheduler import LinearLR
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.v2 import Resize

from pi0.modeling_pi0_demon import PI0Policy
from utils.normalizers import Normalizer

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

def to_device_dtype(d, device, dtype):
    for key, value in d.items():
        if isinstance(value, dict):
            to_device_dtype(value, device, dtype)
        elif isinstance(value, torch.Tensor):
            if key not in ["action_is_pad"]:
                d[key] = value.to(device=device, dtype=dtype)
            else:
                d[key] = value.to(device=device)
        else:
            pass
    return d


class PI0DemonstrationDataset(Dataset):
    def __init__(
        self,
        repo_id="ZibinDong/so100_grab_screwdriver",
        demonstration_image_path="/path/to/demonstration/images",  # 示例图片路径
    ):
        image_transforms = Resize((224, 224))

        # 时间戳设置，包含示例图片
        delta_timestamps = {
            "observation.images.overhead_cam": [0],
            # "observation.images.demonstration": [0],  # 新增示例图片时间戳
            "observation.state": [0],
            "action": [i / 25 for i in range(50)],
        }

        self.dataset = LeRobotDataset(
            repo_id=repo_id,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
        )
        
        # 加载示例图片
        self.demonstration_images = self.load_demonstration_images(demonstration_image_path)
        
        self.normalizer = Normalizer(
            norm_stats=self.dataset.meta.stats,
            norm_type={
                "observation.images.overhead_cam": "identity",
                # "observation.images.demonstration": "identity",  # 示例图片归一化类型
                "observation.state": "meanstd",
                "action": "meanstd",
            },
        )

    def load_demonstration_images(self, demonstration_image_path):
        """加载示例图片"""
        import glob
        from PIL import Image
        import torchvision.transforms as transforms
        
        # 这里需要根据实际的示例图片路径和格式进行调整
        # 假设示例图片是PNG格式
        image_files = glob.glob(os.path.join(demonstration_image_path, "*.png"))
        
        demonstration_images = {}
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
        
        for img_path in image_files:
            # 从文件名提取任务标识符
            task_id = os.path.basename(img_path).split('.')[0]
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img)
            demonstration_images[task_id] = img_tensor
            
        return demonstration_images

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        # 获取任务标识符，用于匹配示例图片
        task = item["task"]
        task_id = self.extract_task_id(task)
        
        # 获取对应的示例图片，如果没有找到则使用默认图片
        demonstration_image = self.demonstration_images.get(
            task_id, 
            torch.zeros(3, 224, 224)  # 默认黑色图片
        )
        
        # 计算相对动作
        item["action"] = item["action"] - item["observation.state"]
        
        normalized_item = self.normalizer.normalize(item)
        base_image = (normalized_item["observation.images.overhead_cam"] * 255).to(torch.uint8)
        
        # 处理示例图片
        demonstration_image = (demonstration_image * 255).to(torch.uint8)
        
        # 构建增强的prompt，包含示例图片指导
        enhanced_prompt = f"根据示例图片来抓取物品: {item['task']}"
        
        return {
            "image": {
                "base_0_rgb": base_image,
                "demonstration_0_rgb": demonstration_image,  # 新增示例图片
            },
            "state": normalized_item["observation.state"][0],
            "action": normalized_item["action"],
            "action_is_pad": normalized_item["action_is_pad"],
            "prompt": enhanced_prompt,
        }
    
    def extract_task_id(self, task):
        """从任务描述中提取任务标识符"""
        # 这里需要根据实际的任务描述格式来实现
        # 示例：从"grab screwdriver"提取"screwdriver"
        import re
        match = re.search(r'grab\s+(\w+)', task.lower())
        if match:
            return match.group(1)
        return "default"


class LightningTrainingWrapper(L.LightningModule):
    def __init__(self, config, ckpt_path):
        super().__init__()
        self.policy = None
        self.config = config
        self.ckpt_path = ckpt_path

    def configure_model(self):
        if self.policy is None:
            self.policy = PI0Policy.from_pretrained(self.ckpt_path, config=self.config)

    def forward(self, batch):
        return self.policy(batch)[0]

    def training_step(self, batch, batch_idx):
        loss = self.policy(batch)[0]
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.policy.get_optim_params(), lr=5e-5, weight_decay=1e-2, eps=1e-6
        )
        scheduler = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=100,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }


if __name__ == "__main__":
    # 设置示例图片路径
    demonstration_image_path = "/path/to/your/demonstration/images"
    
    dataset = PI0DemonstrationDataset(
        "/home/BridgeVLA/data/pi0_microwave_joint",
        demonstration_image_path=demonstration_image_path
    )
    
    dataloader = DataLoader(
        dataset, batch_size=2, shuffle=True, num_workers=8, persistent_workers=True
    )

    callback = ModelCheckpoint(
        dirpath="/home/wzh/openpi_pytorch/demon_pi0_logs",
        filename="{epoch}-{step}",
        save_top_k=5,
        every_n_epochs=1,
        save_weights_only=True,
        monitor="train_loss",
        mode="min",
    )

    trainer = L.Trainer(
        accelerator="cuda",
        devices=4,
        strategy="ddp_find_unused_parameters_true",
        max_epochs=50,
        enable_progress_bar=True,
        gradient_clip_val=1.0,
        precision="bf16-mixed",
        accumulate_grad_batches=4,
        callbacks=[callback],
    )

    with trainer.init_module():
        ckpt_path = "lerobot/pi0"
        config = PreTrainedConfig.from_pretrained(ckpt_path)
        config.device = "cpu"
        config.freeze_vision_encoder = False
        config.train_expert_only = False
        config.train_state_proj = True
        training_policy = LightningTrainingWrapper(config, ckpt_path)

    trainer.fit(training_policy, dataloader)
