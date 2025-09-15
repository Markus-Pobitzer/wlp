import logging
import pickle
import random
from io import BytesIO
from pathlib import Path
from typing import Any, List

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from wlp.utils.frame_sampler import sample_block_indices
from wlp.utils.images import pil_resize, resize_and_center_crop_pil


logger = logging.getLogger(__name__)


class VideoFrameDataset(Dataset):
    """
    PyTorch Dataset for loading video frames and progress values from a custom directory structure.

    Each item corresponds to one video and returns:
        - frames: List of compressed image bytes
        - progress: List of float progress values

    Args:
        dataset_dir (str): Root directory of the dataset.
        split (str): Either 'train' or 'test'.
    """

    def __init__(
        self,
        dataset_dir: str,
        max_num_frames: int = 81,
        height=480,
        width=832,
        split: str = "train",
        pad_frames: bool = False,
    ):
        assert split in ["train", "test"], "Split must be 'train' or 'test'"
        self.dataset_dir = Path(dataset_dir)
        self.split = split
        self.max_num_frames = max_num_frames
        self.height = height
        self.width = width
        self.pad_frames = pad_frames
        self.video_dirs: List[Path] = self._collect_video_dirs()
        self.debug_caption = "Painting process step by step."

        if split == "train":
            random.shuffle(self.video_dirs)

        self.frame_process = v2.Compose(
            [
                v2.Resize(size=(height, width), antialias=True),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def _collect_video_dirs(self) -> List[Path]:
        """Collects all video subdirectories under the split."""
        split_dir = self.dataset_dir / self.split
        video_dirs = []
        for source_dir in split_dir.iterdir():
            if source_dir.is_dir():
                for video_dir in source_dir.iterdir():
                    if video_dir.is_dir():
                        video_dirs.append(video_dir)
        return sorted(video_dirs)

    def _prepare_frame(self, frame: bytes) -> Image.Image:
        img = Image.open(BytesIO(frame))
        # We always keep the aspect ratio of the image
        if self.pad_frames:
            img = pil_resize(image=img, target_size=(self.width, self.height), pad_input=True)
        else:
            img = resize_and_center_crop_pil(image=img, target_width=self.width, target_height=self.height)
        return img

    def __len__(self) -> int:
        return len(self.video_dirs)

    def __getitem__(self, idx: int) -> Any:
        video_dir = self.video_dirs[idx]
        frame_path = video_dir / "frame_data.pkl"
        progress_path = video_dir / "frame_progress.pkl"
        reference_frame_path = video_dir / "reference_frame.png"

        try:
            reference_frame = None
            try:
                reference_frame = Image.open(reference_frame_path)
            except Exception:
                pass
            with open(frame_path, "rb") as f:
                frame_data: List[bytes] = pickle.load(f)

            if reference_frame is None:
                reference_frame = Image.open(BytesIO(frame_data[-1]))

            with open(progress_path, "rb") as f:
                frame_progress: List[float] = pickle.load(f)
            num_frames = len(frame_data)

            # Ensures frames are a multpl of 4 + 1
            if num_frames < self.max_num_frames:
                while num_frames % 4 != 1:
                    num_frames -= 1

            sampled_frame_indices = sample_block_indices(num_frames=num_frames, max_num_frames=self.max_num_frames)
            frame_img_list = [self._prepare_frame(frame_data[idx]) for idx in sampled_frame_indices]
            frame_progress = [frame_progress[idx] for idx in sampled_frame_indices]

            if self.pad_frames:
                reference_img = pil_resize(
                    image=reference_frame, target_size=(self.width, self.height), pad_input=True
                )
            else:
                reference_img = resize_and_center_crop_pil(
                    reference_frame, target_width=self.width, target_height=self.height
                )
            # To tensor
            # It seems like we need the PIL images
            # video_data = torch.stack([self.frame_process(img) for img in frame_img_list], dim=0)
            # video_data = video_data.permute(1,0,2,3) # [C, N, H, W]
            # reference_tensor = self.frame_process(reference_img) # [C, H, W]
            frame_progress_data = torch.tensor(frame_progress)  # [N]

        except Exception as e:
            logger.error(f"While loading data for video {video_dir} an error occurred: {e}")
            # Better to raise an error as long as we do not have a workaround
            raise (ValueError(e))

        return {
            # "video_dir": video_dir,
            "prompt": self.debug_caption,
            "video": frame_img_list,
            "reference_image": reference_img,
            "progress_steps": frame_progress_data,
        }
