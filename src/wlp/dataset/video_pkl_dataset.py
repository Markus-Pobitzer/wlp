import csv
import logging
import pickle
import random
from io import BytesIO
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from wlp.utils.frame_sampler import sample_block_indices, sample_evenly_spaced_indices, sample_randomly_by_bins
from wlp.utils.images import pil_resize, resize_and_center_crop_pil


logger = logging.getLogger(__name__)


class VideoFrameDataset(Dataset):
    """
    PyTorch Dataset for loading video frames and progress values from a custom directory structure.

    Each item corresponds to one video and returns:
        - frames: List of PIL images or NumPy arrays
        - progress: List of float progress values as a tensor
        - reference image: A reference frame (PIL or NumPy array)
        - prompt: A string prompt describing the video

    Args:
        dataset_dir (str): Root directory of the dataset.
        max_num_frames (int): Maximum number of frames to sample per video.
        height (int): Target height for resized frames.
        width (int): Target width for resized frames.
        split (str): Dataset split, either 'train' or 'test'.
        reverse_frame_order (bool): In the dataset the frames are ordered such that the progress goes from empty canvas to finished painting, if this flag is set, reverses the order.
        pad_frames (bool): Whether to pad frames to maintain aspect ratio.
        return_pil_imgs (bool): If True, returns PIL images instead of NumPy arrays (not compatible with DataLoader).
        add_painting_keywords_to_prompt (bool): Whether to prepend art metadata to the prompt.
        add_reference_frame_tag (bool): Whether to load and prepand tags (description) for the reference frame.
        prob_ref_frame_variation (float): Probability of using a reference frame variation instead of the default.
        frame_sampling_stategy (str): Frame sampling strategy, in ['sample_block_indices', 'sample_evenly_spaced_indices', 'sample_randomly_by_bins'].
    """

    def __init__(
        self,
        dataset_dir: str,
        max_num_frames: int = 81,
        height=480,
        width=832,
        split: str = "train",
        reverse_frame_order: bool = False,
        pad_frames: bool = False,
        return_pil_imgs: bool = False,  # If set to True returns the Pil images but can not be used in DataLoader!
        add_painting_keywords_to_prompt: bool = False,
        add_reference_frame_tag: bool = False,
        prob_ref_frame_variation: float = 0.0,
        frame_sampling_stategy: str = "sample_evenly_spaced_indices",
    ):
        assert split in ["train", "test"], "Split must be 'train' or 'test'"
        self.dataset_dir = Path(dataset_dir)
        self.split = split
        self.max_num_frames = max_num_frames
        self.height = height
        self.width = width
        self.reverse_frame_order = reverse_frame_order
        self.pad_frames = pad_frames
        self.return_pil_imgs = return_pil_imgs
        # Adds painting media/style keywords to prompt
        self.add_painting_keywords_to_prompt = add_painting_keywords_to_prompt
        # Adds tags/description for reference frame
        self.add_reference_frame_tag = add_reference_frame_tag
        # If prob_ref_frame_variation is set to > 0., than chance of sampling ref frame
        self.prob_ref_frame_variation = prob_ref_frame_variation
        self.frame_sampling_stategy = frame_sampling_stategy
        self.video_dirs: List[Path] = self._collect_video_dirs()
        self.debug_caption = "Painting process step by step."

        if split == "train":
            random.shuffle(self.video_dirs)

    def _collect_video_dirs(self) -> List[Path]:
        """
        Collects all video subdirectories under the dataset split directory.

        Returns:
            List[Path]: Sorted list of video directory paths.
        """

        split_dir = self.dataset_dir / self.split
        video_dirs = []
        for source_dir in split_dir.iterdir():
            if source_dir.is_dir():
                for video_dir in source_dir.iterdir():
                    if video_dir.is_dir():
                        video_dirs.append(video_dir)
        return sorted(video_dirs)

    def _get_art_metadata(self, video_dir: Path) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Retrieves art metadata (style, genre, media) for a given video directory.

        Args:
            video_dir (Path): Path to the video directory.

        Returns:
            Tuple[Optional[str], Optional[str], Optional[str]]: Art style, genre, and media if available.
        """
        source = video_dir.parts[-2]
        video_url = video_dir.parts[-1]

        metadata_path = self.dataset_dir / self.split / "metadata.csv"

        with metadata_path.open(mode="r", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                if row["source"] == source and row["video_url"] == video_url:
                    return row["art_style"], row["art_genre"], row["art_media"]

        # If no match is found
        return None, None, None

    def _prepare_prompt(self, video_dir: Path) -> str:
        """
        Constructs a prompt string for the video, optionally including art metadata.

        Args:
            video_dir (Path): Path to the video directory.

        Returns:
            str: The constructed prompt.
        """
        prompt = self.debug_caption
        if self.add_painting_keywords_to_prompt:
            art_style, _, art_media = self._get_art_metadata(video_dir=video_dir)
            if art_style is not None and "loomis" in art_style:
                prompt = "<loomis> " + prompt
            elif art_media is not None:
                prompt = f"<{art_media}> " + prompt

        # Add tag (description) of the reference frame
        if self.add_reference_frame_tag:
            ref_frame_tag_path = video_dir / "reference_frame_tags.pkl"
            try:
                with open(ref_frame_tag_path, "rb") as f:
                    reference_frame_tags: List[str] = pickle.load(f)
                if len(reference_frame_tags) > 0:
                    tag = random.choice(reference_frame_tags)
                    prompt += " " + tag
            except Exception as e:
                logger.info(f"Was not able to load reference_frame_tags from {str(ref_frame_tag_path)}: {e}")

        return prompt

    def _get_all_tags(self, video_dir: Path) -> List[str]:
        """
        Constructs a prompt string for the video, optionally including art metadata.

        Args:
            video_dir (Path): Path to the video directory.

        Returns:
            List[str]: The lst of tags.
        """
        ref_frame_tag_path = video_dir / "reference_frame_tags.pkl"
        tag_list: List[str] = []
        try:
            with open(ref_frame_tag_path, "rb") as f:
                tag_list = pickle.load(f)
        except Exception as e:
            logger.info(f"Was not able to load reference_frame_tags from {str(ref_frame_tag_path)}: {e}")

        return tag_list

    def _load_ref_frame(self, video_dir: Path, frame_data: List[bytes]) -> Image.Image:
        """
        Loads the reference frame for a video. If variation is enabled, may load a random variation.

        Args:
            video_dir (Path): Path to the video directory.
            frame_data (List[bytes]): List of frame image bytes.

        Returns:
            Image.Image: The processed reference frame image.
        """
        reference_frame_path = video_dir / "reference_frame.png"
        ref_frame_varaitions_path = video_dir / "ref_frame_variations_data.pkl"
        reference_frame = None
        try:
            reference_frame = Image.open(reference_frame_path)
        except Exception:
            pass

        # If ref frame variation probability is set
        if self.prob_ref_frame_variation > 0.0 and random.random() < self.prob_ref_frame_variation:
            with open(ref_frame_varaitions_path, "rb") as f:
                ref_frame_data: List[bytes] = pickle.load(f)
                if len(ref_frame_data) > 0:
                    img_data = random.choice(ref_frame_data)
                    reference_frame = Image.open(BytesIO(img_data))

        # Load last frame if reference frame is not set
        if reference_frame is None:
            reference_frame = Image.open(BytesIO(frame_data[-1]))

        # Make sure image is RGB
        reference_frame = reference_frame.convert("RGB")

        if self.pad_frames:
            reference_frame = pil_resize(image=reference_frame, target_size=(self.width, self.height), pad_input=True)
        else:
            reference_frame = resize_and_center_crop_pil(
                reference_frame, target_width=self.width, target_height=self.height
            )

        return reference_frame

    def _prepare_frame(self, frame: bytes) -> Image.Image:
        """
        Decodes and resizes a single frame from bytes.

        Args:
            frame (bytes): Compressed image bytes.

        Returns:
            Image.Image: The processed PIL image.
        """
        img = Image.open(BytesIO(frame))

        # Make sure image is RGB
        img = img.convert("RGB")

        # We always keep the aspect ratio of the image
        if self.pad_frames:
            img = pil_resize(image=img, target_size=(self.width, self.height), pad_input=True)
        else:
            img = resize_and_center_crop_pil(image=img, target_width=self.width, target_height=self.height)
        return img

    def __len__(self) -> int:
        return len(self.video_dirs)

    def __getitem__(self, idx: int) -> Any:
        """
        Loads and processes a single video sample.

        Args:
            idx (int): Index of the video sample.

        Returns:
            dict: A dictionary containing:
                - 'video_dir' (str): Path to the video directory.
                - 'prompt' (str): Prompt string.
                - 'video' (List[np.ndarray] or List[PIL.Image.Image]): List of processed frames.
                - 'reference_image' (np.ndarray or PIL.Image.Image): Reference frame.
                - 'progress_steps' (torch.Tensor): Tensor of progress values.
        """
        video_dir = self.video_dirs[idx]
        frame_path = video_dir / "frame_data.pkl"
        progress_path = video_dir / "frame_progress.pkl"

        try:
            with open(frame_path, "rb") as f:
                frame_data: List[bytes] = pickle.load(f)

            reference_image: Any = self._load_ref_frame(video_dir=video_dir, frame_data=frame_data)

            with open(progress_path, "rb") as f:
                frame_progress: List[float] = pickle.load(f)
            num_frames = len(frame_data)

            # Ensures sampled frames are a multiple of 4 + 1
            max_num_frames = min(num_frames, self.max_num_frames)
            while max_num_frames % 4 != 1:
                max_num_frames -= 1

            if self.frame_sampling_stategy == "sample_randomly_by_bins":
                sampled_frame_indices = sample_randomly_by_bins(num_frames=num_frames, max_num_frames=max_num_frames)
            elif self.frame_sampling_stategy == "sample_evenly_spaced_indices":
                sampled_frame_indices = sample_evenly_spaced_indices(
                    num_frames=num_frames, max_num_frames=max_num_frames
                )
            else:
                sampled_frame_indices = sample_block_indices(num_frames=num_frames, max_num_frames=max_num_frames)

            if self.reverse_frame_order:
                # Reverse the indices
                sampled_frame_indices = sampled_frame_indices[::-1]

            frame_img_list: List[Any] = [self._prepare_frame(frame_data[idx]) for idx in sampled_frame_indices]
            frame_progress = [frame_progress[idx] for idx in sampled_frame_indices]

            frame_progress_data = torch.tensor(frame_progress)  # [N]

            prompt = self._prepare_prompt(video_dir=video_dir)

            if not self.return_pil_imgs:
                # np.array can be converted to a tensor therefore it can be laoded with DataLoader
                reference_image = np.array(reference_image)
                frame_img_list = [np.array(img) for img in frame_img_list]

        except Exception as e:
            logger.error(f"While loading data for video {video_dir} an error occurred: {e}")
            # Better to raise an error as long as we do not have a workaround
            raise (ValueError(e))

        return {
            "video_dir": str(video_dir),
            "prompt": prompt,
            "video": frame_img_list,
            "reference_image": reference_image,
            "progress_steps": frame_progress_data,
        }
