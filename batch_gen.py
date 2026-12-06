#!/usr/bin/env python3

import torch
import numpy as np
import random
import os


def clip_stem(vid):
    return os.path.splitext(os.path.basename(vid.replace("\\", "/")))[0]


class FeatureLoader:
    """Load exact clip names, never substitute another augmentation or trim modalities."""
    def __init__(self, features_path, i3d_dim=2048, mode="i3d", spatial_path=None, spatial_dim=256):
        if mode not in ("i3d", "spatial", "concat", "separate"):
            raise ValueError(f"Unknown feature mode: {mode}")
        if i3d_dim <= 0 or spatial_dim <= 0:
            raise ValueError("Feature dimensions must be positive")
        if mode != "i3d" and not spatial_path:
            raise ValueError("Tracking feature directory required")
        self.features_path = features_path
        self.i3d_dim = i3d_dim
        self.mode = mode
        self.spatial_path = spatial_path
        self.spatial_dim = spatial_dim
        self.input_dim = (i3d_dim if mode == "i3d" else spatial_dim if mode == "spatial"
                          else i3d_dim + spatial_dim)

    @staticmethod
    def _open(path, dim):
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if a.ndim != 2 or a.shape[0] != dim or a.shape[1] == 0:
            raise ValueError(f"{path}: expected ({dim}, T>0), got {a.shape}")
        if a.dtype.kind not in "fiu":
            raise ValueError(f"{path}: non-real numeric feature dtype {a.dtype}")
        return a

    def load(self, vid, check_only=False):
        name = clip_stem(vid) + ".npy"
        # I3D is the full-length reference even in the spatial-only experiment.
        i3d = self._open(os.path.join(self.features_path, name), self.i3d_dim)
        spatial = None
        if self.mode != "i3d":
            spatial = self._open(os.path.join(self.spatial_path, name), self.spatial_dim)
            if i3d.shape[1] != spatial.shape[1]:
                raise ValueError(f"{vid}: FRAME ALIGNMENT ERROR: I3D T={i3d.shape[1]} != "
                                 f"Tracking T={spatial.shape[1]}; no cropping permitted")
        if check_only:
            return i3d.shape[1]
        if self.mode == "i3d":
            result = np.array(i3d, dtype=np.float32, copy=True)
        elif self.mode == "spatial":
            result = np.array(spatial, dtype=np.float32, copy=True)
        else:
            result = np.concatenate((i3d, spatial), axis=0).astype(np.float32, copy=False)
        if not np.isfinite(result).all():
            raise ValueError(f"{vid}: non-finite input feature")
        return result


def read_gt(gt_path, vid, num_classes):
    path = os.path.join(gt_path, clip_stem(vid) + ".txt")
    with open(path, "r") as f:
        lines = f.read().splitlines()
    if not lines:
        raise ValueError(f"{path}: empty GT")
    if any(not line.strip() for line in lines):
        raise ValueError(f"{path}: blank GT frame; refusing to shift frame indices")
    rows = []
    for i, line in enumerate(lines):
        labels = list(map(int, line.split()))
        if len(labels) < num_classes:
            raise ValueError(f"{path} frame {i}: expected >= {num_classes} GT columns")
        rows.append(labels[:num_classes])
    return np.asarray(rows, dtype=np.float32)  # [T,C]


class BatchGenerator(object):
    def __init__(self, num_classes, actions_dict, gt_path, features_path, sample_rate, feature_loader=None):
        self.list_of_examples = list()
        self.index = 0
        self.num_classes = num_classes
        self.actions_dict = actions_dict
        self.gt_path = gt_path
        self.features_path = features_path
        self.sample_rate = sample_rate
        self.feature_loader = feature_loader or FeatureLoader(features_path)

    def reset(self):
        self.index = 0
        random.shuffle(self.list_of_examples)

    def has_next(self):
        if self.index < len(self.list_of_examples):
            return True
        return False

    def read_data(self, vid_list_file):
        with open(vid_list_file, 'r') as f:
            self.list_of_examples = [
                line.strip() for line in f if line.strip()
            ]

        random.shuffle(self.list_of_examples)

    def next_batch(self, batch_size):
        batch = self.list_of_examples[self.index:self.index + batch_size]
        self.index += batch_size

        batch_input = []
        batch_target = []
        for vid in batch:
            features = self.feature_loader.load(vid)
            classes = read_gt(self.gt_path, vid, self.num_classes)
            num_frames = min(features.shape[1], len(classes))
            classes = classes[:num_frames]
            batch_input.append(features[:, :num_frames:self.sample_rate])
            batch_target.append(classes[:num_frames:self.sample_rate])

        length_of_sequences = [len(tgt) for tgt in batch_target]
        batch_input_tensor = torch.zeros(len(batch_input), np.shape(batch_input[0])[0], max(length_of_sequences), dtype=torch.float)
        batch_target_tensor = torch.zeros(len(batch_input), self.num_classes, max(length_of_sequences), dtype=torch.float)
        mask = torch.zeros(len(batch_input), self.num_classes, max(length_of_sequences), dtype=torch.float)
        for i in range(len(batch_input)):
            seq_len = np.shape(batch_input[i])[1]
            batch_input_tensor[i, :, :seq_len] = torch.from_numpy(batch_input[i])
            tgt_len = np.shape(batch_target[i])[0]
            batch_target_tensor[i, :, :tgt_len] = torch.from_numpy(batch_target[i].T)
            mask[i, :, :tgt_len] = 1

        return batch_input_tensor, batch_target_tensor, mask
