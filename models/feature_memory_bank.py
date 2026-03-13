"""
# Copyright (c) 2025, Shuxi. Inc. All Rights Reserved
# @brief     : Feature Memory Bank for CNN Features
"""

import torch
from collections import OrderedDict


class FeatureMemoryBank:
    """Feature Memory Bank: cache CNN features of sequence frames to speed up inference."""

    def __init__(self, max_size=5000, store_device='cpu', dtype=torch.float32):
        """
        Args:
            max_size: Maximum cache entries (0 or None for unlimited)
            store_device: Storage device ('cpu' or 'cuda')
            dtype: Cache precision
        """
        self.max_size = max_size if max_size and max_size > 0 else None
        self.store_device = store_device
        self.dtype = dtype
        self._bank = OrderedDict()

    def __len__(self):
        return len(self._bank)

    def get(self, key, device=None):
        """Get cached feature (returns tensor on hit)."""
        if key not in self._bank:
            return None
        feat = self._bank.pop(key)
        self._bank[key] = feat  # LRU: most recently used
        if device is not None and feat.device != torch.device(device):
            return feat.to(device)
        return feat

    def set(self, key, feat_tensor):
        """Write to cache."""
        if key in self._bank:
            self._bank.pop(key)
        feat = feat_tensor.detach().to(self.store_device).to(self.dtype)
        self._bank[key] = feat
        if self.max_size is not None and len(self._bank) > self.max_size:
            self._bank.popitem(last=False)

