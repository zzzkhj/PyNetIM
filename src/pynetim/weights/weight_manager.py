# -*- coding: utf-8 -*-
"""Pretrained weight manager.

A weight management mechanism similar to Hugging Face Transformers, supporting:
- Loading weights from local cache
- Downloading weights from remote URLs
- Version management and verification
"""

import hashlib
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any
from urllib.parse import urlparse
import urllib.request
import warnings
from tqdm import tqdm

WEIGHTS_CACHE_DIR = Path.home() / ".pynetim" / "weights"
WEIGHTS_BASE_URL = "https://pynetim.yinjiy.cn/weights"

WEIGHTS_CONFIG: Dict[str, Dict[str, Any]] = {
    "bigdn_weights.pth": {
        "algorithm": "BiGDN",
        "description": "BiGDN teacher model weights",
        "filename": "bigdn_weights.pth",
        "url": f"{WEIGHTS_BASE_URL}/bigdn_weights.pth",
        "md5": None,
        "size_mb": 0.5,
    },
    "bigdns_weights.pth": {
        "algorithm": "BiGDNS",
        "description": "BiGDN student model weights (distilled)",
        "filename": "bigdns_weights.pth",
        "url": f"{WEIGHTS_BASE_URL}/bigdns_weights.pth",
        "md5": None,
        "size_mb": 0.3,
    },
    "node_encoder.pth": {
        "algorithm": "BiGDN",
        "description": "BiGDN node encoder weights",
        "filename": "node_encoder.pth",
        "url": f"{WEIGHTS_BASE_URL}/node_encoder.pth",
        "md5": None,
        "size_mb": 0.2,
    },
    "q_net_s.pth": {
        "algorithm": "BiGDNS",
        "description": "BiGDN student Q-network weights",
        "filename": "q_net_s.pth",
        "url": f"{WEIGHTS_BASE_URL}/q_net_s.pth",
        "md5": None,
        "size_mb": 0.1,
    },
    "tripling.ckpt": {
        "algorithm": "ToupleGDD",
        "description": "ToupleGDD Tripling model weights",
        "filename": "tripling.ckpt",
        "url": f"{WEIGHTS_BASE_URL}/tripling.ckpt",
        "md5": None,
        "size_mb": 1.2,
    },
    "s2vdqn.ckpt": {
        "algorithm": "S2V-DQN",
        "description": "S2V-DQN model weights",
        "filename": "s2vdqn.ckpt",
        "url": f"{WEIGHTS_BASE_URL}/s2vdqn.ckpt",
        "md5": None,
        "size_mb": 0.8,
    },
}


class WeightManager:
    """Pretrained weight manager.

    Manages pretrained weights for deep reinforcement learning algorithms, supporting:
    - Loading from the local cache directory
    - Downloading from remote URLs into the cache
    - Weight file verification

    Example:
        >>> from pynetim.weights import WeightManager
        >>>
        >>> # Get the weights path
        >>> weights_path = WeightManager.get_weights_path("bigdn_weights.pth")
        >>>
        >>> # Load weights
        >>> import torch
        >>> state_dict = torch.load(weights_path)
    """

    _cache_dir: Path = WEIGHTS_CACHE_DIR
    _initialized: bool = False

    @classmethod
    def _ensure_cache_dir(cls) -> None:
        """Ensure the cache directory exists."""
        if not cls._cache_dir.exists():
            cls._cache_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def _compute_md5(cls, filepath: Path) -> str:
        """Compute the MD5 hash of a file.

        Args:
            filepath: File path.

        Returns:
            str: MD5 hash value.
        """
        md5_hash = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                md5_hash.update(chunk)
        return md5_hash.hexdigest()

    @classmethod
    def _download_file(
        cls,
        url: str,
        dest: Path,
        description: str = "Downloading",
        expected_md5: Optional[str] = None,
    ) -> None:
        """Download a file from a URL.

        The download is first written to a temporary file and atomically moved into
        place after verification, so a partial file left by an interruption is not
        mistaken for a valid cache by later calls.

        Args:
            url: Download URL.
            dest: Destination file path.
            description: Progress bar description.
            expected_md5: Expected MD5 checksum; when empty, only verifies the file is non-empty.
        """
        cls._ensure_cache_dir()
        tmp_dest = dest.with_name(dest.name + ".part")
        if tmp_dest.exists():
            tmp_dest.unlink()

        try:
            print(f"{description}: {url}")

            # Use tqdm to display a progress bar
            with urllib.request.urlopen(url, timeout=30) as response:
                total_size = int(response.headers.get('content-length', 0))
                downloaded = 0

                with tqdm(total=total_size, unit='B', unit_scale=True, desc=dest.name) as pbar:
                    with open(tmp_dest, 'wb') as f:
                        while True:
                            chunk = response.read(8192)
                            if not chunk:
                                break
                            f.write(chunk)
                            downloaded += len(chunk)
                            pbar.update(len(chunk))

            if downloaded == 0:
                raise RuntimeError("downloaded file is empty")
            if total_size > 0 and downloaded < total_size:
                raise RuntimeError(
                    f"incomplete download: got {downloaded} of {total_size} bytes"
                )
            if expected_md5:
                actual_md5 = cls._compute_md5(tmp_dest)
                if actual_md5.lower() != expected_md5.lower():
                    raise RuntimeError(
                        f"MD5 mismatch for {dest.name}: expected {expected_md5}, got {actual_md5}"
                    )

            os.replace(tmp_dest, dest)
            print(f"✓ Downloaded to: {dest}")
        except Exception as e:
            if tmp_dest.exists():
                try:
                    tmp_dest.unlink()
                except OSError:
                    pass
            raise RuntimeError(f"Failed to download weights from {url}: {e}")

    @classmethod
    def get_weights_path(
        cls,
        weight_name: str,
        force_download: bool = False,
        verbose: bool = True,
    ) -> Path:
        """Get the path to a weights file.

        Lookup order:
        1. Local cache directory (~/.pynetim/weights/)
        2. Download from the remote URL into the cache

        Args:
            weight_name: Weights filename or weights config key.
            force_download: Force download from the remote URL.
            verbose: Whether to print detailed information.

        Returns:
            Path: Absolute path to the weights file.

        Raises:
            FileNotFoundError: The weights config does not exist or no download URL is provided.
            ValueError: The weights config does not exist.
            RuntimeError: Raised when the remote download fails.

        Example:
            >>> weights_path = WeightManager.get_weights_path("bigdn_weights.pth")
            >>> print(weights_path)
            /home/user/.pynetim/weights/bigdn_weights.pth
        """
        if weight_name not in WEIGHTS_CONFIG:
            raise ValueError(
                f"Unknown weight name: {weight_name}. "
                f"Available weights: {list(WEIGHTS_CONFIG.keys())}"
            )

        config = WEIGHTS_CONFIG[weight_name]
        filename = config["filename"]
        cache_file = cls._cache_dir / filename
        expected_md5 = config.get("md5")

        if cache_file.exists() and not force_download:
            cache_valid = cache_file.stat().st_size > 0
            if cache_valid and expected_md5:
                cache_valid = cls._compute_md5(cache_file).lower() == expected_md5.lower()
            if cache_valid:
                if verbose:
                    print(f"Using cached weights: {cache_file}")
                return cache_file
            # Corrupted or incomplete cache file: remove and re-download
            try:
                cache_file.unlink()
            except OSError:
                pass

        if config.get("url"):
            cls._download_file(
                config["url"],
                cache_file,
                f"Downloading {weight_name}",
                expected_md5=expected_md5,
            )
            return cache_file

        raise FileNotFoundError(
            f"Weights file '{weight_name}' not found.\n"
            f"Cache directory: {cls._cache_dir}\n"
            f"No download URL configured for this weight.\n"
            f"Please download the weights manually or configure a valid URL in WEIGHTS_CONFIG."
        )

    @classmethod
    def clear_cache(cls) -> None:
        """Clear the weights cache directory."""
        if cls._cache_dir.exists():
            shutil.rmtree(cls._cache_dir)
            print(f"Cleared weights cache: {cls._cache_dir}")

    @classmethod
    def list_cached_weights(cls) -> List[str]:
        """List all weights files in the cache directory.

        Returns:
            list: List of weights filenames.
        """
        if not cls._cache_dir.exists():
            return []
        return [f.name for f in cls._cache_dir.iterdir() if f.is_file()]

    @classmethod
    def get_cache_info(cls) -> Dict[str, Any]:
        """Get cache information.

        Returns:
            Dict: Information including cache directory, file count, and total size.
        """
        if not cls._cache_dir.exists():
            return {
                "cache_dir": str(cls._cache_dir),
                "exists": False,
                "num_files": 0,
                "total_size_mb": 0.0,
            }

        files = list(cls._cache_dir.iterdir())
        total_size = sum(f.stat().st_size for f in files if f.is_file())

        return {
            "cache_dir": str(cls._cache_dir),
            "exists": True,
            "num_files": len([f for f in files if f.is_file()]),
            "total_size_mb": total_size / (1024 * 1024),
        }

    @classmethod
    def set_cache_dir(cls, path: Path):
        """Set the cache directory.

        Args:
            path: New cache directory path.
        """
        cls._cache_dir = Path(path)
        cls._ensure_cache_dir()
