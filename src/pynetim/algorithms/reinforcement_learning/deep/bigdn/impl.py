"""BiGDN and BiGDNS algorithm implementations."""

from pathlib import Path
from typing import Optional, TYPE_CHECKING

import torch

from .base import BiGDNBaseAlgorithm
from .agent import Agent, StudentAgent
from .trainer import BiGDNTrainer
from .models import QValueNet
from .....weights import WeightManager

if TYPE_CHECKING:
    from .....graph import IMGraph


class BiGDNAlgorithm(BiGDNBaseAlgorithm):
    """BiGDN influence maximization algorithm.

    Performs seed node selection using a bidirectional graph network + DQN.

    References:
        Zhu, W., Zhang, K., Zhong, J., Hou, C., & Ji, J. (2025). BiGDN: An end-to-end
        influence maximization framework based on deep reinforcement learning and graph
        neural networks. Expert Systems with Applications, 270, 126384.
    """

    _weights_filename = "bigdn_weights.pth"

    def __init__(
        self,
        graph: 'IMGraph',
        num_features: int = 64,
        device: str = 'auto',
        pretrained: bool = True,
        weights_path: Optional[str] = None,
        encoder_path: Optional[str] = None,
        verbose: bool = False,
        **kwargs
    ):
        """Initialize the BiGDN algorithm.

        Args:
            graph: Input graph object.
            num_features: Feature dimension, defaults to 64.
            device: Compute device, supports 'auto', 'cpu', 'cuda'.
            pretrained: Whether to use pretrained weights, defaults to True.
            weights_path: Local weights path, takes precedence over pretrained.
            encoder_path: Path to NodeEncoder pretrained weights.
            verbose: Whether to output detailed information, defaults to False.
            **kwargs: Additional parameters passed to the parent class, including:
                - diffusion_model: Name of the diffusion model, supports 'IC' or 'LT'
        """
        super().__init__(graph, num_features=num_features, verbose=verbose, **kwargs)

        self.device = self._get_device(device)

        encoder_param_path = encoder_path
        if encoder_path is None and pretrained:
            try:
                encoder_param_path = WeightManager.get_weights_path(
                    "node_encoder.pth",
                    verbose=verbose
                )
            except FileNotFoundError:
                if verbose:
                    print("Warning: node_encoder.pth not found, using random initialization")

        self.agent = Agent(
            num_features=num_features,
            device=self.device,
            encoder_param_path=encoder_param_path
        )

        if weights_path is not None:
            self._load_weights_from_path(weights_path)
        elif pretrained:
            self._load_weights()


class BiGDNSAlgorithm(BiGDNBaseAlgorithm):
    """BiGDNS student model influence maximization algorithm.

    A lightweight student network trained with knowledge distillation.

    References:
        Zhu, W., Zhang, K., Zhong, J., Hou, C., & Ji, J. (2025). BiGDN: An end-to-end
        influence maximization framework based on deep reinforcement learning and graph
        neural networks. Expert Systems with Applications, 270, 126384.
    """

    _weights_filename = "bigdns_weights.pth"

    def __init__(
        self,
        graph: 'IMGraph',
        num_features: int = 64,
        device: str = 'auto',
        pretrained: bool = True,
        weights_path: Optional[str] = None,
        verbose: bool = False,
        **kwargs
    ):
        """Initialize the BiGDNS algorithm.

        Args:
            graph: Input graph object.
            num_features: Feature dimension, defaults to 64.
            device: Compute device, supports 'auto', 'cpu', 'cuda'.
            pretrained: Whether to use pretrained weights, defaults to True.
            weights_path: Local weights path, takes precedence over pretrained.
            verbose: Whether to output detailed information, defaults to False.
            **kwargs: Additional parameters passed to the parent class, including:
                - diffusion_model: Name of the diffusion model, supports 'IC' or 'LT'
        """
        super().__init__(graph, num_features=num_features, verbose=verbose, **kwargs)

        self.device = self._get_device(device)

        teacher_q_net = QValueNet(num_features).to(self.device)
        if pretrained:
            try:
                teacher_path = WeightManager.get_weights_path(
                    "bigdn_weights.pth",
                    verbose=verbose
                )
                teacher_q_net.load_state_dict(
                    torch.load(teacher_path, map_location=self.device, weights_only=True)
                )
                if verbose:
                    print(f"Loaded teacher weights from {teacher_path}")
            except (FileNotFoundError, RuntimeError, OSError) as e:
                if verbose:
                    print(f"Warning: Failed to load teacher weights: {e}")

        self.agent = StudentAgent(
            num_features=num_features,
            device=self.device,
            teacher=teacher_q_net
        )

        if weights_path is not None:
            self._load_weights_from_path(weights_path)
        elif pretrained:
            self._load_weights()
