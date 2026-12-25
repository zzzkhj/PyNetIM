"""Influence maximization algorithms module."""

import warnings

from .base_algorithm import BaseAlgorithm
from .heuristic import (
    DegreeCentralityAlgorithm,
    PageRankAlgorithm,
    VoteRankAlgorithm,
    KShellDecompositionAlgorithm,
    BetweennessCentralityAlgorithm,
    ClosenessCentralityAlgorithm,
    EigenvectorCentralityAlgorithm,
    SingleDiscountAlgorithm,
    DegreeDiscountAlgorithm,
)

try:
    from .heuristic import GATSHAlgorithm
except ImportError:
    GATSHAlgorithm = None
from .simulation import GreedyAlgorithm, CELFAlgorithm, CELFPlusAlgorithm
from .ris import BaseRISAlgorithm, IMMAlgorithm, TIMAlgorithm, TIMPlusAlgorithm, OPIMAlgorithm, OPIMCAlgorithm

from .population import BasePopulationAlgorithm, SADPEAAlgorithm
try:
    from .population import RLSetGWOAlgorithm
except ImportError:
    RLSetGWOAlgorithm = None

from .reinforcement_learning import (
    BaseRLAlgorithm, CoreQAlgorithm, TCQAlgorithm,
)

_DEEP_ALGORITHMS_AVAILABLE = True
try:
    from .reinforcement_learning import (
        BaseDRLAlgorithm,
        BiGDNAlgorithm, BiGDNSAlgorithm, BiGDNTrainer, BiGDNNodeEncoderTrainer,
        ToupleGDDAlgorithm, S2VDQNAlgorithm, ToupleGDDTrainer, S2VDQNTrainer, IMEnvironment
    )
except ImportError:
    _DEEP_ALGORITHMS_AVAILABLE = False
    BaseDRLAlgorithm = None
    BiGDNAlgorithm = None
    BiGDNSAlgorithm = None
    BiGDNTrainer = None
    BiGDNNodeEncoderTrainer = None
    ToupleGDDAlgorithm = None
    S2VDQNAlgorithm = None
    ToupleGDDTrainer = None
    S2VDQNTrainer = None
    IMEnvironment = None

from .deep_learning import IMInfectorAlgorithm

try:
    from .deep_learning import BaseDLAlgorithm
except ImportError:
    BaseDLAlgorithm = None

try:
    from .deep_learning import SIMBAAlgorithm
except ImportError:
    SIMBAAlgorithm = None

try:
    from .deep_learning import HIMAlgorithm
except ImportError:
    HIMAlgorithm = None

try:
    from .deep_learning import HyRESAlgorithm
except ImportError:
    HyRESAlgorithm = None

if not _DEEP_ALGORITHMS_AVAILABLE or RLSetGWOAlgorithm is None or BaseDLAlgorithm is None or SIMBAAlgorithm is None or HIMAlgorithm is None or HyRESAlgorithm is None or GATSHAlgorithm is None:
    _missing_dl = []
    _missing_drl = []
    if RLSetGWOAlgorithm is None:
        _missing_dl.append("RLSetGWOAlgorithm")
    if not _DEEP_ALGORITHMS_AVAILABLE:
        _missing_drl.extend([
            "BaseDRLAlgorithm", "BiGDNAlgorithm", "BiGDNSAlgorithm",
            "ToupleGDDAlgorithm", "S2VDQNAlgorithm",
        ])
    if BaseDLAlgorithm is None:
        _missing_dl.append("BaseDLAlgorithm")
    if SIMBAAlgorithm is None:
        _missing_dl.append("SIMBAAlgorithm")
    if HIMAlgorithm is None:
        _missing_dl.append("HIMAlgorithm")
    if HyRESAlgorithm is None:
        _missing_dl.append("HyRESAlgorithm")
    if GATSHAlgorithm is None:
        _missing_dl.append("GATSHAlgorithm")

    _messages = []
    _hints = []
    if _missing_dl:
        _messages.append(
            f"The following algorithms require dependencies such as torch/torch-geometric but are unavailable: {', '.join(_missing_dl)}"
        )
        _hints.append("'pip install pynetim[deep-learning]'")
    if _missing_drl:
        _messages.append(
            f"The following deep reinforcement learning algorithms require dependencies such as torch-scatter but are unavailable: {', '.join(_missing_drl)}"
        )
        _hints.append("'pip install pynetim[rl]'")
    if _messages:
        warnings.warn(
            "\n".join(_messages) + f"\nPlease install them using {' or '.join(_hints)}.",
            ImportWarning
        )

__all__ = [
    'BaseAlgorithm',
    'BasePopulationAlgorithm',
    'BaseRLAlgorithm',
    'BaseDRLAlgorithm',
    'BaseDLAlgorithm',
    'SIMBAAlgorithm',
    'HIMAlgorithm',
    'HyRESAlgorithm',
    'GATSHAlgorithm',
    'CoreQAlgorithm',
    'TCQAlgorithm',
    'RLSetGWOAlgorithm',
    'SADPEAAlgorithm',
    'BiGDNAlgorithm',
    'BiGDNSAlgorithm',
    'BiGDNTrainer',
    'BiGDNNodeEncoderTrainer',
    'ToupleGDDAlgorithm',
    'S2VDQNAlgorithm',
    'ToupleGDDTrainer',
    'S2VDQNTrainer',
    'IMEnvironment',
    'DegreeCentralityAlgorithm',
    'PageRankAlgorithm',
    'VoteRankAlgorithm',
    'KShellDecompositionAlgorithm',
    'BetweennessCentralityAlgorithm',
    'ClosenessCentralityAlgorithm',
    'EigenvectorCentralityAlgorithm',
    'SingleDiscountAlgorithm',
    'DegreeDiscountAlgorithm',
    'GreedyAlgorithm',
    'CELFAlgorithm',
    'CELFPlusAlgorithm',
    'BaseRISAlgorithm',
    'IMMAlgorithm',
    'TIMAlgorithm',
    'TIMPlusAlgorithm',
    'OPIMAlgorithm',
    'OPIMCAlgorithm',
    'IMInfectorAlgorithm',
]
