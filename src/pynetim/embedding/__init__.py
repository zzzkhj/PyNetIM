"""Graph embedding algorithms module.

Includes several graph node embedding algorithms such as Node2Vec, DeepWalk, Struc2Vec, and Inf2Vec.
"""

from .base import BaseEmbedding
from .node2vec import Node2Vec
from .deepwalk import DeepWalk
from .struc2vec import Struc2Vec
from .inf2vec import Inf2Vec

__all__ = [
    'BaseEmbedding',
    'Node2Vec',
    'DeepWalk',
    'Struc2Vec',
    'Inf2Vec',
]
