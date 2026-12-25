"""Model definitions: the lightweight hybrid CoAtNet from paper Table 3 / Fig. 2."""

from .coatnet import ImprovedCoAtNet, build_model, count_parameters

__all__ = ["ImprovedCoAtNet", "build_model", "count_parameters"]
