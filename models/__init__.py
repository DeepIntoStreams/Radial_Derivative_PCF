"""Model registry. Each public model is implemented in its own module."""

from .pcfd import PCFD
from .opcfd import OPCFD
from .rpcfd import RPCFD
from .jet1 import Jet1
from .jet2 import Jet2
from .ms1 import MS1
from .ms2 import MS2
from .ms3 import MS3
from .fd_jet1 import FDJet1


MODELS = {
    "RPCFD": RPCFD, "PCFD": PCFD, "OPCFD": OPCFD,
    "Jet-1": Jet1, "Jet-2": Jet2,
    "MS-1": MS1, "MS-2": MS2, "MS-3": MS3,
    "FD-Jet-1": FDJet1,
}
DERIVATIVE_MODELS = ("Jet-1", "Jet-2", "MS-1", "MS-2", "MS-3", "FD-Jet-1")


def create_model(name, **kwargs):
    """Construct one of the named models with its documented arguments."""
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {tuple(MODELS)}")
    return MODELS[name](**kwargs)


def load_checkpoint(path, device="cpu"):
    """Restore a frozen feature model and return (model, saved_metadata)."""
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format_version") != 2:
        raise ValueError("This loader expects the unified experiment checkpoint format (version 2)")
    model = create_model(saved["model_name"], **saved["model_kwargs"])
    parameters = dict(model.named_parameters())
    parameter_name = "projection.A" if "projection.A" in parameters else next(iter(parameters))
    parameter = parameters[parameter_name]
    saved_dtype = saved["model_state_dict"][parameter_name].dtype
    if parameter.dtype != saved_dtype:
        model.to(dtype=saved_dtype)
    model.load_state_dict(saved["model_state_dict"])
    model.to(device).eval().requires_grad_(False)
    return model, saved
