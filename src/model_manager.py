# src/model_manager.py
# Manage AI models: ensure availability, manage backend selection.

import os
from .utils_common import ensure_dirs, log_msg

# ---------------------------------------------------------------------
# AI Backend Names
# ---------------------------------------------------------------------

def get_default_ai_backend_name() -> str:
    """
    Returns the preferred AI backend name (DeepFilterNet).
    """
    return "deepfilternet"


# ---------------------------------------------------------------------
# DeepFilterNet Model Handling
# ---------------------------------------------------------------------

def ensure_default_ai_model(models_dir: str) -> str:
    """
    Ensure the default DeepFilterNet model is available.

    Parameters
    ----------
    models_dir : str
        Directory where AI models are stored.

    Returns
    -------
    model_path : str
        Path to DeepFilterNet model directory.
    """
    ensure_dirs(models_dir)
    dfn_dir = os.path.join(models_dir, "deepfilternet_pretrained")
    ensure_dirs(dfn_dir)

    # DeepFilterNet downloads its own weights via its Python package on first run.
    # Here we just provide the directory to hold them.
    marker = os.path.join(dfn_dir, "README.txt")
    if not os.path.exists(marker):
        with open(marker, "w") as f:
            f.write("This folder is reserved for DeepFilterNet pretrained models.\n"
                    "DeepFilterNet will handle downloads automatically when first run.\n")
        log_msg(f"Prepared DeepFilterNet model folder: {dfn_dir}")
    return dfn_dir


# ---------------------------------------------------------------------
# Other Utilities
# ---------------------------------------------------------------------

def list_available_models(models_dir: str):
    """
    List subfolders under models_dir.
    """
    if not os.path.exists(models_dir):
        return []
    return [d for d in os.listdir(models_dir)
            if os.path.isdir(os.path.join(models_dir, d))]
