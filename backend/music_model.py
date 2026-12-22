"""Validation helpers for the optional ACE-Step checkpoint."""
from pathlib import Path


MUSIC_MODEL_DIRS = ("music_dcae_f8c8", "music_vocoder", "ace_step_transformer", "umt5-base")
MUSIC_MODEL_WEIGHT_FILES = {
    "music_dcae_f8c8": ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin"),
    "music_vocoder": ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin"),
    "ace_step_transformer": ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin"),
    "umt5-base": ("model.safetensors", "pytorch_model.bin"),
}


def missing_music_model_weights(checkpoint_dir: Path) -> list[str]:
    """Return model folders whose complete weight file is missing."""
    missing = []
    for model_dir, filenames in MUSIC_MODEL_WEIGHT_FILES.items():
        if not any(
            (checkpoint_dir / model_dir / filename).is_file()
            and (checkpoint_dir / model_dir / filename).stat().st_size > 0
            for filename in filenames
        ):
            missing.append(model_dir)
    return missing


def is_music_model_complete(checkpoint_dir: Path) -> bool:
    return (
        checkpoint_dir.is_dir()
        and all((checkpoint_dir / name).is_dir() for name in MUSIC_MODEL_DIRS)
        and not missing_music_model_weights(checkpoint_dir)
    )
