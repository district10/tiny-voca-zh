"""Optional Python bindings for the C++ tiny-voca core.

The model input is already phonemized. The package deliberately keeps text
frontends in the main Python project so a standalone C++ build has no Python
or PyTorch dependency.
"""

from ._native import Engine, SynthesisOptions, write_wav

__all__ = ["Engine", "SynthesisOptions", "write_wav"]

