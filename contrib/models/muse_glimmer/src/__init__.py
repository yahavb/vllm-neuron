# SPDX-License-Identifier: Apache-2.0
"""Muse-Glimmer-30B for vLLM Neuron (contrib model).

Contrib models are not in ``vllm_neuron/model/registry.py``. ``register()`` makes
this one available without changing the plugin:

  1. vLLM's ``ModelRegistry``: overrides vLLM's own (GPU) class for the
     ``MuseGlimmerForConditionalGeneration`` architecture, as vLLM Neuron does for
     its own models. The API server then also uses this package's multimodal
     processor.
  2. vLLM Neuron's model list (``vllm_neuron.model.registry.get_models``): the
     platform and the runner size the on-device encoder cache from the listed
     class; an unlisted model gets no encoder cache.

``pip install -e contrib/models/muse_glimmer`` adds a ``vllm.general_plugins``
entry point, so vLLM calls ``register()`` in every process (``vllm serve`` and
``LLM(...)``).
"""

import logging

ARCH = "MuseGlimmerForConditionalGeneration"
IMPL = "muse_glimmer_neuron.factory:MuseGlimmerForConditionalGeneration"


class _DropOverwriteWarning(logging.Filter):
    def filter(self, record):
        return ARCH not in record.getMessage()


def _extend_neuron_model_list() -> None:
    from vllm_neuron.model import registry

    if getattr(registry.get_models, "_muse_glimmer", False):
        return
    original = registry.get_models

    def get_models():
        from .factory import MuseGlimmerForConditionalGeneration

        models = [m for m in original() if m[0] != ARCH]
        return models + [(ARCH, MuseGlimmerForConditionalGeneration)]

    get_models._muse_glimmer = True  # type: ignore[attr-defined]
    registry.get_models = get_models


def _pad_encoder_cache_block_count() -> None:
    """Count one padding block per item when sizing Muse's encoder cache (vllm-neuron 0.32).

    With ``encoder_cache_num_blocks`` set, vllm-neuron 0.32 raises the scheduler's encoder
    budget to the tokens those blocks hold, through ``get_encoder_cache_blocks_needed``. For a
    model without ``SupportsEncoderCacheLayout`` that is ``ceil(tokens / block)``, no padding.
    Each Muse item pads its last 256-token block (a 520-token video takes 3), so the device
    blocks ran out first and the engine died with "Encoder cache full". Muse does not take
    ``SupportsEncoderCacheLayout``: it also turns on Qwen3-VL frame-packing request checks,
    which reject Muse videos with a 500. The platform and the runner both call this function
    from ``vllm_neuron.utils.mm_utils`` at call time, so wrapping it covers both.
    """
    try:
        from vllm_neuron.utils import mm_utils
    except ImportError:  # older vllm-neuron (0.29): sizes the cache without this function
        return
    original = getattr(mm_utils, "get_encoder_cache_blocks_needed", None)
    if original is None or getattr(original, "_muse_glimmer", False):
        return

    def get_encoder_cache_blocks_needed(hf_config, encoder_neuron_config, encoder_cache_size):
        blocks = original(hf_config, encoder_neuron_config, encoder_cache_size)
        if ARCH not in (getattr(hf_config, "architectures", None) or []):
            return blocks
        # the smallest item (smallest bucket, in embeds) bounds how many items fit
        merge = hf_config.vision_config.merge_size**2
        buckets = encoder_neuron_config.num_encoder_input_buckets or [
            encoder_neuron_config.encoder_attention_block_size
        ]
        return blocks + encoder_cache_size // max(1, min(buckets) // merge)

    get_encoder_cache_blocks_needed._muse_glimmer = True  # type: ignore[attr-defined]
    mm_utils.get_encoder_cache_blocks_needed = get_encoder_cache_blocks_needed


def register() -> None:
    """Make Muse-Glimmer available to vLLM Neuron. Safe to call more than once."""
    from vllm import ModelRegistry

    log = logging.getLogger("vllm.model_executor.models.registry")
    quiet = _DropOverwriteWarning()
    log.addFilter(quiet)
    try:
        ModelRegistry.register_model(
            ARCH, IMPL
        )  # intentional override of vLLM's GPU class
    finally:
        log.removeFilter(quiet)
    _extend_neuron_model_list()
    _pad_encoder_cache_block_count()


__all__ = ["ARCH", "register"]
