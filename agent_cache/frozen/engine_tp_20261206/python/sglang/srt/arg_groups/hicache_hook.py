# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the hierarchical KV cache."""

from __future__ import annotations

import logging
import math
from typing import Any

from sglang.srt.arg_groups.overrides import (
    declare_resolution,
    resolving_view,
    use_mla_backend,
)

logger = logging.getLogger(__name__)


def handle_hicache(server_args: Any):
    """Normalize hicache-related knobs into a valid runtime configuration.

    Resolution order:
    1) Layout <-> I/O compatibility for direct conflicts.
    2) Storage <-> layout compatibility (may rewrite layout).
    """
    cfg = resolving_view(server_args)
    if cfg.enable_linker_mla_dedup and (
        not cfg.enable_unified_cache_external_linker
        or cfg.unified_cache_external_linker_backend != "mooncake"
    ):
        raise ValueError("--enable-linker-mla-dedup requires the Mooncake linker.")
    if cfg.enable_unified_cache_external_linker:
        if cfg.enable_hierarchical_cache:
            raise ValueError(
                "--enable-unified-cache-external-linker and "
                "--enable-hierarchical-cache are mutually exclusive."
            )
        if cfg.hicache_storage_backend is not None:
            raise ValueError(
                "--enable-unified-cache-external-linker does not use "
                "--hicache-storage-backend."
            )
        return

    # Skip all normalization when neither hicache nor decode-offload path is active.
    if not (
        cfg.enable_hierarchical_cache
        or cfg.disaggregation_decode_enable_offload_kvcache
        or (
            cfg.disaggregation_mode == "decode"
            and cfg.disaggregation_decode_retraction_backup in (None, "host_pool")
        )
    ):
        return

    validate_hicache_host_memory_mode(server_args)
    resolve_storage_read_order(server_args)

    if cfg.disaggregation_decode_host_receive_threshold > 0:
        # The shared host pool must match KV transfer's per-layer buffers.
        declare_resolution(
            server_args, "handle_hicache", hicache_mem_layout="layer_first"
        )

    # Step 1: Initial layout-io compatibility normalization.
    resolve_layout_io_compatibility(server_args)

    # Step 2: Storage-layout normalization without changing io backend.
    resolve_storage_layout_compatibility(server_args)
    if (
        cfg.disaggregation_decode_host_receive_threshold > 0
        and cfg.hicache_mem_layout != "layer_first"
    ):
        raise ValueError(
            f"The resolved HiCache storage layout {cfg.hicache_mem_layout!r} "
            "cannot share the layer_first decode host pool used by KV transfer"
        )

    # Step 3: DCP compatibility for the L2 (device<->host) path.
    resolve_hicache_dcp_compatibility(server_args)


def handle_hicache_ratio_default(server_args: Any):
    """Default the host/device ratio per host memory mode.

    Runs before the dummy-model boundary: direct HostKVCache consumers
    (unit fixtures, dummy-model launches) must never see a None ratio.
    buffer_only stages in flight rather than retaining, so it needs only
    enough to cover the write backlog plus parked prefetches.

    A decode server keeps the ratio unset here: kv_cache_builder resolves
    it against the retraction-backup backend (1.0 for host_pool, else 2.0).

    An explicit --hicache-ratio or --hicache-size is honored as given, so it
    resolves --hicache-host-memory-fraction to None (auto-sizing off).
    """
    cfg = resolving_view(server_args)
    fraction = cfg.hicache_host_memory_fraction
    if fraction is not None and not 0 < fraction <= 1:
        raise ValueError("--hicache-host-memory-fraction must be in (0, 1].")
    fields = {}
    if cfg.hicache_ratio is None and cfg.disaggregation_mode != "decode":
        fields["hicache_ratio"] = (
            1.2 if cfg.hicache_host_memory_mode == "buffer_only" else 2.0
        )
    if cfg.hicache_ratio is not None or cfg.hicache_size > 0:
        fields["hicache_host_memory_fraction"] = None
    if fields:
        declare_resolution(server_args, "_handle_hicache_ratio_default", **fields)


def resolve_hicache_dcp_compatibility(server_args: Any):

    cfg = resolving_view(server_args)
    if cfg.dcp_size <= 1 or not cfg.enable_hierarchical_cache:
        return
    if cfg.hicache_storage_backend is not None:
        raise NotImplementedError(
            "--hicache-storage-backend (L3) with --dcp-size > 1 is not "
            "supported yet: under DCP each rank holds a distinct "
            "interleaved MLA KV shard, so the rank-0-only replicated-MLA "
            "backup and the storage keys must become dcp_rank-aware "
            "first. Run HiCache+DCP with L1/L2 only."
        )
    if cfg.speculative_algorithm not in (None, "DSPARK"):
        raise NotImplementedError(
            "HiCache with --dcp-size > 1 only supports DSPARK speculative "
            "decoding; other draft-model host pools have no DCP index "
            "translation."
        )
    if cfg.enable_lmcache:
        raise NotImplementedError(
            "--enable-lmcache with --dcp-size > 1 is not supported: "
            "LMCache has no DCP-aware index translation."
        )
    if cfg.enable_hisparse:
        raise NotImplementedError(
            "--enable-hisparse with --dcp-size > 1 is not supported: the "
            "HiSparse host pool is constructed without DCP translation."
        )
    if not use_mla_backend(server_args):
        raise NotImplementedError(
            "HiCache with --dcp-size > 1 is only supported for MLA models: "
            "the index translation lives in MLATokenToKVPoolHost, and the "
            "MHA host pool has none."
        )
    logger.info(
        "HiCache + DCP enabled (L1/L2 only): host pool uses widened "
        "logical slot accounting with per-rank physical translation at "
        "the transfer boundary (dcp_size=%d).",
        cfg.dcp_size,
    )


def resolve_layout_io_compatibility(server_args: Any):
    cfg = resolving_view(server_args)
    if (
        cfg.hicache_mem_layout == "page_first_direct"
        and cfg.hicache_io_backend == "kernel"
    ):
        declare_resolution(
            server_args,
            "_resolve_layout_io_compatibility",
            hicache_io_backend="direct",
        )
        logger.warning(
            "Kernel io backend does not support page first direct layout, switching to direct io backend"
        )

    if cfg.hicache_mem_layout == "page_first" and cfg.hicache_io_backend == "direct":
        declare_resolution(
            server_args,
            "_resolve_layout_io_compatibility",
            hicache_mem_layout="page_first_direct",
        )
        logger.warning(
            "Page first layout is not supported with direct IO backend, switching to page first direct layout"
        )


def resolve_storage_layout_compatibility(server_args: Any):
    cfg = resolving_view(server_args)
    if (
        cfg.hicache_storage_backend not in ("mooncake", "npu_memcache")
        or cfg.hicache_mem_layout != "layer_first"
    ):
        return

    if cfg.hicache_io_backend == "direct":
        new_layout = "page_first_direct"
    elif cfg.hicache_io_backend == "kernel":
        new_layout = "page_first"
    else:
        # Keep current behavior for unknown backends (e.g., kernel_ascend).
        new_layout = cfg.hicache_mem_layout

    declare_resolution(
        server_args,
        "_resolve_storage_layout_compatibility",
        hicache_mem_layout=new_layout,
    )
    logger.warning(
        f"Mooncake/Ascend MemCache storage backend does not support layer_first layout, "
        f"switching to {new_layout} layout for {cfg.hicache_io_backend} io backend"
    )


def resolve_storage_read_order(server_args: Any):
    cfg = resolving_view(server_args)
    pin = cfg.hicache_storage_prefetch_pin_fraction
    if not 0.0 <= pin <= 0.5:
        # The prefetch cap is half the host pool; pins above it would gate
        # every lookup on their own.
        raise ValueError(
            f"--hicache-storage-prefetch-pin-fraction must be in [0, 0.5], got {pin}."
        )
    if cfg.hicache_storage_read_window_pages < 1:
        raise ValueError(
            "--hicache-storage-read-window-pages must be at least 1, got "
            f"{cfg.hicache_storage_read_window_pages}."
        )
    arrival_hold = cfg.hicache_storage_next_turn_arrival_hold == "on"
    soft_pins = cfg.hicache_storage_next_turn_soft_pins == "on"
    if (
        cfg.hicache_storage_next_turn_arrival_gate == "on" or arrival_hold or soft_pins
    ) and cfg.hicache_storage_next_turn_prefetch != "on":
        raise ValueError(
            "--hicache-storage-next-turn-arrival-gate, "
            "--hicache-storage-next-turn-arrival-hold and "
            "--hicache-storage-next-turn-soft-pins act on the next-turn prefetcher's "
            "plans and need --hicache-storage-next-turn-prefetch on."
        )
    read_timing = cfg.hicache_storage_next_turn_read_timing
    expected_cost = read_timing in ("expected_cost", "arrival")
    validate_next_turn_pricing(cfg, expected_cost=expected_cost)
    if cfg.hicache_storage_read_order == "fifo":
        if pin > 0:
            raise ValueError(
                "--hicache-storage-prefetch-pin-fraction > 0 needs "
                "--hicache-storage-read-order deadline."
            )
        if arrival_hold or soft_pins or expected_cost:
            raise ValueError(
                "--hicache-storage-next-turn-arrival-hold, "
                "--hicache-storage-next-turn-soft-pins and "
                "--hicache-storage-next-turn-read-timing expected_cost or arrival act "
                "on parked and pinned reads, which need --hicache-storage-read-order "
                "deadline."
            )
        return
    if expected_cost and pin <= 0:
        raise ValueError(
            "--hicache-storage-next-turn-read-timing expected_cost and arrival act on "
            "pinned reads and need --hicache-storage-prefetch-pin-fraction above 0."
        )
    if cfg.hicache_storage_backend is None:
        raise ValueError(
            "--hicache-storage-read-order deadline needs a storage backend "
            "(--hicache-storage-backend)."
        )
    if cfg.hicache_host_memory_mode != "cache":
        raise ValueError(
            "--hicache-storage-read-order deadline needs --hicache-host-memory-mode "
            "cache: the parked reads are inserted into the resident host tier."
        )
    # The TP ranks dispatch on the clock they agree each pass (decision_clock.py);
    # PP stages and DP attention groups agree none.
    if cfg.pp_size != 1 or cfg.enable_dp_attention:
        raise ValueError(
            "--hicache-storage-read-order deadline is validated for PP = 1 without "
            "DP attention only."
        )
    if cfg.hicache_storage_next_turn_prefetch == "on":
        # Paced miss retries are off: the prefetcher's refetch re-issues lookups
        # for queued turns. The admission re-query keeps the attempt budget.
        declare_resolution(
            server_args,
            "resolve_storage_read_order",
            hicache_storage_prefetch_retry_poll_interval=0,
        )


def validate_next_turn_pricing(cfg: Any, *, expected_cost: bool) -> None:
    quantile = cfg.hicache_storage_next_turn_landing_quantile
    if quantile is not None:
        if not 0.0 < quantile < 1.0:
            raise ValueError(
                "--hicache-storage-next-turn-landing-quantile must be in (0, 1), got "
                f"{quantile}."
            )
        if cfg.hicache_storage_next_turn_read_timing != "just_in_time":
            raise ValueError(
                "--hicache-storage-next-turn-landing-quantile times just-in-time "
                "reads and needs --hicache-storage-next-turn-read-timing just_in_time."
            )
    price = cfg.hicache_storage_next_turn_memory_price
    if not (math.isfinite(price) and price >= 0):
        raise ValueError(
            "--hicache-storage-next-turn-memory-price must be a finite, non-negative "
            f"number, got {price}."
        )
    soft_pins = cfg.hicache_storage_next_turn_soft_pins == "on"
    if soft_pins and cfg.hicache_storage_next_turn_read_timing != "expected_cost":
        # The other routines stage a bumped plan again without a cap.
        raise ValueError(
            "--hicache-storage-next-turn-soft-pins on needs "
            "--hicache-storage-next-turn-read-timing expected_cost."
        )
    if (
        cfg.hicache_storage_next_turn_price_learning != "off"
        and cfg.hicache_storage_next_turn_read_timing != "expected_cost"
    ):
        raise ValueError(
            "--hicache-storage-next-turn-price-learning moves the price that "
            "--hicache-storage-next-turn-read-timing expected_cost decides by."
        )
    if expected_cost and cfg.hicache_storage_next_turn_prefetch != "on":
        raise ValueError(
            "--hicache-storage-next-turn-read-timing expected_cost and arrival act on "
            "the next-turn prefetcher's plans and need "
            "--hicache-storage-next-turn-prefetch on."
        )


def validate_hicache_host_memory_mode(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.hicache_host_memory_mode not in ("cache", "buffer_only"):
        raise ValueError(
            "hicache_host_memory_mode must be 'cache' or 'buffer_only', "
            f"got {cfg.hicache_host_memory_mode!r}"
        )

    # Both modes are defaulted upstream (a decode server resolves the
    # ratio later, in kv_cache_builder), so this fires only if that
    # defaulting regresses -- never build an unsized host pool.
    if (
        cfg.hicache_size <= 0
        and cfg.hicache_ratio is None
        and cfg.disaggregation_mode != "decode"
    ):
        raise ValueError(
            f"--hicache-host-memory-mode {cfg.hicache_host_memory_mode} "
            "requires a host pool size: pass --hicache-size or "
            "--hicache-ratio."
        )

    if cfg.hicache_host_memory_mode == "cache":
        return

    if cfg.hicache_storage_backend is None:
        raise ValueError(
            "--hicache-host-memory-mode buffer_only requires a storage backend "
            "(--hicache-storage-backend): host memory is only a staging buffer "
            "and all cached data lives in storage."
        )
    if cfg.hicache_write_policy == "write_back":
        raise ValueError(
            "--hicache-host-memory-mode buffer_only does not support "
            "--hicache-write-policy write_back; use write_through or "
            "write_through_selective."
        )
    if cfg.disaggregation_mode == "decode":
        raise ValueError(
            "--hicache-host-memory-mode buffer_only is not supported on "
            "decode instances: the decode-side prefetch and offload paths "
            "bypass the buffer-mode pipeline, fetching without its prefix "
            "context and never consuming its staged holds. Prefill "
            "instances share the standard scheduler path and are supported."
        )
