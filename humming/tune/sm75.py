import math

from humming import dtypes
from humming.config import GemmType, LayerConfig
from humming.device import current_device
from humming.tune.base import DeviceHeuristics
from humming.utils.smem import estimate_smem_size_layer


class Sm75Heuristics(DeviceHeuristics):
    max_smem_size: int = 64 * 1024
    sm_version: int = 75
    b16_allowed_dtypes: list[dtypes.DataType] = [dtypes.float16]
    b8_allowed_dtypes: list[dtypes.DataType] = [dtypes.int8]
    b4_allowed_dtypes: list[dtypes.DataType] = [dtypes.int4]

    @classmethod
    def get_base_config(
        cls,
        a_dtype: dtypes.DataType,
        b_dtype: dtypes.DataType,
        group_size: int,
        use_f16_accum: bool,
        use_fused_e8m0_scale: bool,
        gemm_type: GemmType,
        shape_k: int,
    ):
        warp_shape_k = 512 // a_dtype.num_bits
        if a_dtype.num_bits == 16:
            warp_shape_k = 64 if b_dtype.num_bits <= 3 else 32
            return {
                "block_shape": (64, 256, warp_shape_k),
                "warp_shape": (64, 64, warp_shape_k),
                "num_ctas_per_sm": 2,
                "output_chunk_rows": 32,
            }
        elif group_size == 0 and b_dtype.num_bits <= 5:
            return {
                "block_shape": (64, 256, warp_shape_k),
                "warp_shape": (64, 64, warp_shape_k),
                "num_ctas_per_sm": 2,
                "output_chunk_rows": 32,
            }
        elif group_size == 0 and gemm_type != GemmType.DENSE:
            return {
                "block_shape": (128, 256, warp_shape_k),
                "warp_shape": (64, 64, warp_shape_k),
                "output_chunk_rows": 64,
            }
        elif group_size == 0:
            return {
                "block_shape": (128, 256, warp_shape_k),
                "warp_shape": (128, 32, warp_shape_k),
                "output_chunk_rows": 64,
            }
        else:
            # Doubling K to 256 for 4-bit activations (e.g. W4A4 / W3A4) overflows
            # SM75's 64 KiB opt-in shared-memory limit across two pipeline stages.
            if a_dtype.num_bits >= 8 and b_dtype.num_bits <= 5:
                warp_shape_k *= 2
            return {
                "block_shape": (64, 256, warp_shape_k),
                "warp_shape": (64, 32, warp_shape_k),
            }

    @classmethod
    def _estimate_config_smem(
        cls,
        layer_config: LayerConfig,
        config: dict,
        gemm_type: GemmType,
        use_f16_accum: bool,
        use_m_major_input_scale: bool,
    ) -> int:
        return estimate_smem_size_layer(
            layer_config,
            config["block_shape"],
            gemm_type,
            config["num_stages"],
            warp_shape=config["warp_shape"],
            output_chunk_rows=config["output_chunk_rows"],
            mma_accum_bits=16 if use_f16_accum else 32,
            use_m_major_input_scale=use_m_major_input_scale,
        )

    @classmethod
    def _fit_smem_budget(
        cls,
        layer_config: LayerConfig,
        config: dict,
        shape_m: int,
        gemm_type: GemmType,
        use_f16_accum: bool,
        use_m_major_input_scale: bool,
    ) -> dict:
        block_m, block_n, block_k = config["block_shape"]
        warp_m, warp_n, warp_k = config["warp_shape"]
        num_stages = config["num_stages"]
        output_chunk_rows = config["output_chunk_rows"]
        min_warp_k = {16: 32, 8: 64, 4: 128}[layer_config.a_dtype.num_bits]
        min_warp_n = 32 if layer_config.a_dtype.num_bits == 16 else 16
        initial_block_n = block_n
        initial_ctas_per_sm = config["num_ctas_per_sm"]

        def current_smem() -> int:
            return cls._estimate_config_smem(
                layer_config,
                config,
                gemm_type,
                use_f16_accum,
                use_m_major_input_scale,
            )

        smem_size = current_smem()
        while smem_size > cls.max_smem_size:
            can_shrink_k = block_k > min_warp_k and layer_config.shape_k % (block_k // 2) == 0
            can_shrink_n = block_n > 64 and layer_config.shape_n % (block_n // 2) == 0
            if num_stages > 2:
                num_stages -= 1
                config["num_stages"] = num_stages
            elif block_m > 32 and (output_chunk_rows == 0 or output_chunk_rows > 32):
                output_chunk_rows = 32
                config["output_chunk_rows"] = output_chunk_rows
            elif can_shrink_k and block_k > warp_k:
                block_k //= 2
                config["block_shape"] = (block_m, block_n, block_k)
            elif can_shrink_k:
                block_k //= 2
                warp_k = min(warp_k, block_k)
                config["block_shape"] = (block_m, block_n, block_k)
                config["warp_shape"] = (warp_m, warp_n, warp_k)
            elif can_shrink_n:
                block_n //= 2
                if warp_n > min_warp_n and warp_n >= block_n:
                    warp_n //= 2
                warp_n = min(warp_n, block_n)
                config["block_shape"] = (block_m, block_n, block_k)
                config["warp_shape"] = (warp_m, warp_n, warp_k)
            else:
                raise ValueError(
                    f"shared memory size {smem_size} bytes exceeds sm{cls.sm_version} limit "
                    f"{cls.max_smem_size} bytes for {layer_config.a_dtype}x{layer_config.b_dtype} "
                    f"block_shape={config['block_shape']}"
                )
            smem_size = current_smem()

        max_resident_ctas = max(1, cls.max_smem_size // smem_size)
        config["num_ctas_per_sm"] = min(config["num_ctas_per_sm"], max_resident_ctas)
        grid_changed = block_n != initial_block_n or config["num_ctas_per_sm"] != initial_ctas_per_sm
        if grid_changed and not config["use_stream_k"]:
            num_blocks_n = layer_config.shape_n // block_n
            if gemm_type != GemmType.DENSE:
                max_blocks_m = math.ceil(shape_m / block_m) + layer_config.num_experts - 1
                max_blocks_m = min(shape_m, max_blocks_m)
            else:
                max_blocks_m = cls.estimate_num_blocks_m(layer_config, shape_m, block_m, gemm_type)
            grid_sms = math.ceil(num_blocks_n * max_blocks_m / config["num_ctas_per_sm"])
            config["num_sms"] = min(current_device.sm_count, grid_sms)
        return config

    @classmethod
    def get_config(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        gemm_type: GemmType = GemmType.DENSE,
        use_m_major_input_scale: bool = False,
    ):
        config = super().get_config(
            layer_config,
            shape_m,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            gemm_type=gemm_type,
            use_m_major_input_scale=use_m_major_input_scale,
        )
        return cls._fit_smem_budget(
            layer_config,
            config,
            shape_m,
            gemm_type,
            use_f16_accum,
            use_m_major_input_scale,
        )
