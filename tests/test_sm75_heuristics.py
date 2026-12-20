import pytest

from humming import dtypes
from humming.config import GemmType, LayerConfig
from humming.config.mma import get_register_budget_error
from humming.device import DeviceInfo
from humming.testing.tuning import create_tuning_config
from humming.tune.sm75 import Sm75Heuristics
from humming.utils.smem import estimate_smem_size_layer

SM75_DEVICES = (
    pytest.param(
        (40, 320.0, {"float16": 65.0, "int8": 130.0, "int4": 260.0}),
        id="t4-40sm",
    ),
    pytest.param(
        (68, 616.0, {"float16": 113.8, "int8": 227.6, "int4": 455.2}),
        id="rtx2080ti-68sm",
    ),
)


@pytest.fixture(autouse=True)
def _mock_sm75_device(monkeypatch, request):
    if "sm75_device" in request.fixturenames:
        sm_count, bandwidth, tops = request.getfixturevalue("sm75_device")
    else:
        sm_count = 40
        bandwidth = 320.0
        tops = {"float16": 65.0, "int8": 130.0, "int4": 260.0}
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: sm_count))
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: 75))
    monkeypatch.setattr(DeviceInfo, "memory_bandwidth_gbps", property(lambda self: bandwidth))
    monkeypatch.setattr(DeviceInfo, "tensorcore_tops", property(lambda self: tops))
    monkeypatch.setattr(DeviceInfo, "is_ppu", property(lambda self: False))
    monkeypatch.setattr(DeviceInfo, "max_smem_size", property(lambda self: 64 * 1024))
    monkeypatch.setattr(DeviceInfo, "max_registers_per_sm", property(lambda self: 65536))


def _assert_legal_sm75_config(
    layer_config: LayerConfig,
    config: dict,
    gemm_type: GemmType,
    *,
    use_f16_accum: bool = False,
    use_m_major_input_scale: bool = False,
) -> None:
    smem_size = estimate_smem_size_layer(
        layer_config,
        config["block_shape"],
        gemm_type,
        config["num_stages"],
        warp_shape=config["warp_shape"],
        output_chunk_rows=config["output_chunk_rows"],
        mma_accum_bits=16 if use_f16_accum else 32,
        use_m_major_input_scale=use_m_major_input_scale,
    )
    assert smem_size <= Sm75Heuristics.max_smem_size, (
        f"per-CTA SMEM {smem_size} exceeds {Sm75Heuristics.max_smem_size} for {config}"
    )
    assert smem_size * config["num_ctas_per_sm"] <= Sm75Heuristics.max_smem_size, (
        f"resident SMEM {smem_size} * {config['num_ctas_per_sm']} exceeds "
        f"{Sm75Heuristics.max_smem_size} for {config}"
    )
    tuning_config = create_tuning_config(config)
    register_error = get_register_budget_error(
        layer_config,
        tuning_config,
        use_f16_accum=use_f16_accum,
        registers_per_sm=65536,
    )
    assert register_error is None, f"{config}: {register_error}"


@pytest.mark.parametrize("sm75_device", SM75_DEVICES)
@pytest.mark.parametrize(
    "a_dtype,b_dtype",
    [
        (dtypes.float16, dtypes.int8),
        (dtypes.float16, dtypes.uint4),
        (dtypes.float16, dtypes.uint3),
        (dtypes.int8, dtypes.int8),
        (dtypes.int8, dtypes.uint4),
        (dtypes.int8, dtypes.uint3),
        (dtypes.int4, dtypes.int4),
        (dtypes.int4, dtypes.uint3),
    ],
)
@pytest.mark.parametrize("group_size", [0, 64, 128, 256])
@pytest.mark.parametrize("gemm_type", list(GemmType))
@pytest.mark.parametrize("shape_m", [1, 16, 64, 128, 512, 4096])
def test_sm75_configs_fit_in_smem_and_registers(
    sm75_device,
    a_dtype,
    b_dtype,
    group_size,
    gemm_type,
    shape_m,
):
    del sm75_device
    if group_size > 0 and group_size < 256 // a_dtype.num_bits:
        pytest.skip("group size smaller than MMA K")

    has_zero_point = a_dtype.num_bits != b_dtype.num_bits
    has_group_input_scale = a_dtype.num_bits < 16 and group_size > 0
    layer_config = LayerConfig(
        sm_version=75,
        shape_n=2048,
        shape_k=2048,
        num_experts=0 if gemm_type == GemmType.DENSE else 8,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        input_scale_group_size=group_size if has_group_input_scale else 0,
        weight_scale_group_size=group_size,
        has_zero_point=has_zero_point,
        has_bias=True,
    )

    config = Sm75Heuristics.get_config(layer_config, shape_m=shape_m, gemm_type=gemm_type)
    _assert_legal_sm75_config(layer_config, config, gemm_type)


@pytest.mark.parametrize("group_size", [0, 64, 128, 256])
@pytest.mark.parametrize("gemm_type", [GemmType.DENSE, GemmType.INDEXED, GemmType.GROUPED_CONTIGUOUS])
@pytest.mark.parametrize("use_batch_invariant", [False, True])
def test_sm75_w4a4_intervals_fit_in_smem(group_size, gemm_type, use_batch_invariant):
    layer_config = LayerConfig(
        sm_version=75,
        shape_n=2048,
        shape_k=2048,
        num_experts=0 if gemm_type == GemmType.DENSE else 8,
        a_dtype=dtypes.int4,
        b_dtype=dtypes.int4,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        input_scale_group_size=group_size,
        weight_scale_group_size=group_size,
        has_bias=True,
    )

    intervals = Sm75Heuristics.get_configs(
        layer_config,
        gemm_type=gemm_type,
        use_batch_invariant=use_batch_invariant,
    )
    assert intervals
    for _, _, config in intervals:
        _assert_legal_sm75_config(layer_config, config, gemm_type)


@pytest.mark.parametrize(
    "gemm_type",
    [GemmType.INDEXED, GemmType.GROUPED_CONTIGUOUS, GemmType.GROUPED_MASKED],
)
def test_sm75_w8a8_moe_chunks_output_to_fit_smem(gemm_type):
    layer_config = LayerConfig(
        sm_version=75,
        shape_n=2048,
        shape_k=2048,
        num_experts=8,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.int8,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        has_bias=True,
    )

    config = Sm75Heuristics.get_config(layer_config, shape_m=4096, gemm_type=gemm_type)
    assert config["output_chunk_rows"] > 0
    _assert_legal_sm75_config(layer_config, config, gemm_type)


def test_sm75_fp_zero_point_fits_in_smem():
    layer_config = LayerConfig(
        sm_version=75,
        shape_n=2048,
        shape_k=2048,
        num_experts=8,
        a_dtype=dtypes.int4,
        b_dtype=dtypes.uint3,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        input_scale_group_size=64,
        weight_scale_group_size=64,
        has_zero_point=True,
        is_fp_zero_point=True,
        has_bias=True,
    )

    config = Sm75Heuristics.get_config(layer_config, shape_m=4096, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    _assert_legal_sm75_config(layer_config, config, GemmType.GROUPED_CONTIGUOUS)


def test_sm75_fit_smem_budget_fallback_and_rejection():
    layer_config = LayerConfig(
        sm_version=75,
        shape_n=2048,
        shape_k=2048,
        a_dtype=dtypes.int4,
        b_dtype=dtypes.int4,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        input_scale_group_size=128,
        weight_scale_group_size=128,
    )
    oversized = {
        "block_shape": (64, 256, 256),
        "warp_shape": (64, 32, 256),
        "use_stream_k": False,
        "use_f16_accum": False,
        "num_sms": 40,
        "num_stages": 3,
        "num_ctas_per_sm": 2,
        "output_chunk_rows": 0,
        "use_pdl": False,
    }
    fitted = Sm75Heuristics._fit_smem_budget(
        layer_config,
        dict(oversized),
        shape_m=1024,
        gemm_type=GemmType.DENSE,
        use_f16_accum=False,
        use_m_major_input_scale=False,
    )
    _assert_legal_sm75_config(layer_config, fitted, GemmType.DENSE)

    impossible_layer = LayerConfig(
        sm_version=75,
        shape_n=256,
        shape_k=256,
        num_experts=16384,
        a_dtype=dtypes.int4,
        b_dtype=dtypes.int4,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
    )
    with pytest.raises(ValueError, match="exceeds sm75 limit"):
        Sm75Heuristics._fit_smem_budget(
            impossible_layer,
            {
                "block_shape": (64, 64, 128),
                "warp_shape": (64, 16, 128),
                "use_stream_k": False,
                "use_f16_accum": False,
                "num_sms": 40,
                "num_stages": 2,
                "num_ctas_per_sm": 1,
                "output_chunk_rows": 32,
                "use_pdl": False,
            },
            shape_m=64,
            gemm_type=GemmType.GROUPED_CONTIGUOUS,
            use_f16_accum=False,
            use_m_major_input_scale=False,
        )
