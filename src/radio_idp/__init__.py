import os
from pathlib import Path

# Disable JAX VRAM preallocation so real on-demand GPU memory usage can be observed
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import jax

# Optimize JAX execution for NVIDIA RTX 4060 GPU (Ada Lovelace):
# Enable TensorFloat-32 Tensor Core math for fast Transformer linear/attention operations
jax.config.update("jax_default_matmul_precision", "tensorfloat32")

# Persistent JAX / XLA compilation cache (excluded from git)
_cache_dir = Path(__file__).resolve().parent.parent.parent / ".jax_cache"
_cache_dir.mkdir(parents=True, exist_ok=True)
jax.config.update("jax_compilation_cache_dir", str(_cache_dir))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)

from radio_idp.benchmark import BenchmarkConfig, run_benchmark
from radio_idp.channel import (
    add_adc_quantization,
    add_awgn,
    add_cfo,
    add_dac_quantization,
    add_dc_offset,
    add_hpa_rapp,
    add_iq_imbalance,
    add_multipath_fading,
    add_phase_noise,
    deterministic_pipeline,
    get_multipath_taps,
    noise_pipeline,
    quantize_uniform,
    stochastic_pipeline,
)
from radio_idp.dataset import (
    LOWER_BOUNDS,
    PARAM_NAMES,
    UPPER_BOUNDS,
    StreamingBurstGenerator,
    TrainingBatch,
    compute_validation_taps,
    generate_single_burst,
    generate_training_batch,
    init_sobol_table,
    invert_burst,
    load_validation_bursts,
    perturb_parameters,
    sample_parameters_sobol,
)
from radio_idp.inversion import (
    LearnableCostasLoop,
    dd_pll_carrier_tracking,
    deterministic_denoise_pipeline,
    invert_cfo,
    invert_dc_offset,
    invert_hpa_rapp,
    invert_iq_imbalance,
    invert_multipath_fading,
)
from radio_idp.models import (
    CFNONeuralODEFlowEngine,
    ConstellationScoreNetwork,
    ConstellationVoronoiDenoiser,
    ConstellationVoronoiDenoiserV3,
    DualDomainRadioIDP,
    FourthPowerPhaseExtractor,
    PIDBReceiver,
    TransformerStage1Estimator,
    UnifiedRadioIDP,
    iq_circularity_whitening,
)
from radio_idp.modulation import (
    demap_symbols,
    encode_symbols,
    generate_data,
    get_apsk_constellation,
    get_psk_constellation,
    get_qam_constellation,
    get_qpsk_constellation,
)
from radio_idp.preprocessing import extract_features
from radio_idp.train_cfno import CFNOTrainConfig, train_cfno
from radio_idp.train_csn import CSNTrainConfig, train_csn
from radio_idp.train_dual_domain import DualDomainTrainConfig, train_dual_domain
from radio_idp.train_pidbr import PIDBRTrainConfig, evaluate_pidbr, train_pidbr
from radio_idp.train_stage1 import Stage1TrainConfig, train_stage1
from radio_idp.train_stage2 import Stage2TrainConfig, train_stage2
from radio_idp.train_unified import UnifiedTrainConfig, train_unified

__all__ = [
    "CFNONeuralODEFlowEngine",
    "CFNOTrainConfig",
    "ConstellationScoreNetwork",
    "CSNTrainConfig",
    "DualDomainRadioIDP",
    "DualDomainTrainConfig",
    "PIDBRTrainConfig",
    "PIDBReceiver",
    "evaluate_pidbr",
    "iq_circularity_whitening",
    "train_pidbr",
    "LOWER_BOUNDS",
    "PARAM_NAMES",
    "UPPER_BOUNDS",
    "BenchmarkConfig",
    "LearnableCostasLoop",
    "CSNTrainConfig",
    "ConstellationScoreNetwork",
    "ConstellationVoronoiDenoiser",
    "ConstellationVoronoiDenoiserV3",
    "Stage1TrainConfig",
    "Stage2TrainConfig",
    "UnifiedTrainConfig",
    "TransformerStage1Estimator",
    "UnifiedRadioIDP",
    "StreamingBurstGenerator",
    "TrainingBatch",
    "add_adc_quantization",
    "add_awgn",
    "add_cfo",
    "add_dac_quantization",
    "add_dc_offset",
    "add_hpa_rapp",
    "add_iq_imbalance",
    "add_multipath_fading",
    "add_phase_noise",
    "compute_validation_taps",
    "dd_pll_carrier_tracking",
    "demap_symbols",
    "deterministic_denoise_pipeline",
    "deterministic_pipeline",
    "encode_symbols",
    "extract_features",
    "generate_data",
    "generate_single_burst",
    "generate_training_batch",
    "get_apsk_constellation",
    "get_multipath_taps",
    "get_psk_constellation",
    "get_qam_constellation",
    "get_qpsk_constellation",
    "init_sobol_table",
    "invert_burst",
    "invert_cfo",
    "invert_dc_offset",
    "invert_hpa_rapp",
    "invert_iq_imbalance",
    "invert_multipath_fading",
    "load_validation_bursts",
    "noise_pipeline",
    "perturb_parameters",
    "quantize_uniform",
    "run_benchmark",
    "sample_parameters_sobol",
    "stochastic_pipeline",
    "train_cfno",
    "train_csn",
    "train_dual_domain",
    "train_stage1",
    "train_stage2",
    "train_unified",
]
