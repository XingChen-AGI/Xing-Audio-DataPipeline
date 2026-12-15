"""pipelines/core/config_schema.py 中 Pydantic 模型的单元测试。

策略：对每个有默认值的模型用最小必填字段构造，断言默认值正确；
对缺必填字段的构造验证 Pydantic 会抛出 ValidationError。
覆盖 StageRunConfig、AlertMailConfig、各 stage 模型及 AppConfig 顶层聚合。
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from pipelines.core.config_schema import (
    AlertMailConfig,
    AppConfig,
    BfaConfig,
    BytesepConfig,
    CanaryConfig,
    DeepFilternetConfig,
    DemucsConfig,
    DialectASRConfig,
    DnsmosConfig,
    DorisConfig,
    FireRedLIDConfig,
    FullbandEnergyConfig,
    MmsFaConfig,
    NvvasrConfig,
    PretrainedModelsConfig,
    Qwen3ASRConfig,
    RedisConnectConfConfig,
    RunConfig,
    SilenceDetectionConfig,
    SourceSeparationConfig,
    SpeakerEmbeddingConfig,
    SquimConfig,
    StageRunConfig,
    VadConfig,
    WhisperConfig,
)


def _minimal_redis_connect_conf() -> dict[str, object]:
    return {
        "host": "127.0.0.1",
        "port": 6379,
        "decode_responses": True,
        "socket_timeout": 5,
        "socket_connect_timeout": 5,
        "max_connections": 100,
    }


def _minimal_stage_run() -> dict[str, object]:
    return {"conda_env": "base"}


# ============================== StageRunConfig ==============================


class TestStageRunConfig:
    def test_conda_env_required(self):
        with pytest.raises(ValidationError):
            StageRunConfig()  # type: ignore[misc]

    def test_use_gpu_default_false(self):
        cfg = StageRunConfig(conda_env="base")
        assert cfg.use_gpu is False

    def test_num_processes_default_none(self):
        cfg = StageRunConfig(conda_env="base")
        assert cfg.num_processes is None

    def test_workers_per_process_default_none(self):
        cfg = StageRunConfig(conda_env="base")
        assert cfg.workers_per_process is None

    def test_workers_per_gpu_default_none(self):
        cfg = StageRunConfig(conda_env="base")
        assert cfg.workers_per_gpu is None


# ============================== AlertMailConfig ==============================


class TestAlertMailConfig:
    def test_defaults_all_disabled(self):
        cfg = AlertMailConfig()
        assert cfg.enabled is False
        assert cfg.smtp_host == ""
        assert cfg.smtp_port == 465
        assert cfg.use_ssl is True
        assert cfg.to_addrs == []
        assert cfg.subject_prefix == "[Pipeline告警]"

    def test_enabled_true_sets_from_addr(self):
        cfg = AlertMailConfig(
            enabled=True,
            smtp_host="smtp.x.com",
            smtp_user="user",
            smtp_password="pw",
            from_addr="a@b.com",
            to_addrs=["ops@x.com"],
        )
        assert cfg.enabled is True
        assert cfg.from_addr == "a@b.com"

    def test_smtp_port_default_465(self):
        cfg = AlertMailConfig()
        assert cfg.smtp_port == 465


# ============================== PretrainedModelsConfig ==============================


class TestPretrainedModelsConfig:
    def test_default_dir(self):
        cfg = PretrainedModelsConfig()
        assert cfg.dir == "./pretrained_models"


# ============================== RunConfig / DataDirsConfig ==============================


class TestRunAndDataDirsConfig:
    def test_run_asr_engines_default_empty_str(self):
        cfg = RunConfig()
        assert cfg.asr_engines == ""

    def test_data_dirs_defaults(self):
        from pipelines.core.config_schema import DataDirsConfig

        cfg = DataDirsConfig()
        assert cfg.raw_dir == ""
        assert cfg.output_base == ""


# ============================== RedisConnectConfConfig ==============================


class TestRedisConnectConfConfig:
    def test_all_fields_required(self):
        """六个字段全部必填，缺失任何一个应抛出 ValidationError。"""
        base = _minimal_redis_connect_conf()
        for key in base:
            partial = {k: v for k, v in base.items() if k != key}
            with pytest.raises(ValidationError):
                RedisConnectConfConfig(**partial)

    def test_correct_minimal_dict_constructs(self):
        cfg = RedisConnectConfConfig(**_minimal_redis_connect_conf())
        assert cfg.host == "127.0.0.1"
        assert cfg.port == 6379


# ============================== SourceSeparationConfig ==============================


class TestSourceSeparationConfig:
    def test_backend_default_demucs(self):
        cfg = SourceSeparationConfig()
        assert cfg.backend == "demucs"


# ============================== DemucsConfig ==============================


class TestDemucsConfig:
    def test_all_fields_required(self):
        required = ["model_path", "batch_size", "output_sr", "save_16k", "save_vad"]
        for field in required:
            partial = {
                f: v
                for f, v in zip(required, ["/m/model", 8, 24000, True, True], strict=False)
                if f != field
            }
            with pytest.raises(ValidationError):
                DemucsConfig(**partial)


# ============================== BytesepConfig ==============================


class TestBytesepConfig:
    def test_model_type_default(self):
        cfg = BytesepConfig(model_path="/m/model.pth")
        assert cfg.model_type == "ResUNet143_Subbandtime"

    def test_save_16k_default_true(self):
        cfg = BytesepConfig(model_path="/m/model.pth")
        assert cfg.save_16k is True

    def test_save_vad_default_true(self):
        cfg = BytesepConfig(model_path="/m/model.pth")
        assert cfg.save_vad is True


# ============================== Vllm 配置 ==============================
# 注：VllmCommonConfig 等需 host 等必填字段；单独测试


class TestVllmCommonConfig:
    def test_host_required(self):
        from pipelines.core.config_schema import VllmCommonConfig

        with pytest.raises(ValidationError):
            VllmCommonConfig()  # type: ignore[misc]


# ============================== SquimConfig / DnsmosConfig / FullbandEnergyConfig ==============================


class TestQualityAssessmentConfigs:
    def test_squim_min_seg_duration_default(self):
        cfg = SquimConfig(sample_rate=16000, model_dir="/m")
        assert cfg.min_seg_duration == 0.5

    def test_dnsmos_sample_rate_default(self):
        cfg = DnsmosConfig()
        assert cfg.sample_rate == 16000

    def test_dnsmos_model_path_default_empty(self):
        cfg = DnsmosConfig()
        assert cfg.model_path == ""

    def test_fullband_energy_sample_rate_default(self):
        cfg = FullbandEnergyConfig()
        assert cfg.sample_rate == 24000


# ============================== FireRedLIDConfig ==============================


class TestFireRedLIDConfig:
    def test_model_path_default(self):
        cfg = FireRedLIDConfig()
        assert cfg.model_path == "FireRedLID"

    def test_use_half_default_false(self):
        cfg = FireRedLIDConfig()
        assert cfg.use_half is False

    def test_batch_size_default_32(self):
        cfg = FireRedLIDConfig()
        assert cfg.batch_size == 32

    def test_min_seg_duration_default(self):
        cfg = FireRedLIDConfig()
        assert cfg.min_seg_duration == 0.49

    def test_max_seg_duration_default(self):
        cfg = FireRedLIDConfig()
        assert cfg.max_seg_duration == 60.0

    def test_single_speaker_only_default(self):
        cfg = FireRedLIDConfig()
        assert cfg.single_speaker_only is True


# ============================== ASR 引擎 Config 默认值 ==============================


class TestCanaryConfigDefaults:
    def test_defaults(self):
        cfg = CanaryConfig()
        assert cfg.model_name == "nvidia/canary-qwen-2.5b"
        assert cfg.sample_rate == 16000
        assert cfg.max_workers == 8
        assert cfg.min_seg_duration == 0.49
        assert cfg.single_speaker_only is True


class TestQwen3ASRConfigDefaults:
    def test_defaults(self):
        cfg = Qwen3ASRConfig()
        assert cfg.model_name == "Qwen/Qwen3-ASR-1.7B"
        assert cfg.temperature == 0.0
        assert cfg.pool_maxsize == 16
        assert cfg.max_retries == 3


class TestNvvasrConfigDefaults:
    def test_defaults(self):
        cfg = NvvasrConfig()
        assert cfg.model_name == "nvvasr"
        assert cfg.temperature == 0.0
        assert cfg.max_retries == 3


class TestWhisperConfigDefaults:
    def test_defaults(self):
        cfg = WhisperConfig()
        assert cfg.model_name == "openai/whisper-large-v3"
        assert cfg.api_key == "EMPTY"
        assert cfg.max_workers == 16


class TestDialectASRConfigDefaults:
    def test_defaults(self):
        cfg = DialectASRConfig()
        assert cfg.model_code_dir == "Xing-Audio-DialectASR"
        assert cfg.batch_size == 16
        assert cfg.sample_rate == 16000
        assert cfg.allow_tf32 is True
        assert cfg.cudnn_benchmark is True


# ============================== VadConfig ==============================


class TestVadConfig:
    def test_model_path_required(self):
        with pytest.raises(ValidationError):
            VadConfig()  # type: ignore[misc]

    def test_hop_size_default(self):
        cfg = VadConfig(model_path="/m/onnx")
        assert cfg.hop_size == 0.032


# ============================== DeepFilternetConfig ==============================


class TestDeepFilternetConfig:
    def test_df_init_dir_required(self):
        partial: dict[str, object] = {
            "model_path": "/m/model.pth",
            "inter_op_threads": 1,
            "intra_op_threads": 1,
            "min_seg_duration": 0.49,
        }
        with pytest.raises(ValidationError):
            DeepFilternetConfig(**partial)  # type: ignore[misc]

    def test_min_seg_duration_default(self):
        cfg = DeepFilternetConfig(df_init_dir="/init", model_path="/m/model.pth")
        assert cfg.min_seg_duration == 0.49


# ============================== ForcedAlignment / MmsFa / Bfa ==============================


class TestForcedAlignConfigs:
    def test_mms_fa_backend_default(self):
        from pipelines.core.config_schema import ForcedAlignmentConfig

        cfg = ForcedAlignmentConfig()
        assert cfg.backend == "mms_fa"

    def test_mms_fa_defaults(self):
        cfg = MmsFaConfig(model_dir="/m/mms-fa")
        assert cfg.use_g2pw is False
        assert cfg.batch_size == 8

    def test_bfa_defaults(self):
        cfg = BfaConfig()
        assert cfg.preset == "en-us"
        assert cfg.duration_max == 30.0
        assert cfg.batch_size == 8
        assert cfg.model_dir == ""
        assert cfg.g2p_model_dir == ""


# ============================== DorisConfig ==============================


class TestDorisConfigDefaults:
    def test_defaults(self):
        cfg = DorisConfig()
        assert cfg.fe_host == "127.0.0.1"
        assert cfg.fe_http_port == 8030
        assert cfg.user == "root"
        assert cfg.database == "speech_data"
        assert cfg.table == "audio_segments"
        assert cfg.batch_size == 5000


# ============================== SilenceDetectionConfig ==============================


class TestSilenceDetectionConfig:
    def test_defaults(self):
        cfg = SilenceDetectionConfig()
        assert cfg.speech_threshold == 0.5
        assert cfg.min_silence_frames == 3


# ============================== SpeakerEmbeddingConfig ==============================


class TestSpeakerEmbeddingConfig:
    def test_backend_default(self):
        cfg = SpeakerEmbeddingConfig()
        assert cfg.backend == "voxblink2"


# ============================== AppConfig 顶层聚合 ==============================


class TestAppConfigTopLevel:
    """验证 AppConfig 必填子树完整后能通过构造，缺失时抛错。"""

    @staticmethod
    def _full_minimal() -> dict[str, object]:
        """返回仅含必填字段的最小 AppConfig dict。

        FireRedASRAEDConfig 与 VllmServersConfig 有较多必填字段，
        此处全部填充以通过顶层校验。
        """
        return {
            "pretrained_models": {"dir": "./models"},
            "run": {},
            "lang_model": {
                "mandarin_aliases": ["zh", "mandarin"],
                "dialects": ["yue"],
                "models": {
                    "mandarin": ["fireredasr2aed"],
                    "dialect": ["dialectasr"],
                    "en": ["canary_qwen2.5b"],
                    "fallback": ["whisper_large_v3"],
                },
            },
            "env": {},
            "data_dirs": {},
            "redis": {
                "connect_conf": _minimal_redis_connect_conf(),
                "batch_pipe": 10,
                "block_timeout": 60,
            },
            "task": {"max_run_sec": 86400, "max_thread": 8},
            "alert_mail": {},  # AlertMailConfig all fields have defaults
            "stages": {"stage10_demucs": _minimal_stage_run()},
            "source_separation": {},
            "demucs": {
                "model_path": "/m/demucs",
                "batch_size": 8,
                "output_sr": 24000,
                "save_16k": True,
                "save_vad": True,
            },
            "bytesep": {"model_path": "/m/bytesep"},
            "moss_transcribe_diarize": {
                "max_segment_sec": 30.0,
                "min_segment_sec": 5.0,
                "interval_refresh_sec": 60,
                "model_name": "MOSS",
                "temperature": 0.0,
                "max_new_tokens": 32768,
                "prompt": "",
                "vad_sample_rate": 16000,
                "silence_gap_sec_list": [5.0],
                "silence_threshold": 0.5,
            },
            "speaker_embedding": {},
            "speaker_map": {
                "sample_rate": 16000,
                "max_embed_duration_sec": 300.025,
                "min_embed_duration_sec": 15,
                "inter_op_threads": 2,
                "intra_op_threads": 1,
                "embed_batch_size": 1,
                "min_speaker_duration_sec": 0.5,
                "voxblink2": {"model_path": "/m/vox", "thresh_inner": 0.95, "thresh_inter": 0.6},
                "campplus": {"model_path": "/m/camp", "thresh_inner": 0.95, "thresh_inter": 0.6},
            },
            "segment_concat": {
                "vad_sample_rate": 16000,
                "device": "cpu",
                "min_silence_sec": 0.1,
                "silence_threshold": 0.5,
                "merge_p_threshold": 0.30,
                "merge_hard_high_sec": 0.6,
                "merge_hard_low_sec": 0.1,
                "gap_threshold": 2,
                "sample_min_sec": 1.0,
                "sample_max_sec": 28.0,
                "dc_offset_threshold": 0.01,
                "adj_frame_ms": 10.0,
                "adj_threshold_min_dbfs": -60.0,
                "adj_threshold_max_dbfs": -40.0,
                "adj_rms_percentile_min": 50.0,
                "adj_rms_percentile_max": 95.0,
                "adj_min_silence_ms": 50.0,
                "adj_max_silence_ms": 150.0,
                "adj_search_range_ms": 1000.0,
                "adj_threshold_ratio": 0.10,
            },
            "fireredasraed": {
                "model_path": "/m/aed",
                "batch_size": 16,
                "use_half": True,
                "beam_size": 5,
                "nbest": 1,
                "decode_max_len": 200,
                "softmax_smoothing": 0.8,
                "aed_length_penalty": 0.7,
                "eos_penalty": 1.0,
                "return_timestamp": 1,
                "sample_rate": 16000,
            },
            "fireredlid": {},
            "dialectasr": {},
            "vad": {"model_path": "/m/vad.onnx"},
            "squim": {"sample_rate": 16000, "model_dir": "/m/squim"},
            "dnsmos": {},
            "fullband_energy": {},
            "deepfilternet": {"df_init_dir": "/init", "model_path": "/m/dfn"},
            "silence_detection": {},
            "canary": {},
            "qwen3asr": {},
            "nvvasr": {},
            "whisper": {},
            "vllm_servers": {
                "common": {"host": "0.0.0.0", "health_timeout": 30, "health_interval": 10},
                "moss": {
                    "model_subdir": "",
                    "served_model_name": "x",
                    "port": 8000,
                    "max_model_len": 4096,
                    "max_num_seqs": 256,
                    "gpu_memory_utilization": 0.9,
                },
                "qwen3asr": {
                    "model_subdir": "",
                    "served_model_name": "x",
                    "port": 8001,
                    "max_model_len": 4096,
                    "max_num_seqs": 256,
                    "gpu_memory_utilization": 0.9,
                },
                "nvvasr": {
                    "model_path": "/m/nvv",
                    "served_model_name": "x",
                    "port": 8002,
                    "max_model_len": 4096,
                    "max_num_seqs": 256,
                    "gpu_memory_utilization": 0.9,
                },
                "whisper": {
                    "model_subdir": "",
                    "served_model_name": "x",
                    "port": 8003,
                    "max_model_len": 4096,
                    "max_num_seqs": 256,
                    "gpu_memory_utilization": 0.9,
                },
                "canary": {
                    "model_subdir": "",
                    "served_model_name": "x",
                    "port": 8004,
                    "max_model_len": 4096,
                    "max_num_seqs": 256,
                    "gpu_memory_utilization": 0.9,
                },
            },
            "forced_alignment": {},
            "mms_fa": {"model_dir": "/m/mms-fa"},
            "bfa": {},
            "doris": {},
        }

    def test_full_minimal_config_constructs(self):
        cfg = AppConfig(**self._full_minimal())
        assert isinstance(cfg, BaseModel)

    def test_missing_task_raises(self):
        data = self._full_minimal()
        del data["task"]
        with pytest.raises(ValidationError):
            AppConfig(**data)

    def test_missing_lang_model_raises(self):
        data = self._full_minimal()
        del data["lang_model"]
        with pytest.raises(ValidationError):
            AppConfig(**data)

    def test_lang_model_missing_category_raises(self):
        data = self._full_minimal()
        del data["lang_model"]["models"]["fallback"]
        with pytest.raises(ValidationError):
            AppConfig(**data)

    def test_missing_stages_raises(self):
        data = self._full_minimal()
        del data["stages"]
        with pytest.raises(ValidationError):
            AppConfig(**data)

    def test_missing_source_separation_raises(self):
        data = self._full_minimal()
        del data["source_separation"]
        with pytest.raises(ValidationError):
            AppConfig(**data)
