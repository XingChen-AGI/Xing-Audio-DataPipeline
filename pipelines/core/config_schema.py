"""Pydantic 配置模型，用于 pipeline.yaml 的结构化校验。

定义了与 ``pipeline.yaml`` 一一对应的 Pydantic 模型层级，
可在加载配置后调用 ``AppConfig(**config)`` 进行完整性校验。
"""

from __future__ import annotations

from pydantic import BaseModel

# ========== 顶层基础配置 ==========


class PretrainedModelsConfig(BaseModel):
    dir: str = "./pretrained_models"


class RunConfig(BaseModel):
    asr_engines: str = ""


class LangModelMappingConfig(BaseModel):
    """单个语种类别的模型列表（有序，首位为主选模型）。"""

    mandarin: list[str]
    dialect: list[str]
    en: list[str]
    fallback: list[str]


class LangModelConfig(BaseModel):
    """语种 → ASR 模型映射（lang_to_model 加载）。

    Attributes:
        mandarin_aliases: 视为普通话的语种标识列表。
        dialects: 支持的中文方言代码（前缀 "zh " 组合生效）。
        models: 各语种类别的 ASR 模型列表。
    """

    mandarin_aliases: list[str]
    dialects: list[str]
    models: LangModelMappingConfig


class DataDirsConfig(BaseModel):
    raw_dir: str = ""
    output_base: str = ""


class EnvConfig(BaseModel):
    conda_activate_script: str = ""


class RedisConnectConfConfig(BaseModel):
    host: str
    port: int
    decode_responses: bool
    socket_timeout: int
    socket_connect_timeout: int
    max_connections: int


class RedisConfig(BaseModel):
    connect_conf: RedisConnectConfConfig
    batch_pipe: int
    block_timeout: int


class TaskConfig(BaseModel):
    max_run_sec: int
    max_thread: int


class AlertMailConfig(BaseModel):
    enabled: bool = False
    smtp_host: str = ""
    smtp_port: int = 465
    smtp_user: str = ""
    smtp_password: str = ""
    use_ssl: bool = True
    from_addr: str = ""
    to_addrs: list[str] = []
    subject_prefix: str = "[Pipeline告警]"


class StageRunConfig(BaseModel):
    """单个 stage 的运行配置。"""

    conda_env: str
    use_gpu: bool = False
    num_processes: int | None = None
    workers_per_process: int | None = None
    workers_per_gpu: int | None = None


class DemucsConfig(BaseModel):
    model_path: str
    batch_size: int
    output_sr: int
    save_16k: bool
    save_vad: bool


class BytesepConfig(BaseModel):
    model_path: str
    model_type: str = "ResUNet143_Subbandtime"
    output_sr: int = 24000
    save_16k: bool = True
    save_vad: bool = True


class SourceSeparationConfig(BaseModel):
    backend: str = "demucs"  # "demucs" | "bytesep"


class MossTranscribeDiarizeConfig(BaseModel):
    max_segment_sec: float
    min_segment_sec: float
    interval_refresh_sec: int
    model_name: str
    temperature: float
    max_new_tokens: int
    prompt: str
    vad_sample_rate: int
    silence_gap_sec_list: list[float]
    silence_threshold: float


# ========== 说话人 embedding 模型 ==========
class SpeakerMapBackendConfig(BaseModel):
    model_path: str
    thresh_inner: float
    thresh_inter: float


class SpeakerMapConfig(BaseModel):
    sample_rate: int
    max_embed_duration_sec: float
    min_embed_duration_sec: int
    inter_op_threads: int
    intra_op_threads: int
    embed_batch_size: int
    min_speaker_duration_sec: float
    voxblink2: SpeakerMapBackendConfig
    campplus: SpeakerMapBackendConfig


class SpeakerEmbeddingConfig(BaseModel):
    backend: str = "voxblink2"  # "voxblink2" | "campplus"


class SegmentConcatConfig(BaseModel):
    vad_sample_rate: int
    device: str
    min_silence_sec: float
    silence_threshold: float
    merge_p_threshold: float
    merge_hard_high_sec: float
    merge_hard_low_sec: float
    gap_threshold: float
    sample_min_sec: float
    sample_max_sec: float
    dc_offset_threshold: float
    bins: list[list[list[float]]] | None = None
    adj_frame_ms: float
    adj_threshold_min_dbfs: float
    adj_threshold_max_dbfs: float
    adj_rms_percentile_min: float
    adj_rms_percentile_max: float
    adj_min_silence_ms: float
    adj_max_silence_ms: float
    adj_search_range_ms: float
    adj_threshold_ratio: float


class FireRedASRAEDConfig(BaseModel):
    model_path: str
    batch_size: int
    use_half: int
    beam_size: int
    nbest: int
    decode_max_len: int
    softmax_smoothing: float
    aed_length_penalty: float
    eos_penalty: float
    return_timestamp: int
    sample_rate: int
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True
    use_gpu: bool = True


class FireRedLIDConfig(BaseModel):
    model_path: str = "FireRedLID"
    use_gpu: bool = True
    use_half: bool = False
    batch_size: int = 32
    sample_rate: int = 16000
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True


class DialectASRConfig(BaseModel):
    # Xing-Audio-DialectASR 仓库根目录名（相对项目根），代码位于其中（第三方维护）；
    # 模型权重不随仓库分发，需自行获取后放入 model_code_dir 下
    model_code_dir: str = "Xing-Audio-DialectASR"
    model_path: str = ""  # 相对 model_code_dir 的权重路径
    config_path: str = ""  # 相对 model_code_dir 的 train.yaml 路径
    batch_size: int = 16
    sample_rate: int = 16000
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True
    allow_tf32: bool = True
    cudnn_allow_tf32: bool = True
    cudnn_benchmark: bool = True


class VadConfig(BaseModel):
    model_path: str
    hop_size: float = 0.032


class CanaryConfig(BaseModel):
    model_name: str = "nvidia/canary-qwen-2.5b"
    sample_rate: int = 16000
    max_workers: int = 8
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True


class Qwen3ASRConfig(BaseModel):
    model_name: str = "Qwen/Qwen3-ASR-1.7B"
    sample_rate: int = 16000
    max_workers: int = 16
    timeout: int = 600
    temperature: float = 0.0
    pool_connections: int = 16
    pool_maxsize: int = 16
    max_retries: int = 3
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True


class NvvasrConfig(BaseModel):
    model_name: str = "nvvasr"
    sample_rate: int = 16000
    max_workers: int = 16
    timeout: int = 600
    temperature: float = 0.0
    pool_connections: int = 16
    pool_maxsize: int = 16
    max_retries: int = 3
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True


class WhisperConfig(BaseModel):
    model_name: str = "openai/whisper-large-v3"
    sample_rate: int = 16000
    max_workers: int = 16
    timeout: int = 600
    api_key: str = "EMPTY"
    min_seg_duration: float = 0.49
    max_seg_duration: float = 60.0
    single_speaker_only: bool = True


class SquimConfig(BaseModel):
    sample_rate: int
    model_dir: str
    min_seg_duration: float = 0.5


class DnsmosConfig(BaseModel):
    sample_rate: int = 16000
    model_path: str = ""


class FullbandEnergyConfig(BaseModel):
    sample_rate: int = 24000


class DeepFilternetConfig(BaseModel):
    df_init_dir: str
    model_path: str
    inter_op_threads: int = 1
    intra_op_threads: int = 1
    min_seg_duration: float = 0.49


class SilenceDetectionConfig(BaseModel):
    speech_threshold: float = 0.5
    min_silence_frames: int = 3


# ========== vLLM 服务配置 ==========


class VllmCommonConfig(BaseModel):
    host: str
    health_timeout: int
    health_interval: int


class VllmMossConfig(BaseModel):
    conda_activate_script: str = ""
    conda_env: str = ""
    model_subdir: str
    served_model_name: str
    port: int
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float


class VllmQwen3ASRConfig(BaseModel):
    conda_activate_script: str = ""
    conda_env: str = ""
    model_subdir: str
    served_model_name: str
    port: int
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float


class VllmNvvasrConfig(BaseModel):
    conda_activate_script: str = ""
    conda_env: str = ""
    model_path: str
    served_model_name: str
    port: int
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float


class VllmWhisperConfig(BaseModel):
    conda_activate_script: str = ""
    conda_env: str = ""
    model_subdir: str
    served_model_name: str
    port: int
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float


class VllmCanaryConfig(BaseModel):
    conda_activate_script: str = ""
    conda_env: str = ""
    model_subdir: str
    served_model_name: str
    port: int
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float


class VllmServersConfig(BaseModel):
    common: VllmCommonConfig
    moss: VllmMossConfig
    qwen3asr: VllmQwen3ASRConfig
    nvvasr: VllmNvvasrConfig
    whisper: VllmWhisperConfig
    canary: VllmCanaryConfig


# ========== 强制对齐 ==========
class ForcedAlignmentConfig(BaseModel):
    backend: str = "mms_fa"  # "mms_fa" | "bfa"


class MmsFaConfig(BaseModel):
    model_dir: str
    use_g2pw: bool = False
    batch_size: int = 8


class BfaConfig(BaseModel):
    preset: str = "en-us"
    duration_max: float = 30.0
    batch_size: int = 8
    model_dir: str = ""       # BFA 对齐权重目录（相对 pretrained_models.dir）；空 = BFA 自行下载
    g2p_model_dir: str = ""   # G2P 模型目录（相对 model_dir）；空 = BFA 自行下载


# ========== Doris 配置 ==========
class DorisConfig(BaseModel):
    fe_host: str = "127.0.0.1"
    fe_http_port: int = 8030
    be_http_port: int = 8040
    user: str = "root"
    password: str = ""
    database: str = "speech_data"
    table: str = "audio_segments"
    batch_size: int = 5000
    max_filter_ratio: str = "0.01"


# 顶层总配置
class AppConfig(BaseModel):
    pretrained_models: PretrainedModelsConfig
    run: RunConfig
    lang_model: LangModelConfig
    env: EnvConfig
    data_dirs: DataDirsConfig
    redis: RedisConfig
    task: TaskConfig
    alert_mail: AlertMailConfig
    stages: dict[str, StageRunConfig]
    source_separation: SourceSeparationConfig
    demucs: DemucsConfig
    bytesep: BytesepConfig
    moss_transcribe_diarize: MossTranscribeDiarizeConfig
    speaker_embedding: SpeakerEmbeddingConfig
    speaker_map: SpeakerMapConfig
    segment_concat: SegmentConcatConfig
    fireredasraed: FireRedASRAEDConfig
    fireredlid: FireRedLIDConfig
    dialectasr: DialectASRConfig
    vad: VadConfig
    squim: SquimConfig
    dnsmos: DnsmosConfig
    fullband_energy: FullbandEnergyConfig
    deepfilternet: DeepFilternetConfig
    silence_detection: SilenceDetectionConfig
    canary: CanaryConfig
    qwen3asr: Qwen3ASRConfig
    nvvasr: NvvasrConfig
    whisper: WhisperConfig
    vllm_servers: VllmServersConfig
    forced_alignment: ForcedAlignmentConfig
    mms_fa: MmsFaConfig
    bfa: BfaConfig
    doris: DorisConfig
