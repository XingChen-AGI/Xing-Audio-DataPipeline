"""stage 元数据注册表 -- 替代 common.sh 的 STAGExx_NAME_{KEY} 变量约定。

每个 StageSpec 描述一个 stage 的:
- Python 入口模块路径
- Redis task_name 后缀
- GPU/CPU 模式
- pipeline.yaml 中对应的 stages key
- 额外命令行参数（模板化路径）
- --field 多值参数
- vLLM 服务配置键（用于从 pipeline.yaml 读取端口和构造 URL）

所有路径模板支持占位符: {raw_dir} {output_base} {node_ip} {port} {proc_id}
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class StageSpec:
    name: str  # "stage10_demucs" 或 "stage31_asr/canary"
    entry_module: str  # "pipelines.stage10_demucs.run_demucs"
    redis_suffix: str  # "demucs" -> task_name = {dataset}_{suffix}
    use_gpu: bool = False
    yaml_key: str = ""  # pipeline.yaml stages 中的 key
    extra_args: dict = field(
        default_factory=dict
    )  # 模板变量 {raw_dir} {output_base} {node_ip} {port}
    fields: list = field(default_factory=list)  # --field 多值参数
    # vLLM 服务配置（空串=不使用 vLLM）
    # 指定 pipeline.yaml 中 vllm_servers 下的 key，launcher 会自动读取端口和构造 URL
    vllm_config_key: str = ""  # 如 "canary", "whisper", "qwen3asr" 等
    # URL 路径后缀（拼接到 http://{node_ip}:{port} 后面）
    # canary 用 /v1/chat/completions，其他 ASR 引擎用 /v1/audio/transcriptions
    vllm_url_path: str = ""
    # 是否按 proc_id 递增端口（单卡多实例模式，如 canary）
    port_increment: bool = False  # True=按 proc_id 递增端口


STAGES: dict[str, StageSpec] = {
    "stage10_demucs": StageSpec(
        name="stage10_demucs",
        entry_module="pipelines.stage10_demucs.run_demucs",
        redis_suffix="demucs",
        use_gpu=True,
        yaml_key="stage10_demucs",
    ),
    "stage10_bytesep": StageSpec(
        name="stage10_bytesep",
        entry_module="pipelines.stage10_bytesep.run_bytesep",
        redis_suffix="demucs",
        use_gpu=True,
        yaml_key="stage10_bytesep",
    ),
    "stage11_resample_vad": StageSpec(
        name="stage11_resample_vad",
        entry_module="pipelines.stage11_resample_vad.run_resample_vad",
        redis_suffix="resample_vad",
        use_gpu=False,
        yaml_key="stage11_resample_vad",
    ),
    "stage20_spkdiar": StageSpec(
        name="stage20_spkdiar",
        entry_module="pipelines.stage20_spkdiar.run_spk_diar",
        redis_suffix="spkdiar",
        use_gpu=False,
        yaml_key="stage20_spkdiar",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkdiar_dir": "{output_base}/stage20_spkdiar",
        },
        vllm_config_key="moss",
        vllm_url_path="/v1/audio/transcriptions",
    ),
    "stage21_spkmap": StageSpec(
        name="stage21_spkmap",
        entry_module="pipelines.stage21_spkmap.run_spkmap",
        redis_suffix="spkmap",
        use_gpu=True,
        yaml_key="stage21_spkmap",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkdiar_dir": "{output_base}/stage20_spkdiar",
            "spkmap_dir": "{output_base}/stage21_spkmap",
            "spkmap_tmp_dir": "{output_base}/stage21_spkmap_tmp",
        },
    ),
    "stage22_concat": StageSpec(
        name="stage22_concat",
        entry_module="pipelines.stage22_concat.run_concat",
        redis_suffix="concat",
        use_gpu=False,
        yaml_key="stage22_concat",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkdiar_dir": "{output_base}/stage20_spkdiar",
            "spkmap_dir": "{output_base}/stage21_spkmap",
            "spkmap_tmp_dir": "{output_base}/stage21_spkmap_tmp",
        },
    ),
    "stage30_lid": StageSpec(
        name="stage30_lid",
        entry_module="pipelines.stage30_lid.run_lid",
        redis_suffix="lid",
        use_gpu=True,
        yaml_key="stage30_lid",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkmap_dir": "{output_base}/stage21_spkmap",
            "save_dir": "{output_base}/stage30_lid",
        },
    ),
    "stage31_asr/canary": StageSpec(
        name="stage31_asr/canary",
        entry_module="pipelines.stage31_asr.canary.run_asr_canary",
        redis_suffix="canary",
        use_gpu=False,
        yaml_key="stage31_canary",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkmap_dir": "{output_base}/stage30_lid",
            "save_dir": "{output_base}/stage31_asr/canary",
        },
        vllm_config_key="canary",
        vllm_url_path="/v1/chat/completions",
        port_increment=True,
    ),
    "stage31_asr/whisper": StageSpec(
        name="stage31_asr/whisper",
        entry_module="pipelines.stage31_asr.whisper.run_asr_whisper",
        redis_suffix="whisper",
        use_gpu=False,
        yaml_key="stage31_whisper",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkmap_dir": "{output_base}/stage30_lid",
            "save_dir": "{output_base}/stage31_asr/whisper",
        },
        vllm_config_key="whisper",
        vllm_url_path="/v1",
    ),
    "stage31_asr/frdasr": StageSpec(
        name="stage31_asr/frdasr",
        entry_module="pipelines.stage31_asr.frdasr.run_asr_frdasr",
        redis_suffix="frdasr",
        use_gpu=True,
        yaml_key="stage31_frdasr",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkmap_dir": "{output_base}/stage30_lid",
            "save_dir": "{output_base}/stage31_asr/frdasr",
        },
    ),
    "stage31_asr/dialectasr": StageSpec(
        name="stage31_asr/dialectasr",
        entry_module="pipelines.stage31_asr.dialectasr.run_asr_dialectasr",
        redis_suffix="dialectasr",
        use_gpu=True,
        yaml_key="stage31_dialectasr",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkmap_dir": "{output_base}/stage30_lid",
            "save_dir": "{output_base}/stage31_asr/dialectasr",
        },
    ),
    "stage31_asr/qwen3asr": StageSpec(
        name="stage31_asr/qwen3asr",
        entry_module="pipelines.stage31_asr.qwen3asr.run_asr_qwen3asr",
        redis_suffix="qwen3asr",
        use_gpu=False,
        yaml_key="stage31_qwen3asr",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkmap_dir": "{output_base}/stage30_lid",
            "save_dir": "{output_base}/stage31_asr/qwen3asr",
        },
        vllm_config_key="qwen3asr",
        vllm_url_path="/v1/audio/transcriptions",
    ),
    "stage31_asr/nvvasr": StageSpec(
        name="stage31_asr/nvvasr",
        entry_module="pipelines.stage31_asr.nvvasr.run_asr_nvvasr",
        redis_suffix="nvvasr",
        use_gpu=False,
        yaml_key="stage31_nvvasr",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkmap_dir": "{output_base}/stage30_lid",
            "save_dir": "{output_base}/stage31_asr/nvvasr",
        },
        vllm_config_key="nvvasr",
        vllm_url_path="/v1/audio/transcriptions",
    ),
    "stage40_squim": StageSpec(
        name="stage40_squim",
        entry_module="pipelines.stage40_squim.run_squim",
        redis_suffix="squim",
        use_gpu=True,
        yaml_key="stage40_squim",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkmap_dir": "{output_base}/stage21_spkmap",
            "save_dir": "{output_base}/stage40_squim",
        },
    ),
    "stage41_dnsmos": StageSpec(
        name="stage41_dnsmos",
        entry_module="pipelines.stage41_dnsmos.run_dnsmos",
        redis_suffix="dnsmos",
        use_gpu=True,
        yaml_key="stage41_dnsmos",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkmap_dir": "{output_base}/stage21_spkmap",
            "save_dir": "{output_base}/stage41_dnsmos",
        },
    ),
    "stage42_desnr": StageSpec(
        name="stage42_desnr",
        entry_module="pipelines.stage42_desnr.run_desnr",
        redis_suffix="desnr",
        use_gpu=False,
        yaml_key="stage42_desnr",
        extra_args={
            "raw_dir": "{raw_dir}",
            "seg_dir": "{output_base}/stage21_spkmap",
            "save_dir": "{output_base}/stage42_desnr",
        },
    ),
    "stage43_energy": StageSpec(
        name="stage43_energy",
        entry_module="pipelines.stage43_energy.run_energy",
        redis_suffix="energy",
        use_gpu=False,
        yaml_key="stage43_energy",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkmap_dir": "{output_base}/stage21_spkmap",
            "save_dir": "{output_base}/stage43_energy",
        },
    ),
    "stage44_dfnsnr": StageSpec(
        name="stage44_dfnsnr",
        entry_module="pipelines.stage44_dfnsnr.run_dfnsnr",
        redis_suffix="dfnsnr",
        use_gpu=False,
        yaml_key="stage44_dfnsnr",
        extra_args={
            "raw_dir": "{raw_dir}",
            "spkmap_dir": "{output_base}/stage21_spkmap",
            "save_dir": "{output_base}/stage44_dfnsnr",
        },
    ),
    "stage50_textsim": StageSpec(
        name="stage50_textsim",
        entry_module="pipelines.stage50_textsim.run_textsim",
        redis_suffix="textsim",
        use_gpu=False,
        yaml_key="stage50_textsim",
        extra_args={
            "raw_dir": "{raw_dir}",
            "lid_dir": "{output_base}/stage30_lid",
            "asr_dir": "{output_base}/stage31_asr",
            "save_dir": "{output_base}/stage50_textsim",
        },
    ),
    "stage51_ctc": StageSpec(
        name="stage51_ctc",
        entry_module="pipelines.stage51_ctc.run_ctc",
        redis_suffix="ctc",
        use_gpu=True,
        yaml_key="stage51_ctc",
        extra_args={
            "raw_dir": "{raw_dir}",
            "seg_dir": "{output_base}/stage50_textsim",
            "save_dir": "{output_base}/stage51_ctc",
        },
        fields=[
            "qwen3asr_res",
            "whisper_large_v3_res",
            "fireredasr2aed_res",
            "canary_qwen2.5b_res",
            "dialectasr_res",
        ],
    ),
    "stage51_ctc_bfa": StageSpec(
        name="stage51_ctc_bfa",
        entry_module="pipelines.stage51_ctc_bfa.run_ctc_bfa",
        redis_suffix="ctc",
        use_gpu=True,
        yaml_key="stage51_ctc_bfa",
        extra_args={
            "raw_dir": "{raw_dir}",
            "seg_dir": "{output_base}/stage50_textsim",
            "save_dir": "{output_base}/stage51_ctc",  # 注意: 复用 stage51_ctc 目录
        },
        fields=[
            "qwen3asr_res",
            "whisper_large_v3_res",
            "fireredasr2aed_res",
            "canary_qwen2.5b_res",
            "dialectasr_res",
        ],
    ),
    "stage52_punc": StageSpec(
        name="stage52_punc",
        entry_module="pipelines.stage52_punc.run_punc",
        redis_suffix="punc",
        use_gpu=False,
        yaml_key="stage52_punc",
        extra_args={
            "raw_dir": "{raw_dir}",
            "seg_dir": "{output_base}/stage51_ctc",
            "save_dir": "{output_base}/stage52_punc",
        },
        fields=[
            "qwen3asr_res",
            "whisper_large_v3_res",
            "fireredasr2aed_res",
            "canary_qwen2.5b_res",
            "dialectasr_res",
        ],
    ),
    "stage60_merge": StageSpec(
        name="stage60_merge",
        entry_module="pipelines.stage60_merge.run_merge",
        redis_suffix="merge",
        use_gpu=False,
        yaml_key="stage60_merge",
        extra_args={
            "raw_dir": "{raw_dir}",
            "output_base": "{output_base}",
            "save_dir": "{output_base}/stage60_merge",
        },
    ),
}


# -- stat 脚本注册表 --
@dataclass(frozen=True)
class StatSpec:
    """stat 脚本元数据。

    所有 stat 从 audio_list_path（任务列表 JSONL）逐行读取路径字段，
    按 ``jsonl_path_mode`` 推导每个任务对应的输出 ``.jsonl`` 路径，逐个读取统计。

    Attributes:
        name: stat 命令名。
        module: Python 模块路径。
        output_name: {output_base}/statis/ 下的输出文件名。
        yaml_key: 用于查找 conda_env 的 yaml stages key。
        jsonl_path_mode: 输出 .jsonl 路径推导模式。
            - "source_suffix": Path(source_audio_path).with_suffix(".jsonl")
            - "raw_replace": raw_audio_path.replace(raw_dir, output_base/jsonl_subdir) -> .jsonl
        jsonl_subdir: raw_replace 模式下 output_base 下的目标子目录；
            source_suffix 模式下未使用。
    """

    name: str
    module: str
    output_name: str
    yaml_key: str
    jsonl_path_mode: str = "raw_replace"
    jsonl_subdir: str = ""


STATS: dict[str, StatSpec] = {
    "demucs": StatSpec(
        name="demucs",
        module="pipelines.stage10_demucs.stat_demucs",
        output_name="demucs.jsonl",
        yaml_key="stage10_demucs",
        jsonl_path_mode="source_suffix",  # Path(source_audio_path).with_suffix(".jsonl")
    ),
    "concat": StatSpec(
        name="concat",
        module="pipelines.stage22_concat.stat_concat",
        output_name="concat.jsonl",
        yaml_key="stage22_concat",
        jsonl_path_mode="raw_replace",
        jsonl_subdir="stage21_spkmap",  # concat 输出在 spkmap 目录
    ),
    "lid": StatSpec(
        name="lid",
        module="pipelines.stage30_lid.stat_lid",
        output_name="lid.jsonl",
        yaml_key="stage30_lid",
        jsonl_path_mode="raw_replace",
        jsonl_subdir="stage30_lid",
    ),
    "dnsmos": StatSpec(
        name="dnsmos",
        module="pipelines.stage41_dnsmos.stat_dnsmos",
        output_name="dnsmos.jsonl",
        yaml_key="stage41_dnsmos",
        jsonl_path_mode="raw_replace",
        jsonl_subdir="stage41_dnsmos",
    ),
    "textsim": StatSpec(
        name="textsim",
        module="pipelines.stage50_textsim.stat_textsim",
        output_name="textsim.jsonl",
        yaml_key="stage50_textsim",
        jsonl_path_mode="raw_replace",
        jsonl_subdir="stage50_textsim",
    ),
}


def get_stage(name: str) -> StageSpec:
    if name not in STAGES:
        raise ValueError(f"未知 stage: {name}，可用: {list(STAGES.keys())}")
    return STAGES[name]
