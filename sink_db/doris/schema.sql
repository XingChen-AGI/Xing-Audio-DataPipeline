-- ============================================================
-- Doris 建表脚本: speech_data.audio_segments
--
-- 用途: 存储 stage60_merge 输出的语音数据标注结果
-- 依赖: Doris 2.1+
-- 使用: mysql -h <fe_host> -P 9030 -u root < sink_db/doris/schema.sql
-- ============================================================

CREATE DATABASE IF NOT EXISTS speech_data;

USE speech_data;

CREATE TABLE IF NOT EXISTS audio_segments (
    -- Key 列
    source_wav VARCHAR(512) COMMENT '源音频标识',
    seg_index INT COMMENT 'segment 序号',

    -- 音频文件级别字段
    version VARCHAR(32) COMMENT 'pipeline 版本',
    source_wav_path VARCHAR(1024) COMMENT '源音频路径',
    raw_audio_path VARCHAR(1024) COMMENT '原始音频路径',
    raw_sample_rate INT COMMENT '原始采样率',
    audio_duration DOUBLE COMMENT '音频时长（秒）',
    domain VARCHAR(128) COMMENT '领域（英文）',
    domain_cn VARCHAR(128) COMMENT '领域（中文）',
    subtopics STRING COMMENT '子主题 JSON 数组',
    genre_ytb VARCHAR(128) COMMENT 'YouTube 分类',

    -- segment 级别字段
    speaker STRING COMMENT '说话人 JSON 数组',
    seg_start DOUBLE COMMENT 'segment 开始时间',
    seg_end DOUBLE COMMENT 'segment 结束时间',
    start_raw DOUBLE COMMENT '原始 segment 开始时间',
    end_raw DOUBLE COMMENT '原始 segment 结束时间',
    start_silence BOOLEAN COMMENT '开始静音',
    start_silence_sec DOUBLE COMMENT '开始静音时长',
    end_silence BOOLEAN COMMENT '结束静音',
    end_silence_sec DOUBLE COMMENT '结束静音时长',

    -- fireredlid 语种识别结果
    lid_lang VARCHAR(64) COMMENT '语种',
    lid_confidence DOUBLE COMMENT '语种置信度',
    lid_dur_s DOUBLE COMMENT '音频时长（秒）',
    lid_rtf VARCHAR(32) COMMENT 'RTF',

    silence_list STRING COMMENT '静音列表 JSON',

    -- qwen3asr 结果
    qwen3_text STRING COMMENT 'Qwen3 ASR 文本',
    qwen3_norm_text STRING COMMENT 'Qwen3 归一化文本',
    qwen3_punc_text STRING COMMENT 'Qwen3 标点纠正文本',
    qwen3_speed DOUBLE COMMENT 'Qwen3 语速',

    -- fireredasr2aed 结果
    fire2aed_text STRING COMMENT 'FireRedASR2 文本',
    fire2aed_norm_text STRING COMMENT 'FireRedASR2 归一化文本',
    fire2aed_punc_text STRING COMMENT 'FireRedASR2 标点纠正文本',
    fire2aed_speed DOUBLE COMMENT 'FireRedASR2 语速',

    -- 质量评分
    text_sim_score DOUBLE COMMENT '文本相似度',
    pesq_score DOUBLE COMMENT 'PESQ 评分',
    stoi_score DOUBLE COMMENT 'STOI 评分',
    si_sdr_score DOUBLE COMMENT 'SI-SDR 评分',
    dnsmos_score DOUBLE COMMENT 'DNSMOS 评分',
    is_fullband INT COMMENT '是否全频段',
    demucs_snr_score DOUBLE COMMENT 'Demucs SNR 评分',
    dfn_snr_score DOUBLE COMMENT 'DFN SNR 评分',
    cut_wav VARCHAR(512) COMMENT '切片音频标识'
)
DUPLICATE KEY(source_wav, seg_index)
DISTRIBUTED BY HASH(source_wav) BUCKETS 10
PROPERTIES (
    'replication_num' = '1'
);

-- ============================================================
-- 已有表的升级脚本: 在 seg_end 之后新增 start_raw / end_raw 列。
-- 新建表直接执行上方建表语句即可，无需运行本段。
--
-- ALTER TABLE 在 Doris 中为异步 schema change 操作，
-- 执行后可通过 SHOW ALTER TABLE COLUMN 查看进度。
-- ============================================================
-- USE speech_data;
-- ALTER TABLE audio_segments
--     ADD COLUMN start_raw DOUBLE COMMENT '原始 segment 开始时间' AFTER seg_end,
--     ADD COLUMN end_raw DOUBLE COMMENT '原始 segment 结束时间' AFTER start_raw;
