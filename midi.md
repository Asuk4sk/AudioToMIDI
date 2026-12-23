# 多轨音频分轨与转 MIDI 流水线实施计划（全云端 Colab 版）

## 1. 项目目标与核心架构

构建一套面向 **Google Colab 单卡 GPU（L4 / T4）** 的模块化、按需并行「音频分轨 → 节拍基准 → 专模转 MIDI → 多轨合轨」全云端流水线。

* **代码真源（GitHub）**：GitHub 仓库仅托管轻量源码、配置与启动脚本，**严禁提交**模型权重、音频或输出产物。
* **存储与产出（Google Drive）**：预训练模型权重、待处理音频、5 轨分离缓存以及最终单轨/多轨 MIDI 全部直接读写 Google Drive，实现跨机器（开发机 ↔ 低显存 DAW 工作站）零配置复用。
* **算力执行（Google Colab）**：100% 运行在 Colab Linux CUDA 环境中，DAW 工作站无需安装 PyTorch 或重型深度学习依赖。

### 四阶段数据流

1. **阶段 1：两级级联音源分离（落盘缓存至 Google Drive）**
   * **一级分离**：使用 `audio-separator`（`BS-RoFormer`）将原曲拆分为高质量 `vocals.wav` 与 `instrumental.wav`；可选开启 `--karaoke` 模式（`mel_band_roformer_karaoke`）从人声中剥离和声，仅保留纯主唱。
   * **二级分离**：将 `instrumental.wav` 送入 `htdemucs_ft` 拆出 `drums.wav`、`bass.wav`、`other.wav`。
   * **缓存产物**：在 Google Drive 缓存目录统一落盘 5 个音频文件（`vocals`、`bass`、`drums`、`other`、`instrumental`），支持 `--skip-sep` 跳过分离、直接重跑下游转录与调参。

2. **阶段 2：全局节拍与小节线提取（公共基准分支）**
   * 对**原曲或 `instrumental.wav`**（严禁仅靠 `vocals`）运行 `CPJKU/beat_this`（`Beat This!`），输出 `TempoContext(bpm, beats, downbeats)`，统一作为下游所有音轨的时间与小节线基准。

3. **阶段 3：插件化按需并行路由（Fan-out）**
   * 通过 `StemTranscriber` 抽象基类与 `PipelineRouter` 注册表，根据 `--targets` 参数（例如 `vocals bass drums`）仅调度指定音轨的专用识别模型。

4. **阶段 4：MIDI 清洗、差异化量化与合轨输出（Fan-in 至 Google Drive）**
   * 写入阶段 2 的统一 Tempo Map。
   * 将单轨 MIDI（`vocals.mid`、`bass.mid`、`drums.mid`）与合并后的 **Type-1 多轨 MIDI**（`merged_all.mid`）直接写入 Google Drive 输出目录。

---

## 2. 资产托管与 Google Drive 目录规范

### 2.1 GitHub 仓库保管原则
* **只存代码与配置**：仅纳入 `.py`、`.sh`、`.ipynb`、`requirements.txt`、`config.yaml` 等文本文件。
* **严格配置 `.gitignore`**：必须忽略 `models/`、`checkpoints/`、`input/`、`output/`、`cache_stems/`、`*.wav`、`*.mp3`、`*.mid`、`*.ckpt`、`*.pth`、`*.safetensors`、`*.onnx`。
* **云端拉取机制**：Colab 启动时自动执行 `git clone` / `git pull` 获取最新代码，避免多台电脑手动拷贝。

### 2.2 Google Drive 统一目录结构
所有模型权重（约 2–3 GB）与输入输出统一挂载在 `/content/drive/MyDrive/AudioToMidi/` 下，首次下载后跨会话永久复用：

```text
/content/drive/MyDrive/AudioToMidi/
├── models/                  # 预训练模型权重缓存目录（严禁放临时盘 /content）
│   ├── huggingface/         # 绑定环境变量 HF_HOME
│   ├── torch/               # 绑定环境变量 TORCH_HOME
│   ├── audio_separator/     # 传给 Separator(model_file_dir=...)
│   └── game/                # 存放 openvpi/GAME 预训练权重
├── input/                   # 待处理的原曲（wav / mp3 / flac）
├── cache_stems/             # 按歌曲名子目录缓存分离好的 5 轨 WAV（支持 --skip-sep）
│   └── <song_name>/
│       ├── vocals.wav
│       ├── instrumental.wav
│       ├── bass.wav
│       ├── drums.wav
│       └── other.wav
└── output/                  # 最终转录产物（直接同步给 DAW 工作站）
    └── <song_name>/
        ├── vocals.mid
        ├── bass.mid
        ├── drums.mid
        └── merged_all.mid
```

---

## 3. 各模块算法选型表

| 模块 | 推荐开源方案 | 关键参数与处理策略 |
| :--- | :--- | :--- |
| **一级分离** | `audio-separator` (`BS-RoFormer`) | 保证人声与总伴奏分离上限；和声重时串联 Karaoke 模型 |
| **二级分离** | `audio-separator` (`htdemucs_ft`) | 仅处理剥离人声后的 `instrumental.wav`，减少人声串扰 |
| **节拍/BPM** | `CPJKU/beat_this` | 纯 PyTorch，直接输出 `beats` 与 `downbeats` 时间戳 |
| **Vocals 转录** | `openvpi/GAME` | 指定语种（`zh`/`ja`/`en`/`yue`）；后处理滤除短于 50ms 的碎音，**保留原始微节奏不强行量化** |
| **Bass 转录** | **首选**：纯 PyTorch `RMVPE`/`FCPE` + Onset 切片<br>**备选**：`basic-pitch`（ONNX 后端） | 锁死低频范围 `30–400 Hz`（E1–G4）防八度跳变；按单声部清理重叠音符；可选轻度 1/16 吸附 |
| **Drums 转录** | `xavriley/ADTOF-pytorch` | 纯 PyTorch；输出标准 **GM Channel 10**（`is_drum=True`，底鼓 36 / 军鼓 38 / 踩镲 42,46 等）；可选 1/16 网格吸附 |
| **Other 转录** | *(预留扩展插件)* `YourMT3+` 或 `basic-pitch` | 默认不启用，保留接口供后续按需接入 |

---

## 4. Colab 使用注意事项与工程约束（Agent 执行规范）

1. **防空烧算力与防丢文件双保险**
   * **严禁空闲挂机**：Colab GPU 分配后即使空闲也会持续消耗 Compute Units。
   * **先刷写云盘、再销毁实例**：
     * **Notebook 模式**：在最后一个 Cell 末尾必须先执行 `drive.flush_and_unmount()` 并等待 3 秒，再调用 `runtime.unassign()` 自动释放 GPU，防止 Google Drive FUSE 缓存未落盘导致文件截断。
     * **CLI 模式（`google-colab-cli`）**：在调度脚本顶部设置 `trap 'colab stop -s audio-midi' EXIT`，确保无论成功还是报错均自动停机；切勿在未写盘 Drive 或未加 `--keep` 的情况下直接用默认 `colab run` 导致产物随 VM 销毁。
2. **GPU 选型与单卡显存互斥**
   * 优先选择性价比最高的 **`L4`（24GB）** 或 **`T4`（16GB）**，无需高价 A100/H100。
   * 阶段 1 结束后必须显式销毁分离模型实例，并执行 `gc.collect()` 与 `torch.cuda.empty_cache()`，再进入阶段 3。
   * 阶段 3 使用 `ThreadPoolExecutor` 并发处理 CPU 预处理、磁盘 I/O 与 MIDI 后处理；所有 GPU 推理调用统一通过 `threading.Semaphore(1)` 排队执行，严防单卡 OOM（同时保留 `gpu_concurrency` 参数以便未来扩展）。
3. **保护 Colab 原生 CUDA PyTorch 与系统依赖**
   * `colab_setup.sh` 增量安装依赖时，**禁止覆盖 Colab 原生 GPU 版 `torch`**，并在安装结束后强制执行自检：`python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable!'"`。
   * 显式检查并确保系统已安装 `ffmpeg`（缺失时通过 `apt-get install -y ffmpeg` 补装）。
   * 全流程坚持纯 PyTorch / ONNX Runtime，避免引入完整 TensorFlow 引发 CUDA 冲突。
4. **模型权重路径强制重定向**
   * 启动脚本必须在导入模型前设置 `HF_HOME`、`TORCH_HOME` 等环境变量指向 `/content/drive/MyDrive/AudioToMidi/models/`，避免每次新开实例重复下载 2–3 GB 权重。
5. **断点续跑与幂等缓存**
   * 若 Google Drive 的 `cache_stems/<song_name>/` 已存在完整的 5 轨 WAV 文件且未显式强制重跑，默认复用缓存直接进入节拍与转录阶段。

---

## 5. 建议仓库目录结构

| 文件路径 | 职责说明 |
| :--- | :--- |
| `.gitignore` | 忽略模型权重、音频、MIDI 输出与本地临时文件，保持 GitHub 仓库轻量 |
| `main.py` | CLI 入口（支持 `--input`、`--output`、`--cache-dir`、`--model-dir`、`--targets`、`--lang`、`--karaoke`、`--skip-sep`、`--quantize`） |
| `core/types.py` | 数据结构定义：`TempoContext`、`PipelineConfig`、`StemPaths` |
| `core/router.py` | `StemTranscriber` 抽象基类、`PipelineRouter`（注册表 + 线程池 + GPU 信号量） |
| `stages/separator.py` | 阶段 1：两级级联分离（`BS-RoFormer` + 可选 Karaoke + `htdemucs_ft`）与显存回收 |
| `stages/tempo.py` | 阶段 2：`Beat This!` 推理与 BPM / Tempo Map 提取 |
| `transcribers/vocals_game.py` | `openvpi/GAME` 封装 + 小于 50ms 碎音过滤与单声部重叠裁剪 |
| `transcribers/bass.py` | Bass 转录插件（`30–400 Hz` 频段锁定与单声部后处理） |
| `transcribers/drums_adtof.py` | `ADTOF-pytorch` 封装与 GM Channel 10 映射 |
| `stages/assembler.py` | 阶段 4：写入 Tempo Map、按乐器差异化量化、导出单轨与 `merged_all.mid` 到 Google Drive |
| `scripts/colab_setup.sh` | Colab 环境增量安装、`ffmpeg` 与 CUDA 自检、模型缓存环境变量配置 |
| `notebooks/colab_runner.ipynb` | 面向 DAW 工作站的一键浏览器运行入口（挂载 Drive → 拉取 GitHub 最新代码 → 运行流水线 → `flush_and_unmount` → `runtime.unassign()`） |

---

## 6. 分阶段执行里程碑与验收标准

### Milestone 1：骨架、Git 规范与环境脚手架
* **任务**：创建目录结构、`.gitignore`、`core/types.py`、`core/router.py`、`scripts/colab_setup.sh` 与基础 CLI 参数解析。
* **验收标准**：本地跑通带 Mock 插件的单元测试，验证按 `--targets` 筛选路由、信号量并发调度与单轨/多轨 MIDI 导出逻辑无报错；确认 `.gitignore` 正确屏蔽权重与媒体文件。

### Milestone 2：Drive 挂载 + 分离与节拍基准闭环
* **任务**：实现 `stages/separator.py` 与 `stages/tempo.py`，打通 Google Drive 模型缓存与 5 轨 WAV 落盘。
* **验收标准**：在 Colab GPU（L4/T4）上输入一段 15–30 秒测试音频，确认模型权重正确下载至 `MyDrive/AudioToMidi/models/`、产出全部 5 个非空 WAV 至 `cache_stems/`、显存正常释放、输出合理 BPM 与 `downbeats` 数组，且 `--skip-sep` 可秒级复用缓存。

### Milestone 3：三大音轨转录插件逐一接入
* **任务**：依次实现并单独测试 `vocals_game.py` → `drums_adtof.py` → `bass.py`。
* **验收标准**：每个插件输出合法的 `pretty_midi.Instrument` 对象；人声无小于 50ms 残片，贝斯音符严格落在 `30–400 Hz` 对应 MIDI 音高范围，鼓轨标记 `is_drum=True` 且音符编号符合 GM 标准。

### Milestone 4：端到端云端合轨、自动停机与 DAW 对齐验收
* **任务**：接入 `stages/assembler.py` 与 `notebooks/colab_runner.ipynb` 完成全链路联调。
* **验收标准**：在 Colab 一键跑通完整歌曲，产物自动完整写入 `MyDrive/AudioToMidi/output/<song_name>/` 并自动执行 `flush_and_unmount()` 与 `runtime.unassign()` 释放 GPU；在 DAW 工作站导入 `merged_all.mid` 与分轨 WAV 后，音轨自动对齐工程速度与小节第一拍，各乐器无明显八度漂移或串轨错位。