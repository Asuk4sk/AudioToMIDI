# 项目级 Agent 规则：全云端音频转 MIDI 流水线（Colab 版）

本规则仅作用于当前音频转 MIDI 仓库，所有代码生成、依赖脚本编写与调试操作均须严格遵守以下红线。

---

## 1. 目标运行环境与依赖红线（保护 Colab 原生 CUDA PyTorch）

* **专攻 Colab Linux CUDA**：所有推理与安装脚本默认面向 Google Colab（L4 / T4 GPU）环境，无需引入 macOS MPS 或本地 Windows 跨平台兼容层。
* **严禁覆盖原生 PyTorch**：编写 `scripts/colab_setup.sh` 或 `requirements.txt` 时，**禁止**写入会降级、重装或覆盖 Colab 原生 GPU 版 `torch` / `torchaudio` 的依赖声明（必要时使用 `--no-deps` 或拆分核心依赖与业务包）。
* **强制环境自检**：安装脚本末尾必须包含以下两项硬性校验，任一失败则立即终止：
  1. `python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable!'"`
  2. 检查 `ffmpeg` 是否可用（缺失时通过 `apt-get update && apt-get install -y ffmpeg` 补装）。
* **拒绝重型 TensorFlow**：全栈优先使用纯 PyTorch（`audio-separator`、`Beat This!`、`openvpi/GAME`、`ADTOF-pytorch`、`RMVPE/FCPE`）或 `onnxruntime`，严禁引入完整版 `tensorflow` 以防与 Colab CUDA 驱动冲突。

---

## 2. 存储、权重缓存与 GitHub 隔离规范

* **GitHub 仅存轻量源码**：严禁将任何模型权重（`.ckpt`、`.pth`、`.safetensors`、`.onnx`）、音频文件（`.wav`、`.mp3`、`.flac`）或输出产物（`.mid`）提交至 Git 仓库。初始化项目时必须优先创建并维护严格的 `.gitignore`。
* **模型权重与产物强制落盘 Google Drive**：
  * 所有默认路径与环境变量必须指向 `/content/drive/MyDrive/AudioToMidi/`，**严禁**将模型权重或最终输出留在临时盘 `/content/` 中。
  * 代码启动前必须自动创建缺失目录（`Path(...).mkdir(parents=True, exist_ok=True)`），并设置如下标准目录映射：
    * `HF_HOME` → `/content/drive/MyDrive/AudioToMidi/models/huggingface`
    * `TORCH_HOME` → `/content/drive/MyDrive/AudioToMidi/models/torch`
    * `audio-separator` 权重目录 → `/content/drive/MyDrive/AudioToMidi/models/audio_separator`
    * `GAME` 权重目录 → `/content/drive/MyDrive/AudioToMidi/models/game`
    * 输入音频 → `/content/drive/MyDrive/AudioToMidi/input/`
    * 5 轨分离缓存 → `/content/drive/MyDrive/AudioToMidi/cache_stems/<song_name>/`
    * 最终 MIDI 输出 → `/content/drive/MyDrive/AudioToMidi/output/<song_name>/`
* **幂等缓存与断点续跑**：若 `cache_stems/<song_name>/` 下已存在完整的 5 个非空 WAV 文件，支持通过 `--skip-sep` 直接跳过分离阶段复用缓存。

---

## 3. 算力防空烧与自动释放 GPU 兜底逻辑

任何涉及 Colab 远程执行的入口脚本或 Notebook，**必须**内置自动落盘与停机兜底，禁止留置空闲 GPU 实例：

* **Notebook 入口（`notebooks/colab_runner.ipynb`）**：
  * 最后一个代码单元必须包裹在 `try ... finally` 块中，确保无论主流程成功还是抛出异常，最终都会按严格顺序执行：
    1. `from google.colab import drive, runtime`
    2. `drive.flush_and_unmount()`（确保 FUSE 缓存完整刷写进云盘，防止 `.mid` / `.wav` 截断）
    3. `time.sleep(3)`
    4. `runtime.unassign()`（立即销毁 GPU 实例停止计费）
* **CLI 调度脚本（如使用 `google-colab-cli`）**：
  * 必须在脚本顶部注册 `trap 'colab stop -s audio-midi' EXIT`，确保异常退出时自动停机。
  * 严禁在未将产物写入 Google Drive 或未显式 `colab download` 的情况下调用默认 `colab run`。

---

## 4. 架构与单卡显存管理规范

* **逻辑并行，GPU 互斥**：
  * 转录阶段采用 `StemTranscriber` 插件接口 + `PipelineRouter` 注册表，按 `--targets` 参数扇出调度。
  * 使用 `ThreadPoolExecutor` 并发执行 CPU 预处理与 I/O，但所有 GPU 推理调用必须统一经过 `threading.Semaphore(1)`（保留 `gpu_concurrency` 参数以便扩展），严防 T4/L4 单卡 OOM。
* **阶段间强制显存回收**：阶段 1（`BS-RoFormer` + `htdemucs_ft`）完成后，必须显式删除模型引用并执行 `gc.collect()` 与 `torch.cuda.empty_cache()`，再进入阶段 2/3。
* **公共节拍基准**：BPM 与 `downbeats` 必须从原曲或 `instrumental.wav` 提取，严禁仅从 `vocals.wav` 提取；同一份 `TempoContext` 必须统一写入所有单轨与合并多轨 MIDI（`merged_all.mid`）。

---

## 5. 开发与验证工作流

* **先本地 Mock，后云端 GPU**：涉及路由、CLI 参数解析、MIDI 后处理（如人声 50ms 碎音过滤、贝斯 `30–400 Hz` 频段裁剪、鼓轨 GM Channel 10 映射）的逻辑，须优先在本地用 Mock 数据跑通单元测试，再提交至 Colab 消耗 GPU 算力联调。
* **按 Milestone 推进**：严格对照根目录的 `audio_to_midi_pipeline_plan.md` 分阶段交付，每完成一个 Milestone 须先验证验收标准再进入下一阶段。