# 安装与检查

## 已运行的环境

Python3.11、PyTorch2.8.0（CUDA12.8）、torchvision0.23.0、transformers4.57.1、diffusers0.37.0、accelerate1.14.0、xfuser0.7.0、yunchang0.6.4。其余版本见`requirements/tested-environment.json`，这是旧服务器的实测记录，不是跨硬件保证。

安装FFmpeg、curl和编译工具，例如Ubuntu下：

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg curl git python3.11-venv build-essential
```

创建环境与安装Python依赖的命令见README。GPU版本的torch要先装，避免被其他包隐式换成不同版本。序列并行使用FlashAttention3，导入名是`flash_attn_interface`。旧服务器的wheel版本是`3.0.0+20260302.cu128torch280cxx11abitrue.ceb109`，安装来源文件现已不在源码目录，故没有把一个未经验证的下载地址写成安装命令。请取得兼容本机的wheel，或依照[FlashAttention官方仓库](https://github.com/Dao-AILab/flash-attention)的Hopper说明编译；更换GPU架构后必须先验证attention，不能假定相同二进制可用。

```bash
python scripts/doctor.py --inference
```

此命令检查依赖导入、CUDA可见性和仓库内H3后端文件哈希，不加载权重。新服务器还应运行小型attention一致性检查，替换GPU索引为实际可用的两张卡：

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run \
  --standalone --nproc_per_node=2 scripts/run_h3_keyframe_sp.py \
  --ids attention_probe --ulysses-degree 2 --memory-gib 28 --test-attention-only
```

通过这项检查不等于生成视频已经合格。先准备一条真实请求，完整推理、解码和审核后，再扩大队列。

## 权重与存储

FL2VA权重位于`checkpoints/MiniMax-H3/FL2VA/`，包括transformer、text_encoder、video_vae、audio_vae等，共约134 GiB。`config/model_files.json`保留81个文件的长度和SHA256，`download_models.py`只下载这套文件。模型地址的master可能更新；如果字节与记录不符，脚本会报错，不会静默接受新权重。也可以从旧服务器复制同一套文件，再运行校验。

权重建议放在持久磁盘，再软链接到上述目录。不要默认放进`/dev/shm`：tmpfs会占主存，加剧CPU卸载的内存压力。下载使用`.partial`文件支持续传；下载与校验会消耗磁盘带宽。

H3后端的40个必要Python源文件已保存在`third_party/VideoX-Fun/`，不是另外下载一个最新版。此副本保留原许可证和本地FSDP、原精度、恢复采样等修改。原提取目录没有Git信息，因此只提供逐文件哈希，不编造上游commit。

## GPU与主存

当前推理使用2或4个GPU rank。每rank PyTorch显存上限28 GiB，启动时至少留5.5 GiB额外空间；实际需求还随共享进程变化。默认调度不检查GPU利用率，且不会终止其他进程。

CPU卸载显著占用主存。原服务器一次4卡任务实测约350–425 GiB进程内存；调度为新4卡任务预留至少384 GiB，为2卡预留512 GiB，另留128 GiB系统余量，并计入已运行任务的后续增长。因此只剩几十GiB主存的机器即使GPU有空闲也不能直接运行这套配置。

`freeze --gpus ... --ranks ...`写入本机GPU池，支持只有两张卡的服务器。不要复制旧服务器的GPU编号、PID或冻结文件。若新硬件需要另一套推理策略，应另建版本并验证，不能只删掉内存检查。

## 常见安装错误

- `No module named flash_attn_interface`：缺少FA3；`flash_attn`的FA2导入名不同。
- `undefined symbol`：wheel与PyTorch/CUDA/ABI不匹配；重装匹配的wheel。
- `Missing recorded capacity policy`：该批还没有运行`human_video freeze`。
- `Frozen batch code changed`：冻结之后改了代码或配置；不要覆盖旧批冻结记录，应另建批次或重试目录。
- `HOST_MEMORY_ADMISSION_WAIT`：主存不足，含已有任务的加载/增长预算；不是队列只允许两条。
- 下载404或权重哈希不符：上游地址或内容已变化，改用旧机已验证的文件，不要跳过校验。
