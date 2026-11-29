# RoboCasa → Human Video with MiniMax H3

将RoboCasa GR1机器人演示转换为对应的人类操作视频。仓库包含当前使用的提示模板、源片与条件图检查、MiniMax-H3 FL2VA推理、共享GPU队列、审核材料制作和配对导出代码。

**这是带人工检查步骤的生成流程。** H3接收人类首尾图和动作文字；机器人视频用于分析与审核，没有作为逐帧运动控制输入。条件图目前使用会话中的imagegen制作，Python队列不会自动生成条件图，也不会自动判断视频合格。

## 四个任务

| 名称 | 含义 | 必须保留的动作 |
|---|---|---|
| `bottle_cabinet` | 瓶子放入柜子并关门 | 左手放瓶，右手按源片的指背接触方式关门 |
| `cup_drawer` | 杯子放入抽屉并关抽屉 | 左手放杯，右手指背推，不能改成抓把手 |
| `plate_bowl` | 物体从盘子移到碗 | 根据每条源片确定搬运手 |
| `tray_plate` | 物体从托盘移到盘子 | 根据每条源片确定搬运手 |

保留源视角、家具几何、物体身份和材质、左右手职责、接触及松手顺序。允许人更快、自然放稳杯子、省略空抓和无效等待。不得用换视角、换手或放宽审核来提高通过率。

## 已有结果与限制

源码整理时，严格审核通过的不同episode为：瓶柜3、抽屉19、盘到碗86、托盘到盘77，共185条。最近完成的50–59号批次分别为 **2/10、9/10、9/10、9/10**，其中后三项合计包含3条历史合格片复用。扣除复用后，37个新episode通过26个；35条实际成片通过26条。

瓶柜仍然不稳定，主要问题是H3在中途改成抓把手。首尾手势正确不保证中间接触正确。因此不能将当前流程称为四任务都达到高成功率，也没有“与Zero-WAM质量定量相同”的结论。方法和修复依据见[方法说明](docs/method.md)。

仓库只保存源码和少量JSON/TXT示例。**不含视频、图片、日志、数据集、checkpoint、虚拟环境或推理中间文件。** 已合格episode的编号登记在`config/accepted_episode_ids.json`，用于换服务器后避免重复生成；它不是可导出的视频库存。

## 新服务器开始运行

需要Linux、Python3.11、FFmpeg、curl、NVIDIA驱动和至少两张可用于序列并行的GPU。当前配置每卡需要约33.5 GiB剩余显存；CPU卸载还需要大量主存，详见[安装说明](docs/setup.md)。

```bash
git clone https://github.com/jason-xzs/robocasa-human-h3.git
cd robocasa-human-h3
python3.11 -m venv .venv-h3
source .venv-h3/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/h3.txt
python -m pip install -e '.[export]'
# 安装与本机GPU、CUDA12.8、PyTorch2.8匹配的FlashAttention3 wheel：
python -m pip install /path/to/compatible_flash_attn_3.whl
python scripts/doctor.py --inference
python -m unittest discover -s tests
python -m human_video init
```

FlashAttention3不能用任意`flash-attn`包替代；当前导入名为`flash_attn_interface`。准确环境版本、源代码快照和安装问题见[安装说明](docs/setup.md)。

下载约134 GiB的FL2VA权重，或者将另一台服务器的同一套权重复制/软链接到`checkpoints/MiniMax-H3/FL2VA/`。默认校验模式不会下载：

```bash
python scripts/download_models.py --download
# 已经有权重时只校验，不加 --download：
python scripts/download_models.py
python scripts/download_gr1.py
```

GR1下载脚本先取四个任务的元数据；`batch-prepare`只下载本批需要的MP4和Parquet，不会下载4000条视频。

## 一轮生成

每任务连续10个官方episode，整批结算后再改公共方案。继续当前工作从60–69号开始；从头使用可改为`--start 0`。编号登记中的已合格episode会跳过，不重新推理。

```bash
python -m human_video batch-plan --start 60
python -m human_video batch-prepare --batch runs/batch_000060/batch.json
python -m human_video batch-status --batch runs/batch_000060/batch.json
```

接下来逐条完成以下准备，字段和实际示例见[操作说明](docs/workflow.md)与[examples](examples)：

1. 查看`robot.mp4`、概览和接触帧，填写`source_review.json`。
2. 根据源帧制作人类首尾图，保存完整imagegen请求；检查视角、物体、双手和首尾一致性。
3. 制作源图/条件图比较图，填写`inputs.json`。示例中的`pending`不能机械替换成`pass`，必须查看实际图片。
4. 编译请求。编译只验证记录完整性及哈希，不代替视觉审核。

```bash
python -m human_video compile --batch runs/batch_000060/batch.json \
  --sample cup_drawer_ep000060
# GPU索引按本机修改；两张卡用 --gpus 0,1 --ranks 2。
python -m human_video freeze --batch runs/batch_000060/batch.json \
  --gpus 0,1,2,3,4,5,6,7 --ranks 4
nohup python -m human_video.resource_worker \
  --batch runs/batch_000060/batch.json \
  > runs/batch_000060/worker.log 2>&1 < /dev/null &
```

冻结后可继续准备同批其余episode，再编译入队，但不要改公共源码或配置。若worker已处理完所有就绪请求并退出，补充请求后再次运行同一启动命令；同批锁会阻止重复worker。

队列按剩余显存和主存分配资源，允许共享GPU、不看利用率、不杀其他进程。默认原精度、50步、1152×768、24fps；关门任务CFG1.5，搬运任务CFG1。后台不会发送自动对话。

## 审核与续跑

推理结束自动产生`human.mp4`、`comparison.mp4`以及全部帧的审核材料。拼接视频左robot、右human，各自按原速度播放，较短一侧保持末帧。

实际查看全片与原尺寸接触帧，按`config/acceptance_current.json`填写`review.json`，再记录结果：

```bash
python -m human_video record-review --batch runs/batch_000060/batch.json \
  --sample cup_drawer_ep000060 --review /absolute/path/review.json
python -m human_video batch-status --batch runs/batch_000060/batch.json
python scripts/export_paired_episodes.py --inventory runs/accepted.json \
  --output deliveries/accepted
```

导出会校验文件和配对，但不能替代质量审核。四任务整批结束后统一定位问题、修改流程，再选70–79号；新一批成功率提高后，使用`retry-plan`选择上一批失败项，保留原失败记录。

换机器后，Git克隆不会恢复旧机器的活动进程或中间latent。**推荐从下一批开始，旧队列留在旧机器完成。** 若要迁移已准备的批次、首尾图或旧视频，需要另行传输文件并处理绝对路径，见[迁移说明](docs/migration.md)。

## 文件位置

```text
human_video/       连续选源、提示模板、输入检查、编译和后台队列
scripts/           H3推理、下载、审核材料、导出与环境检查
config/            当前方法、审核要求、权重哈希、已合格episode编号
examples/          四任务实际使用过的文字提示与未批准的填写示例
third_party/       当前H3后端的必要源码与原许可证，无模型权重
requirements/      已用依赖版本
docs/              安装、操作、方法、数据、迁移说明
tests/             选源、重试、审核记录、共享资源与迁移测试
```

首尾图提示在`human_video/prompts.py`，左右手解剖描述在`hand_pose.py`，逐episode动作文字在`source_contract.py`，推理入口在`scripts/run_h3_keyframe_sp.py`。`segments.py`等少量兼容代码仅保留旧记录的验证能力，不是当前推荐生成路径。

项目自有代码采用MIT许可证；第三方源码与模型、数据分别遵循原许可，见[第三方说明](THIRD_PARTY_NOTICES.md)。
