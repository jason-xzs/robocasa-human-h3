# 换服务器继续运行

## 只迁移代码，继续下一批

这是推荐方式：克隆仓库、按README安装依赖和权重、下载官方元数据、`human_video init`，再从`batch-plan --start 60`开始。旧服务器的40–49重试队列可以继续完成，不需要停止它。

`config/accepted_episode_ids.json`只记录迁移时已经通过的185个episode及视频/源片哈希，不包含视频、日志或审核路径。选源时会将这些标为复用，避免生成重复episode。`runs/accepted.json`则只保存当前服务器后来实际通过、拥有本地媒体的结果；导出不会把远端编号当成本地文件。

若旧服务器后来新增通过，在开始下一批之前更新编号登记；已冻结的批次不原地改选源记录。若要完全从头研究，可以在新批建立前从`config/pipeline.json`移除`known_accepted_inventory`设置，但这会允许重新生成旧episode。

## 单独迁移数据和媒体

以下内容不走GitHub：

- `checkpoints/MiniMax-H3/FL2VA/`：约134 GiB，可复制或在新机重新下载；复制时需要跟随旧机指向`/dev/shm`的链接。
- `datasets/gr1/`：官方MP4与Parquet，可以按批重新下载。
- 已准备的首尾图与源审核文件：需要另行传输，仓库只含文字示例。
- `deliveries/strict_accepted_20261117/`：原服务器的已审核human/robot配对包；包内文件及清单可以独立校验。

例如从旧机向新机传权重，替换SSH目标和路径：

```bash
rsync -aL --info=progress2 checkpoints/MiniMax-H3/FL2VA/ \
  USER@NEW_SERVER:/work/robocasa-human-h3/checkpoints/MiniMax-H3/FL2VA/
```

`-L`将模型软链接的实际内容复制过去，避免新机链接仍指向旧机的共享内存。先确认新机持久磁盘容量。

## 为什么不能直接复制worker.json继续

`worker.json`和`run.json`含旧机PID、GPU编号、队列状态；请求、审核、冻结记录还含绝对路径和文件哈希。复制它们不等于恢复进程。不要启动新worker去认领旧机PID，也不要把全部文件做字符串替换后称为同一个冻结尝试。

如果必须接续已准备的某些episode：保留旧记录只读，在新机建立独立批次/重试目录；复制对应robot和条件图；按新路径重建比较图与输入记录，保留旧审核来源，核实SHA256后重新编译、冻结。没有复查的条件图保持`pending`。不要覆盖原失败或通过记录。

采样中间latent没有随Git提交。跨机器恢复可能改变attention后端、rank数量或依赖，当前没有提供自动无损迁移工具；从完整请求重新推理更容易追溯。要继续使用旧的合格视频，优先迁移独立配对包，而不是将缺少媒体的历史库存直接导入新机。

## 发布目录与旧运行目录

发布源码整理在新目录，旧服务器正在推理的原目录没有被替换。发布版增加了初始化、GPU池配置、当前Python启动和迁移去重登记；质量提示与H3采样参数沿用当前v6。推送GitHub不会上传或中断旧队列。
