# 输入、推理与审核

## 1. 准备源片

先运行`init`、`download_gr1.py`、`batch-plan`和`batch-prepare`。每个episode目录中会有`robot.mp4`、`source.json`、12帧概览和源帧PNG。原始官方MP4与Parquet留在`datasets/gr1/`。

实际查看源视频及接触附近的密集帧。填写`source_review.json`，可参考`examples/*/source_review.json`，但不得直接沿用别的episode的描述或审批结果。

共同字段：`sample_id`、`task`、`decision`、`source_sha256`、`frames_reviewed`、`contact_observation`、`human_duration_seconds`、`prompt_format: h3_shot_v1`、`reference_mode: first_last_frame`、`preparation_revision: source_pose_contact_cfg_20261124`。

动作字段包括：

```json
{
  "hand_roles": {"transport": "LEFT", "close": "RIGHT"},
  "role_evidence": {
    "grasp": {"hand": "LEFT", "frame": 101, "observation": "填写实际抓取观察"},
    "place": {"hand": "LEFT", "frame": 172, "observation": "填写实际支撑和松手观察"},
    "close": {"hand": "RIGHT", "frame": 192, "observation": "填写实际指背接触观察"}
  },
  "target_description": "目标的颜色、材质、形状和身份特征",
  "origin_description": "原支撑位置",
  "destination_description": "目标支撑位置",
  "scene_description": "静态场景、家具和周边物体",
  "closing_mode": "dorsal_push",
  "closing_surface": "实际推动的原表面",
  "right_hand_visibility": "outside_source_crop"
}
```

上面的帧号只是格式示例。所有证据帧必须实际看过，并列入`frames_reviewed`。搬运任务只填写transport、grasp和place，不默认RIGHT。源片的碰撞、空抓等记录在单独观察字段，不塞进`scene_description`。源任务确实失败时使用`record-failure --stage source --reason '具体观察'`，不替换成另一条简单episode。

## 2. 制作首尾图

提示函数在`human_video/prompts.py`；解剖方向由`human_video/hand_pose.py`提供。四个已通过样例的完整视频提示与imagegen请求见`examples/`。这些例子展示如何把具体物体和接触写入提示，并不是通用固定场景。

- 首图使用真实源初态，只把可见机器人手和连着的前臂换成人类。杯抽屉可在原腕部位置形成空拳；源瓶柜右手在画外时不额外画进来。
- 搬运末图编辑已检查的人类首图，只移动同一个目标和搬运手；闲置手、容器及其他物体不动。`ending_prompt`必须传入实际`transport_hand`。
- 关门末图使用同一episode实际闭门源帧确定门板、把手和周边物体。只画源裁剪可见的手，不要求露出被家具遮住的瓶子或杯子。

会话imagegen不是这个仓库可调用的本地Python模型。可以用可用的图像生成工具制作图片，保存完整请求、参考图路径、输出和选择理由到`image_requests.json`。失败图另存，采用新文件名修复，避免覆盖审核证据。

制作并查看源图/条件图比较：

```bash
python -m human_video.conditions \
  --video runs/batch_000060/cup_drawer_ep000060/robot.mp4 \
  --frame 0 \
  --condition runs/batch_000060/cup_drawer_ep000060/first.png \
  --output runs/batch_000060/cup_drawer_ep000060/first_comparison.jpg
```

末图也做一次，使用实际闭门/放稳源帧号。比较工具只制作审核图，不修改推理图片。

## 3. 填写输入记录

`inputs.json`完整结构见`examples/*/inputs.json`。示例中的决策已改为`pending`，`${PROJECT_ROOT}`和`${IMAGEGEN_OUTPUT}`只是占位符，不会自动展开。

每张图的`first`/`last`记录真实path、SHA256、decision和具体observation。`geometry_review.first/last`记录源帧、对应图哈希、比较图元数据，以及相机/裁剪、家具/把手、目标大小材质、静态物体、双手职责的具体检查。

`pair_review`记录首尾作为一对的实际比较；`canvas_review`绑定首尾SHA256，分别描述camera、stationary_props、target_transition和hardware_transition。关门任务还填写`opening_contact_posture`，绑定首图哈希，visibility只能是`visible_curled`或`outside_source_crop`。

源片、首尾图、比较材料都通过实际检查后，编译该episode。源`motion_text`字段仍需存在以兼容请求结构；v6的实际视频提示会从结构化源职责重新生成，避免旧文字覆盖左右手。不能把占位文本作为真实证据。

## 4. 冻结并推理

使用README中的`compile`、`freeze`和`resource_worker`命令。单独`freeze`只记录代码与资源配置，不启动GPU任务；在新机填写实际GPU池。代码修改后必须新建批次/重试记录，不要覆盖旧冻结哈希。

冻结版本是v6首尾图单段；没有启用旧的分段、Ref2VA或控制网路线。队列可在资源不足时等待，推理中断只能恢复完全匹配的请求签名。

在批目录建立`STOP`文件可以停止接收新请求，已提交的队列和推理会自然完成。不要把它理解为暂停GPU任务，也不要kill其他人的进程。移除STOP后可重新启动worker；普通队列不产生自动聊天消息。

## 5. 审核成片

每条完成后，`outputs/reviews/<sample>/<candidate>/`中有左右拼接、全部帧材料和待填的`acceptance.json`。查看整段时序，对抓取、支撑、释放、接触门/抽屉及异常位置查看原尺寸帧。可用以下脚本提取指定帧：

```bash
python scripts/make_native_contacts.py --video /absolute/path/human.mp4 \
  --output /absolute/path/review-directory/native_contacts \
  --frames 0 45 90 125 160 191
```

帧号按实际长度和接触时刻选取；搬运片一般为141帧，不能沿用192帧示例。此脚本不判质量。

复制待填审核到新的`review.json`，填写reviewer、reviewed_utc、review_scope、每项检查的decision和时间范围内的具体观察，以及实际查看的`review_artifacts`路径。失败写清failure_codes和证据；不确定就记录uncertain。

通过记录必须包含实际Zero-WAM/HumanGen视觉参考的`zero_wam_reference.video`、`sha256`和`evidence`。参考来源与旧参考哈希见`config/reference_provenance.json`，视频不在Git内；可以从旧服务器复制已用参考，实际查看后记录。不能用空文件或虚构已查看记录填补这个检查。

最后使用`record-review`。它检查证据、帧覆盖、文件哈希和决策一致性，不会自动看懂视频。通过后更新本机`runs/accepted.json`；失败保留原成片、记录和批次分母。

## 6. 结算、重试、导出

`batch-status`分别报告整批通过率、扣除复用的新episode通过率和实际成片通过率。四任务完整结算后再调整公共流程，下一批采用下一组连续编号。新一批改善后：

```bash
python -m human_video retry-plan \
  --previous runs/batch_000060/batch.json \
  --current runs/batch_000070/batch.json \
  --output runs/retry_60_after_70/batch.json
```

只选改善任务的旧失败，保留原结果，重新按当前方法检查输入。重试目录也需要独立冻结，不复制旧机器PID或冻结路径。

配对导出见README。`export_paired_episodes.py`自动检查媒体、原始robot episode、哈希和配对；重复导出不覆盖不同字节的已有文件。原服务器已有的185条若没有迁移媒体，不会出现在新服务器导出包里。
