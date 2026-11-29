# 数据和编号

本机使用 Hugging Face 数据集 `nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim` 的以下 GR1 子集；下载版本固定在 `datasets/gr1/provenance.json` 中：`ea7ac0b68f87da62f1e726771bba0fe74300802f`。

| 项目任务名 | 官方子集 |
|---|---|
| bottle_cabinet | gr1_unified.PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_1000 |
| cup_drawer | gr1_unified.PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_1000 |
| plate_bowl | gr1_unified.PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_1000 |
| tray_plate | gr1_unified.PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_1000 |

以本机 `provenance.json` 的实际映射为准。每任务1000个 episode，元数据编号从0开始。原始ego视频为256×256、20fps；本流程只去掉上下黑边，保留256×170内容，不重新选摄影机位置。

不同 episode 并不是同一画面简单重复。已有源视频中，物体外观、容器、台面、摆放和轨迹都会变化；同任务表示动作目标相同。不能直接套用 RoboTwin 的 clean/random 名称，也不能把连续编号理解成“场景固定”。

从2026-11-16起按官方编号连续取10条，不再使用旧随机源池。旧的82条合格视频继续保留，因此编号不连续；这不影响新批次从0开始。

每个交付 episode 保存：human视频、官方原始robot视频、机器人状态/动作Parquet、去黑边的对比用robot视频、左robot右human拼接视频和审核清单。Parquet是机器人记录，不是生成的人体动作标注。
