# 提示示例

这里选取v6完整批次中实际通过的四条：瓶柜52、抽屉50、盘碗51、托盘50。每条包含：

- `video_prompt.txt`：实际提交给H3的文字。
- `image_requests.json`：条件图生成/修改的完整请求与原参考关系，路径已经脱离旧机器。
- `source_review.json`：填写格式参考，审批已改成pending，源视频哈希要求重新填写。
- `inputs.json`：首尾图、比较图与跨端点检查结构，审批已全部改成pending。

图片、视频和原审核证据不随仓库发布。`${PROJECT_ROOT}`、`${IMAGEGEN_OUTPUT}`是文档占位符；实际使用要写入本机存在的文件路径。不能把样例的帧号、物体描述、哈希或审核文字直接挪到另一条episode。

通用提示代码在`human_video/prompts.py`，手部描述在`human_video/hand_pose.py`，实际动作文字在`human_video/source_contract.py`。只改文字不能保证中间动作正确，必须检查最终视频。
