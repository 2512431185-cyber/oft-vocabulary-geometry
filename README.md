# OFT vocabulary geometry and consensus

这是本次课程论文的评测结果分析与图表代码。研究延续 LightVLA 的选择规则，在原生 OpenVLA-OFT 上分析查询词表、严格交集与视觉读回几何。

## 复现入口

Python 3.12，建议在新虚拟环境安装 requirements.txt。以下步骤在本仓库根目录运行，仅使用CPU，不连接服务器：

    python -m pip install -r requirements.txt
    python code/audit_episodes.py
    python code/audit_mechanism.py
    python code/summarize.py
    python code/gen_fig_vocabulary.py
    python code/gen_fig_intersection.py
    python code/gen_fig_geometry.py
    python code/gen_fig_initialstates.py

结果入口：results/episode_audit.json、mechanism_audit.json、paper_summary.json、geometry_from_records.json。生成图表在paper/figures和paper/tables。

## 数据层次

- data/episodes：38条件、1340回合的压缩JSONL，保留success、suite/task/initial_state、每次决策selected_ids、层数标记及原JSON SHA。可以完整重算论文涉及的成功数和平均K。这是原始回合JSON的字段投影，不是额外仿真。
- evidence：非动力学条件目录；论文用35个条件，分组由code/summarize.py的GROUP_IDS明确指定。不同任务/初态范围分别报告，未将条件目录的全部回合合并成成功率。
- mechanism：固定Spatial0初态0首帧，300文本方向的12次构造；保存BF16行赢家、原帧特征、来源与覆盖率控制。audit_mechanism.py从已保存赢家重算整数统计，并从视觉特征独立重算覆盖率。
- methods：已完成实验的词表、种子、协议、checkpoint哈希和选择器源码片段。历史路径是溯源信息；这些文件不是可直接启动新仿真的入口。

平均K先在每个回合内按决策平均，再对回合等权，包含成功和失败。基准为四套件40任务初态0；另外三任务各初态0--9。单帧词表重复是选择器探针，未执行动作。

## 方法与复现范围

固定模型的视觉编码器、投影、主干、状态和动作头来自相应OFT套件checkpoint。LightVLA指选择算法。原生任务提示含格式模板、终止项和56个零action占位。512个视觉位置各投1票；增加词表不增加选票。动作策略始终接收真实任务指令。

TopK仅保留正票位置；实际K和名义上限分别报告。严格交集使用100张互不重叠的300-token词表和固定移除顺序。详细参数见methods/protocol_notes.json。

本仓库可复现保存结果的统计与论文图表。重新执行机器人仿真还需独立安装OFT/LIBERO、获取对应权重并按协议适配运行层；仓库未把历史绝对路径脚本包装成已验证的新仿真入口。GPU词嵌入干预的BF16输出已归档，CPU审计验证其保存输出，不伪称重新执行该GPU探针。

## 来源与致谢

LightVLA: https://github.com/LiAutoAD/LightVLA
OpenVLA-OFT: https://github.com/moojink/openvla-oft
LIBERO: https://github.com/Lifelong-Robot-Learning/LIBERO
ARIS: https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep

选择器源码片段的来源、原文件行号和SHA保存在methods/token_pruner_provenance.json。新分析与制图代码在code/。ARIS使用记录见ARIS_USAGE.md。

## 访问与论文

本项目仓库独立于旧SimpleVLA-RL作业。若当前为私有仓库，只有已授权账户可以访问；提交课程前需由仓库所有者向助教授权或公开。论文的个人信息仅放课程PDF，不在本仓库。

### 字体与原始导出工具

绘图默认读取Windows Times New Roman。Linux/macOS可设置OFT_FIGURE_FONT为本机Times兼容TTF（例如Liberation Serif）的绝对路径；字体不会随仓库分发。更换字体可能改变字形，数据不变。code/export_episode_metrics.py是从本地完整原JSON导出字段投影的溯源工具，需要未随仓库分发的episode_evidence目录；常规复现直接使用data中的文件，无需该导出步骤。
