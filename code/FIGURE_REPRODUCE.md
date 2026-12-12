# 图表复现

工作目录为本独立临时目录。使用已有 Python 环境，不安装或修改依赖，也不调用模型、GPU或历史实验脚本。

~~~text
python code/summarize.py
python code/gen_fig_geometry.py
python code/gen_fig_vocabulary.py
python code/gen_fig_intersection.py
python code/gen_fig_initialstates.py
~~~

本机已验证 Python：C:/Users/25124/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe。需要标准库及 reportlab、pypdfium2、Pillow。字体默认读取 C:/Windows/Fonts/times.ttf；其它平台可设置进程环境变量 OFT_FIGURE_FONT 指向合法的 Times 兼容 TTF，PDF会嵌入字体。字体是只读引用，不随项目再分发。

summarize.py 校验 evidence/non_dynamics_table.json 与72份 records 的共同字段、成功数和分母、已知ID1/4重复及选择集唯一性。输出35个指定条件的 results/paper_summary.json/csv，字段 aggregation_source=condition_summary。它不从摘要恢复逐回合记录，也不合并40任务与3任务初态评测。

gen_fig_geometry.py 单独读取 mechanism/main_probe/records.json，从48条记录的512个行赢家重算自然K和自投票，并检查两份既有摘要。输出 results/geometry_from_records.json 后由该派生文件绘图。每组12个词表构造，共享1个固定帧；误差线为样本SD，不是CI。

四张PDF及其300DPI PNG预览在 paper/figures/；六个LaTeX表在 paper/tables/。绘图样式保存在code/plot_style.py，所有结果数字由JSON读入，未硬编码。图注、LaTeX插入片段和自检记录分别为CAPTIONS.md、latex_includes.tex和FIGURE_CHECK.json。第三方复核由主代理另行安排；自检不冒充独立审阅。
