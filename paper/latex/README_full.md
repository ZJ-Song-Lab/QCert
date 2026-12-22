# QCert 中文长稿

阅读入口为 latex/main.pdf。使用 XeLaTeX、ctex、elsarticle 和 Windows 字体，在 latex 目录运行两次 xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex 即可重新排版。文件夹结构请保持不变。图像使用上一级 figs 目录。

摘要、作者信息和声明保存在 main.tex。正文和参考文献保存在 body.tex，直接修改这两个文件后可用 XeLaTeX 编译，无需运行 Python。

若从 Markdown 重新生成正文，可在 latex 中依次运行 python build_paper.py body 和 python build_paper.py pandoc。这两步从 20_论文全文_插图版.md 提取正文与参考文献，使用 Python 标准库覆盖 body.md 和 body.tex。命令名 pandoc 为兼容旧版保留。如直接执行 python build_paper.py，还会先将 11_实验章节.md 的内容同步到全文的实验章。单章文件 10、12 至 16 为编辑副本。

图 1 至图 3 使用 figs/method_diagrams.py 和 method_assets。图 20、图 21 使用 figs/compare_verified.py、comparison_models.csv 和 latex/qcert_zh/audit_detection.json。图 31 至图 33 使用 figs/scene_plots.py，重新绘制需要原工作区的检测输出、图像和分组记录。排版时直接使用包中的成图。此包不包含数据集、权重或原始板端导出文件。
