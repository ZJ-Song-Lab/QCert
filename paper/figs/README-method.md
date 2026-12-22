# QCert 方法图

脚本和 method_assets 文件夹可以一起复制到任意目录。绘图需要这两项、下列 Python 依赖和 Windows 字体，无需模型、实验数据或 LaTeX。

    python -m pip install -r requirements-method.txt
    python -B method_diagrams.py

脚本会在本目录重建三个同名文件组及 method_preview.png，保留其他图片。已测试 Python 3.12，字体选用微软雅黑、Arial 和 Times New Roman。使用 python -B method_diagrams.py --dpi 1200 可以改用 1200 dpi 输出 PNG。

| 文件名 | 内容 | 600 dpi PNG 尺寸 |
|---|---|---|
| 01_architecture | QCert 总体结构 | 3834 × 1684 |
| 02_scale_transfer | 跨配置阈值重编码 | 3834 × 1046 |
| 03_integer_gate | 无除法整数判决 | 3834 × 1235 |

论文采用嵌入字体的矢量 PDF，编辑时可用分组 SVG。PNG 从矢量 PDF 直接渲染。method_preview.png 仅用于浏览。图 1 使用 SSDD 测试图像 000729 与 000739 的原分辨率中心裁剪作为输入示意。图 2 右侧的 2.4 倍比例用于演示换算。图 3 用 16 位左移示意局部标准化路径，三幅图里的网格和候选均为结构示意。
