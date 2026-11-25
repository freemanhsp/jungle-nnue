# 维护与复现脚本

`sync_references.py` 根据参考 manifest 克隆、更新外层仓库并导入内层源码快照。默认一个命令执行两个步骤，`--update` 显式推进版本，`--dry-run` 只预览。参数、清单维护和测试命令见 [参考同步说明](../docs/references/sync.md)。

`init_workspace.py` 用主仓库内的模板初始化外层导航和参考缓存目录，使用 Python 标准库，可重复执行且保留已有文件。默认定位主仓库的父目录，`--dry-run` 只预览。新设备用法见 [跨设备说明](../docs/setup.md)。

`workspace-templates/` 保存外层文件的模板，目录名用 `{{PROJECT_DIR}}` 占位。外层导航需要变更时，先维护这些模板，再核对各设备的现有文件。

`extract_pdf_text.swift` 用于在 macOS 上通过系统 PDFKit 提取 PDF 的逐页文本，不需要下载第三方 PDF 解析库。需要本机 Swift 工具链；首次编译可能需要一些时间。

从主项目目录运行：

```sh
swift -module-cache-path /private/tmp/jungle-nnue-swift-cache \
  scripts/extract_pdf_text.swift \
  docs/references/original/NNUE.pdf \
  docs/references/text/NNUE.txt

swift -module-cache-path /private/tmp/jungle-nnue-swift-cache \
  scripts/extract_pdf_text.swift \
  docs/references/original/NNUE介绍.pdf \
  docs/references/text/NNUE介绍.txt
```

脚本原子替换指定文本输出，不修改 PDF。图表、图片和部分公式的排版可能无法体现在提取文本中，需要回看原件。重新提取后核对页数，并更新 `docs/references/manifest.json` 中提取文本的校验值。

数据检查、样本生成、实验执行与结果汇总脚本均尚未实现，待相应模块建立后加入。
