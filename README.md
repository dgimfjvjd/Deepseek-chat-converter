# DeepSeek Chat Converter

把 DeepSeek 导出的 `conversations.json` 转成可读的 UTF-8 纯文本，支持汇总成一个文件或按对话拆分成多个 txt。

## 运行

需要 Python 3.10+，脚本只用 Python 标准库，不需要安装第三方依赖。

- `python convert_chat.py --input conversations.json --stats`
- `python convert_chat.py --input conversations.json --output chat_clean.txt`
- `python convert_chat.py --input conversations.json --split-by-conversation --output-dir chat_split`

## 输出格式

每条消息单独成块，保留原始换行、代码块和列表：

```text
【对话 1/3：示例标题】

我：
用户问题

AI：
回答内容
```

## 处理规则

- 按当前对话分支 `current_node` 回溯父节点，不会把旧的重生成分支一起导出。
- 优先读取 `fragments` 中的 `REQUEST` 和 `RESPONSE`。
- 如果没有 fragments，会尝试读取常见的 `role` + `content` 格式。
- 输入文件和输出文件不能是同一路径。
- 输出先写临时文件，成功后再替换目标；写入失败不会破坏原输出文件。
- 如果完全没有提取到消息，会直接报错，不再生成 0 字节文件并假装成功。

## 注意

- 文件会一次性读入内存。234MB 左右的导出可能需要较多内存，建议先运行 `--stats` 查看规模。
- 分文件模式会给文件名加序号，并清理 Windows 不允许的字符。
- 文本输出统一为 UTF-8，不写 BOM。
