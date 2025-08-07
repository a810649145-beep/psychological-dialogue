# 🧠 心理学对话系统（LoRA + RAG + Gradio）

## 📌 项目简介
本项目是一个结合 LoRA 微调和 RAG（Retrieval-Augmented Generation）技术的心理学对话系统，旨在为心理学研究或辅助心理咨询提供智能化支持。前端界面基于 Gradio 搭建，用户可通过网页交互实现对话体验。

## 🔧 技术栈
- 🤖 大语言模型（如 Qwen、ChatGLM 等）
- 🔧 LoRA（低秩适配）进行微调
- 🔍 RAG（检索增强生成）融合本地知识库
- 🌐 Gradio 前端交互界面
- 📄 支持心理学问答/案例知识的自定义接入

## 📁 项目结构
psychology-dialogue-lora-rag/
├── data/ # 心理学对话原始数据/知识库
├── train/ # 模型的微调训练
├── epoch_110/ # 微调后的模型权重
├── 前端.py/ # Gradio 前端界面逻辑
├── requirements.txt # 所需依赖
├── README.md # 项目说明文件


## 🚀 快速开始

1. 安装依赖：
```bash
pip install -r requirements.txt

2. 准备数据：

   * 将心理对话语料放入 `data/`；
   * 预处理并构建知识向量库（如使用 FAISS 或 SentenceTransformers）；
   * 配置 RAG 检索流程。

3. 加载或微调模型：

   * 使用 LoRA 对模型进行微调（参考 `train/`）；
   * 或直接加载已训练权重文件（放入 `epoch_110/`）。

4. 启动 Gradio 界面：

```bash
python frontend/app.py
```

5. 在浏览器中访问显示的网址（如 `http://localhost:7860`），开始心理学对话交互。

## 📚 应用场景

* 心理咨询模拟对话
* 情绪分析与干预辅助
* 心理学教材知识问答
* 人机交互研究与实验平台

## ⚠️ 注意事项

* 对话数据应遵守隐私保护和伦理规范；
* 模型输出不作为医疗建议，仅供研究参考；
* 本项目默认不包含真实咨询数据，请自行准备或合成。

## 📄 许可证

本项目基于 MIT License 开源，可自由使用与修改。

