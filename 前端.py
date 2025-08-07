import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# 1. 加载LoRA微调模型
base_model = AutoModelForCausalLM.from_pretrained(
    r"D:\PY\code\py\大模型\04 本地部署大模型\models\Qwen\Qwen2___5-0___5B-Instruct",
    torch_dtype=torch.float16
)
model = PeftModel.from_pretrained(base_model, "checkpoints/epoch_110").eval()
tokenizer = AutoTokenizer.from_pretrained(
    r"D:\PY\code\py\大模型\04 本地部署大模型\models\Qwen\Qwen2___5-0___5B-Instruct"
)

# 2. 加载知识库向量索引和检索器
embedder = HuggingFaceEmbeddings(
    model_name=r"D:/PY/code/py/循环神经网络/03 文本向量化/bge_small_zh",
    encode_kwargs={"normalize_embeddings": True}
)
vectorstore = FAISS.load_local("faiss_index", embedder, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 3. 聊天主函数，融合知识库内容+历史对话+用户问题，调用LoRA模型生成回答
def chat_with_backend(message, history, sys_prompt, history_len, temperature, top_p, max_tokens, stream):
    # 先检索知识库相关内容
    docs = retriever.get_relevant_documents(message)
    knowledge_context = "\n".join([doc.page_content for doc in docs])

    # 构造 prompt
    messages = [{"role": "system", "content": sys_prompt}] if sys_prompt else []
    if knowledge_context:
        messages.append({"role": "system", "content": f"参考资料:\n{knowledge_context}"})

    # 追加历史对话
    for user_msg, bot_msg in history[-history_len:] if history_len != -1 else history:
        messages.append({"role": "user", "content": user_msg})
        if bot_msg:
            messages.append({"role": "assistant", "content": bot_msg})

    # 追加当前用户提问
    messages.append({"role": "user", "content": message})

    # 格式化为模型输入格式
    prompt = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            prompt += f"<|system|>\n{content}\n"
        elif role == "user":
            prompt += f"<|user|>\n{content}\n"
        elif role == "assistant":
            prompt += f"<|assistant|>\n{content}\n"
    prompt += "<|assistant|>\n"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    yield response

# 4. Gradio UI
with gr.Blocks() as demo:
    with gr.Row():
        gr.Markdown("## 🚀 明心对话录")

    with gr.Row():
        with gr.Column(scale=1):
            sys_prompt = gr.Textbox(label="系统提示语", value="你是一个心理咨询的专家")
            history_len = gr.Slider(minimum=-1, maximum=10, value=-1, label="历史对话保留轮数")
            temperature = gr.Slider(minimum=0.01, maximum=2.0, value=0.7, step=0.01, label="采样温度")
            top_p = gr.Slider(minimum=0.01, maximum=1.0, value=0.9, step=0.01, label="采样概率top_p")
            max_tokens = gr.Slider(minimum=64, maximum=4096, value=512, step=8, label="最大生成token数")
            stream = gr.Checkbox(label="是否流式输出", value=True)

        with gr.Column(scale=5):
            chatbot = gr.Chatbot(height=500, label="对话记录")

            chat_interface = gr.ChatInterface(
                fn=chat_with_backend,
                chatbot=chatbot,
                additional_inputs=[
                    sys_prompt,
                    history_len,
                    temperature,
                    top_p,
                    max_tokens,
                    stream
                ],
                clear_btn="清空",
                submit_btn="发送",
                retry_btn="重试",
                undo_btn="撤销"
            )

demo.launch()
