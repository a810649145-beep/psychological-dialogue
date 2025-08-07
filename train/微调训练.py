import os
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from 数据集 import prepare_data


def train():
    # 初始化
    model_name = r"D:\PY\code\py\大模型\04 本地部署大模型\models\Qwen\Qwen2___5-0___5B-Instruct"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型和分词器
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16
    ).to(device)

    # 配置LoRA
    peft_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"]
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 准备数据
    dataset = prepare_data(tokenizer)
    train_loader = DataLoader(dataset, batch_size=2, shuffle=True)

    # 训练配置
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    accelerator = Accelerator()
    model, optimizer, train_loader = accelerator.prepare([model, optimizer, train_loader])

    # 学习率调度
    num_epochs = 200
    num_training_steps = num_epochs * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * num_training_steps),
        num_training_steps=num_training_steps
    )

    # 训练循环
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        print(f"[{epoch+1}/{num_epochs}]")
        for batch in train_loader:
            # 将每个批次的数据移动到和模型相同的设备上
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            print(f"Loss: {loss:.4f}")
            accelerator.backward(loss)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item()

            # 释放不必要的显存
            torch.cuda.empty_cache()
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1}, Loss: {avg_loss:.4f}")

        # 每10轮保存一次
        if (epoch + 1) % 10 == 0 and accelerator.is_main_process:
            save_path = f"checkpoints/epoch_{epoch + 1}"
            os.makedirs(save_path, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)



if __name__ == "__main__":
    train()


