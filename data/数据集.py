import json
import torch
from torch.utils.data import Dataset

class IdentityDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=512):
        """
        file_path : JSON数据文件路劲
        tokenizer : 分词器对象【之前我们在沐雪AI中使用BGE，现在我们使用QWen2.5-0.5B】
        max_length : 单个

        """

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []          # 存储加载的数据

        # 读取JSON文件 并解析数据
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for item in data:
                # 保留instruction和output字段 去除input字段存储到data[]中
                self.data.append({
                    "instruction": item["instruction"],
                    "output": item["output"]
                })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 获取指定索引idx的样本
        item = self.data[idx]

        # 构建对话模板 【使用了控制token 】
        prompt = f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{item['instruction']}<|im_end|>\n<|im_start|>assistant\n"
        response = item['output']

        # 分别编码
        prompt_enc = self.tokenizer(
            prompt,
            add_special_tokens=False,       # 不自动添加特殊token
            return_tensors="pt"             # 返回
        )
        response_enc = self.tokenizer(
            response,
            add_special_tokens=False,
            return_tensors="pt"
        )

        # 合并输入
        input_ids = torch.cat([
            prompt_enc["input_ids"][0],         # prompt的索引序列
            response_enc["input_ids"][0],       # response 的索引序列
            torch.tensor([self.tokenizer.eos_token_id])     # eos结束符的索引序列
        ])

        attention_mask = torch.cat([
            prompt_enc["attention_mask"][0],
            response_enc["attention_mask"][0],
            torch.tensor([1])           # EOS结束符的掩码
        ])

        # 标签设置（只计算response部分的loss）
        labels = torch.cat([
            torch.full_like(prompt_enc["input_ids"][0], -100),      # prompt部分用-100填充
            response_enc["input_ids"][0],           # response部分需要预测
            torch.tensor([self.tokenizer.eos_token_id])         # EOS部分也需要预测
        ])

        # 截断或填充
        if len(input_ids) > self.max_length:
            return {
                "input_ids": input_ids[:self.max_length],
                "attention_mask": attention_mask[:self.max_length],
                "labels": labels[:self.max_length]
            }
        else:
            pad_len = self.max_length - len(input_ids)
            return {
                "input_ids": torch.cat([input_ids, torch.full((pad_len,), self.tokenizer.pad_token_id)]),
                "attention_mask": torch.cat([attention_mask, torch.zeros(pad_len)]),
                "labels": torch.cat([labels, torch.full((pad_len,), -100)])
            }


def prepare_data(tokenizer, data_path="Psychology-10K-ZH_top1000.json"):
    dataset = IdentityDataset(data_path, tokenizer)
    return dataset



