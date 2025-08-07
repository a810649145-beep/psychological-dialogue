import torch
from transformers import AutoTokenizer
from peft import AutoPeftModelForCausalLM


def generate_response(model, tokenizer, prompt):
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

    response = outputs[0][inputs.input_ids.shape[-1]:]
    return tokenizer.decode(response, skip_special_tokens=True)


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "checkpoints/epoch_100"

    model = AutoPeftModelForCausalLM.from_pretrained(model_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.eval()

    # 测试样例
    test_prompts = [
        "你是谁？",
        "介绍一下你自己",
        "你能做什么？",
        "你是哪个公司开发的？"
    ]

    for prompt in test_prompts:
        response = generate_response(model, tokenizer, prompt)
        print(f"Prompt: {prompt}\nResponse: {response}\n")


if __name__ == "__main__":
    evaluate()












