"""
Script để fine-tune mô hình Qwen từ dữ liệu y tế bằng thư viện Unsloth (tối ưu cho RTX 3070 8GB).
Yêu cầu cài đặt môi trường trước khi chạy: 
pip install -r requirements-train.txt
"""

import os
from unsloth import FastLanguageModel
from datasets import load_dataset
from unsloth.chat_templates import get_chat_template, standardize_sharegpt
from unsloth import is_bfloat16_supported
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq

# Cấu hình siêu tham số (Hyperparameters)
max_seq_length = 1024 # Giảm xuống 1024 để tiết kiệm VRAM đáng kể
dtype = None # Tự động chọn (Float16 cho 3070, Bfloat16 nếu Ampere trở lên)
load_in_4bit = True # Bắt buộc phải là True để chạy trên 8GB VRAM (RTX 3070)

# Sử dụng Qwen 2.5 3B (hoặc mô hình gốc bạn đang dùng, ở đây lấy 3B Instruct làm base)
# Unsloth hỗ trợ tự động tải weights.
model_name = "unsloth/Qwen2.5-3B-Instruct"

print(f"Loading Base Model {model_name} in 4-bit...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

# Thêm kĩ thuật LoRA để train siêu tốc (ít tốn RAM)
print("Setting up PEFT / LoRA...")
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # Rank của LoRA (thường dùng 16 hoặc 32)
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0, # Dropout 0 cho tốc độ cao nhất
    bias = "none",
    use_gradient_checkpointing = "unsloth", # Xformers siêu tốc
    random_state = 3407,
    use_rslora = False,  
    loftq_config = None, 
)

# Chuẩn bị Chat Template để huấn luyện
tokenizer = get_chat_template(
    tokenizer,
    chat_template = "qwen-2.5", 
)

def formatting_prompts_func(examples):
    convos = examples["messages"]
    texts = [tokenizer.apply_chat_template(convo, tokenize = False, add_generation_prompt = False) for convo in convos]
    return { "text" : texts, }

print("Loading dataset...")
dataset_path = os.path.join(os.path.dirname(__file__), "medical_dataset.jsonl")
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Không tìm thấy file dataset: {dataset_path}. Vui lòng chạy prepare_data.py trước.")

dataset = load_dataset("json", data_files={"train": dataset_path}, split="train")

# Áp dụng template
dataset = dataset.map(formatting_prompts_func, batched = True,)

# Huấn luyện mô hình
print("Initializing SFT Trainer...")
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    data_collator = DataCollatorForSeq2Seq(tokenizer = tokenizer),
    dataset_num_proc = 2,
    packing = False, # Can make training 5x faster for short sequences.
    args = TrainingArguments(
        per_device_train_batch_size = 1, # Đổi thành 1 để tránh lỗi hết RAM GPU
        gradient_accumulation_steps = 8, # Tăng lên 8 để bù lại batch_size nhỏ
        warmup_steps = 5,
        num_train_epochs = 3, # Training 3 epoch
        learning_rate = 2e-4,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
    ),
)

print("🚀 Bắt đầu huấn luyện mô hình bằng GPU (RTX 3070)...")
trainer_stats = trainer.train()
print("✅ Huấn luyện hoàn tất!")

# ==============================================================
# BƯỚC XUẤT MÔ HÌNH
# ==============================================================
print("Đang lưu mô hình LoRA...")
# Lưu mô hình LoRA
model.save_pretrained("lora_model")
tokenizer.save_pretrained("lora_model")
print("✅ Lưu thành công vào thư mục `lora_model`!")

print("-" * 50)
print("HƯỚNG DẪN BƯỚC TIẾP THEO:")
print(f"Để nạp mô hình vào Ollama, hãy chạy script gộp mô hình:")
print(f"python merge_model.py")
print("-" * 50)
