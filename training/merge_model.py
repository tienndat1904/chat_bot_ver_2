from unsloth import FastLanguageModel
import os

print("Loading the trained LoRA model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "lora_model",
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = False, # Load in 16-bit for merging
)

print("Merging LoRA weights with the base model and saving to `merged_model` folder...")
model.save_pretrained_merged("merged_model", tokenizer, save_method="merged_16bit")

print("✅ Thành công! Mô hình đã được gộp (merged) và lưu tại: merged_model/")
print("Ollama có thể đọc trực tiếp thư mục này.")

# Tạo Modelfile cho thư mục vừa lưu
modelfile_output = "Modelfile"
with open(modelfile_output, "w", encoding="utf-8") as f:
    f.write('FROM ./merged_model\n')
    f.write('TEMPLATE """{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}{{ if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n{{ end }}<|im_start|>assistant\n"""\n')
    f.write('SYSTEM """Bạn là trợ lý ảo y tế của Trung tâm Y tế TP Cao Lãnh, tỉnh Đồng Tháp. Lắng nghe triệu chứng, tư vấn nhẹ nhàng và lịch sự xem bệnh nhân nên đi khám khoa nào."""')
