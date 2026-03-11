"""
基于 fine_tune_for_image_classification.ipynb 的原理，使用 LoRA 微调 MedSigLIP 做 BIRADS 1/3/4 分类。
BIRADS 标签按文档要求转换为固定长度的二值向量（One-hot 编码）。
仅训练 LoRA 适配器 + 分类头，视觉编码器主体冻结。
"""
import os
import logging

# 必须在 import 任何可能加载 TensorFlow 的库之前设置，以抑制 oneDNN/tf 提示
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
logging.getLogger("tensorflow").setLevel(logging.ERROR)

import csv
import argparse
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose, CenterCrop, Resize, ToTensor, Normalize, InterpolationMode
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer,
)
from torch.nn import BCEWithLogitsLoss
from datasets import Dataset
import evaluate
from peft import LoraConfig, get_peft_model

# 仅使用 BIRADS 1, 3, 4
TARGET_BIRADS = (1, 3, 4)
NUM_CLASSES = len(TARGET_BIRADS)
# 类别索引 -> BIRADS 等级（用于 id2label）
IDX_TO_BIRADS = {0: 1, 1: 3, 2: 4}
BIRADS_TO_IDX = {1: 0, 3: 1, 4: 2}


def image_id_to_path(image_id: str, processed_mammo_dir: str) -> str:
    """Metadata 中为 Img002，文件夹中为 IMG002.png。"""
    base = image_id.upper() if not image_id.isupper() else image_id
    return os.path.join(processed_mammo_dir, f"{base}.png")


def birads_to_one_hot(birads: int) -> list:
    """
    将 BIRADS 等级转为固定长度的二值向量（One-hot 编码）。
    BIRADS 1 -> [1, 0, 0], 3 -> [0, 1, 0], 4 -> [0, 0, 1]
    """
    idx = BIRADS_TO_IDX[int(birads)]
    return [1.0 if i == idx else 0.0 for i in range(NUM_CLASSES)]


def load_birads_dataset(metadata_csv: str, processed_mammo_dir: str):
    """
    读取 Metadata.csv，筛选 BIRADS 1/3/4 且存在对应图片的样本，
    返回 (image_paths, one_hot_labels)。
    """
    image_paths = []
    one_hot_labels = []
    with open(metadata_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                birads = int(row["birads_general"])
            except (ValueError, KeyError):
                continue
            if birads not in TARGET_BIRADS:
                continue
            path = image_id_to_path(row["image_id"], processed_mammo_dir)
            if not os.path.isfile(path):
                continue
            image_paths.append(path)
            one_hot_labels.append(birads_to_one_hot(birads))
    return image_paths, one_hot_labels


def build_and_preprocess_datasets(
    image_paths,
    one_hot_labels,
    image_processor,
    val_ratio=0.15,
    seed=42,
):
    """构建 HuggingFace Dataset 并做与 notebook 一致的图像预处理。"""
    size = image_processor.size["height"]
    mean = image_processor.image_mean
    std = image_processor.image_std
    if not isinstance(mean, (list, tuple)):
        mean = [mean] * 3
    if not isinstance(std, (list, tuple)):
        std = [std] * 3

    transform = Compose([
        Resize((size, size), interpolation=InterpolationMode.BILINEAR),
        ToTensor(),
        Normalize(mean=mean, std=std),
    ])

    def load_and_transform(path):
        img = Image.open(path).convert("RGB")
        # 与 notebook 一致：先 CenterCrop 成正方形（短边用零填充）
        w, h = img.size
        s = max(w, h)
        canvas = Image.new("RGB", (s, s), (0, 0, 0))
        canvas.paste(img, ((s - w) // 2, (s - h) // 2))
        return transform(canvas)

    n = len(image_paths)
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = max(1, int(n * val_ratio))
    val_idx = set(idx[:n_val])
    train_idx = set(idx[n_val:])

    def to_records(indices):
        paths = [image_paths[i] for i in indices]
        labels = [one_hot_labels[i] for i in indices]
        pixel_values = [load_and_transform(p) for p in paths]
        return {
            "pixel_values": [p.numpy() for p in pixel_values],
            "label": labels,
        }

    train_records = to_records(sorted(train_idx))
    val_records = to_records(sorted(val_idx))

    train_data = Dataset.from_dict(train_records)
    val_data = Dataset.from_dict(val_records)
    return train_data, val_data


def collate_fn(examples):
    pixel_values = torch.tensor(np.stack([e["pixel_values"] for e in examples]))
    labels = torch.tensor([e["label"] for e in examples], dtype=torch.float)
    return {"pixel_values": pixel_values, "labels": labels}


def print_trainable_parameters(model):
    """打印可训练参数量与占比（用于确认 LoRA 仅训练少量参数）。"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"可训练参数: {trainable:,} | 总参数: {total:,} | 可训练占比: {100 * trainable / total:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune MedSigLIP for BIRADS 1/3/4 classification")
    parser.add_argument("--metadata", default=None, help="Metadata.csv 路径")
    parser.add_argument("--images", default=None, help="Processed_Mammo 目录路径")
    parser.add_argument("--output_dir", default="medsiglip-448-birads", help="模型与 checkpoint 输出目录")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="验证集比例")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--push_to_hub", action="store_true", help="是否推送到 Hugging Face Hub")
    # LoRA 超参
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA 秩")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA 缩放 alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")
    parser.add_argument("--lora_target_modules", type=str, default="q_proj,v_proj", help="LoRA 目标模块，逗号分隔（SigLIP 用 q_proj,v_proj）")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    metadata_csv = args.metadata or os.path.join(base_dir, "Metadata.csv")
    processed_mammo_dir = args.images or os.path.join(base_dir, "Processed_Mammo")

    print("加载 BIRADS 1/3/4 样本...")
    image_paths, one_hot_labels = load_birads_dataset(metadata_csv, processed_mammo_dir)
    print(f"有效样本数: {len(image_paths)}")
    if len(image_paths) < 10:
        raise SystemExit("样本过少，请检查 Metadata.csv 与 Processed_Mammo。")

    print("加载 image processor 并构建数据集...")
    image_processor = AutoImageProcessor.from_pretrained("google/medsiglip-448", use_fast=True)
    train_data, val_data = build_and_preprocess_datasets(
        image_paths, one_hot_labels, image_processor, val_ratio=args.val_ratio
    )
    print(f"训练集: {train_data.num_rows}, 验证集: {val_data.num_rows}")

    # 类别映射（用于模型 config）
    id2label = {i: f"BIRADS_{IDX_TO_BIRADS[i]}" for i in range(NUM_CLASSES)}
    label2id = {v: k for k, v in id2label.items()}

    print("加载 MedSigLIP 分类模型（带 image classification head）...")
    model = AutoModelForImageClassification.from_pretrained(
        "google/medsiglip-448",
        problem_type="multi_label_classification",
        num_labels=NUM_CLASSES,
        id2label=id2label,
        label2id=label2id,
    )

    # LoRA：仅对视觉编码器中的 attention 指定线性层注入低秩矩阵，分类头完整训练
    # SigLIP 视觉编码器层名为 vision_model.encoder.layers.*.self_attn.(q_proj,v_proj,...)
    lora_targets = [s.strip() for s in args.lora_target_modules.split(",") if s.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=lora_targets,
        lora_dropout=args.lora_dropout,
        bias="none",
        modules_to_save=["classifier"],
    )
    model = get_peft_model(model, lora_config)
    print_trainable_parameters(model)

    # 加权 loss：按文档使用 BCEWithLogitsLoss + pos_weight
    labels_tensor = torch.tensor(train_data["label"])
    num_samples = labels_tensor.shape[0]
    num_positive = labels_tensor.sum(dim=0)
    num_negative = num_samples - num_positive
    pos_weight = num_negative / num_positive.clamp(min=1)

    class BiradsTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.get("logits")
            loss_fct = BCEWithLogitsLoss(pos_weight=pos_weight.to(logits.device))
            loss = loss_fct(logits, labels)
            return (loss, outputs) if return_outputs else loss

    # 评估指标：macro ROC AUC（与 notebook 一致）+ 准确率
    roc_auc = evaluate.load("roc_auc", "multilabel")

    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        scores = sigmoid(logits)
        auc = roc_auc.compute(
            prediction_scores=scores,
            references=labels,
            average="macro",
            multi_class="ovr",
        )
        preds = (scores >= 0.5).astype(np.float32)
        # 单标签：预测为 argmax
        pred_idx = np.argmax(preds, axis=1)
        true_idx = np.argmax(labels, axis=1)
        acc = (pred_idx == true_idx).mean()
        return {"roc_auc": float(auc["roc_auc"]) if isinstance(auc, dict) else float(auc), "accuracy": float(acc)}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        push_to_hub=args.push_to_hub,
        report_to="tensorboard",
    )

    trainer = BiradsTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
    )

    print("开始 LoRA 微调...")
    trainer.train()
    out_path = os.path.join(args.output_dir, "final")
    trainer.save_model(out_path)
    print("完成。LoRA 适配器与分类头已保存至", out_path)
    print("推理时：先加载 base 模型，再 PeftModel.from_pretrained(model, output_dir)")


if __name__ == "__main__":
    main()
