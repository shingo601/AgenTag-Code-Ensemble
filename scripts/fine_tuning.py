# 1 foldで学習と検証
# python scripts/fine_tuning.py
#
# 第2段階Bにクラス重みを適用
# python scripts/fine_tuning.py --weighted-b
#
# 全foldで学習・検証・テスト
# python scripts/fine_tuning.py --evaluate
#
# 条件Bで末尾4層を更新し、各段階を最大6エポック学習
# python scripts/fine_tuning.py --unfreeze-layers 4 --max-epochs 6
#
# JSONの実験設定を読み込み、エポック上限を上書き
# python scripts/fine_tuning.py --config configs/exp_4layers_weighted.json --max-epochs 3

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass, field, fields
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from transformers import AutoModel, AutoTokenizer

from code_ensemble import (
    ENCODERS,
    MAX_LENGTH,
    f1_metrics,
    load_code_prs,
    repository_folds,
)
from shared.common import AGENTS, SEED


@dataclass(frozen=True)
class ExperimentConfig:
    max_per_agent: int = 2500
    n_splits: int = 5
    batch_size: int = 8
    max_epochs: int = 9
    patience: int = 2
    warmup_head_lr: float = 3e-4
    finetune_head_lr: float = 1e-4
    finetune_encoder_lr: float = 1e-5
    unfreeze_layers: int = 2
    output_csv: str = "learning_curves.csv"
    evaluate_all_folds: bool = False
    use_weighted_b: bool = False
    seed: int = SEED
    device: torch.device = field(
        default_factory=lambda: torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )

    def __post_init__(self):
        for name in ("max_per_agent", "batch_size", "max_epochs", "patience"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")
        if self.n_splits < 3:
            raise ValueError(
                "n_splits must be at least 3 for training, validation, and testing."
            )
        if self.unfreeze_layers < 0:
            raise ValueError("unfreeze_layers must be non-negative.")
        for name in ("warmup_head_lr", "finetune_head_lr", "finetune_encoder_lr"):
            learning_rate = getattr(self, name)
            if not isfinite(learning_rate) or learning_rate < 0:
                raise ValueError(f"{name} must be finite and non-negative.")


class CodeBERTClassifier(nn.Module):
    def __init__(self, model_id, revision):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(
            model_id, revision=revision, use_safetensors=False
        )
        self.classifier = nn.Linear(self.backbone.config.hidden_size, len(AGENTS))

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state

        # 現行の埋め込み処理と同じ平均プーリングとL2正規化。
        mask = attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.classifier(F.normalize(pooled, dim=1))

    def configure_trainable_layers(self, *, head_lr, encoder_lr, unfreeze_layers):
        layers = self.backbone.encoder.layer
        if not 0 <= unfreeze_layers <= len(layers):
            raise ValueError(
                f"unfreeze_layers must be between 0 and {len(layers)} "
                f"(got {unfreeze_layers})."
            )

        self.backbone.requires_grad_(False)
        parameter_groups = [{"params": self.classifier.parameters(), "lr": head_lr}]
        if encoder_lr is not None and unfreeze_layers > 0:
            target_layers = layers[-unfreeze_layers:]
            target_layers.requires_grad_(True)
            parameter_groups.append(
                {"params": target_layers.parameters(), "lr": encoder_lr}
            )
        return parameter_groups


@torch.no_grad()
def evaluate(model, loader, device, *, show_agent_metrics=False):
    model.eval()
    targets = []
    predictions = []
    loss_sum = torch.zeros((), device=device)

    for input_ids, attention_mask, labels in loader:
        logits = model(input_ids.to(device), attention_mask.to(device))
        loss_sum += F.cross_entropy(
            logits, labels.to(device), reduction="sum"
        )
        targets.append(labels)
        predictions.append(logits.argmax(dim=1).cpu())

    y_true = torch.cat(targets).numpy()
    y_pred = torch.cat(predictions).numpy()
    metrics = f1_metrics(y_true, y_pred)
    metrics["loss"] = loss_sum.item() / len(y_true)

    if show_agent_metrics:
        actual_counts = np.bincount(y_true, minlength=len(AGENTS))
        predicted_counts = np.bincount(y_pred, minlength=len(AGENTS))

        print(f"  {'Agent':<16} {'Actual':>7} {'Predicted':>10} {'F1':>7}")
        for class_id, agent in enumerate(AGENTS):
            agent_f1 = metrics[f"f1_{agent}"]
            print(
                f"  {agent:<16} {actual_counts[class_id]:>7}"
                f" {predicted_counts[class_id]:>10} {agent_f1:>7.4f}"
            )

    return metrics


def train_epoch(model, loader, optimizer, device, *, class_weights):
    model.train()
    # 重みを更新する層はrequires_gradで指定し、CodeBERTのドロップアウトは無効にする。
    model.backbone.eval()
    loss_sum = torch.zeros((), device=device)

    for input_ids, attention_mask, labels in loader:
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids.to(device), attention_mask.to(device))
        loss = F.cross_entropy(logits, labels, weight=class_weights)

        # 条件間で比較できるよう、学習曲線には重みなしの損失を記録する。
        loss_sum += F.cross_entropy(logits.detach(), labels, reduction="sum")

        loss.backward()
        optimizer.step()

    return loss_sum.item() / len(loader.dataset)


def fit(
    model,
    train_data,
    val_loader,
    config: ExperimentConfig,
    *,
    head_lr,
    encoder_lr=None,
    class_weights=None,
):
    parameter_groups = model.configure_trainable_layers(
        head_lr=head_lr, encoder_lr=encoder_lr, unfreeze_layers=config.unfreeze_layers
    )
    optimizer = torch.optim.AdamW(parameter_groups)
    train_loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    trainable = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    trainable_count = sum(parameter.numel() for parameter in trainable.values())
    total_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"  Trainable parameters {trainable_count:,} / {total_count:,}")

    best_f1 = float("-inf")
    best_weights = {}
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, config.max_epochs + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, config.device, class_weights=class_weights
        )
        val_metrics = evaluate(model, val_loader, config.device)
        val_loss = val_metrics["loss"]
        val_f1 = val_metrics["macro_f1"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_f1,
        })
        print(
            f"  epoch {epoch} | train loss {train_loss:.4f} "
            f"| val loss {val_loss:.4f} | val macro-F1 {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            # 検証macro-F1が最良だった時点の重みをCPUメモリに保存する。
            best_weights = {
                name: parameter.detach().cpu().clone()
                for name, parameter in trainable.items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement == config.patience:
                break

    with torch.no_grad():
        for name, parameter in trainable.items():
            parameter.copy_(best_weights[name])

    return best_f1, history


def tokenize_prs(texts, labels, model_id, revision):
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokens = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    return TensorDataset(
        tokens["input_ids"], tokens["attention_mask"], torch.from_numpy(labels)
    )


def run_fold(fold_idx, splits, dataset, model_source, config: ExperimentConfig):
    torch.manual_seed(config.seed)
    fold_number = fold_idx + 1
    outer_train, outer_test = splits[fold_idx]

    # 次のfoldのテスト集合を検証に使い、テストと検証を除いたfoldで学習する。
    val_idx = splits[fold_number % len(splits)][1]
    train_idx = np.setdiff1d(outer_train, val_idx)
    train_data = Subset(dataset, train_idx.tolist())
    val_loader = DataLoader(
        Subset(dataset, val_idx.tolist()), batch_size=config.batch_size
    )

    b_class_weights = None
    if config.use_weighted_b:
        _, _, labels = dataset.tensors
        counts = np.bincount(labels[train_idx].numpy(), minlength=len(AGENTS))
        b_class_weights = torch.as_tensor(
            np.sqrt(counts.max() / counts), dtype=torch.float32, device=config.device
        )

    print(f"\nFold {fold_number} | train {len(train_idx)} | val {len(val_idx)}")
    model = CodeBERTClassifier(*model_source).to(config.device)

    print("第1段階 | 分類器だけを学習")
    _, warmup_history = fit(
        model, train_data, val_loader, config, head_lr=config.warmup_head_lr
    )
    stage_histories = {"Warm-up": warmup_history}
    warmup_head = deepcopy(model.classifier.state_dict())

    test_loader = None
    if config.evaluate_all_folds:
        test_loader = DataLoader(
            Subset(dataset, outer_test.tolist()), batch_size=config.batch_size
        )

    unfreeze_layers = config.unfreeze_layers
    if unfreeze_layers == 0:
        b_condition, b_description = "B frozen", "B 固定"
    else:
        layer_label = "layer" if unfreeze_layers == 1 else "layers"
        b_condition = f"B last {unfreeze_layers} {layer_label}"
        b_description = f"B 末尾{unfreeze_layers}層を更新"

    test_macro_f1 = []
    for condition, description, encoder_lr, class_weights in (
        ("A frozen", "A 固定", None, None),
        (b_condition, b_description, config.finetune_encoder_lr, b_class_weights),
    ):
        # AとBは同じ分類器から始める。Aで固定したエンコーダーはBにも引き継ぐ。
        model.classifier.load_state_dict(warmup_head)
        print(f"第2段階 | {description}")

        if class_weights is not None:
            condition += " weighted"
            weights_by_agent = {
                agent: round(weight, 3)
                for agent, weight in zip(AGENTS, class_weights.tolist())
            }
            print(f"  Class weights {weights_by_agent}")

        best_val, history = fit(
            model,
            train_data,
            val_loader,
            config,
            head_lr=config.finetune_head_lr,
            encoder_lr=encoder_lr,
            class_weights=class_weights,
        )
        stage_histories[condition] = history
        print(f"  best validation macro-F1 {best_val:.4f}")
        print(f"  Validation metrics by agent | {description}")
        evaluate(model, val_loader, config.device, show_agent_metrics=True)

        if test_loader is not None:
            test_metrics = evaluate(model, test_loader, config.device)
            test_macro_f1.append(test_metrics["macro_f1"])
            print(f"  test metrics {test_metrics}")

    delta = None
    if test_loader is not None:
        a_f1, b_f1 = test_macro_f1
        delta = b_f1 - a_f1
        print(f"  test macro-F1差（B − A）{delta:+.4f}")

    history_rows = [
        {"fold": fold_number, "condition": condition, **row}
        for condition, history in stage_histories.items()
        for row in history
    ]
    return history_rows, delta


def run(config: ExperimentConfig):
    print(f"Device {config.device}")

    prs, _ = load_code_prs(max_per_agent=config.max_per_agent)
    labels = pd.Categorical(prs["agent"], categories=AGENTS).codes.astype(np.int64)
    splits, split_seed = repository_folds(prs, labels, n_splits=config.n_splits)
    print(f"PRs {len(prs):,} | split seed {split_seed}")

    model_source = ENCODERS["CodeBERT"]
    dataset = tokenize_prs(prs["code"].tolist(), labels, *model_source)

    history_rows = []
    fold_deltas = []
    fold_count = len(splits) if config.evaluate_all_folds else 1
    for fold_idx in range(fold_count):
        fold_history, delta = run_fold(
            fold_idx, splits, dataset, model_source, config
        )
        history_rows.extend(fold_history)
        if delta is not None:
            fold_deltas.append(delta)

    pd.DataFrame(history_rows).to_csv(config.output_csv, index=False)
    print(f"Saved {config.output_csv}")

    if fold_deltas:
        mean_delta = np.mean(fold_deltas)
        print(f"\n{len(fold_deltas)} foldの平均macro-F1差（B − A）{mean_delta:+.4f}")


def parse_args():
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help="Path to an experiment JSON file")
    parser.add_argument(
        "--evaluate", dest="evaluate_all_folds", action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--weighted-b", dest="use_weighted_b", action=argparse.BooleanOptionalAction
    )
    parser.add_argument("--max-per-agent", type=int, help="Maximum PRs sampled per agent")
    parser.add_argument("--n-splits", type=int, help="Number of repository folds (minimum 3)")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-epochs", type=int, help="Maximum epochs per training stage")
    parser.add_argument(
        "--patience", type=int, help="Epochs without improvement before stopping"
    )
    parser.add_argument(
        "--warmup-head-lr", type=float, help="Classifier learning rate during warm-up"
    )
    parser.add_argument(
        "--finetune-head-lr", type=float, help="Classifier learning rate during stage two"
    )
    parser.add_argument(
        "--finetune-encoder-lr", type=float, help="Encoder learning rate in condition B"
    )
    parser.add_argument(
        "--unfreeze-layers",
        type=int,
        help="Number of final encoder layers to train in B (0 freezes the encoder)",
    )
    parser.add_argument("--output-csv", help="Path for the learning curves CSV")
    parser.add_argument("--seed", type=int, help="Seed for model initialization and training batch order")
    cli_values = vars(parser.parse_args())
    config_path = cli_values.pop("config", None)
    file_values = {}

    if config_path is not None:
        try:
            file_values = json.loads(config_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            parser.error(f"Could not read {config_path} ({error})")
        if not isinstance(file_values, dict):
            parser.error("The config file must contain a JSON object.")

    values = {**file_values, **cli_values}
    field_types = {
        item.name: item.type
        for item in fields(ExperimentConfig)
        if item.init and item.name != "device"
    }
    for name, value in values.items():
        if name not in field_types:
            parser.error(f"Unknown config key {name!r}")
        expected = field_types[name]
        accepted_types = (int, float) if expected is float else (expected,)
        if type(value) not in accepted_types:
            parser.error(f"Invalid value for {name!r} (expected {expected.__name__})")

    try:
        return ExperimentConfig(**values)
    except ValueError as error:
        parser.error(str(error))


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
