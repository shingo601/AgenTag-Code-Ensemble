# 1 foldで学習と検証
# python scripts/fine_tuning.py
#
# 第2段階Bにクラス重みを適用
# python scripts/fine_tuning.py --weighted-b
#
# 全5 foldで学習・検証・テスト
# python scripts/fine_tuning.py --evaluate

import argparse
from copy import deepcopy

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


def fit(
    model, train_data, val_loader, device, batch_size,
    *, head_lr, encoder_lr=None, class_weights=None,
):
    model.backbone.requires_grad_(False)
    parameter_groups = [
        {"params": model.classifier.parameters(), "lr": head_lr}
    ]

    if encoder_lr is not None:
        last_two_layers = model.backbone.encoder.layer[-2:]
        last_two_layers.requires_grad_(True)
        parameter_groups.append(
            {"params": last_two_layers.parameters(), "lr": encoder_lr}
        )

    optimizer = torch.optim.AdamW(parameter_groups)
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    trainable = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    best_f1 = float("-inf")
    best_weights = {}
    epochs_without_improvement = 0
    history = []

    # 各段階を最大9エポック学習する。
    for epoch in range(1, 11):
        model.train()

        # 両条件でCodeBERTのドロップアウトを無効にする。
        # 重みを更新する層はrequires_gradで指定する。
        model.backbone.eval()
        train_loss_sum = torch.zeros((), device=device)

        for input_ids, attention_mask, labels in train_loader:
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids.to(device), attention_mask.to(device))

            # 逆伝播に使う損失。class_weightsがNoneなら通常の損失。
            loss = F.cross_entropy(logits, labels, weight=class_weights)

            # 学習曲線は重みなしのlossを共通尺度として記録する。
            train_loss_sum += F.cross_entropy(
                logits.detach(), labels, reduction="sum"
            )

            loss.backward()
            optimizer.step()

        train_loss = train_loss_sum.item() / len(train_data)
        val_metrics = evaluate(model, val_loader, device)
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
            if epochs_without_improvement == 2:
                break

    with torch.no_grad():
        for name, parameter in trainable.items():
            parameter.copy_(best_weights[name])

    return best_f1, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--weighted-b", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device {device}")

    prs, _ = load_code_prs(max_per_agent=2500)
    y = pd.Categorical(prs["agent"], categories=AGENTS).codes.astype(np.int64)
    splits, split_seed = repository_folds(prs, y, n_splits=5)
    print(f"PRs {len(prs):,} | split seed {split_seed}")

    model_id, revision = ENCODERS["CodeBERT"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokens = tokenizer(
        prs["code"].tolist(),
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    dataset = TensorDataset(
        tokens["input_ids"], tokens["attention_mask"], torch.from_numpy(y)
    )

    fold_deltas = []
    history_rows = []
    run_splits = splits if args.evaluate else splits[:1]

    for fold_idx, (outer_train, outer_test) in enumerate(run_splits):
        torch.manual_seed(SEED)

        # 訓練側の4組のうち1組を検証に使う。残り3組で学習する。
        val_idx = splits[(fold_idx + 1) % len(splits)][1]
        train_idx = np.setdiff1d(outer_train, val_idx)

        b_class_weights = None
        if args.weighted_b:
            counts = np.bincount(y[train_idx], minlength=len(AGENTS))
            b_class_weights = torch.as_tensor(
                np.sqrt(counts.max() / counts),
                dtype=torch.float32,
                device=device,
            )

        train_data = Subset(dataset, train_idx.tolist())
        val_loader = DataLoader(
            Subset(dataset, val_idx.tolist()), batch_size=args.batch_size
        )

        print(f"\nFold {fold_idx + 1} | train {len(train_idx)} | val {len(val_idx)}")
        model = CodeBERTClassifier(model_id, revision).to(device)

        print("第1段階 | 分類器だけを学習")
        _, warmup_history = fit(
            model, train_data, val_loader, device, args.batch_size, head_lr=3e-4
        )
        history_rows.extend(
            {"fold": fold_idx + 1, "condition": "Warm-up", **row}
            for row in warmup_history
        )
        initial_head = deepcopy(model.classifier.state_dict())

        if args.evaluate:
            test_loader = DataLoader(
                Subset(dataset, outer_test.tolist()), batch_size=args.batch_size
            )

        test_scores = {}
        for name, encoder_lr, class_weights in (
            ("A 固定", None, None),
            ("B 末尾2層を更新", 1e-5, b_class_weights),
        ):
            # AとBは第1段階で選んだ同じ分類器から始める。
            model.classifier.load_state_dict(initial_head)
            print(f"第2段階 | {name}")

            if class_weights is not None:
                weights_by_agent = {
                    agent: round(weight, 3)
                    for agent, weight in zip(AGENTS, class_weights.tolist())
                }
                print(f"  Class weights {weights_by_agent}")

            best_val, history = fit(
                model,
                train_data,
                val_loader,
                device,
                args.batch_size,
                head_lr=1e-4,
                encoder_lr=encoder_lr,
                class_weights=class_weights,
            )

            condition = "A frozen" if encoder_lr is None else "B last 2 layers"
            if class_weights is not None:
                condition += " weighted"

            history_rows.extend(
                {"fold": fold_idx + 1, "condition": condition, **row}
                for row in history
            )

            print(f"  best validation macro-F1 {best_val:.4f}")
            print(f"  Validation metrics by agent | {name}")
            evaluate(model, val_loader, device, show_agent_metrics=True)

            if args.evaluate:
                test_scores[name] = evaluate(model, test_loader, device)
                print(f"  test metrics {test_scores[name]}")

        if args.evaluate:
            delta = (
                test_scores["B 末尾2層を更新"]["macro_f1"]
                - test_scores["A 固定"]["macro_f1"]
            )
            fold_deltas.append(delta)
            print(f"  test macro-F1差（B − A）{delta:+.4f}")

    pd.DataFrame(history_rows).to_csv("learning_curves.csv", index=False)
    print("Saved learning_curves.csv")

    if fold_deltas:
        print(f"\n5 foldの平均macro-F1差（B − A）{np.mean(fold_deltas):+.4f}")


if __name__ == "__main__":
    main()