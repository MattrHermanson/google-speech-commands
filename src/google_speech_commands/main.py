import argparse
import json
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard.summary import hparams
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
from tqdm import tqdm

from google_speech_commands.dataset_optimized import AudioClipDataset, AugmentorConfig
from google_speech_commands.model import CNN

DEFAULT_NOISE_PATH = "./data/noise-samples"
DEFAULT_REVERB_PATH = "./data/ir-samples"

CONFIG_FILENAME = "config.json"
BEST_MODEL_FILENAME = "model_best.pt"

PACKAGED_MODEL_PATH = "./model/" + BEST_MODEL_FILENAME


# --------------------------------------------------------------------------- #
# Config / shared helpers
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    model: str = "CNN-V3-cosine-data_aug"
    input_dim: int = 16000
    num_classes: int = 10
    batch_size: int = 32
    epochs: int = 25
    lr: float = 0.001
    lr_min: float = 1e-5
    weight_decay: float = 0.02
    dropout: float = 0.5
    hidden_dim: int = 128
    aug_copies: int = 3


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(cfg: Config, input_shape, device: torch.device) -> CNN:
    return CNN(1, cfg.num_classes, tuple(input_shape), cfg.hidden_dim, cfg.dropout).to(device)


def build_metrics(num_classes: int, device: torch.device):
    acc = MulticlassAccuracy(num_classes=num_classes, average="micro").to(device)
    f1 = MulticlassF1Score(num_classes=num_classes, average="macro").to(device)
    return acc, f1


def build_aug_config(noise_path: str, reverb_path: str) -> AugmentorConfig:
    return AugmentorConfig(
        seed=1,
        pitch_prob=0.5,
        noise_prob=0.5,
        time_prob=0.5,
        reverb_prob=0.5,
        stretch_prob=0.5,
        pitch_range=2.0,
        noise_path=noise_path,
        noise_snr_db=(0.0, 25.0),
        time_range=10,
        reverb_path=reverb_path,
        reverb_drr_db=(-5.0, 20.0),
        stretch_range=0.0,
        show_progress=True,
        num_workers=-1,
    )


def log_config(writer: SummaryWriter, cfg: Config) -> None:
    params = asdict(cfg)

    writer.add_text("config", f"```json\n{json.dumps(params, indent=2)}\n```", 0)

    metrics = ["dev_loss", "dev_acc", "dev_macro_f1"]
    exp, ssi, sei = hparams(params, {m: 0.0 for m in metrics})
    file_writer = writer._get_file_writer()
    file_writer.add_summary(exp)
    file_writer.add_summary(ssi)
    file_writer.add_summary(sei)


def train_one_epoch(
    loader,
    criterion,
    optimizer,
    model,
    epoch_index,
    tb_writer,
    total_epochs,
    device,
    acc_metric,
):
    running_loss = 0.0
    epoch_loss = 0.0
    acc_metric.reset()

    pbar = tqdm(
        loader,
        desc=f"Epoch {epoch_index + 1}/{total_epochs} [train]",
        leave=False,
        unit="batch",
    )

    for i, data in enumerate(pbar):
        inputs, labels = data
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        acc_metric.update(outputs.detach(), labels)
        running_loss += loss.item()
        epoch_loss += loss.item()

        pbar.set_postfix(loss=f"{epoch_loss / (i + 1):.4f}")

        if i % 1000 == 999:
            last_loss = running_loss / 1000
            tb_x = epoch_index * len(loader) + i + 1
            tb_writer.add_scalar("train_loss_batch", last_loss, tb_x)
            running_loss = 0.0

    train_acc = acc_metric.compute().item()
    acc_metric.reset()
    return epoch_loss / len(loader), train_acc


def evaluate(model, loader, criterion, device, acc_metric, f1_metric, desc: str):
    """Return (avg_loss, accuracy, macro_f1) over the loader."""
    acc_metric.reset()
    f1_metric.reset()
    running_loss = 0.0

    model.eval()
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc=desc, leave=False, unit="batch"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            running_loss += criterion(outputs, labels).item()
            acc_metric.update(outputs, labels)
            f1_metric.update(outputs, labels)

    avg_loss = running_loss / len(loader)
    acc = acc_metric.compute().item()
    f1 = f1_metric.compute().item()
    acc_metric.reset()
    f1_metric.reset()
    return avg_loss, acc, f1


def run_train(args: argparse.Namespace) -> None:
    tqdm.write("Starting training...")
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})

    device = get_device()
    tqdm.write(f"Using device: {device}")

    aug_config = build_aug_config(args.noise_path, args.reverb_path)

    train = AudioClipDataset(args.train_path, args.train_labels, aug_config, cfg.aug_copies)
    train_loader = DataLoader(train, batch_size=cfg.batch_size, shuffle=True)

    dev = AudioClipDataset(args.dev_path, args.dev_labels)
    dev_loader = DataLoader(dev, batch_size=cfg.batch_size, shuffle=False)

    input_shape = tuple(train.data[0].shape)
    model = build_model(cfg, input_shape, device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr_min
    )

    train_acc_metric, f1_metric = build_metrics(cfg.num_classes, device)
    dev_acc_metric, _ = build_metrics(cfg.num_classes, device)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_dir) / f"{cfg.model}-{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    log_config(writer, cfg)

    # write config.json
    (run_dir / CONFIG_FILENAME).write_text(
        json.dumps({"config": asdict(cfg), "input_shape": list(input_shape)}, indent=2)
    )
    tqdm.write(f"Run directory: {run_dir}")

    best_vloss = float("inf")
    epoch_bar = tqdm(range(cfg.epochs), desc="Training", unit="epoch")

    for epoch_number in epoch_bar:
        model.train(True)
        avg_loss, train_acc = train_one_epoch(
            train_loader,
            criterion,
            optimizer,
            model,
            epoch_number,
            writer,
            cfg.epochs,
            device,
            train_acc_metric,
        )

        avg_vloss, avg_dev_acc, dev_f1 = evaluate(
            model,
            dev_loader,
            criterion,
            device,
            dev_acc_metric,
            f1_metric,
            desc=f"Epoch {epoch_number + 1}/{cfg.epochs} [dev]  ",
        )

        tqdm.write(
            f"epoch {epoch_number + 1}: "
            f"loss train {avg_loss:.4f} dev {avg_vloss:.4f} | "
            f"acc train {train_acc:.4f} dev {avg_dev_acc:.4f} | dev f1 {dev_f1:.4f}"
        )
        epoch_bar.set_postfix(
            train_loss=f"{avg_loss:.4f}",
            train_acc=f"{train_acc:.4f}",
            dev_loss=f"{avg_vloss:.4f}",
            dev_acc=f"{avg_dev_acc:.4f}",
            dev_f1=f"{dev_f1:.4f}",
        )

        writer.add_scalar("train_loss", avg_loss, epoch_number + 1)
        writer.add_scalar("train_acc", train_acc, epoch_number + 1)
        writer.add_scalar("dev_loss", avg_vloss, epoch_number + 1)
        writer.add_scalar("dev_acc", avg_dev_acc, epoch_number + 1)
        writer.add_scalar("dev_macro_f1", dev_f1, epoch_number + 1)
        writer.flush()

        scheduler.step()

        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            torch.save(model.state_dict(), run_dir / BEST_MODEL_FILENAME)

    writer.close()
    tqdm.write(f"Done. Best dev loss {best_vloss:.4f}. Model: {run_dir / BEST_MODEL_FILENAME}")


def run_predict(args: argparse.Namespace) -> None:
    model_path = Path(args.model_path)
    config_path = Path(args.config) if args.config else model_path.parent / CONFIG_FILENAME
    if not config_path.exists():
        raise FileNotFoundError(
            f"Could not find {config_path}. Pass --config pointing at the {CONFIG_FILENAME} "
            "saved alongside the model during training."
        )

    meta = json.loads(config_path.read_text())
    cfg = Config(**meta["config"])

    device = get_device()
    tqdm.write(f"Using device: {device}")

    dataset = AudioClipDataset(args.data_path, args.labels_path)
    loader = DataLoader(dataset, batch_size=args.batch_size or cfg.batch_size, shuffle=False)

    model = build_model(cfg, meta["input_shape"], device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    has_labels = args.labels_path is not None

    preds, labels_all = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting", unit="batch"):
            if has_labels:
                inputs, labels = batch
                labels_all.append(labels.cpu())
            else:
                inputs = batch
            preds.append(model(inputs.to(device)).argmax(dim=1).cpu())

    preds = torch.cat(preds)
    labels_all = torch.cat(labels_all) if has_labels else None

    # write preds
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(f"{int(p)}\n" for p in preds))
    tqdm.write(f"Wrote {len(preds)} predictions to {out_path}")

    if labels_all is not None:
        acc_metric, f1_metric = build_metrics(cfg.num_classes, torch.device("cpu"))
        acc = acc_metric(preds, labels_all).item()
        f1 = f1_metric(preds, labels_all).item()
        tqdm.write(f"accuracy {acc:.4f} | macro f1 {f1:.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    train_p = sub.add_parser("train", help="Train a model")
    train_p.add_argument("--train-path", required=True, help="Training audio data (e.g. train.X)")
    train_p.add_argument("--train-labels", required=True, help="Training labels (e.g. train.CT)")
    train_p.add_argument("--dev-path", required=True, help="Dev audio data (e.g. dev.X)")
    train_p.add_argument("--dev-labels", required=True, help="Dev labels (e.g. dev.CT)")
    train_p.add_argument(
        "--noise-path", default=DEFAULT_NOISE_PATH, help="Noise samples for augmentation"
    )
    train_p.add_argument(
        "--reverb-path", default=DEFAULT_REVERB_PATH, help="Impulse responses for augmentation"
    )
    train_p.add_argument("--output-dir", default="runs", help="Where run directories are created")

    # hyperparameters
    defaults = Config()
    for f in fields(Config):
        train_p.add_argument(
            f"--{f.name.replace('_', '-')}",
            dest=f.name,
            type=type(getattr(defaults, f.name)),
            default=getattr(defaults, f.name),
            help=f"(default: {getattr(defaults, f.name)})",
        )
    train_p.set_defaults(func=run_train)

    # predict
    pred_p = sub.add_parser("predict", help="Run predictions with a saved model")
    pred_p.add_argument("--model-path", required=True, help="Path to model_best.pt")
    pred_p.add_argument("--data-path", required=True, help="Audio data to predict on")
    pred_p.add_argument(
        "--labels-path", default=None, help="Optional labels; enables accuracy/F1 reporting"
    )
    pred_p.add_argument(
        "--config", default=None, help=f"Path to {CONFIG_FILENAME} (default: next to the model)"
    )
    pred_p.add_argument(
        "--output", default="predictions.CT", help="Where to write predictions (.CT format)"
    )
    pred_p.add_argument(
        "--batch-size", type=int, default=None, help="Override the batch size from the config"
    )
    pred_p.set_defaults(func=run_predict)

    return parser


def predict_cli() -> None:
    """Entry point for `uv run predict <data.X> <preds.CT>`: uses the packaged best model."""
    parser = argparse.ArgumentParser(
        prog="predict",
        description="Classify clips in a .X file with the packaged best model and write a .CT file.",
    )
    parser.add_argument("data_path", help="Input .X file (one 16000-sample clip per line)")
    parser.add_argument("output", help="Where to write predictions (.CT: one class index per line)")
    parser.add_argument(
        "--model-path",
        default=str(PACKAGED_MODEL_PATH),
        help=f"Model weights (default: {PACKAGED_MODEL_PATH})",
    )
    parser.add_argument(
        "--config", default=None, help=f"default: {CONFIG_FILENAME} next to the model"
    )
    parser.add_argument(
        "--labels-path", default=None, help="Optional .CT labels; prints accuracy/F1"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Override the config batch size"
    )
    run_predict(parser.parse_args())


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
