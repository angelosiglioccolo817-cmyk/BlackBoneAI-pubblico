"""
Fine-tuning developer per modelli di separazione sorgente (voce / strumentale).

Modulo puro backend, nessuna GUI: si pilota da riga di comando con un file JSON di configurazione.
Si allena su coppie (mix, voce, strumentale) fornite dall'utente: i file audio devono essere
già presenti in locale (cartella dataset). Non scarica nulla da YouTube/Spotify.

Struttura dataset prevista (esempio):
    datasets/miadb/
        train/
            mix/  canzone1.wav  canzone2.wav ...
            vocals/  canzone1.wav  canzone2.wav ...
            instrumental/  canzone1.wav  canzone2.wav ...
        val/
            mix/ ...
            vocals/ ...
            instrumental/ ...

Uso:
    python separation_trainer.py --config configs/separation_ft.json --stage train
    python separation_trainer.py --config configs/separation_ft.json --stage validate --checkpoint runs/run1/best.pt

Output:
    runs/<run_name>/  checkpoints, log.csv, config.json copia
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from config import DEVICE, MODELS_DIR  # noqa: E402


# --------------------------------------------------------------------------- config

@dataclass
class TrainConfig:
    run_name: str = "sep_ft_run1"
    dataset_root: str = "datasets/mixvocals"
    sample_rate: int = 44100
    n_fft: int = 2048
    hop: int = 512
    win: int = 2048
    segment_sec: float = 6.0
    batch_size: int = 4
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-5
    channels: int = 32
    depth: int = 4
    num_stems: int = 2
    target_stem: int = 0
    seed: int = 42
    pretrained_checkpoint: str | None = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True            # mixed precision
    num_workers: int = 2
    save_every: int = 5
    patience: int = 15          # early stopping su val loss
    clip_grad: float = 1.0
    resume_checkpoint: str | None = None
    output_dir: str = "runs"

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_json(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------- dataset

class SeparationDataset(Dataset):
    """
    Dataset di separazione: carica mix + stems, calcola STFT, restituisce
    (mix_mag, mix_phase, target_mag) per ogni stem target selezionato.
    I file devono avere lo stesso nome nelle sottocartelle mix/, vocals/, instrumental/.
    """

    STEM_DIRS = ("vocals", "instrumental")

    def __init__(self, root: str | Path, cfg: TrainConfig, split: str = "train",
                 target_stem: int = 0):
        self.root = Path(root) / split
        self.cfg = cfg
        self.target_stem = target_stem
        self.is_train = split == "train"
        self.sr = cfg.sample_rate
        self.n_fft = cfg.n_fft
        self.hop = cfg.hop
        self.win = cfg.win
        self.seg_samples = int(cfg.segment_sec * cfg.sample_rate)

        mix_dir = self.root / "mix"
        if not mix_dir.exists():
            raise FileNotFoundError(f"Cartella mix mancante: {mix_dir}")

        self.samples: list[dict] = []
        exts = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
        for f in sorted(mix_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in exts:
                stem_name = f.stem
                entry = {"mix": f}
                for i, dname in enumerate(self.STEM_DIRS):
                    sp = self.root / dname / f"{stem_name}{f.suffix}"
                    entry[dname] = sp if sp.exists() else None
                # serve almeno il target selezionato
                tname = self.STEM_DIRS[target_stem]
                if entry[tname] is not None:
                    self.samples.append(entry)

        if not self.samples:
            raise FileNotFoundError(
                f"Nessun campione valido in {self.root} (target={self.STEM_DIRS[target_stem]})"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def _load_mono(self, path: Path | None) -> np.ndarray:
        if path is None:
            return np.zeros(self.seg_samples, dtype=np.float32)
        a, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if a.ndim == 2:
            a = a.mean(axis=1)
        if sr != self.sr:
            import librosa
            a = librosa.resample(a, orig_sr=sr, target_sr=self.sr)
        return np.ascontiguousarray(a, dtype=np.float32)

    def _crop_or_pad(self, a: np.ndarray) -> np.ndarray:
        if len(a) >= self.seg_samples:
            start = random.randint(0, len(a) - self.seg_samples) if self.is_train else 0
            return a[start:start + self.seg_samples]
        return np.pad(a, (0, self.seg_samples - len(a)))

    def _stft(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        spec = np.fft.rfft(a * np.hanning(len(a)), n=self.n_fft)
        mag = np.abs(spec).astype(np.float32)
        phase = np.angle(spec).astype(np.float32)
        return mag, phase

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        entry = self.samples[idx]
        mix = self._load_mono(entry["mix"])
        target = self._load_mono(entry[self.STEM_DIRS[self.target_stem]])
        mix = self._crop_or_pad(mix)
        target = self._crop_or_pad(target)
        mix_mag, mix_phase = self._stft(mix)
        tgt_mag, _ = self._stft(target)
        return {
            "mix_mag": torch.from_numpy(mix_mag),
            "mix_phase": torch.from_numpy(mix_phase),
            "target_mag": torch.from_numpy(tgt_mag),
        }


def collate_fn(batch: list[dict]) -> dict[str, torch.Tensor]:
    out = {}
    for k in batch[0].keys():
        out[k] = torch.stack([b[k] for b in batch])
    return out


# --------------------------------------------------------------------------- modello

class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, down: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, 3, padding=1) if down else nn.ConvTranspose2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SeparationUNet(nn.Module):
    """
    U-Net semplice sul spectrogramma di magnitude.
    In:  (B, 1, F, T)  mix magnitude
    Out: (B, num_stems, F, T) maschere di magnitude (una per stem)
    """

    def __init__(self, in_ch: int = 1, base_ch: int = 32, depth: int = 4, num_stems: int = 2):
        super().__init__()
        self.depth = depth
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pools = nn.ModuleList()

        c = in_ch
        for i in range(depth):
            out_c = base_ch * (2 ** i)
            self.downs.append(ConvBlock(c, out_c, down=True))
            if i < depth - 1:
                self.pools.append(nn.MaxPool2d(2))
            c = out_c

        self.bottleneck = ConvBlock(c, c * 2, down=True)

        c = c * 2
        for i in range(depth - 1, -1, -1):
            out_c = base_ch * (2 ** i)
            self.ups.append(nn.Sequential(
                nn.ConvTranspose2d(c, out_c, 2, stride=2),
                nn.ReLU(inplace=True),
            ))
            self.ups.append(ConvBlock(out_c * 2, out_c, down=False))
            c = out_c

        self.head = nn.Conv2d(base_ch, num_stems, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, F, T)
        skips = []
        for i, down in enumerate(self.downs):
            x = down(x)
            if i < self.depth - 1:
                skips.append(x)
                x = self.pools[i](x)
        x = self.bottleneck(x)
        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)
            skip = skips.pop()
            # allinea dimensioni se necessario
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = self.ups[i + 1](x)
        masks = torch.sigmoid(self.head(x))  # (B, num_stems, F, T)
        return masks


# --------------------------------------------------------------------------- loss

def spectral_convergence_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.norm(target - pred, p="fro") / (torch.norm(target, p="fro") + 1e-8)


def log_mag_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(torch.log1p(pred), torch.log1p(target))


def separation_loss(pred_masks: torch.Tensor, mix_mag: torch.Tensor, target_mag: torch.Tensor,
                    stem_idx: int) -> torch.Tensor:
    """
    pred_masks: (B, num_stems, F, T)
    Applica la maschera dello stem target al mix e confronta con il target magnitude.
    """
    mask = pred_masks[:, stem_idx:stem_idx + 1]  # (B, 1, F, T)
    est = mask * mix_mag.unsqueeze(1)
    loss = spectral_convergence_loss(est, target_mag.unsqueeze(1))
    loss = loss + 0.5 * log_mag_loss(est, target_mag.unsqueeze(1))
    return loss


# --------------------------------------------------------------------------- trainer

class SeparationTrainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.model = SeparationUNet(
            in_ch=1, base_ch=cfg.channels, depth=cfg.depth, num_stems=cfg.num_stems
        ).to(self.device)

        if cfg.pretrained_checkpoint:
            ckpt = torch.load(cfg.pretrained_checkpoint, map_location=self.device, weights_only=False)
            state = ckpt.get("model", ckpt)
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            print(f"[pretrained] caricato da {cfg.pretrained_checkpoint} "
                  f"(missing={len(missing)}, unexpected={len(unexpected)})")

        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.opt, mode="min", factor=0.5, patience=max(1, cfg.patience // 2), verbose=True
        )
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and self.device.type == "cuda")

        self.run_dir = Path(cfg.output_dir) / cfg.run_name
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        cfg.to_json(self.run_dir / "config.json")

        self.log_path = self.run_dir / "log.csv"
        self._log_fields = ["epoch", "train_loss", "val_loss", "lr", "time_s"]
        self._log_file = open(self.log_path, "a", newline="", encoding="utf-8")
        if self.log_path.stat().st_size == 0:
            w = csv.DictWriter(self._log_file, fieldnames=self._log_fields)
            w.writeheader()

        self.start_epoch = 1
        self.best_val = float("inf")
        self.patience_left = cfg.patience
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self.status = "idle"
        self.current_epoch = 0
        self.current_train_loss = 0.0
        self.current_val_loss = 0.0

        if cfg.resume_checkpoint:
            self._load_checkpoint(cfg.resume_checkpoint)

    @property
    def running(self) -> bool:
        return self.status == "running"

    def get_state(self) -> dict:
        return {
            "status": self.status,
            "name": self.cfg.run_name,
            "epoch": self.current_epoch,
            "epochs": self.cfg.epochs,
            "train_loss": self.current_train_loss,
            "val_loss": self.current_val_loss,
            "best_val": self.best_val,
        }

    def stop(self) -> bool:
        if not self.running:
            return False
        self._cancel.set()
        self.status = "stopping"
        return True

    def _load_checkpoint(self, path: str | Path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.opt.load_state_dict(ckpt["opt"])
        self.sched.load_state_dict(ckpt["sched"])
        self.start_epoch = int(ckpt.get("epoch", 0)) + 1
        self.best_val = float(ckpt.get("best_val", float("inf")))
        self.patience_left = int(ckpt.get("patience_left", self.cfg.patience))
        print(f"[ckpt] ripreso da {path} (epoca {self.start_epoch}, best_val={self.best_val:.4f})")

    def _save_checkpoint(self, epoch: int, val_loss: float, is_best: bool = False):
        ckpt = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "best_val": self.best_val,
            "patience_left": self.patience_left,
            "config": asdict(self.cfg),
        }
        path = self.ckpt_dir / f"epoch_{epoch:03d}.pt"
        torch.save(ckpt, path)
        if is_best:
            torch.save(ckpt, self.ckpt_dir / "best.pt")
            self.best_val = val_loss
            print(f"[ckpt] best salvato: {path} (val={val_loss:.4f})")
        elif epoch % self.cfg.save_every == 0:
            print(f"[ckpt] salvato: {path}")

    def _log(self, row: dict):
        w = csv.DictWriter(self._log_file, fieldnames=self._log_fields)
        w.writerow(row)
        self._log_file.flush()

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total = 0.0
        n = 0
        for batch in loader:
            mix_mag = batch["mix_mag"].unsqueeze(1).to(self.device)   # (B,1,F,T)
            target_mag = batch["target_mag"].to(self.device)          # (B,F,T)

            self.opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=self.scaler.is_enabled()):
                masks = self.model(mix_mag)                            # (B,num_stems,F,T)
                loss = separation_loss(masks, mix_mag.squeeze(1), target_mag, stem_idx=self.cfg.target_stem)

            self.scaler.scale(loss).backward()
            if self.cfg.clip_grad > 0:
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_grad)
            self.scaler.step(self.opt)
            self.scaler.update()

            total += loss.item()
            n += 1
        return total / max(1, n)

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> float:
        self.model.eval()
        total = 0.0
        n = 0
        for batch in loader:
            mix_mag = batch["mix_mag"].unsqueeze(1).to(self.device)
            target_mag = batch["target_mag"].to(self.device)
            with torch.cuda.amp.autocast(enabled=False):
                masks = self.model(mix_mag)
                loss = separation_loss(masks, mix_mag.squeeze(1), target_mag, stem_idx=self.cfg.target_stem)
            total += loss.item()
            n += 1
        return total / max(1, n)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader):
        self.status = "running"
        self._cancel.clear()
        t0 = time.time()
        try:
            for epoch in range(self.start_epoch, self.cfg.epochs + 1):
                if self._cancel.is_set():
                    self.status = "cancelled"
                    print("[annullato] training interrotto dall'utente.")
                    break
                et0 = time.time()
                train_loss = self._train_epoch(train_loader)
                val_loss = self._validate(val_loader)
                self.sched.step(val_loss)

                self.current_epoch = epoch
                self.current_train_loss = train_loss
                self.current_val_loss = val_loss

                is_best = val_loss < self.best_val
                if is_best:
                    self.patience_left = self.cfg.patience
                else:
                    self.patience_left -= 1

                self._save_checkpoint(epoch, val_loss, is_best=is_best)

                row = {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "lr": round(self.opt.param_groups[0]["lr"], 8),
                    "time_s": round(time.time() - et0, 2),
                }
                self._log(row)
                print(f"[ep {epoch:03d}/{self.cfg.epochs}] train={train_loss:.4f} val={val_loss:.4f} "
                      f"lr={row['lr']} best={self.best_val:.4f} {'BEST' if is_best else ''} "
                      f"({time.time()-et0:.1f}s)")

                if self.patience_left <= 0:
                    print(f"[early stop] nessuna miglioria per {self.cfg.patience} epoche.")
                    break

            if self.status != "cancelled":
                self.status = "done"
            print(f"[done] training completato in {time.time()-t0:.1f}s. Best val={self.best_val:.4f}")
            # copia automatica del modello migliore in models/separation per BlackBoneAI Cover
            try:
                best = self.ckpt_dir / "best.pt"
                if best.exists():
                    sep_models_dir = MODELS_DIR / "separation"
                    sep_models_dir.mkdir(parents=True, exist_ok=True)
                    dst = sep_models_dir / f"{self.cfg.run_name}.pt"
                    shutil.copyfile(best, dst)
                    print(f"[model] modello copiato in {dst}")
            except Exception as exc:
                print(f"[model] copia automatica fallita: {exc}")
        finally:
            self._log_file.close()


def build_loaders(cfg: TrainConfig, target_stem_idx: int = 0):
    train_ds = SeparationDataset(cfg.dataset_root, cfg, split="train", target_stem=target_stem_idx)
    val_ds = SeparationDataset(cfg.dataset_root, cfg, split="val", target_stem=target_stem_idx)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, collate_fn=collate_fn,
                              pin_memory=cfg.device == "cuda")
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, collate_fn=collate_fn,
                            pin_memory=cfg.device == "cuda")
    return train_loader, val_loader


# --------------------------------------------------------------------------- CLI

def _cmd_train(args):
    cfg = TrainConfig.from_json(args.config)
    if args.target_stem is not None:
        cfg.target_stem = args.target_stem
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.resume:
        cfg.resume_checkpoint = args.resume
    if args.pretrained_checkpoint:
        cfg.pretrained_checkpoint = args.pretrained_checkpoint
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.run_name:
        cfg.run_name = args.run_name

    print(f"[cfg] {cfg.run_name} | device={cfg.device} | stem={cfg.STEM_DIRS[cfg.target_stem] if hasattr(cfg, 'STEM_DIRS') else 'vocals'}")
    train_loader, val_loader = build_loaders(cfg, target_stem_idx=cfg.target_stem)
    trainer = SeparationTrainer(cfg)
    trainer.fit(train_loader, val_loader)


def _cmd_validate(args):
    cfg = TrainConfig.from_json(args.config)
    if args.target_stem is not None:
        cfg.target_stem = args.target_stem
    _, val_loader = build_loaders(cfg, target_stem_idx=cfg.target_stem)
    trainer = SeparationTrainer(cfg)
    trainer._load_checkpoint(args.checkpoint)
    val_loss = trainer._validate(val_loader)
    print(f"[val] loss={val_loss:.4f}")


def _cmd_dataset_info(args):
    root = Path(args.dataset)
    for split in ("train", "val"):
        mix_dir = root / split / "mix"
        if not mix_dir.exists():
            print(f"[info] {split}: cartella mix mancante")
            continue
        exts = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
        files = [f for f in mix_dir.iterdir() if f.is_file() and f.suffix.lower() in exts]
        print(f"[info] {split}: {len(files)} mix in {mix_dir}")


def main():
    p = argparse.ArgumentParser(description="Fine-tuning developer modelli di separazione sorgente.")
    sub = p.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Avvia il fine-tuning.")
    p_train.add_argument("--config", required=True, help="Percorso file JSON di configurazione.")
    p_train.add_argument("--target-stem", type=int, default=0, help="Indice stem target (0=vocals, 1=instrumental).")
    p_train.add_argument("--epochs", type=int, help="Override epoche.")
    p_train.add_argument("--batch-size", type=int, help="Override batch size.")
    p_train.add_argument("--lr", type=float, help="Override learning rate.")
    p_train.add_argument("--resume", help="Checkpoint da cui riprendere.")
    p_train.add_argument("--pretrained-checkpoint", help="Modello di partenza per fine-tuning (.pt).")
    p_train.add_argument("--output-dir", default="runs", help="Cartella output runs.")
    p_train.add_argument("--run-name", help="Nome della run.")
    p_train.set_defaults(func=_cmd_train)

    p_val = sub.add_parser("validate", help="Valuta un checkpoint.")
    p_val.add_argument("--config", required=True, help="File JSON di configurazione.")
    p_val.add_argument("--checkpoint", required=True, help="Percorso checkpoint .pt.")
    p_val.add_argument("--target-stem", type=int, default=0, help="Indice stem target.")
    p_val.set_defaults(func=_cmd_validate)

    p_info = sub.add_parser("dataset-info", help="Statistiche del dataset.")
    p_info.add_argument("--dataset", required=True, help="Cartella root del dataset.")
    p_info.set_defaults(func=_cmd_dataset_info)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
