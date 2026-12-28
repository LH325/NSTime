"""Training and evaluation adapted from CycleNet for NSTime."""
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from torch.optim import lr_scheduler

from data_provider.data_factory import data_provider
from models import NSTime
from utils.tools import EarlyStopping


class Exp_Main:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        self.model = NSTime.Model(args).float().to(self.device)
        self.criterion = nn.MSELoss()
        print(f"Using {self.device}")

    def _batch(self, batch):
        x, y, _, _, cycle = batch
        x = x.float().to(self.device)
        y = y.float()[:, -self.args.pred_len:, :].to(self.device)
        cycle = cycle.int().to(self.device)
        pred = self.model(x, cycle)[:, -self.args.pred_len:, :]
        return pred, y

    @torch.no_grad()
    def vali(self, loader):
        self.model.eval()
        losses = []
        for batch in loader:
            pred, y = self._batch(batch)
            losses.append(self.criterion(pred.cpu(), y.cpu()).item())
        self.model.train()
        return np.average(losses)

    def train(self, setting):
        args = self.args
        train_loader = data_provider(args, "train")
        val_loader = data_provider(args, "val")
        test_loader = data_provider(args, "test")
        path = Path(args.checkpoints) / setting
        path.mkdir(parents=True, exist_ok=True)
        stop = EarlyStopping(patience=args.patience, verbose=True)
        optimizer = optim.Adam(self.model.parameters(), lr=args.learning_rate)

        lr_scheduler.OneCycleLR(
            optimizer, steps_per_epoch=len(train_loader), pct_start=args.pct_start,
            epochs=args.train_epochs, max_lr=args.learning_rate,
        )
        for epoch in range(1, args.train_epochs + 1):
            self.model.train()
            losses = []
            for batch in train_loader:
                optimizer.zero_grad()
                pred, y = self._batch(batch)
                loss = self.criterion(pred, y)
                losses.append(loss.item())
                loss.backward()
                optimizer.step()

            val_loss = self.vali(val_loader)
            test_loss = self.vali(test_loader)
            print(f"Epoch {epoch} | train {np.average(losses):.7f} | "
                  f"validation {val_loss:.7f} | test {test_loss:.7f}")
            stop(val_loss, self.model, str(path))
            if stop.early_stop:
                print("Early stopping")
                break
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate * 0.5 ** (epoch - 1)

    @torch.no_grad()
    def test(self, setting):
        loader = data_provider(self.args, "test")
        checkpoint = Path(self.args.checkpoints) / setting / "checkpoint.pth"
        self.model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
        self.model.eval()
        preds, trues = [], []
        for batch in loader:
            pred, y = self._batch(batch)
            preds.append(pred.cpu().numpy())
            trues.append(y.cpu().numpy())
        error = np.concatenate(preds, axis=0) - np.concatenate(trues, axis=0)
        mse = np.mean(error ** 2)
        mae = np.mean(np.abs(error))
        metrics = f"mse:{mse}, mae:{mae}"
        print(metrics)
        with Path("result.txt").open("a", encoding="utf-8") as file:
            file.write(f"{setting}\n{metrics}\n\n")
        return mse, mae
