import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Dataset wrapper ----
class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ---- Vanilla RNN model ----
class RNNRegressor(nn.Module):
    def __init__(self, input_dim=1, hidden=64, layers=1, dropout=0.0):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_dim,
            hidden_size=hidden,
            num_layers=layers,
            nonlinearity="tanh",
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x: (B, L, 1)
        out, h_n = self.rnn(x)     # out: (B, L, hidden), h_n: (layers, B, hidden)
        last = h_n[-1]             # last layer final hidden: (B, hidden)
        return self.head(last)     # (B, 1)

# ---- Train / eval loops ----
def run_epoch(model, loader, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    loss_fn = nn.MSELoss()

    total_loss, n = 0.0, 0
    for Xb, yb in loader:
        Xb, yb = Xb.to(device), yb.to(device)

        pred = model(Xb)
        loss = loss_fn(pred, yb)

        if is_train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item() * len(Xb)
        n += len(Xb)

    return total_loss / max(n, 1)

def predict(model, loader):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for Xb, yb in loader:
            Xb = Xb.to(device)
            pred = model(Xb).cpu().numpy()
            preds.append(pred)
            trues.append(yb.numpy())
    return np.concatenate(preds).squeeze(), np.concatenate(trues).squeeze()


# assuming you already have: X_train, y_train, X_val, y_val, X_test, y_test (from your windowing)
train_loader = DataLoader(SeqDataset(X_train, y_train), batch_size=64, shuffle=False)
val_loader   = DataLoader(SeqDataset(X_val, y_val),     batch_size=64, shuffle=False)
test_loader  = DataLoader(SeqDataset(X_test, y_test),   batch_size=64, shuffle=False)

model = RNNRegressor(input_dim=1, hidden=64, layers=1).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

best_val = float("inf")
best_state = None

for epoch in range(1, 31):
    tr = run_epoch(model, train_loader, optimizer)
    va = run_epoch(model, val_loader)
    if va < best_val:
        best_val = va
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if epoch % 5 == 0 or epoch == 1:
        print(f"epoch {epoch:02d} | train MSE {tr:.5f} | val MSE {va:.5f}")

model.load_state_dict(best_state)

preds_scaled, y_scaled = predict(model, test_loader)
print("Test scaled RMSE:", math.sqrt(np.mean((preds_scaled - y_scaled) ** 2)))
