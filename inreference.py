import torch, re, numpy as np
from torch import nn
import tkinter as tk
from tkinter import messagebox

MODEL_PATH = "lstm_model.pt"
MAX_LEN = 60

# ---------- Checkpoint yükle ----------
ckpt = torch.load(MODEL_PATH, map_location='cpu')
w2i = ckpt['w2i']
state = ckpt['state']

# ---------- Model Tanımı ----------
EMB_DIM = 300
HIDDEN = 128
vocab_size = len(w2i)

class BiLSTMAtt(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB_DIM, padding_idx=0)
        self.lstm = nn.LSTM(EMB_DIM, HIDDEN, batch_first=True, bidirectional=True)
        self.att = nn.Linear(HIDDEN * 2, 1)
        self.fc = nn.Linear(HIDDEN * 2, 1)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        a = torch.softmax(self.att(h).squeeze(-1), dim=1)
        v = (h * a.unsqueeze(-1)).sum(1)
        return torch.sigmoid(self.fc(v)).squeeze(1)

model = BiLSTMAtt()
model.load_state_dict(state)
model.eval()

# ---------- Temizleme + İndeksleme ----------
def clean(text: str):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+|\S+\.com', ' urltoken ', text)
    text = re.sub(r'\d+', ' numbertoken ', text)
    text = re.sub(r'[^a-zçğıöşü<>\s]', ' ', text)
    return text.split()

def tok2idx(tokens):
    idx = [w2i.get(t, 1) for t in tokens][:MAX_LEN]
    return idx + [0] * (MAX_LEN - len(idx))

# ---------- Tahmin Fonksiyonu ----------
def predict_sms():
    sms = entry.get("1.0", tk.END).strip()
    if not sms:
        messagebox.showwarning("Uyarı", "Lütfen bir SMS metni girin.")
        return
    x = torch.tensor([tok2idx(clean(sms))])
    p = model(x).item()
    sonuc = f"{'Spam' if p >= 0.5 else 'Normal'}  (p={p:.2f})"
    result_label.config(text=sonuc)

# ---------- Arayüz ----------
root = tk.Tk()
root.title("SMS Spam Sınıflandırıcı")

tk.Label(root, text="SMS Mesajınızı Girin:", font=("Arial", 12)).pack(pady=10)
entry = tk.Text(root, height=5, width=50)
entry.pack()

tk.Button(root, text="Tahmin Et", command=predict_sms, font=("Arial", 10)).pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 12, "bold"), fg="blue")
result_label.pack(pady=5)

root.mainloop()
