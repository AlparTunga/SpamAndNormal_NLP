
import os, re, hashlib, numpy as np, pandas as pd, torch
import torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==================  Hiperparametreler ==================
EMB_DIM       = 300          
HIDDEN_DIM    = 128
EPOCHS        = 6
BATCH_SIZE    = 64
LR            = 1e-3
MAX_LEN       = 60
DEVICE        = 'cuda' if torch.cuda.is_available() else 'cpu'
VEC_FILE      = 'cc.tr.300.vec'     

# ================== Veri Hazırlığı =====================
CSV_SPLIT = 'sms_dl_split.csv'       # prepare_dl.py çıktısı
if not os.path.isfile(CSV_SPLIT):
    raise FileNotFoundError(
        f"{CSV_SPLIT} yok. Önce prepare_dl.py çalıştır.")

df = pd.read_csv(CSV_SPLIT)
def clean(text: str):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+|\S+\.com', ' urltoken ', text)
    text = re.sub(r'\d+', ' numbertoken ', text)
    text = re.sub(r'[^a-zçğıöşü<>\s]', ' ', text)
    return text.split()

df['tokens'] = df['Message'].apply(clean)

# ---- Vocab ----
freq = {}
for toks in df['tokens']:
    for t in toks: freq[t] = freq.get(t, 0) + 1
vocab = ['<PAD>', '<UNK>'] + [w for w,c in sorted(freq.items(), key=lambda x:-x[1]) if c >= 3]
w2i = {w:i for i,w in enumerate(vocab)}

def tok2idx(tokens):
    idx = [w2i.get(t,1) for t in tokens][:MAX_LEN]
    return idx + [0]*(MAX_LEN - len(idx))

df['idx'] = df['tokens'].apply(tok2idx)

class SMSDataset(Dataset):
    def __init__(self, split):
        sub = df[df.split==split]
        self.x = sub['idx'].tolist()
        self.y = sub['label'].tolist()
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return torch.tensor(self.x[i]), torch.tensor(self.y[i], dtype=torch.float32)

train_loader = DataLoader(SMSDataset('train'), BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(SMSDataset('valid'), BATCH_SIZE)

# ==================  Embedding Matrisi ==================
vocab_size = len(vocab)
rng = np.random.default_rng(seed=42)
weights = rng.normal(scale=0.6, size=(vocab_size, EMB_DIM)).astype('float32')

if os.path.isfile(VEC_FILE):
    try:
        from gensim.models.keyedvectors import KeyedVectors
        print(" fastText bulunuyor, yükleniyor…")
        ft = KeyedVectors.load_word2vec_format(VEC_FILE, binary=False)
        hit = 0
        for w, i in w2i.items():
            if w in ft:
                weights[i] = ft[w]
                hit += 1
        print(f"  • {hit}/{vocab_size} kelime fastText’ten bulundu.")
    except Exception as e:
        print(f" fastText okunamadı ({e}). Rastgele embedding ile devam.")
else:
    print(" fastText dosyası yok, rastgele embedding kullanılıyor.")

weights = torch.tensor(weights)

# ==================  Model ==============================
class BiLSTMAtt(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(weights, freeze=False, padding_idx=0)
        self.lstm = nn.LSTM(EMB_DIM, HIDDEN_DIM, batch_first=True,
                            bidirectional=True)
        self.att  = nn.Linear(HIDDEN_DIM*2, 1)
        self.fc   = nn.Linear(HIDDEN_DIM*2, 1)
    def forward(self, x):
        e = self.emb(x)                    
        h, _ = self.lstm(e)                
        a = torch.softmax(self.att(h).squeeze(-1), dim=1)  
        v = (h * a.unsqueeze(-1)).sum(1)   
        return torch.sigmoid(self.fc(v)).squeeze(1)

model = BiLSTMAtt().to(DEVICE)
opt   = optim.Adam(model.parameters(), lr=LR)
criterion = nn.BCELoss()

# ================== Eğitim Döngüsü =====================
best_f1, patience = 0.0, 0
for epoch in range(1, EPOCHS+1):
    # ---- train ----
    model.train(); total = 0
    for x, y in tqdm(train_loader, desc=f"Epoch {epoch}", ncols=70):
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        p = model(x)
        loss = criterion(p, y)
        loss.backward()
        opt.step()
        total += loss.item() * x.size(0)
    print(f"  Train loss: {total/len(train_loader.dataset):.4f}")

    # ---- valid ----
    model.eval(); preds, targets = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(DEVICE)
            preds += model(x).cpu().tolist()
            targets += y.tolist()
    preds = np.array(preds); targets = np.array(targets)
    pred_lbl = (preds >= 0.5).astype(int)
    tp = ((pred_lbl==1)&(targets==1)).sum()
    fp = ((pred_lbl==1)&(targets==0)).sum()
    fn = ((pred_lbl==0)&(targets==1)).sum()
    prec = tp / (tp+fp+1e-6); rec = tp/(tp+fn+1e-6)
    f1   = 2*prec*rec/(prec+rec+1e-6)
    print(f"  Val  P={prec:.3f} R={rec:.3f} F1={f1:.3f}")

    # ---- early stop ----
    if f1 > best_f1 + 1e-4:
        best_f1 = f1; patience = 0
        torch.save({'state':model.state_dict(), 'w2i':w2i}, 'lstm_model.pt')
        print("  ↳ Yeni en iyi model kaydedildi.")
    else:
        patience += 1
        if patience >= 2:
            print("  ↳ Early stopping.")
            break

print(f"En iyi F1: {best_f1:.3f}")
