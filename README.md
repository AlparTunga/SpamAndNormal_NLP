# 📱 Türkçe SMS Spam Sınıflandırma | Turkish SMS Spam Classification

Bu proje, Türkçe SMS mesajlarını **Spam / Normal** olarak sınıflandırmak için geliştirilmiştir.  
Model, **BiLSTM + Attention** mimarisiyle **PyTorch** kullanılarak eğitilmiştir ve  
sonrasında **Tkinter GUI** ile kullanıcı arayüzü üzerinden test edilebilir.

---

## 🇹🇷 Özellikler (Features)
- **Model:** BiLSTM + Attention (ikili sınıflandırma)  
- **Kütüphaneler:** PyTorch, pandas, numpy, tqdm  
- **Dil:** Türkçe (opsiyonel fastText gömme desteği)  
- **Arayüz:** Tkinter GUI – kolay test imkanı  
- **Veri Seti:** Türkçe SMS mesajları (`Spam` / `Normal` etiketli)

---

## 📂 Dosya Yapısı (Project Structure)
├── TurkishSMSCollection_augmented_v2.csv # Veri seti
├── prepare_dl.py # Veri hazırlama
├── smsmodel.py # Model eğitimi
├── lstm_model.pt # Kayıtlı model
└── inreference.py # GUI ile tahmin

yaml
Copy code

---

## ⚙️ Kurulum (Setup)

pip install torch pandas numpy tqdm
python prepare_dl.py
python smsmodel.py
python inreference.py
Eğer cc.tr.300.vec (Türkçe fastText embedding) dosyan varsa, kök klasöre ekleyebilirsin.
Model bunu otomatik olarak yükleyecektir.

🧠 Model Özeti (Model Summary)
Embedding: 300 boyutlu, rastgele veya fastText tabanlı

Katmanlar: BiLSTM (128 gizli birim), Attention, Linear

Kayıp Fonksiyonu: Binary CrossEntropy

Optimizer: Adam

Değerlendirme: Precision, Recall, F1-score

🖥️ GUI Kullanımı (Using the GUI)
bash
Copy code
python inreference.py
Metni yaz → Tahmin Et butonuna tıkla → Model sonucu gösterir:
✅ Normal veya 🚫 Spam

---------------------------------------------------------------------------------------------

# 📱 Turkish SMS Spam Classification

This project classifies **Turkish SMS messages** as **Spam** or **Normal** using a **BiLSTM + Attention** model built with **PyTorch**.  
A simple **Tkinter GUI** is included for easy message testing after training.

---

## 🚀 Features
- **Model:** BiLSTM + Attention (binary classification)  
- **Libraries:** PyTorch, pandas, numpy, tqdm  
- **Language:** Turkish (supports optional fastText embeddings)  
- **Interface:** Tkinter GUI for real-time predictions  
- **Dataset:** Turkish SMS messages labeled as Spam / Normal  

---

## 📁 Project Structure
├── TurkishSMSCollection_augmented_v2.csv # Dataset
├── prepare_dl.py # Data preprocessing
├── smsmodel.py # Model training
├── lstm_model.pt # Saved model
└── inreference.py # GUI prediction app

yaml
Copy code

---

## ⚙️ Setup

pip install torch pandas numpy tqdm
python prepare_dl.py
python smsmodel.py
python inreference.py
Optional: Add cc.tr.300.vec (Turkish fastText embedding) to the root directory.
The model will automatically load it if available.

🧠 Model Summary
Embedding: 300-dimensional, random or fastText

Layers: BiLSTM (128 hidden units), Attention, Linear

Loss Function: Binary CrossEntropy

Optimizer: Adam

Metrics: Precision, Recall, F1-score

🖥️ Using the GUI
bash
Copy code
python inreference.py
Type your SMS → click Predict → see result:
✅ Normal or 🚫 Spam
