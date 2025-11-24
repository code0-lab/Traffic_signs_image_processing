import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from model import TrafficSignNet # Az önce yazdığımız modeli çağırıyoruz
import time

# --- AYARLAR ---
EPOCHS = 5          # Veri setini kaç tur döneceği
BATCH_SIZE = 64     # Her seferde işlenecek resim sayısı
LEARNING_RATE = 0.001

# --- 1. CİHAZ SEÇİMİ (Apple Silicon Hızlandırma) ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("🚀 Eğitim Apple M1/M2/M3 GPU (MPS) üzerinde yapılacak!")
else:
    device = torch.device("cpu")
    print("⚠️ MPS bulunamadı, CPU kullanılıyor (Yavaş olabilir).")

# --- 2. VERİ HAZIRLIĞI ---
# Görüntüleri modele uygun hale getir (Boyutlandırma ve Tensör'e çevirme)
transform = transforms.Compose([
    transforms.Resize((32, 32)), # Standart boyut
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)) # Renkleri -1 ile 1 arasına çek
])

print("📦 Veri yükleniyor...")
train_data = torchvision.datasets.GTSRB(root='../data', split='train', download=False, transform=transform)
train_loader = torch.utils.data.DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)

# --- 3. MODELİ KUR ---
model = TrafficSignNet(num_classes=43).to(device) # Modeli GPU'ya gönder

# Hata ve Optimizasyon Fonksiyonları
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 4. EĞİTİMİ BAŞLAT ---
print(f"🔥 Eğitim başlıyor! Toplam {EPOCHS} tur (Epoch) sürecek.")
start_time = time.time()

for epoch in range(EPOCHS):
    running_loss = 0.0
    correct = 0
    total = 0
    
    for i, data in enumerate(train_loader, 0):
        # Veriyi GPU'ya gönder
        inputs, labels = data[0].to(device), data[1].to(device)

        # Gradyanları sıfırla
        optimizer.zero_grad()

        # İleri yayılım (Tahmin yap)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # Geri yayılım (Öğren)
        loss.backward()
        optimizer.step()

        # İstatistik
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        if i % 100 == 99:    # Her 100 batch'te bir durum yazdır
            print(f'[Epoch {epoch + 1}, Batch {i + 1}] Kayıp: {running_loss / 100:.3f} | Doğruluk: {100 * correct / total:.2f}%')
            running_loss = 0.0

print("✅ Eğitim Tamamlandı!")
print(f"⏱️ Toplam Süre: {(time.time() - start_time) / 60:.2f} dakika")

# Modeli kaydet
torch.save(model.state_dict(), 'trafik_modeli.pth')
print("💾 Model 'trafik_modeli.pth' olarak kaydedildi.")