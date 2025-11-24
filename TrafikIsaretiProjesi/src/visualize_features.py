import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import random
from model import TrafficSignNet # Model mimarimizi çağırıyoruz

# --- AYARLAR ---
# Cihaz Seçimi
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

# --- 1. VERİ HAZIRLIĞI ---
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Test veri setinden rastgele bir görüntü alalım
test_data = torchvision.datasets.GTSRB(root='../data', split='test', download=False, transform=transform)
random_idx = random.randint(0, len(test_data) - 1)
sample_image, sample_label = test_data[random_idx]

# Orijinal görüntüyü normalize etmeden yükle (görselleştirme için)
original_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])
original_test_data = torchvision.datasets.GTSRB(root='../data', split='test', download=False, transform=original_transform)
original_image, _ = original_test_data[random_idx]

# Sınıf isimleri (örnek, tam liste makaleden alınmalı)
classes = {
    0: 'Hız Limiti (20)', 1: 'Hız Limiti (30)', 4: 'Hız Limiti (70)',
    11: 'Öncelik Hakkı', 12: 'Anayol', 13: 'Yol Ver',
    14: 'Dur', 17: 'Girilmez', 18: 'Genel Dikkat', 
    33: 'Sağa Dönülmez', 35: 'Düz Gidiniz', 38: 'Sağından Gidiniz'
}
label_name = classes.get(sample_label, f"Sinif ID: {sample_label}")

# --- 2. KAYDEDİLEN MODELİ YÜKLE ---
model = TrafficSignNet(num_classes=43).to(device)
model.load_state_dict(torch.load('trafik_modeli.pth', weights_only=True))
model.eval() # Modeli test moduna al

print(f"🔍 Seçilen Görüntü: {label_name}")

# --- 3. ÖZELLİK HARİTALARINI ÇIKAR ---
# Modeli ara katmandan kesmek için hook kullanabiliriz veya forward metodunu değiştirebiliriz.
# Daha basit bir yol: Sadece conv1'den sonraki çıktıyı alalım.
with torch.no_grad():
    input_batch = sample_image.unsqueeze(0).to(device) # Batch boyutu ekle
    # Sadece ilk evrişim katmanının (conv1) çıktısını alıyoruz
    features = model.conv1(input_batch)
    features = model.relu1(features) # relu'dan geçir

# Özellik haritalarını CPU'ya ve numpy'a çevir
features = features.squeeze(0).cpu().numpy() # Batch boyutunu kaldır

# --- 4. GÖRSELLEŞTİR ---
num_features = features.shape[0] # Kaç tane özellik haritası var (32 adet)
print(f"Toplam {num_features} adet özellik haritası bulundu.")

# Orijinal görüntüyü ve özellik haritalarını yan yana göster
fig = plt.figure(figsize=(16, 10))

# Orijinal Görüntü
ax_orig = fig.add_subplot(4, 8, 1) # 4 satır, 8 sütunluk ızgarada 1. konum
ax_orig.imshow(original_image.permute(1, 2, 0).cpu().numpy()) # (C, H, W) -> (H, W, C)
ax_orig.set_title(f"Orijinal: {label_name}")
ax_orig.axis('off')

# Özellik Haritaları
for i in range(min(num_features, 31)): # İlk 31 tanesini gösterelim (1 orijinal + 31 harita = 32)
    ax = fig.add_subplot(4, 8, i + 2) # 2. konumdan başla
    ax.imshow(features[i], cmap='gray') # Her haritayı gri tonlamalı göster
    ax.set_title(f"Filtre {i+1}", fontsize=8)
    ax.axis('off')

plt.tight_layout()
save_path = 'feature_maps.png'
plt.savefig(save_path)
print(f"✅ Özellik haritaları '{save_path}' olarak kaydedildi.")