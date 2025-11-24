import torch
import torchvision
import os

# Verilerin ineceği klasör
root_dir = './data'

print("⬇️  GTSRB veri seti indiriliyor... (Yaklaşık 300-600 MB)")
print("Not: İnternet hızına göre 1-5 dakika sürebilir.")

# Eğitim (Train) setini indir
train_data = torchvision.datasets.GTSRB(
    root=root_dir,
    split='train',
    download=True,
    transform=None # Şimdilik ham halini indiriyoruz
)

# Test setini indir
test_data = torchvision.datasets.GTSRB(
    root=root_dir,
    split='test',
    download=True,
    transform=None
)

print("\n✅ İndirme Tamamlandı!")
print(f"📂 Kayıt yeri: {os.path.abspath(root_dir)}")
print(f"📊 Eğitim Görüntü Sayısı: {len(train_data)}")
print(f"📊 Test Görüntü Sayısı: {len(test_data)}")