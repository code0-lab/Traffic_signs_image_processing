import torch
import torchvision
import torchvision.transforms as transforms
from model import TrafficSignNet

# --- AYARLAR ---
BATCH_SIZE = 64

# Cihaz Seçimi
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

# --- 1. VERİ HAZIRLIĞI (TEST SETİ) ---
# Veri yolu düzeltmesi: ../data
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

print("📦 Test verisi yükleniyor...")
# Dikkat: split='test' kullanıyoruz
test_data = torchvision.datasets.GTSRB(root='../data', split='test', download=True, transform=transform)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

# --- 2. KAYDEDİLEN MODELİ YÜKLE ---
model = TrafficSignNet(num_classes=43).to(device)
model.load_state_dict(torch.load('trafik_modeli.pth', weights_only=True))
model.eval() # Modeli test moduna al (Dropout vb. kapanır)

print("🔍 Model test ediliyor...")

# --- 3. TEST DÖNGÜSÜ ---
correct = 0
total = 0

# Gradyan hesaplamayı kapat (Hafıza tasarrufu ve hız için)
with torch.no_grad():
    for data in test_loader:
        images, labels = data[0].to(device), data[1].to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print("-" * 30)
print(f"🏆 TEST SONUCU (Tablo 3 Verisi)")
print(f"Test edilen görüntü sayısı: {total}")
print(f"Doğru tahmin sayısı: {correct}")
print(f"✅ GENEL DOĞRULUK (ACCURACY): %{accuracy:.2f}")
print("-" * 30)