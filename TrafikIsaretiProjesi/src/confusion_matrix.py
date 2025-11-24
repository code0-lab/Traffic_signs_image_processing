import torch
import torchvision
import torchvision.transforms as transforms
from model import TrafficSignNet
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

# --- AYARLAR ---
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

print("📦 Test verisi hazırlanıyor...")
test_data = torchvision.datasets.GTSRB(root='../data', split='test', download=False, transform=transform)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=64, shuffle=False)

# --- 2. MODELİ YÜKLE ---
model = TrafficSignNet(num_classes=43).to(device)
model.load_state_dict(torch.load('trafik_modeli.pth', weights_only=True))
model.eval()

# --- 3. TAHMİNLERİ TOPLA ---
y_pred = [] # Modelin tahminleri
y_true = [] # Gerçek etiketler

print("🔍 Analiz yapılıyor (Bu biraz sürebilir)...")

with torch.no_grad():
    for data in test_loader:
        images, labels = data[0].to(device), data[1].to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        
        # Sonuçları listeye ekle (CPU'ya çekerek)
        y_pred.extend(predicted.cpu().numpy())
        y_true.extend(labels.cpu().numpy())

# --- 4. MATRİSİ ÇİZ ---
print("📊 Grafik çiziliyor...")

# Karışıklık matrisini hesapla
cm = confusion_matrix(y_true, y_pred)

# Grafiği oluştur (Heatmap)
plt.figure(figsize=(20, 20))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Traffic Sign Recognition - Confusion Matrix', fontsize=20)
plt.xlabel('Tahmin Edilen (Predicted)', fontsize=15)
plt.ylabel('Gerçek (Actual)', fontsize=15)

plt.tight_layout()
plt.savefig('confusion_matrix_result.png')
print("✅ Matris kaydedildi: confusion_matrix_result.png")
print("İpucu: Köşegen (Diagonal) üzerindeki koyu renkler DOĞRU tahminleri gösterir.")
print("Köşegen dışındaki sayılar modelin HATALARIDIR.")