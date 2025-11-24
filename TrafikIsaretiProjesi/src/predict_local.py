import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
from model import TrafficSignNet
import os

# --- AYARLAR ---
# Resim dosyasının adı (src klasörünün içinde olmalı)
IMAGE_PATH = "test_resmi.jpg"  
# Eğer png ise: "test_resmi.png" yap

# Cihaz ayarı
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# --- 1. MODELİ YÜKLE ---
# Model dosyasının yolunu kontrol et (aynı klasörde ise sadece ismi yeterli)
model_path = 'trafik_modeli.pth'
if not os.path.exists(model_path):
    print(f"⚠️ HATA: '{model_path}' dosyası bulunamadı!")
    exit()

model = TrafficSignNet(num_classes=43).to(device)
model.load_state_dict(torch.load(model_path, weights_only=True))
model.eval()

# --- 2. YEREL RESMİ AÇ VE İŞLE ---
if not os.path.exists(IMAGE_PATH):
    print(f"⚠️ HATA: '{IMAGE_PATH}' isimli resim src klasöründe yok!")
    print("Lütfen indirdiğin resmi kodun yanına taşı.")
    exit()

print(f"📂 Resim okunuyor: {IMAGE_PATH}")
img_pil = Image.open(IMAGE_PATH).convert('RGB')

# Modelin anlayacağı formata çevir (32x32 boyut, Normalize et)
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

img_tensor = transform(img_pil).unsqueeze(0).to(device) # Batch boyutu ekle

# --- 3. TAHMİN YAP ---
with torch.no_grad():
    output = model(img_tensor)
    _, predicted_idx = torch.max(output, 1)
    probability = torch.nn.functional.softmax(output, dim=1)[0] * 100

# Sınıf İsimleri (GTSRB Listesi)
classes = {
    0: 'Hız Limiti (20)', 1: 'Hız Limiti (30)', 2: 'Hız Limiti (50)', 
    3: 'Hız Limiti (60)', 4: 'Hız Limiti (70)', 5: 'Hız Limiti (80)',
    6: 'Hız Limiti Sonu (80)', 7: 'Hız Limiti (100)', 8: 'Hız Limiti (120)',
    9: 'Geçiş Yok', 10: 'Kamyon Giremez', 11: 'Öncelik Hakkı', 
    12: 'Anayol', 13: 'Yol Ver', 14: 'Dur', 15: 'Taşıt Giremez', 
    16: 'Kamyon Geçemez', 17: 'Girilmez (Tek Yön)', 18: 'Genel Dikkat', 
    19: 'Sola Tehlikeli Viraj', 20: 'Sağa Tehlikeli Viraj', 21: 'Çift Viraj', 
    22: 'Engebeli Yol', 23: 'Kaygan Yol', 24: 'Yol Daralması', 
    25: 'Yol Çalışması', 26: 'Trafik Işığı', 27: 'Yaya Geçidi', 
    28: 'Okul Geçidi', 29: 'Bisiklet Geçidi', 30: 'Buzlanma',
    31: 'Vahşi Hayvan', 32: 'Tüm Kısıtlamaların Sonu', 33: 'Sağa Dönülmez', 
    34: 'Sola Dönülmez', 35: 'Düz Gidiniz', 36: 'Düz veya Sağa', 
    37: 'Düz veya Sola', 38: 'Sağından Gidiniz', 39: 'Solundan Gidiniz', 
    40: 'Döner Kavşak', 41: 'Geçiş Serbest (Genel)', 42: 'Kamyon Geçiş Serbest'
}

predicted_label = classes.get(predicted_idx.item(), f"Sinif ID: {predicted_idx.item()}")
confidence = probability[predicted_idx].item()

# --- 4. SONUCU GÖSTER ---
plt.figure(figsize=(6, 6))
plt.imshow(img_pil)
plt.axis('off')
plt.title(f"Tahmin: {predicted_label}\nGüven: %{confidence:.2f}", fontsize=14, color='blue')
plt.show()

print("-" * 30)
print(f"🤖 MODELİN TAHMİNİ: {predicted_label}")
print(f"📊 Güven Oranı: %{confidence:.2f}")
print("-" * 30)