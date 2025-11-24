import matplotlib
matplotlib.use('Agg') # Arayüz gerektirmeyen arka plan motoru
import matplotlib.pyplot as plt
import torchvision
import random
import os

print("🖼️  Görselleştirme hazırlanıyor...")

# Veri setini yükle
dataset = torchvision.datasets.GTSRB(root='./data', split='train', download=False)

# Sınıf isimleri (Örnek)
classes = {
    0: 'Hız Limiti (20)', 1: 'Hız Limiti (30)', 4: 'Hız Limiti (70)',
    11: 'Öncelik Hakkı', 12: 'Anayol', 13: 'Yol Ver',
    14: 'Dur', 17: 'Girilmez', 18: 'Genel Dikkat', 
    33: 'Sağa Dönülmez', 35: 'Düz Gidiniz', 38: 'Sağından Gidiniz'
}

# Çizim alanını hazırla
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes = axes.ravel()

print(f"📊 Toplam Görüntü Sayısı: {len(dataset)}")

for i in range(6):
    idx = random.randint(0, len(dataset))
    img, label_id = dataset[idx]
    axes[i].imshow(img)
    label_name = classes.get(label_id, f"Sinif ID: {label_id}")
    axes[i].set_title(label_name)
    axes[i].axis('off')

plt.tight_layout()

# Pencere açmak yerine dosyaya kaydet
save_path = 'veri_ornekleri.png'
plt.savefig(save_path)
print(f"✅ Başarılı! '{save_path}' dosyası oluşturuldu.")
print("Dosyayı görmek için Finder'dan klasöre bakabilirsin.")