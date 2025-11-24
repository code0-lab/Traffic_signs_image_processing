import torch
import torch.nn as nn

class TrafficSignNet(nn.Module):
    def __init__(self, num_classes=43):
        super(TrafficSignNet, self).__init__()
        
        # --- 1. EVRIŞİM BLOĞU (Convolution) ---
        # Makaledeki Şekil 6'ya göre buradaki sayıları değiştirebiliriz.
        # Örnek: Conv2d(Giriş Kanalı, Çıkış Filtresi, Çekirdek Boyutu)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5) 
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2)

        # --- 2. EVRIŞİM BLOĞU ---
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        # --- 3. TAM BAĞLANTI (Fully Connected) ---
        # Flatten: Görüntüyü düz vektöre çevirir
        self.flatten = nn.Flatten()
        
        # Hesaplama: Giriş 32x32 -> Conv1(5x5) -> 28x28 -> Pool(2) -> 14x14
        # 14x14 -> Conv2(5x5) -> 10x10 -> Pool(2) -> 5x5
        # Çıkış: 64 filtre * 5 * 5 = 1600 nöron
        self.fc1 = nn.Linear(64 * 5 * 5, 256)
        self.relu3 = nn.ReLU()
        
        # ÇIKIŞ KATMANI (Sınıf sayısı kadar nöron: 43)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        # Verinin ağ içindeki yolculuğu
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return x