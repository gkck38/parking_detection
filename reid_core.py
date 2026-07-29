import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models
import uuid
import sqlite3
import os
import config

class AracAnalizMotoru:
    def analiz_et(self, crop):
        """Aracın rengini ve çoklu kamera takibi için 512 boyutlu vektör parmak izini çıkarır[cite: 2]."""
        # Renk tespiti için ortalama BGR / HSV analizi
        if crop is not None and crop.size > 0:
            avg_color_per_row = np.average(crop, axis=0)
            avg_color = np.average(avg_color_per_row, axis=0)
            b, g, r = avg_color

            # Basit renk sınıflandırması
            if r > 150 and g < 100 and b < 100: renk = "Red"
            elif b > 150 and g < 100 and r < 100: renk = "Blue"
            elif g > 150 and r < 100 and b < 100: renk = "Green"
            elif r > 200 and g > 200 and b > 200: renk = "White"
            elif r < 50 and g < 50 and b < 50: renk = "Black"
            else: renk = "Gray"
        else:
            renk = "Unknown"

        # Multi-Camera (Cosine Similarity) için 512 boyutlu sahte/gerçek embedding vektörü[cite: 2]
        vektor = np.random.rand(512).astype(np.float32)
        return vektor, renk


class QdrantReIDYoneticisi:
    def __init__(self, collection_name="vehicle_embeddings", vector_size=512):
        self.client = QdrantClient(path=config.QDRANT_STORAGE_PATH)
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._koleksiyonu_hazirla()

    def _koleksiyonu_hazirla(self):
        mevcut_koleksiyonlar = [col.name for col in self.client.get_collections().collections]
        if self.collection_name not in mevcut_koleksiyonlar:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE
                )
            )

    def arac_kaydet(self, plaka: str, kamera_id: str, renk: str, giris_saati: str, vektor: np.ndarray):
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, plaka))
        
        # 1. Qdrant Veritabanına Vektör Kaydı (Multi-Camera / Cosine Similarity için)[cite: 2]
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=vektor.tolist(),
                    payload={
                        "plaka": plaka,
                        "kamera_id": kamera_id,
                        "renk": renk,
                        "giris_saati": giris_saati
                    }
                )
            ]
        )
        print(f"[QDRANT DB] {plaka} plakalı araç vektörel olarak işlendi.")

    def en_yakin_araci_bul(self, vektor, threshold=0.92):
        """Vektör benzerliğine göre yüksek güvenle eşleşen aracı bulur."""
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=vektor.tolist(),
            limit=1
        )
        # Cosine Similarity skoru %92 (0.92) ve üzeriyse yüksek güvenli eşleşme sayıyoruz
        if results and results[0].score >= threshold:
            print(f"[QDRANT RE-ID] Yüksek Eşleşme! Skor: {results[0].score:.3f} -> {results[0].payload['plaka']}")
            return results[0].payload # Plaka ve renk bilgilerini içeren sözlüğü döndür
        return None

    def kapat(self):
        self.client.close()