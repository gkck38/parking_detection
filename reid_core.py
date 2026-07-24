"""
DOĞRULUK ODAKLI QDRANT VERİTABANI YÖNETİMİ
Aracın matematiksel vektörü, rengi ve giriş saati plaka ID'siyle Qdrant'ta tutulur.
"""
import uuid
import cv2
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
import config

class AracAnalizMotoru:
    def analiz_et(self, arac_goruntusu: np.ndarray):
        if arac_goruntusu is None or arac_goruntusu.size == 0:
            return np.zeros(config.VECTOR_SIZE, dtype=np.float32), "Unknown"

        # Işık değişimlerinden etkilenmemek için HSV uzayına geçiş yapılır[cite: 18]
        hsv_goruntu = cv2.cvtColor(arac_goruntusu, cv2.COLOR_BGR2HSV)
        
        # 1. Matematiksel Vektör (Qdrant Cosine Similarity için)[cite: 18]
        histogram = cv2.calcHist(
            [hsv_goruntu], channels=[0, 1], mask=None,
            histSize=[config.HUE_BINS, config.SATURATION_BINS],
            ranges=[0, 180, 0, 256],
        )
        cv2.normalize(histogram, histogram, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        vektor = histogram.flatten().astype(np.float32)

        # 2. İnsan Okunabilir Renk
        hue_kanali = hsv_goruntu[:, :, 0]
        ortalama_hue = np.median(hue_kanali)

        if 0 <= ortalama_hue <= 10 or 160 <= ortalama_hue <= 180:
            renk_metni = "Red"
        elif 11 <= ortalama_hue <= 35:
            renk_metni = "Yellow"
        elif 36 <= ortalama_hue <= 85:
            renk_metni = "Green"
        elif 86 <= ortalama_hue <= 130:
            renk_metni = "Blue"
        elif 131 <= ortalama_hue <= 159:
            renk_metni = "Purple"
        else:
            renk_metni = "Gray/Unknown"

        return vektor, renk_metni

class QdrantReIDYoneticisi:
    def __init__(self):
        self.client = QdrantClient(path=config.QDRANT_STORAGE_PATH)
        self._koleksiyonu_hazirla()

    def _koleksiyonu_hazirla(self):
        mevcut = [c.name for c in self.client.get_collections().collections]
        if config.COLLECTION_NAME not in mevcut:
            self.client.create_collection(
                collection_name=config.COLLECTION_NAME,
                vectors_config=qmodels.VectorParams(
                    size=config.VECTOR_SIZE, distance=qmodels.Distance.COSINE
                ),
            )

    def _nokta_id_uret(self, plaka_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, str(plaka_id)))

    def arac_kaydet(self, plaka: str, kamera_id: str, renk: str, vektor: np.ndarray, giris_saati: float):
        if not plaka or plaka == "Unknown":
            return 

        self.client.upsert(
            collection_name=config.COLLECTION_NAME,
            points=[
                qmodels.PointStruct(
                    id=self._nokta_id_uret(plaka),
                    vector=vektor.tolist(),
                    payload={
                        "plaka_id": plaka,
                        "kamera_id": kamera_id,
                        "arac_rengi": renk,
                        "giris_saati": giris_saati,
                    },
                )
            ],
        )

    def kapat(self):
        # Qdrant arka plan iş parçacıklarını güvenli şekilde sonlandırır (msvcrt hatasını çözer).
        try:
            self.client.close()
        except:
            pass