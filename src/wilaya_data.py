"""Approximate centroids for the 58 Algerian wilayas.

Used by:
 - `src.generate_data` to place payer home locations and transaction coordinates;
 - `src.features` to compute distance from each payer's home wilaya.

These are approximate values compiled from public knowledge. They are NOT
authoritative. They exist only to give the synthetic dataset plausible
coordinates. Treat them as calibration constants, not official gazetteer data.
"""
from __future__ import annotations

import math


WILAYA_CENTROIDS: dict[str, tuple[float, float]] = {
    "Adrar": (27.87, -0.29),
    "Chlef": (36.17, 1.33),
    "Laghouat": (33.80, 2.86),
    "Oum El Bouaghi": (35.87, 7.11),
    "Batna": (35.56, 6.17),
    "Bejaia": (36.75, 5.07),
    "Biskra": (34.85, 5.73),
    "Bechar": (31.62, -2.22),
    "Blida": (36.47, 2.83),
    "Bouira": (36.37, 3.90),
    "Tamanrasset": (22.79, 5.52),
    "Tébessa": (35.40, 8.12),
    "Tlemcen": (34.88, -1.32),
    "Tiaret": (35.37, 1.32),
    "Tizi Ouzou": (36.72, 4.05),
    "Alger": (36.75, 3.06),
    "Djelfa": (34.67, 3.25),
    "Jijel": (36.82, 5.77),
    "Sétif": (36.19, 5.41),
    "Saida": (34.84, 0.15),
    "Skikda": (36.88, 6.91),
    "Sidi Bel Abbes": (35.19, -0.63),
    "Annaba": (36.90, 7.77),
    "Guelma": (36.47, 7.43),
    "Constantine": (36.37, 6.61),
    "Médéa": (36.27, 2.75),
    "Mostaganem": (35.93, 0.09),
    "Msila": (35.70, 4.54),
    "Mascara": (35.40, 0.14),
    "Ouargla": (31.95, 5.33),
    "Oran": (35.70, -0.63),
    "El Bayadh": (33.68, 1.02),
    "Illizi": (26.49, 8.47),
    "Bordj Bou Arreridj": (36.07, 4.76),
    "Boumerdes": (36.77, 3.48),
    "El Tarf": (36.77, 8.31),
    "Tindouf": (27.67, -8.15),
    "Tissemsilt": (35.60, 1.81),
    "El Oued": (33.37, 6.87),
    "Khenchela": (35.44, 7.14),
    "Souk Ahras": (36.29, 7.95),
    "Tipaza": (36.59, 2.45),
    "Mila": (36.45, 6.26),
    "Ain Defla": (36.26, 1.97),
    "Naama": (33.27, -0.31),
    "Ain Temouchent": (35.30, -1.14),
    "Ghardaia": (32.49, 3.67),
    "Relizane": (35.74, 0.56),
    "Timimoun": (29.26, 0.23),
    "Bordj Badji Mokhtar": (21.33, 0.95),
    "Ouled Djellal": (34.42, 5.08),
    "Beni Abbes": (30.13, -2.17),
    "In Salah": (27.20, 2.47),
    "In Guezzam": (19.56, 5.78),
    "Touggourt": (33.11, 6.07),
    "Djanet": (24.55, 9.49),
    "El Megaier": (33.95, 5.92),
    "El Meniaa": (30.58, 2.88),
}


_EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two (lat, lon) pairs in degrees."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    c = 2.0 * math.asin(min(1.0, math.sqrt(a)))
    return _EARTH_RADIUS_KM * c


def centroid_or_nan(wilaya: str) -> tuple[float, float]:
    """Return the centroid for a wilaya, or (nan, nan) if unknown (synthetic-safe)."""
    coords = WILAYA_CENTROIDS.get(wilaya)
    if coords is None:
        return (float("nan"), float("nan"))
    return coords
