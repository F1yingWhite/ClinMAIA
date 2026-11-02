import numpy as np

from clinmaia.models.asphyxia.features import FEATURES


def context(raw):
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[1] < len(FEATURES):
        raise ValueError("Clinical view does not contain the 110 ordered base features")
    static = raw[:, :4]
    vc = np.column_stack(
        [raw[:, FEATURES.index(k + "_count")] for k in ["sbp", "dbp", "pulse", "respiration", "temperature"]]
    )
    lc = np.column_stack(
        [raw[:, FEATURES.index(k + "_count")] for k in ["cervical_dilation_cm", "fetal_head_descent_station"]]
    )
    vobs = vc > 0
    lobs = lc > 0
    ga = np.isfinite(static[:, 1])
    return np.column_stack(
        [
            np.isfinite(static),
            vobs,
            lobs,
            np.isfinite(raw[:, 110:]).any(1),
            np.log1p(vc.mean(1)) / 4,
            np.log1p(lc.mean(1)) / 4,
            vobs.any(1) & (vc.max(1) <= 1),
            ga & vobs.any(1),
        ]
    ).astype(np.float32)
