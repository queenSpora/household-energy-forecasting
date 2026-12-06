"""Part 7: zero-shot forecasts from a time-series foundation model (Chronos-Bolt, Amazon).

Chronos models are pre-trained on a large collection of public time series and forecast a new
series without any training on it ("zero-shot"). Chronos-Bolt is the faster version; it
returns quantiles, which give a prediction interval. It runs locally (no API key) on CPU or GPU.
Reference: Ansari et al. (2024), "Chronos: Learning the Language of Time Series", TMLR.
"""
import numpy as np
import pandas as pd

import config
from evaluation import forecast_frame, history_before, target_window


def load_chronos(model_id: str = config.CHRONOS_MODEL):
    """Load the pre-trained pipeline (downloaded from Hugging Face on first use)."""
    import torch
    from chronos import BaseChronosPipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {model_id} on {device} ...")
    return BaseChronosPipeline.from_pretrained(model_id, device_map=device,
                                               torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32)


def chronos_forecasts(series: pd.Series, origins, pipeline=None, horizon: int = config.HORIZON,
                      context_hours: int = config.CHRONOS_CONTEXT_HOURS,
                      quantiles=config.CHRONOS_QUANTILES, name: str = "Chronos-Bolt") -> pd.DataFrame:
    """Median forecast and the 10%-90% quantile band for each origin.

    Only the target history is given (univariate): the model never sees covariates or test data.
    """
    import torch
    pipeline = pipeline or load_chronos()
    contexts = [torch.tensor(history_before(series, o).iloc[-context_hours:].to_numpy(), dtype=torch.float32)
                for o in origins]
    q, _ = pipeline.predict_quantiles(contexts, prediction_length=horizon, quantile_levels=list(quantiles))
    q = q.float().cpu().numpy()                      # shape: (origins, horizon, quantiles)
    lo, mid, hi = quantiles.index(0.1), quantiles.index(0.5), quantiles.index(0.9)
    frames = [forecast_frame(name, o, target_window(series, o, horizon), q[i, :, mid], q[i, :, lo], q[i, :, hi])
              for i, o in enumerate(origins)]
    return pd.concat(frames, ignore_index=True)
