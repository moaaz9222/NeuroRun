"""Train-only spatial filters and covariance features for recorded motor imagery."""
from __future__ import annotations

import numpy as np
import pywt
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin


def covariances(x, shrinkage):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    cov = x @ x.swapaxes(-1, -2)
    trace = np.trace(cov, axis1=-2, axis2=-1)
    cov = cov / np.maximum(trace[..., None, None], 1e-30)
    channels = x.shape[-2]
    return (1 - shrinkage) * cov + shrinkage * np.eye(channels) / channels


def matrix_power(a, power):
    values, vectors = np.linalg.eigh(a)
    return (vectors * np.maximum(values, 1e-12) ** power) @ vectors.T


def matrix_log(a):
    values, vectors = np.linalg.eigh(a)
    return (vectors * np.log(np.maximum(values, 1e-12))) @ vectors.T


class SpatialFeatures(TransformerMixin, BaseEstimator):
    """Input [epochs, main+bank bands, EEG channels, past samples]."""

    def __init__(self, kind='fbcsp', components=4, shrinkage=0.1):
        self.kind = kind
        self.components = components
        self.shrinkage = shrinkage

    def _bands(self, x):
        if self.kind in ('csp', 'tangent'):
            return x[:, :1]
        if self.kind == 'fbcsp':
            return x[:, 1:]
        if self.kind == 'wavelet_csp':
            coefficients = pywt.wavedec(x[:, 0], 'db4', level=4, axis=-1)
            # Spatial filters learn from D4, D3, D2 separately; boundaries are past-only.
            return [coefficients[i] for i in (1, 2, 3)]
        raise ValueError('Unknown spatial feature kind')

    def fit(self, x, y):
        bands = self._bands(x)
        if self.kind == 'tangent':
            self.reference_ = covariances(bands[:, 0], self.shrinkage).mean(axis=0)
            self.whitener_ = matrix_power(self.reference_, -0.5)
            self.indices_ = np.triu_indices(self.reference_.shape[0])
            return self
        self.filters_ = []
        sources = bands if isinstance(bands, list) else np.moveaxis(bands, 1, 0)
        for band in sources:
            cov = covariances(band, self.shrinkage)
            left, right = cov[np.asarray(y) == 0].mean(0), cov[np.asarray(y) == 1].mean(0)
            _, vectors = eigh(left, left + right)
            count = min(self.components // 2, vectors.shape[1] // 2)
            indices = np.ravel(np.column_stack((np.arange(count),
                                                np.arange(vectors.shape[1]-1,
                                                          vectors.shape[1]-count-1,-1))))
            self.filters_.append(vectors[:, indices].T)
        return self

    def transform(self, x):
        bands = self._bands(x)
        if self.kind == 'tangent':
            cov = covariances(bands[:, 0], self.shrinkage)
            logs = np.asarray([matrix_log(self.whitener_ @ item @ self.whitener_) for item in cov])
            out = logs[:, self.indices_[0], self.indices_[1]].copy()
            out[:, self.indices_[0] != self.indices_[1]] *= np.sqrt(2)
            return out
        sources = bands if isinstance(bands, list) else np.moveaxis(bands, 1, 0)
        outputs = []
        for band, filters in zip(sources, self.filters_, strict=True):
            power = np.var(filters @ band, axis=-1)
            outputs.append(np.log(np.maximum(power, 1e-30)))
        return np.concatenate(outputs, axis=1)
