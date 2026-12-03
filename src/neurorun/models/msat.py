"""NeuroMSAT-v1: multiscale EEG convolution, attention/TCN and learned log variance.

Random initialization only. This project design combines established EEGNet,
ATCNet, TCN and band-power ideas; it does not establish research novelty.
References: 10.1088/1741-2552/aace8c; 10.1109/TII.2022.3197419.
No published weights or session-E files are read by this module.
"""
from functools import lru_cache

import numpy as np

from neurorun.models.fusion import check_epochs, tensorflow_runtime

ARCHITECTURE = "NeuroMSAT-v1"
CANDIDATES = ("msat", "power")


def run_split(groups, validation_run):
    groups = np.asarray(groups)
    if set(groups) != set(range(1, 7)) or validation_run not in range(1, 7):
        raise ValueError("Six T runs and a validation run in 1..6 are required")
    return np.flatnonzero(groups != validation_run), np.flatnonzero(groups == validation_run)


class MSATNormalizer:
    """Per-channel mean and scale fitted to training windows only, without CAR/DWT.

    Keeping the original broadband window lets the multiscale filters learn the
    representation. No statistics are estimated from a transformed held-out batch.
    """
    def fit(self, epochs):
        x = check_epochs(epochs)
        self.mean = x.mean(axis=(0, 2), dtype=np.float64)[:, None]
        self.scale = np.maximum(x.std(axis=(0, 2), dtype=np.float64)[:, None], 1e-6)
        return self

    def transform(self, epochs):
        x = check_epochs(epochs)
        normalized = ((x - self.mean) / self.scale).astype(np.float32)
        return {"temporal": normalized.transpose(0, 2, 1)[..., None]}

    def save(self, path):
        np.savez_compressed(path, mean=self.mean, scale=self.scale)

    @classmethod
    def load(cls, path):
        result = cls()
        with np.load(path, allow_pickle=False) as arrays:
            result.mean, result.scale = arrays["mean"], arrays["scale"]
        for value in (result.mean, result.scale):
            if value.shape != (22, 1) or not np.isfinite(value).all():
                raise ValueError("Invalid MSAT normalization state")
        if (result.scale <= 0).any():
            raise ValueError("Nonpositive MSAT normalization scale")
        return result


@lru_cache(maxsize=1)
def log_variance_layer():
    tf = tensorflow_runtime()

    @tf.keras.utils.register_keras_serializable(package="NeuroRun")
    class LogVariancePooling(tf.keras.layers.Layer):
        def call(self, inputs):
            return tf.math.log(tf.clip_by_value(tf.math.reduce_variance(inputs, axis=1), 1e-6, 1e6))

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[-1])

    return LogVariancePooling


def build_model(candidate="msat", seed=42):
    if candidate not in CANDIDATES:
        raise ValueError("Unknown MSAT candidate")
    tf = tensorflow_runtime()
    tf.keras.utils.set_random_seed(seed)
    layer = tf.keras.layers
    l2 = tf.keras.regularizers.l2(1e-4)
    inputs = layer.Input((1125, 22, 1), name="temporal")
    x = layer.GaussianNoise(0.025, name="training_noise")(inputs)
    scales = [layer.Conv2D(8, (kernel, 1), padding="same", use_bias=False,
              kernel_regularizer=l2, name=f"temporal_scale_{kernel}")(x) for kernel in (16, 32, 64)]
    x = layer.Concatenate(name="multiscale_features")(scales)
    x = layer.BatchNormalization(momentum=0.9)(x)
    x = layer.DepthwiseConv2D((1, 22), depth_multiplier=2, use_bias=False,
            depthwise_constraint=tf.keras.constraints.max_norm(1., axis=(0, 1)),
            name="learned_spatial_filters")(x)
    x = layer.BatchNormalization(momentum=0.9)(x)
    x = layer.Activation("elu")(x)
    x = layer.AveragePooling2D((8, 1))(x)
    x = layer.Dropout(0.3)(x)
    x = layer.SeparableConv2D(48, (16, 1), padding="same", use_bias=False,
            depthwise_regularizer=l2, pointwise_regularizer=l2)(x)
    x = layer.BatchNormalization(momentum=0.9)(x)
    x = layer.Activation("elu")(x)
    x = layer.AveragePooling2D((7, 1))(x)
    sequence = layer.Reshape((20, 48), name="feature_sequence")(x)
    # Log variance is taken from the shared convolutional features, keeping a
    # direct learned-power route even when attention changes the temporal route.
    power = log_variance_layer()(name="learned_log_power")(sequence)
    temporal = sequence
    if candidate == "msat":
        normalized = layer.LayerNormalization(epsilon=1e-6)(temporal)
        attention = layer.MultiHeadAttention(num_heads=2, key_dim=16, dropout=0.2,
                                             name="temporal_attention")(normalized, normalized)
        temporal = layer.Add()([temporal, layer.Dropout(0.2)(attention)])
        for dilation in (1, 2):
            residual = temporal
            for _ in range(2):
                temporal = layer.Conv1D(48, 4, padding="causal", dilation_rate=dilation,
                        kernel_initializer="he_uniform", kernel_regularizer=l2)(temporal)
                temporal = layer.BatchNormalization(momentum=0.9)(temporal)
                temporal = layer.Activation("elu")(temporal)
                temporal = layer.Dropout(0.3)(temporal)
            temporal = layer.Activation("elu")(layer.Add()([residual, temporal]))
    temporal = layer.GlobalAveragePooling1D(name="temporal_summary")(temporal)
    x = layer.Concatenate(name="temporal_power_fusion")([temporal, power])
    x = layer.Dense(32, activation="elu", kernel_regularizer=l2)(x)
    x = layer.Dropout(0.3)(x)
    output = layer.Dense(4, activation="softmax", name="imagery")(x)
    model = tf.keras.Model({"temporal": inputs}, output, name=f"NeuroMSAT_{candidate}")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    return model
