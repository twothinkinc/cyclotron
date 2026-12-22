"""ONNX actor. CPU only; the stock velocity network is an MLP."""

from __future__ import annotations

import numpy as np


class Actor:
    def __init__(self, onnx_path: str, obs_dim: int, action_dim: int):
        import onnxruntime as ort

        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("the Asimov velocity runtime runs an MLP with one obs input and one actions output")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    def forward(self, obs) -> np.ndarray:
        array = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        if array.shape != (1, self.obs_dim) or not np.isfinite(array).all():
            raise ValueError(f"observation must be {self.obs_dim} finite floats")
        try:
            output = self.session.run([self.output_name], {self.input_name: array})[0]
        except Exception as error:
            raise ValueError(f"policy forward failed: {error}") from error
        raw = np.asarray(output, dtype=np.float32).reshape(-1)
        if raw.shape != (self.action_dim,) or not np.isfinite(raw).all():
            raise ValueError(f"policy action must be {self.action_dim} finite floats")
        return raw
