"""Predict a query solution or a coefficient from an unordered set of Darcy pairs."""

import torch
from torch import nn
from neuralop.layers.channel_mlp import ChannelMLP
from neuralop.models import FNO


class _FNOBranch(FNO):
    # neuraloperator 2.0's BaseModel writes a top-level "_metadata" key for
    # every nested FNO. Use ordinary PyTorch serialization for these branches
    # so a single FNOSets state_dict can be loaded strictly with weights_only.
    state_dict = nn.Module.state_dict


def _encoder(n_modes, hidden_channels, layers, channels, channel_mlp_expansion):
    branch = _FNOBranch(n_modes=n_modes, in_channels=channels,
                        hidden_channels=hidden_channels, out_channels=hidden_channels,
                        n_layers=layers, channel_mlp_expansion=channel_mlp_expansion)
    branch.projection = nn.Identity()
    return branch


class _ContextEncoder(nn.Module):
    """Shared pair encoding and spatially resolved mean pooling."""

    # Keep the original constructor defaults for saved model_config dictionaries
    # that predate configurable expansion, normalization and inverse activation.
    def __init__(self, n_modes=(12, 12), hidden_channels=32, encoder_layers=4,
                 decoder_layers=4, in_channels=1, out_channels=1,
                 channel_mlp_expansion=0.5, normalization=None):
        super().__init__()
        if len(n_modes) != 2 or min(*n_modes, hidden_channels, encoder_layers,
                                    decoder_layers, in_channels, out_channels) < 1:
            raise ValueError("Expected two Fourier mode counts and positive model dimensions")
        self.in_channels = in_channels
        self.out_channels = out_channels

        if int(hidden_channels * channel_mlp_expansion) < 1:
            raise ValueError("channel_mlp_expansion must give at least one hidden channel")
        self.normalized = normalization is not None
        if self.normalized:
            # Statistics live in model_config. Buffers follow model.to(device)
            # and broadcast across both batches and context examples.
            for field in {"f", "u", self.output_field}:
                for stat in ("mean", "std"):
                    value = torch.tensor(normalization[field][stat]).reshape(-1, 1, 1)
                    self.register_buffer(f"{field}_{stat}", value, persistent=False)

        self.f_context_encoder = _encoder(n_modes, hidden_channels, encoder_layers, in_channels,
                                          channel_mlp_expansion)
        self.u_context_encoder = _encoder(n_modes, hidden_channels, encoder_layers, out_channels,
                                          channel_mlp_expansion)
        self.context_pair_mixer = ChannelMLP(
            in_channels=2 * hidden_channels, hidden_channels=2 * hidden_channels,
            out_channels=hidden_channels, n_layers=2, n_dim=2,
        )

    def normalize(self, value, field):
        if not self.normalized:
            return value
        return (value - getattr(self, f"{field}_mean")) / getattr(self, f"{field}_std")

    def denormalize_output(self, value):
        if not self.normalized:
            return value
        return value * getattr(self, f"{self.output_field}_std") + getattr(self, f"{self.output_field}_mean")

    def encode_context(self, f_context, u_context):
        if f_context.ndim != 5:
            raise ValueError("Expected f_context with shape (batch, examples, channels, H, W)")
        batch, count, channels, h, w = f_context.shape
        if count < 1 or channels != self.in_channels:
            raise ValueError("Expected at least one context pair and matching input channels")
        if u_context.shape != (batch, count, self.out_channels, h, w):
            raise ValueError("u_context must match the context batch, examples and grid")
        h_f = self.f_context_encoder(self.normalize(f_context.flatten(0, 1), "f"))
        h_u = self.u_context_encoder(self.normalize(u_context.flatten(0, 1), "u"))
        pairs = self.context_pair_mixer(torch.cat((h_f, h_u), dim=1))
        return pairs.unflatten(0, (batch, count)).mean(dim=1)


class FNOSets(_ContextEncoder):
    """Map (f_context, u_context, f_query) to a predicted query solution.

    Context tensors have shape (batch, examples, channels, height, width).
    The query and prediction omit the examples axis. Each batch item represents
    one operator, whose coefficient is never passed to the model.
    """

    output_field = "u"

    def __init__(self, n_modes=(12, 12), hidden_channels=32, encoder_layers=4,
                 decoder_layers=4, in_channels=1, out_channels=1,
                 channel_mlp_expansion=0.5, normalization=None):
        super().__init__(n_modes, hidden_channels, encoder_layers, decoder_layers,
                         in_channels, out_channels, channel_mlp_expansion, normalization)
        self.f_query_encoder = _encoder(n_modes, hidden_channels, encoder_layers, in_channels,
                                        channel_mlp_expansion)
        # The decoder's lifting MLP mixes the operator field with the query.
        self.decoder = _FNOBranch(
            n_modes=n_modes, in_channels=2 * hidden_channels, hidden_channels=hidden_channels,
            out_channels=out_channels, n_layers=decoder_layers, positional_embedding=None,
            channel_mlp_expansion=channel_mlp_expansion,
        )

    def encode_query(self, f_query):
        return self.f_query_encoder(self.normalize(f_query, "f"))

    def decode_query(self, operator, query):
        return self.denormalize_output(self.decoder(torch.cat((operator, query), dim=1)))

    def forward(self, f_context, u_context, f_query):
        operator = self.encode_context(f_context, u_context)
        if f_query.shape != (operator.size(0), self.in_channels, *operator.shape[-2:]):
            raise ValueError("f_query must match the context batch, input channels and grid")
        return self.decode_query(operator, self.encode_query(f_query))


class FNOSetsInverse(_ContextEncoder):
    """Decode a set of scalar (f, u) pairs into a Darcy coefficient.

    Tensor outputs contain the symmetric components (a11, a22, a12).
    output_shape is the coefficient grid including boundaries. If omitted,
    the decoder keeps the input grid resolution.
    """

    output_field = "a"

    def __init__(self, n_modes=(12, 12), hidden_channels=32, encoder_layers=4,
                 decoder_layers=4, coefficient_type="scalar", output_shape=None,
                 channel_mlp_expansion=0.5, normalization=None, output_activation="softplus"):
        super().__init__(n_modes, hidden_channels, encoder_layers, decoder_layers,
                         channel_mlp_expansion=channel_mlp_expansion, normalization=normalization)
        if output_activation not in ("identity", "softplus"):
            raise ValueError("output_activation must be identity or softplus")
        self.output_activation = output_activation
        if coefficient_type not in ("scalar", "tensor"):
            raise ValueError("coefficient_type must be scalar or tensor")
        if output_shape is not None and (len(output_shape) != 2 or min(output_shape) < 2):
            raise ValueError("Expected a 2D coefficient grid with at least two nodes per axis")
        self.output_shape = tuple(output_shape) if output_shape is not None else None
        self.coefficient_type = coefficient_type
        self.coefficient_channels = 1 if coefficient_type == "scalar" else 3
        self.decoder = _FNOBranch(
            n_modes=n_modes, in_channels=hidden_channels, hidden_channels=hidden_channels,
            out_channels=self.coefficient_channels, n_layers=decoder_layers,
            positional_embedding=None, channel_mlp_expansion=channel_mlp_expansion,
        )

    def forward(self, f_context, u_context):
        operator = self.encode_context(f_context, u_context)
        raw = self.denormalize_output(self.decoder(operator, output_shape=self.output_shape))
        if self.output_activation == "identity":
            return raw
        # Constrain physical coefficients, since standardized targets can be negative.
        # Positive diagonal entries and |a12| < sqrt(a11*a22) ensure ellipticity.
        if self.coefficient_type == "scalar":
            return torch.nn.functional.softplus(raw) + 1e-6
        diagonal = torch.nn.functional.softplus(raw[:, :2]) + 1e-6
        correlation = (1 - 1e-6) * raw[:, 2:].tanh()
        a12 = correlation * diagonal.prod(dim=1, keepdim=True).sqrt()
        return torch.cat((diagonal, a12), dim=1)
