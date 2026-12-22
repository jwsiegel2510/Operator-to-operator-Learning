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


def _encoder(n_modes, hidden_channels, layers, channels):
    branch = _FNOBranch(n_modes=n_modes, in_channels=channels,
                        hidden_channels=hidden_channels, out_channels=hidden_channels,
                        n_layers=layers)
    branch.projection = nn.Identity()
    return branch


class _ContextEncoder(nn.Module):
    """Shared pair encoding and spatially resolved mean pooling."""

    def __init__(self, n_modes=(12, 12), hidden_channels=32, encoder_layers=4,
                 decoder_layers=4, in_channels=1, out_channels=1):
        super().__init__()
        if len(n_modes) != 2 or min(*n_modes, hidden_channels, encoder_layers,
                                    decoder_layers, in_channels, out_channels) < 1:
            raise ValueError("Expected two Fourier mode counts and positive model dimensions")
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.f_context_encoder = _encoder(n_modes, hidden_channels, encoder_layers, in_channels)
        self.u_context_encoder = _encoder(n_modes, hidden_channels, encoder_layers, out_channels)
        self.context_pair_mixer = ChannelMLP(
            in_channels=2 * hidden_channels, hidden_channels=2 * hidden_channels,
            out_channels=hidden_channels, n_layers=2, n_dim=2,
        )

    def encode_context(self, f_context, u_context):
        if f_context.ndim != 5:
            raise ValueError("Expected f_context with shape (batch, examples, channels, H, W)")
        batch, count, channels, h, w = f_context.shape
        if count < 1 or channels != self.in_channels:
            raise ValueError("Expected at least one context pair and matching input channels")
        if u_context.shape != (batch, count, self.out_channels, h, w):
            raise ValueError("u_context must match the context batch, examples and grid")
        h_f = self.f_context_encoder(f_context.flatten(0, 1))
        h_u = self.u_context_encoder(u_context.flatten(0, 1))
        pairs = self.context_pair_mixer(torch.cat((h_f, h_u), dim=1))
        return pairs.unflatten(0, (batch, count)).mean(dim=1)


class FNOSets(_ContextEncoder):
    """Map (f_context, u_context, f_query) to a predicted query solution.

    Context tensors have shape (batch, examples, channels, height, width).
    The query and prediction omit the examples axis. Each batch item represents
    one operator, whose coefficient is never passed to the model.
    """

    def __init__(self, n_modes=(12, 12), hidden_channels=32, encoder_layers=4,
                 decoder_layers=4, in_channels=1, out_channels=1):
        super().__init__(n_modes, hidden_channels, encoder_layers, decoder_layers,
                         in_channels, out_channels)
        self.f_query_encoder = _encoder(n_modes, hidden_channels, encoder_layers, in_channels)
        # The decoder's lifting MLP mixes the operator field with the query.
        self.decoder = _FNOBranch(
            n_modes=n_modes, in_channels=2 * hidden_channels, hidden_channels=hidden_channels,
            out_channels=out_channels, n_layers=decoder_layers, positional_embedding=None,
        )

    def forward(self, f_context, u_context, f_query):
        operator = self.encode_context(f_context, u_context)
        if f_query.shape != (operator.size(0), self.in_channels, *operator.shape[-2:]):
            raise ValueError("f_query must match the context batch, input channels and grid")
        query = self.f_query_encoder(f_query)
        return self.decoder(torch.cat((operator, query), dim=1))


class FNOSetsInverse(_ContextEncoder):
    """Decode a set of scalar (f, u) pairs into a positive Darcy coefficient.

    Tensor outputs contain the symmetric components (a11, a22, a12).
    output_shape is the coefficient grid including boundaries. If omitted,
    the decoder keeps the input grid resolution.
    """

    def __init__(self, n_modes=(12, 12), hidden_channels=32, encoder_layers=4,
                 decoder_layers=4, coefficient_type="scalar", output_shape=None):
        super().__init__(n_modes, hidden_channels, encoder_layers, decoder_layers)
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
            positional_embedding=None,
        )

    def forward(self, f_context, u_context):
        operator = self.encode_context(f_context, u_context)
        raw = self.decoder(operator, output_shape=self.output_shape)
        # Positive diagonal entries and |a12| < sqrt(a11*a22) ensure ellipticity.
        if self.coefficient_type == "scalar":
            return torch.nn.functional.softplus(raw) + 1e-6
        diagonal = torch.nn.functional.softplus(raw[:, :2]) + 1e-6
        correlation = (1 - 1e-6) * raw[:, 2:].tanh()
        a12 = correlation * diagonal.prod(dim=1, keepdim=True).sqrt()
        return torch.cat((diagonal, a12), dim=1)
