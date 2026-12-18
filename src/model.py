"""Shared-parameter relational message passing and full-candidate scoring."""
import torch
from torch import nn

def pair_features(c, d):
    return torch.cat([c, d, torch.abs(c - d), c * d], dim=1)


class RelationLayer(nn.Module):
    def __init__(self, width, message_width, channels):
        super().__init__()
        self.self_map = nn.Linear(width, width)
        self.message = nn.Linear(width, message_width, bias=False)
        self.output = nn.Linear(message_width, width, bias=False)
        self.gates = nn.Parameter(torch.randn(channels, message_width) * 0.05 + .25)
        self.norm = nn.LayerNorm(width)

    def forward(self, state, matrices):
        messages = self.message(state)
        total = torch.zeros_like(messages)
        for channel, adjacency in matrices.items():
            total = total + torch.sparse.mm(adjacency, messages) * self.gates[channel]
        return self.norm(self.self_map(state) + self.output(total))


class Ranker(nn.Module):
    def __init__(self, kind, input_width, text_width, channels, width=48, dropout=.15):
        super().__init__()
        self.kind = kind
        self.dropout = nn.Dropout(dropout)
        if kind != 'text':
            self.input = nn.Linear(input_width, width)
            self.gnn = nn.ModuleList(RelationLayer(width, 8, channels) for _ in range(2))
        if kind != 'graph':
            self.text = nn.Sequential(nn.Linear(text_width, width), nn.LayerNorm(width), nn.GELU())
        pair_width = 4 * width * (2 if kind == 'fusion' else 1)
        self.head = nn.Sequential(nn.Linear(pair_width, width), nn.GELU(), self.dropout, nn.Linear(width, 1))

    def encode(self, graph, text, compounds, diseases):
        result = []
        if self.kind != 'text':
            state = nn.functional.gelu(self.input(graph.features))
            for layer in self.gnn:
                state = nn.functional.gelu(layer(self.dropout(state), graph.matrices))
            result.append((state[compounds], state[diseases]))
        if self.kind != 'graph':
            ctext, dtext = text
            result.append((self.text(ctext), self.text(dtext)))
        return result

    def score(self, encoded, c, d):
        return self.head(torch.cat([pair_features(cs[c], ds[d]) for cs, ds in encoded], dim=-1)).squeeze(-1)
