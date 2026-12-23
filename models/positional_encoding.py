import math
import torch
import torch.nn as nn


class FourierPositionalEncoding(nn.Module):
    def __init__(self, num_frequencies: int = 6, include_input: bool = True):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.include_input = include_input

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        terms = []
        if self.include_input:
            terms.append(coords)
        for i in range(self.num_frequencies):
            freq = (2 ** i) * math.pi
            terms.append(torch.sin(freq * coords))
            terms.append(torch.cos(freq * coords))
        return torch.cat(terms, dim=-1)

    def output_dim(self) -> int:
        return 3 * int(self.include_input) + 3 * 2 * self.num_frequencies