import torch
import torch.nn as nn
import torch.nn.functional as F

class EncoderGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(EncoderGRU, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)

    def forward(self, x, lengths):
        """
        Args:
            x: (batch, max_seq_len, input_size)
            lengths: (batch,) with the true lengths of each sequence.
        Returns:
            encoded: (batch, hidden_size) – the last hidden state from the GRU.
        """
        # Pack the batch so padded timesteps do not affect the final hidden state.
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, hidden = self.gru(packed)
        # hidden shape: (num_layers, batch, hidden_size)
        encoded = hidden[-1]  # take the last layer's hidden state.
        return encoded

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost):
        super(VectorQuantizer, self).__init__()
        self.commitment_cost = commitment_cost

        # Initialize the embeddings (the codebook)
        self.embedding = nn.Parameter(torch.randn(num_embeddings, embedding_dim))

    def forward(self, inputs):
        """
        Args:
            inputs: (batch, embedding_dim) – continuous latent vectors.
        Returns:
            quantized: (batch, embedding_dim) – quantized latent vectors.
            vq_loss: scalar – the VQ loss.
        """
        # Select the nearest codebook vector by squared Euclidean distance.
        distances = (
            inputs.square().sum(dim=1, keepdim=True)
            + self.embedding.square().sum(dim=1)
            - 2 * (inputs @ self.embedding.T)
        )
        quantized = F.embedding(distances.argmin(dim=1), self.embedding)
        codebook_loss = F.mse_loss(quantized, inputs.detach())
        commitment_loss = self.commitment_cost * F.mse_loss(inputs, quantized.detach())
        vq_loss = codebook_loss + commitment_loss

        # Use the codebook vector in the forward pass and pass gradients to the encoder.
        quantized = inputs + (quantized - inputs).detach()
        return quantized, vq_loss

class DecoderGRU(nn.Module):
    def __init__(self, hidden_size, output_size, num_layers):
        super(DecoderGRU, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers
        self.gru = nn.GRU(output_size, hidden_size, num_layers, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, z, seq_len):
        """
        Args:
            z: (batch, hidden_size) – the quantized latent representation.
            seq_len: The length of the sequence to be reconstructed.
        Returns:
            reconstructed: (batch, seq_len, output_size)
        """
        hidden = z.unsqueeze(0).repeat(self.num_layers, 1, 1)
        batch_size = z.size(0)
        # Condition reconstruction on the latent state alone.
        input_seq = torch.zeros(batch_size, seq_len, self.output_size, device=z.device)
        outputs, _ = self.gru(input_seq, hidden)
        reconstructed = self.output_layer(outputs)
        return reconstructed

class VQVAEClassifier(nn.Module):
    def __init__(self, hidden_size=64, num_layers=2, num_embeddings=512, beta=0.25):
        super().__init__()
        self.encoder = EncoderGRU(2, hidden_size, num_layers)
        self.vector_quantizer = VectorQuantizer(num_embeddings, hidden_size, beta)
        self.decoder = DecoderGRU(hidden_size, 2, num_layers)
        self.classifier = nn.Linear(hidden_size, 4)

    def forward(self, x, lengths, reconstruct=True):
        encoded = self.encoder(x, lengths)
        quantized, vq_loss = self.vector_quantizer(encoded)
        logits = self.classifier(quantized)
        reconstruction = self.decoder(quantized, x.size(1)) if reconstruct else None
        return logits, reconstruction, vq_loss


def masked_reconstruction_loss(reconstruction, target, lengths):
    # Average squared error over real samples and channels, excluding padding.
    mask = torch.arange(target.size(1), device=target.device)[None, :] < lengths.to(target.device)[:, None]
    errors = (reconstruction - target).square() * mask.unsqueeze(-1)
    return errors.sum() / (mask.sum() * target.size(2))
