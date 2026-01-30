import torch
import torch.nn as nn
from torch.nn.functional import softmax


class MSA_masking(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, kv_context=None, apply_causal_masking=False, padding_mask=None):
        batch_size, seq_len, _ = x.shape
        kv_input = kv_context if kv_context is not None else x
        kv_len = kv_input.shape[1]

        Q = self.W_Q(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = self.W_K(kv_input).view(batch_size, kv_len, self.num_heads, self.head_dim)
        V = self.W_V(kv_input).view(batch_size, kv_len, self.num_heads, self.head_dim)

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / (self.d_model ** 0.5)

        if apply_causal_masking:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
            scores = scores.masked_fill(mask, float('-inf'))

        if padding_mask is not None:
            # Adjust padding mask shape if necessary for broadcasting
            scores = scores.masked_fill(padding_mask, float('-inf'))

        attn_weights = softmax(scores, dim=-1)
        out = attn_weights @ V
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return out


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=300):
        super().__init__()
        p = torch.arange(0, max_len).unsqueeze(1).float()
        i = torch.arange(0, d_model).unsqueeze(0).float()
        pe = torch.zeros(max_len, d_model)
        denominator = 10000 ** ((2 * i) / d_model)
        argument = p / denominator
        pe[0::2] = torch.sin(argument[0::2])
        pe[1::2] = torch.cos(argument[1::2])
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # Slice pe to the current sequence length
        return x + self.pe[:, :x.size(1), :]


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.w_2(self.relu(self.w_1(x)))


class Custom_RMSNorm(nn.Module):
    def __init__(self, dmodel):
        super().__init__()
        self.dmodel = dmodel
        self.weights = nn.Parameter(torch.ones(dmodel))

    def forward(self, input):
        eps = torch.tensor(1e-6, device=input.device)
        rms = torch.sqrt(eps + (1.0 / self.dmodel) * torch.sum(input ** 2, dim=-1, keepdim=True))
        normalized = input / rms * self.weights
        return normalized


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.self_attn = MSA_masking(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = Custom_RMSNorm(d_model)
        self.norm2 = Custom_RMSNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, src_mask):
        attn_output = self.self_attn(x, apply_causal_masking=False, padding_mask=src_mask)
        x = self.norm1(x + attn_output)
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.self_attn = MSA_masking(d_model, num_heads)
        self.cross_attn = MSA_masking(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = Custom_RMSNorm(d_model)
        self.norm2 = Custom_RMSNorm(d_model)
        self.norm3 = Custom_RMSNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, enc_output, src_mask, tgt_mask):
        attn_output1 = self.self_attn(x, apply_causal_masking=True, padding_mask=tgt_mask)
        x = self.norm1(x + self.dropout(attn_output1))

        attn_output2 = self.cross_attn(x, kv_context=enc_output, apply_causal_masking=False, padding_mask=src_mask)
        x = self.norm2(x + self.dropout(attn_output2))

        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        return x


class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, pad_idx, num_languages=2):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx

        self.lang_embedding = nn.Embedding(num_languages, d_model)

        self.enc_embedding = nn.Embedding(vocab_size + 5, d_model)
        self.enc_pos_encoder = PositionalEncoding(d_model)
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)])

        self.dec_embedding = nn.Embedding(vocab_size + 5, d_model)
        self.dec_pos_encoder = PositionalEncoding(d_model)
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)])

        self.final_linear = nn.Linear(d_model, vocab_size + 5)

    def make_src_mask(self, src):
        return (src == self.pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt):
        return (tgt == self.pad_idx).unsqueeze(1).unsqueeze(2)

    def forward(self, src_tokens, target_tokens, src_lang_id, tgt_lang_id):
        # Original forward used for training
        src_mask = self.make_src_mask(src_tokens).to(src_tokens.device)
        tgt_mask = self.make_tgt_mask(target_tokens).to(target_tokens.device)

        src_lang_emb = self.lang_embedding(src_lang_id).unsqueeze(1)
        enc_input = self.enc_embedding(src_tokens)
        enc_input = enc_input + src_lang_emb
        enc_input = self.enc_pos_encoder(enc_input)
        x_enc = enc_input
        for layer in self.encoder_layers:
            x_enc = layer(x_enc, src_mask)

        tgt_lang_emb = self.lang_embedding(tgt_lang_id).unsqueeze(1)
        dec_input = self.dec_embedding(target_tokens)
        dec_input = dec_input + tgt_lang_emb
        dec_input = self.dec_pos_encoder(dec_input)
        x_dec = dec_input
        for layer in self.decoder_layers:
            x_dec = layer(x_dec, x_enc, src_mask, tgt_mask)

        logits = self.final_linear(x_dec)
        return logits