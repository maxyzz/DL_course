import torch
from torch import nn
from torch import Tensor
import numpy as np

class Embedding(nn.Module):
    """
    Переводит токены в эмбеддинги Трансформера,
    суммируя эмбеддинги токенов и их позиций
    """

    def __init__(self, vocab_size, hidden_size, max_len, drop_prob=0.1):
        """
        vocab_size: размер словаря
        hidden_size: размер скрытого слоя
        max_len: максимальная возможная длина текста
        drop_prob: вероятность удаления нейрона в dropout
        """
        super().__init__()
        self.token_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.position_embeddings = nn.Embedding(max_len, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(drop_prob)

        self.register_buffer("position_ids", torch.arange(max_len).unsqueeze(0))

    def forward(self, input_ids) -> Tensor:
        """
        input_ids: Tensor[bs, seq_len] – индексы токенов текста
        """
        assert input_ids.ndim == 2
        seq_len = input_ids.size(1)

        token_embeds = self.token_embeddings(input_ids)
        pos_ids = self.position_ids[:, :seq_len]
        pos_embeds = self.position_embeddings(pos_ids)

        embeddings = token_embeds + pos_embeds
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class MultiHeadAttention(nn.Module):
    """
    Реализует Multi-Head Self-Attention слой Трансформера.
    """
    def __init__(self, hidden_size, n_head, drop_prob=0.1):
        """
        hidden_size: размер скрытого слоя
        n_head: число голов внимания
        drop_prob: вероятность удаления нейрона в dropout
        """
        super().__init__()

        assert hidden_size % n_head == 0

        self.hidden_size = hidden_size
        self.n_head = n_head
        self.head_dim = hidden_size // n_head

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)

        self.dropout = nn.Dropout(drop_prob)

    def forward(self, q, k, v, attention_mask=None) -> Tensor:
        """
        q, k, v: Tensor[bs, seq_len, hidden_size] – входные аргументы для соответствующих линейных слоев
        attention_mask: Tensor[bs, 1, 1 or seq_len, seq_len] – маска внимания, содержащая значения 0 и -inf;
                                                               добавляется к скорам механизма внимания (до softmax)
        """
        assert q.ndim == k.ndim == v.ndim == 3
        if attention_mask is not None:
            assert attention_mask.ndim == 4

        bs, q_len, _ = q.shape
        k_len = k.size(1)
        v_len = v.size(1)

        # 1. Считаем матрицы K, Q и V и разделяем их на головы.
        # [bs, seq_len, n_head, head_dim] -> [bs, n_head, seq_len, head_dim]
        Q = self.query(q).view(bs, q_len, self.n_head, self.head_dim).transpose(1, 2)
        K = self.key(k).view(bs, k_len, self.n_head, self.head_dim).transpose(1, 2)
        V = self.value(v).view(bs, v_len, self.n_head, self.head_dim).transpose(1, 2)

        # 2. Считаем attention_scores: Q * K^T / sqrt{head_dim}
        # Результат: [bs, n_head, q_len, k_len]
        attention_scores = torch.matmul(Q, K.transpose(-1, -2)) / (self.head_dim ** 0.5)

        # 3. Добавляем attention_mask к полученным скорам
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask

        # 4. Считаем attention_probs: softmax(attention_scores)
        attention_probs = torch.softmax(attention_scores, dim=-1)

        # 5. Добавляем dropout к полученным вероятностям
        attention_probs = self.dropout(attention_probs)

        # 6. Считаем выход внимания: attention_probs * V
        # Результат: [bs, n_head, q_len, head_dim]
        context = torch.matmul(attention_probs, V)

        # 7. Конкатенируем обратно векторы всех голов -> [bs, q_len, hidden_size]
        context = context.transpose(1, 2).contiguous().view(bs, q_len, self.hidden_size)

        # 8. Применяем последний линейный слой -> [bs, q_len, hidden_size]
        output = self.out(context)
        return output

class FeedForward(nn.Module):
    """
    Реализует Feed Forward Network слой Трансформера c skip-connection и нормализацией.
    """
    def __init__(self, hidden_size, intermediate_size, drop_prob=0.1):
        """
        hidden_size: размер скрытого слоя
        intermediate_size: размер промежуточного слоя
        drop_prob: вероятность удаления нейрона в dropout
        """
        super().__init__()

        self.linear1 = nn.Linear(hidden_size, intermediate_size)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(intermediate_size, hidden_size)
        self.dropout = nn.Dropout(drop_prob)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states) -> Tensor:
        """
        hidden_states: Tensor[bs, seq_len, hidden_size] – входное представление текста
        """
        assert hidden_states.ndim == 3

        residual = hidden_states
        x = self.linear1(hidden_states)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.dropout(x)
        output = self.layer_norm(residual + x)
        return output


class EncoderBlock(nn.Module):
    """
    Реализует блок Encoder'a.
    """
    def __init__(self, hidden_size, intermediate_size, n_head, drop_prob=0.1):
        """
        hidden_size: размер скрытого слоя
        intermediate_size: размер промежуточного слоя
        n_head: число голов внимания
        drop_prob: вероятность удаления нейрона в dropout
        """
        super().__init__()

        self.attention = MultiHeadAttention(hidden_size, n_head, drop_prob)
        self.dropout = nn.Dropout(drop_prob)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.ffn = FeedForward(hidden_size, intermediate_size, drop_prob)

    def forward(self, hidden_states, attention_mask) -> Tensor:
        """
        hidden_states: Tensor[bs, seq_len, hidden_size] – входное представление текста
        attention_mask: Tensor[bs, 1, 1, seq_len] – маска внимания, содержащая значения 0 и -inf
        """
        assert hidden_states.ndim == 3
        if attention_mask is not None:
            assert attention_mask.ndim == 4

        attn_output = self.attention(hidden_states, hidden_states, hidden_states, attention_mask)
        attn_output = self.dropout(attn_output)
        hidden_states = self.layer_norm(hidden_states + attn_output)
        output = self.ffn(hidden_states)
        return output


from functools import reduce

class Encoder(nn.Module):
    """
    Encoder Трансформера.
    """
    def __init__(self, vocab_size, max_len, hidden_size,
                 intermediate_size, n_head, n_layers, drop_prob=0.1):
        """
        vocab_size: размер словаря
        max_len: максимальная возможная длина текста
        hidden_size: размер скрытого слоя
        intermediate_size: размер промежуточного слоя
        n_head: число голов внимания
        n_layers: число блоков Encoder
        drop_prob: вероятность удаления нейрона в dropout
        """
        super().__init__()

        self.embeddings = Embedding(vocab_size, hidden_size, max_len, drop_prob)
        self.layers = nn.ModuleList(
            list(map(lambda _: EncoderBlock(hidden_size, intermediate_size, n_head, drop_prob), range(n_layers)))
        )

    def forward(self, input_ids, attention_mask=None) -> Tensor:
        """
        input_ids: Tensor[bs, seq_len] – индексы токенов текста
        attention_mask: Tensor[bs, 1, 1, seq_len] – маска внимания, содержащая значения 0 и -inf
        """
        assert input_ids.ndim == 2
        if attention_mask is not None:
            assert attention_mask.ndim == 4

        hidden_states = self.embeddings(input_ids)
        hidden_states = reduce(lambda h, layer: layer(h, attention_mask), self.layers, hidden_states)
        return hidden_states

class DecoderBlock(nn.Module):
    """
    Реализует блок Decoder'a.
    """
    def __init__(self, hidden_size, intermediate_size, n_head, drop_prob=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(hidden_size, n_head, drop_prob)
        self.self_attn_dropout = nn.Dropout(drop_prob)
        self.self_attn_layer_norm = nn.LayerNorm(hidden_size)

        self.cross_attention = MultiHeadAttention(hidden_size, n_head, drop_prob)
        self.cross_attn_dropout = nn.Dropout(drop_prob)
        self.cross_attn_layer_norm = nn.LayerNorm(hidden_size)

        self.ffn = FeedForward(hidden_size, intermediate_size, drop_prob)
        self.ffn_layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states, attention_mask, encoder_hidden_states, encoder_attention_mask) -> Tensor:
        # 1. Masked Self-Attention
        self_attn_output = self.self_attention(hidden_states, hidden_states, hidden_states, attention_mask)
        self_attn_output = self.self_attn_dropout(self_attn_output)
        hidden_states = self.self_attn_layer_norm(hidden_states + self_attn_output)

        # 2. Cross-Attention
        cross_attn_output = self.cross_attention(
            hidden_states, encoder_hidden_states, encoder_hidden_states, encoder_attention_mask
        )
        cross_attn_output = self.cross_attn_dropout(cross_attn_output)
        hidden_states = self.cross_attn_layer_norm(hidden_states + cross_attn_output)

        # 3. Feed Forward Network + Add & Norm
        ffn_output = self.ffn(hidden_states)
        output = self.ffn_layer_norm(hidden_states + ffn_output)
        return output

from functools import reduce
class Decoder(nn.Module):
    """
    Decoder Трансформера.
    """
    def __init__(self, vocab_size, max_len, hidden_size,
                 intermediate_size, n_head, n_layers, drop_prob=0.1):
        """
        vocab_size: размер словаря
        max_len: максимальная возможная длина текста
        hidden_size: размер скрытого слоя
        intermediate_size: размер промежуточного слоя
        n_head: число голов внимания
        n_layers: число блоков Decoder
        drop_prob: вероятность удаления нейрона в dropout
        """
        super().__init__()

        self.embeddings = Embedding(vocab_size, hidden_size, max_len, drop_prob)
        self.layers = nn.ModuleList(
            list(map(lambda _: DecoderBlock(hidden_size, intermediate_size, n_head, drop_prob), range(n_layers)))
        )
        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids, attention_mask, encoder_hidden_states, encoder_attention_mask) -> Tensor:
        """
        input_ids: Tensor[bs, seq_len] – индексы токенов текста
        attention_mask: Tensor[bs, 1, trg_seq_len, trg_seq_len] – маска внимания Decoder'a
        encoder_hidden_states: Tensor[bs, src_seq_len, hidden_size] – выход последнего слоя Encoder
        encoder_attention_mask: Tensor[bs, 1, 1, src_seq_len] – маска внимания Encoder'a
        """
        assert input_ids.ndim == 2
        assert encoder_hidden_states.ndim == 3
        if attention_mask is not None:
            assert attention_mask.ndim == 4
        if encoder_attention_mask is not None:
            assert encoder_attention_mask.ndim == 4

        hidden_states = self.embeddings(input_ids)
        hidden_states = reduce(
            lambda h, layer: layer(h, attention_mask, encoder_hidden_states, encoder_attention_mask),
            self.layers,
            hidden_states,
        )
        logits = self.fc_out(hidden_states)
        return logits

def get_extended_attention_mask(attention_mask, dtype=torch.float):
    extended_attention_mask = attention_mask[:, None, None, :].to(dtype=dtype)
    extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(dtype).min
    return extended_attention_mask


def get_causal_extended_attention_mask(attention_mask, dtype=torch.float):
    bs, seq_len = attention_mask.shape
    device = attention_mask.device

    # Верхнетреугольная матрица (1 выше главной диагонали, 0 на диагонали и ниже)
    causal_mask = torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=dtype), diagonal=1)
    causal_mask = causal_mask[None, None, :, :] * torch.finfo(dtype).min

    # Расширенная маска паддингов: [bs, 1, 1, seq_len]
    padding_mask = get_extended_attention_mask(attention_mask, dtype=dtype)

    # Складываем и ограничиваем снизу значением min, чтобы избежать переполнения
    extended_attention_mask = torch.clamp(causal_mask + padding_mask, min=torch.finfo(dtype).min)
    return extended_attention_mask

class Transformer(nn.Module):
    def __init__(self, encoder_vocab_size, decoder_vocab_size, hidden_size, n_head,
                 intermediate_size, encoder_max_len, decoder_max_len, n_layers, drop_prob=0.1):
        super().__init__()
        """
        Все параметры означают то же самое, что и в предыдущих классах
        """
        self.encoder = Encoder(
            vocab_size=encoder_vocab_size,
            max_len=encoder_max_len,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            n_head=n_head,
            n_layers=n_layers,
            drop_prob=drop_prob,
        )
        self.decoder = Decoder(
            vocab_size=decoder_vocab_size,
            max_len=decoder_max_len,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            n_head=n_head,
            n_layers=n_layers,
            drop_prob=drop_prob,
        )

    def forward(self, src_input_ids, trg_input_ids, src_attention_mask=None, trg_attention_mask=None) -> Tensor:
        """
        src_input_ids: Tensor[bs, src_seq_len] – индексы токенов входного текста
        trg_input_ids: Tensor[bs, trg_seq_len] – индексы токенов выходного текста
        src_attention_mask: Tensor[bs, scr_seq_len] – маска внимания входного текста
        trg_attention_mask: Tensor[bs, trg_seq_len] – маска внимания выходного текста
        """
        if src_attention_mask is None:
            src_attention_mask = torch.ones_like(src_input_ids)
        if trg_attention_mask is None:
            trg_attention_mask = torch.ones_like(trg_input_ids)

        dtype = next(self.parameters()).dtype

        ext_src_mask = get_extended_attention_mask(src_attention_mask, dtype=dtype)
        ext_trg_mask = get_causal_extended_attention_mask(trg_attention_mask, dtype=dtype)

        encoder_hidden_states = self.encoder(src_input_ids, attention_mask=ext_src_mask)
        logits = self.decoder(
            trg_input_ids,
            attention_mask=ext_trg_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=ext_src_mask,
        )
        return logits
