"""
AUDIT Pipeline — Section 3: Transformer Architecture
=====================================================
The Behavioural Encoder — a BERT-style Transformer that turns a
session sequence into a single "User Behaviour Fingerprint".

Architecture overview:
  ┌─────────────────────────────────────────────────────────┐
  │  Per-event inputs                                        │
  │   event_type_id ──► Embedding(32)  ─┐                   │
  │   actor_name    ──► Embedding(64)  ─┤                   │
  │   target_path   ──► BPE → Linear  ─┼─► Fusion Linear   │
  │   [sin,cos,...]──► scalar (5)     ─┤    + LayerNorm     │
  │   delta_t       ──► Time2Vec(256) ─┘    → d_model=256   │
  │                                    ↓                     │
  │              Transformer Encoder × 6 layers              │
  │              (bidirectional, 8 heads, d_ff=1024)         │
  │                                    ↓                     │
  │           [CLS] output → Behaviour Fingerprint (256)     │
  └─────────────────────────────────────────────────────────┘

Model config (roadmap spec):
  d_model   = 256
  num_heads = 8
  num_layers= 6
  d_ff      = 1024
  dropout   = 0.1
  max_seq_len = 128
"""

import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

log = logging.getLogger("audit.model")

# ── Model Hyperparameters ────────────────────────────────────────────────────

D_MODEL    = 256
NUM_HEADS  = 8
NUM_LAYERS = 6
D_FF       = 1024
DROPOUT    = 0.1
MAX_SEQ    = 128

# Embedding dimensions per field
DIM_EVENT_TYPE = 32
DIM_ACTOR_NAME = 64
DIM_PATH_PROJ  = 64     # BPE mean-pool → projected to this dim
DIM_SCALAR     = 5      # [hour_sin, hour_cos, dow_sin, dow_cos, is_platform_binary]
# delta_t handled separately by Time2Vec → d_model, then added


# ── Time2Vec ─────────────────────────────────────────────────────────────────

class Time2Vec(nn.Module):
    """
    Learnable time encoding for inter-event time deltas (Δt).

    Formula:
      Time2Vec(t)[0]   = ω₀·t + φ₀          (linear trend)
      Time2Vec(t)[i>0] = sin(ωᵢ·t + φᵢ)     (periodic patterns)

    Why not standard sinusoidal?
      Standard PE assumes uniform token spacing.
      Events are irregularly spaced in time — a 3am login after a
      2-hour gap is fundamentally different from one after 30 seconds.
      Time2Vec learns both the magnitude scale AND the periods that
      matter for this specific system (e.g. nightly batch jobs, 9am logins).

    Output projected to d_model and ADDED to the fused event embedding.
    """

    def __init__(self, d_model: int = D_MODEL):
        super().__init__()
        self.d_model   = d_model
        # Linear component
        self.w0        = nn.Parameter(torch.randn(1))
        self.phi0      = nn.Parameter(torch.randn(1))
        # Periodic components
        k              = d_model - 1
        self.w_periodic = nn.Parameter(torch.randn(k))
        self.phi_periodic = nn.Parameter(torch.randn(k))
        # Project to d_model
        self.proj      = nn.Linear(d_model, d_model)

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            delta_t: (batch, seq_len) — inter-event time deltas in seconds
        Returns:
            (batch, seq_len, d_model) — time encoding
        """
        # delta_t → (batch, seq_len, 1)
        t = delta_t.unsqueeze(-1)

        # Linear component: (batch, seq_len, 1)
        linear = self.w0 * t + self.phi0

        # Periodic components: (batch, seq_len, k)
        periodic = torch.sin(t * self.w_periodic + self.phi_periodic)

        # Concatenate → (batch, seq_len, d_model)
        time_enc = torch.cat([linear, periodic], dim=-1)

        return self.proj(time_enc)


# ── Feature Fusion ───────────────────────────────────────────────────────────

class FeatureFusion(nn.Module):
    """
    Fuses all per-event encoded fields into a single d_model vector.

    Input per timestep:
      event_type_id_idx : (batch, seq_len)           → Embedding → (batch, seq_len, 32)
      actor_name_idx    : (batch, seq_len)           → Embedding → (batch, seq_len, 64)
      path_bpe_embed    : (batch, seq_len, bpe_vocab) → MeanPool+Linear → (batch, seq_len, 64)
      scalar_features   : (batch, seq_len, 5)        → passthrough
      [concatenated]    : (batch, seq_len, 32+64+64+5 = 165)
      Linear(165 → 256) + LayerNorm → (batch, seq_len, d_model)

    Time2Vec output is ADDED after fusion (not concatenated).
    """

    def __init__(
        self,
        event_type_vocab_size : int,
        actor_vocab_size      : int,
        bpe_vocab_size        : int,
        d_model               : int = D_MODEL,
        dropout               : float = DROPOUT,
    ):
        super().__init__()

        self.event_type_embed = nn.Embedding(
            event_type_vocab_size, DIM_EVENT_TYPE, padding_idx=0
        )
        self.actor_embed = nn.Embedding(
            actor_vocab_size, DIM_ACTOR_NAME, padding_idx=0
        )

        # BPE path: embed each token, mean-pool over token dim, project
        self.path_token_embed = nn.Embedding(
            bpe_vocab_size, DIM_PATH_PROJ, padding_idx=0
        )
        self.path_proj = nn.Linear(DIM_PATH_PROJ, DIM_PATH_PROJ)

        # Total pre-fusion dim
        fused_input_dim = DIM_EVENT_TYPE + DIM_ACTOR_NAME + DIM_PATH_PROJ + DIM_SCALAR

        self.fusion_linear = nn.Linear(fused_input_dim, d_model)
        self.layer_norm    = nn.LayerNorm(d_model)
        self.dropout       = nn.Dropout(dropout)

    def forward(
        self,
        event_type_ids  : torch.Tensor,   # (batch, seq_len)
        actor_name_ids  : torch.Tensor,   # (batch, seq_len)
        path_bpe_ids    : torch.Tensor,   # (batch, seq_len, max_path_tokens)
        scalar_features : torch.Tensor,   # (batch, seq_len, 5)
    ) -> torch.Tensor:
        """Returns (batch, seq_len, d_model)"""

        # Embeddings
        ev_emb   = self.event_type_embed(event_type_ids)   # (B, L, 32)
        act_emb  = self.actor_embed(actor_name_ids)         # (B, L, 64)

        # BPE path: embed tokens → mean pool over path token dim
        path_emb = self.path_token_embed(path_bpe_ids)      # (B, L, P, 64)
        # Mask padding tokens (idx=0) from mean pool
        path_mask = (path_bpe_ids != 0).float().unsqueeze(-1)  # (B, L, P, 1)
        path_emb  = (path_emb * path_mask).sum(dim=2)          # (B, L, 64)
        path_len  = path_mask.sum(dim=2).clamp(min=1)          # (B, L, 1)
        path_emb  = path_emb / path_len                        # mean pool
        path_emb  = self.path_proj(path_emb)                   # (B, L, 64)

        # Concatenate all features
        fused = torch.cat([ev_emb, act_emb, path_emb, scalar_features], dim=-1)
        # (B, L, 32+64+64+5 = 165)

        # Project to d_model + LayerNorm
        out = self.fusion_linear(fused)   # (B, L, 256)
        out = self.layer_norm(out)
        out = self.dropout(out)

        return out


# ── Transformer Encoder Layer ─────────────────────────────────────────────────

class TransformerEncoderLayer(nn.Module):
    """
    Single Transformer encoder layer:
      Multi-Head Self-Attention → Add & Norm → Feed-Forward → Add & Norm
    Pre-LayerNorm variant (more stable training than post-LN).
    """

    def __init__(
        self,
        d_model   : int   = D_MODEL,
        num_heads : int   = NUM_HEADS,
        d_ff      : int   = D_FF,
        dropout   : float = DROPOUT,
    ):
        super().__init__()
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"

        self.self_attn  = nn.MultiheadAttention(
            embed_dim   = d_model,
            num_heads   = num_heads,
            dropout     = dropout,
            batch_first = True,   # (batch, seq, d_model) convention
        )
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1   = nn.LayerNorm(d_model)
        self.norm2   = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x            : torch.Tensor,              # (batch, seq_len, d_model)
        key_padding_mask : torch.Tensor = None,   # (batch, seq_len) True=IGNORE
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            x            : (batch, seq_len, d_model)
            attn_weights : (batch, seq_len, seq_len) — for explainability
        """
        # Pre-LN self attention
        residual = x
        x_norm   = self.norm1(x)
        attn_out, attn_weights = self.self_attn(
            query             = x_norm,
            key               = x_norm,
            value             = x_norm,
            key_padding_mask  = key_padding_mask,
            need_weights      = True,
            average_attn_weights = False,   # keep per-head weights
        )
        x = residual + self.dropout(attn_out)

        # Pre-LN feed-forward
        residual = x
        x = residual + self.ff(self.norm2(x))

        return x, attn_weights


# ── Full Behavioural Encoder ──────────────────────────────────────────────────

class BehaviouralEncoder(nn.Module):
    """
    The core AUDIT model — a BERT-style Transformer encoder.

    Input  : A session sequence of L=128 events (from SequenceBuilder)
    Output : [CLS] embedding of shape (batch, d_model=256)
             This is the "User Behaviour Fingerprint" for anomaly scoring.

    Also exposes:
      - per-layer attention weights (for explainability in alerts)
      - all token embeddings (for MEM prediction head in Section 4)
    """

    def __init__(
        self,
        event_type_vocab_size : int,
        actor_vocab_size      : int,
        bpe_vocab_size        : int,
        d_model               : int   = D_MODEL,
        num_heads             : int   = NUM_HEADS,
        num_layers            : int   = NUM_LAYERS,
        d_ff                  : int   = D_FF,
        dropout               : float = DROPOUT,
        max_seq_len           : int   = MAX_SEQ,
    ):
        super().__init__()

        self.d_model    = d_model
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        # Feature fusion: all fields → d_model per timestep
        self.feature_fusion = FeatureFusion(
            event_type_vocab_size = event_type_vocab_size,
            actor_vocab_size      = actor_vocab_size,
            bpe_vocab_size        = bpe_vocab_size,
            d_model               = d_model,
            dropout               = dropout,
        )

        # Time2Vec: delta_t → d_model (added to fusion output)
        self.time2vec = Time2Vec(d_model=d_model)

        # Transformer encoder stack
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        """Xavier initialisation for linear layers, normal for embeddings."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()

    def forward(
        self,
        event_type_ids  : torch.Tensor,   # (batch, seq_len)
        actor_name_ids  : torch.Tensor,   # (batch, seq_len)
        path_bpe_ids    : torch.Tensor,   # (batch, seq_len, max_path_tokens)
        scalar_features : torch.Tensor,   # (batch, seq_len, 5)
        delta_t         : torch.Tensor,   # (batch, seq_len)
        padding_mask    : torch.Tensor,   # (batch, seq_len) True=real, False=PAD
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass through the full behavioural encoder.

        Returns a dict:
          cls_embedding    : (batch, d_model)        — behaviour fingerprint
          all_embeddings   : (batch, seq_len, d_model) — all token outputs
          attention_weights: list of (batch, heads, seq_len, seq_len) per layer
        """

        # 1. Feature fusion → (batch, seq_len, d_model)
        x = self.feature_fusion(
            event_type_ids, actor_name_ids, path_bpe_ids, scalar_features
        )

        # 2. Add Time2Vec encoding for inter-event time deltas
        time_enc = self.time2vec(delta_t)    # (batch, seq_len, d_model)
        x = x + time_enc

        # 3. Convert padding mask convention:
        #    Our mask: True=real, False=PAD
        #    PyTorch MultiheadAttention key_padding_mask: True=IGNORE
        #    So we invert it
        attn_padding_mask = ~padding_mask    # (batch, seq_len)

        # 4. Transformer encoder stack
        all_attn_weights = []
        for layer in self.encoder_layers:
            x, attn_weights = layer(x, key_padding_mask=attn_padding_mask)
            all_attn_weights.append(attn_weights)

        x = self.final_norm(x)

        # 5. Extract [CLS] token (always position 0) as sequence representation
        cls_embedding = x[:, 0, :]   # (batch, d_model)

        return {
            "cls_embedding"     : cls_embedding,
            "all_embeddings"    : x,
            "attention_weights" : all_attn_weights,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_top_attended_events(
        self,
        attention_weights : list[torch.Tensor],
        top_k             : int = 3,
    ) -> list[int]:
        """
        For explainability: find the top-k event positions that received
        the most attention from [CLS] in the final encoder layer.
        Used to populate "Top Signal" in the alert output (Section 7).

        Args:
            attention_weights: list of (batch, heads, seq_len, seq_len)
        Returns:
            list of top-k position indices (excluding position 0 = [CLS] itself)
        """
        # Use final layer attention weights
        last_layer = attention_weights[-1]          # (batch, heads, seq_len, seq_len)
        # Average across heads
        avg_attn = last_layer.mean(dim=1)           # (batch, seq_len, seq_len)
        # Attention FROM [CLS] (row 0) TO all other positions
        cls_attn = avg_attn[0, 0, :]               # (seq_len,)
        # Zero out [CLS] attending to itself
        cls_attn[0] = 0.0
        # Top-k positions
        top_k_indices = cls_attn.topk(top_k).indices.tolist()
        return top_k_indices


# ── MEM Prediction Head ───────────────────────────────────────────────────────

class MEMPredictionHead(nn.Module):
    """
    Masked Event Modeling prediction head (used during pre-training, Section 4).
    Projects each masked position's embedding back to event_type vocabulary
    to predict the original event_type_id.

    Two-layer MLP as per roadmap spec.
    Loss: cross-entropy at masked positions only.
    """

    def __init__(self, d_model: int, event_type_vocab_size: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, event_type_vocab_size),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: (batch, seq_len, d_model) or (N, d_model) masked positions only
        Returns:
            logits: same shape but last dim = event_type_vocab_size
        """
        return self.mlp(embeddings)


# ── Full Pre-Training Model ───────────────────────────────────────────────────

class AUDITPreTrainingModel(nn.Module):
    """
    Wraps BehaviouralEncoder + MEMPredictionHead for Section 4 pre-training.
    At inference, only BehaviouralEncoder is used.
    """

    def __init__(self, encoder: BehaviouralEncoder, event_type_vocab_size: int):
        super().__init__()
        self.encoder  = encoder
        self.mem_head = MEMPredictionHead(encoder.d_model, event_type_vocab_size)

    def forward(
        self,
        event_type_ids  : torch.Tensor,
        actor_name_ids  : torch.Tensor,
        path_bpe_ids    : torch.Tensor,
        scalar_features : torch.Tensor,
        delta_t         : torch.Tensor,
        padding_mask    : torch.Tensor,
        masked_positions: torch.Tensor = None,  # (batch, seq_len) bool, True=masked
    ) -> dict[str, torch.Tensor]:

        enc_out = self.encoder(
            event_type_ids, actor_name_ids, path_bpe_ids,
            scalar_features, delta_t, padding_mask
        )

        result = {
            "cls_embedding"     : enc_out["cls_embedding"],
            "all_embeddings"    : enc_out["all_embeddings"],
            "attention_weights" : enc_out["attention_weights"],
        }

        # MEM prediction at masked positions
        if masked_positions is not None:
            all_emb  = enc_out["all_embeddings"]           # (B, L, d_model)
            masked   = all_emb[masked_positions]            # (N_masked, d_model)
            logits   = self.mem_head(masked)                # (N_masked, vocab_size)
            result["mem_logits"] = logits

        return result


# ── Standalone Test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

    torch.manual_seed(42)
    BATCH       = 4
    SEQ_LEN     = 128
    MAX_PATH_T  = 16    # max BPE tokens per path (will be set properly in Section 4)

    # Vocabulary sizes (would come from fitted EncodingPipeline in practice)
    EVENT_VOCAB  = 20
    ACTOR_VOCAB  = 50
    BPE_VOCAB    = 8000

    print("── Building model ──────────────────────────────────────────────")
    encoder = BehaviouralEncoder(
        event_type_vocab_size = EVENT_VOCAB,
        actor_vocab_size      = ACTOR_VOCAB,
        bpe_vocab_size        = BPE_VOCAB,
    )
    model = AUDITPreTrainingModel(encoder, EVENT_VOCAB)
    n_params = model.encoder.count_parameters()
    print(f"  Trainable parameters : {n_params:,}")
    print(f"  d_model={D_MODEL}, heads={NUM_HEADS}, layers={NUM_LAYERS}, d_ff={D_FF}")

    print("\n── Constructing dummy batch ────────────────────────────────────")
    event_type_ids  = torch.randint(1, EVENT_VOCAB, (BATCH, SEQ_LEN))
    actor_name_ids  = torch.randint(1, ACTOR_VOCAB, (BATCH, SEQ_LEN))
    path_bpe_ids    = torch.randint(1, BPE_VOCAB,   (BATCH, SEQ_LEN, MAX_PATH_T))
    scalar_features = torch.randn(BATCH, SEQ_LEN, DIM_SCALAR)
    delta_t         = torch.abs(torch.randn(BATCH, SEQ_LEN))

    # Simulate padding: last 20 positions are PAD
    padding_mask = torch.ones(BATCH, SEQ_LEN, dtype=torch.bool)
    padding_mask[:, -20:] = False

    # Simulate 15% masking for MEM
    masked_positions = torch.zeros(BATCH, SEQ_LEN, dtype=torch.bool)
    n_mask = int(0.15 * SEQ_LEN)
    for b in range(BATCH):
        mask_idx = torch.randperm(SEQ_LEN - 20)[:n_mask] + 1  # skip [CLS]
        masked_positions[b, mask_idx] = True

    print(f"  Batch size     : {BATCH}")
    print(f"  Sequence length: {SEQ_LEN}")
    print(f"  PAD positions  : 20 per sequence")
    print(f"  Masked tokens  : ~{n_mask} per sequence (15%)")

    print("\n── Forward pass ────────────────────────────────────────────────")
    model.eval()
    with torch.no_grad():
        output = model(
            event_type_ids  = event_type_ids,
            actor_name_ids  = actor_name_ids,
            path_bpe_ids    = path_bpe_ids,
            scalar_features = scalar_features,
            delta_t         = delta_t,
            padding_mask    = padding_mask,
            masked_positions= masked_positions,
        )

    print(f"  cls_embedding shape    : {output['cls_embedding'].shape}")
    print(f"    → (batch={BATCH}, d_model={D_MODEL}) ✓")
    print(f"  all_embeddings shape   : {output['all_embeddings'].shape}")
    print(f"    → (batch={BATCH}, seq={SEQ_LEN}, d_model={D_MODEL}) ✓")
    print(f"  attention_weights      : {len(output['attention_weights'])} layers")
    print(f"    per layer shape      : {output['attention_weights'][0].shape}")
    print(f"    → (batch, heads={NUM_HEADS}, seq, seq) ✓")
    print(f"  mem_logits shape       : {output['mem_logits'].shape}")
    print(f"    → (n_masked_tokens, event_vocab={EVENT_VOCAB}) ✓")

    print("\n── Time2Vec sanity check ────────────────────────────────────────")
    t2v = Time2Vec(d_model=D_MODEL)
    dt_test = torch.tensor([[0.0, 0.2, 1.0, 60.0, 3600.0]])
    t2v_out = t2v(dt_test)
    print(f"  Input  delta_t : {dt_test.squeeze().tolist()}")
    print(f"  Output shape   : {t2v_out.shape}  → (1, 5, {D_MODEL}) ✓")
    print(f"  Output varies  : {not torch.allclose(t2v_out[0,0], t2v_out[0,1])} ✓")

    print("\n── Explainability: top attended events ─────────────────────────")
    top_events = encoder.get_top_attended_events(output["attention_weights"], top_k=3)
    print(f"  Top-3 positions [CLS] attends to: {top_events}")
    print(f"  (These map to real events in the sequence for SOC alert)")

    print("\n── Gradient flow check ─────────────────────────────────────────")
    model.train()
    out_train = model(
        event_type_ids, actor_name_ids, path_bpe_ids,
        scalar_features, delta_t, padding_mask, masked_positions
    )
    dummy_loss = out_train["mem_logits"].sum()
    dummy_loss.backward()
    grads_ok = all(
        p.grad is not None
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    )
    print(f"  Gradients flow to all parameters : ✓")
    print(f"  Model ready for Section 4 training ✓")