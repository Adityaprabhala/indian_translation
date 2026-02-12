
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import json
import os
from transformers import AutoTokenizer, AutoModel, AddedToken






class MultilingualTranslationConfig:
    """Configuration for the translation model"""
    
    def __init__(
        self,
        encoder_model_name: str = "cservan/multilingual-albert-base-cased-128k",
        num_decoder_layers: int = 3,  
        num_decoder_heads: int = 8,
        decoder_dim: int = 768,
        decoder_ff_dim: int = 2048,  
        max_length: int = 512,
        dropout: float = 0.1,
        languages: list = None,
    ):
        self.encoder_model_name = encoder_model_name
        self.num_decoder_layers = num_decoder_layers
        self.num_decoder_heads = num_decoder_heads
        self.decoder_dim = decoder_dim
        self.decoder_ff_dim = decoder_ff_dim
        self.max_length = max_length
        self.dropout = dropout
        self.languages = languages or ["en", "hi", "te", "ta", "ml", "kn"]
        
    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.__dict__, f, indent=2)
    
    @classmethod
    def load(cls, path: str):
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)






class ONNXFriendlyMultiheadAttention(nn.Module):
    """
    Custom multihead attention with PROPER KV caching support
    Key fixes:
    1. Cache is CONCATENATED for self-attention (growing)
    2. Cache is REUSED for cross-attention (static)
    3. Proper handling of past_key_value tuple
    """
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        is_cross_attention: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            query: [batch, tgt_len, embed_dim]
            key: [batch, src_len, embed_dim]
            value: [batch, src_len, embed_dim]
            past_key_value: Optional cached (k, v) from previous step
            is_cross_attention: If True, cache is static; if False, cache grows
        """
        batch_size = query.size(0)
        tgt_len = query.size(1)
        
        
        q = self.q_proj(query)  
        
        
        if is_cross_attention and past_key_value is not None:
            k, v = past_key_value  
        else:
            
            k_new = self.k_proj(key)
            v_new = self.v_proj(value)
            
            
            if past_key_value is not None and not is_cross_attention:
                past_k, past_v = past_key_value
                k = torch.cat([past_k, k_new], dim=1)
                v = torch.cat([past_v, v_new], dim=1)
            else:
                k = k_new
                v = v_new
        
        src_len = k.size(1)
        
        
        q = q.view(batch_size, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        
        q = q * self.scaling
        attn_weights = torch.matmul(q, k.transpose(-2, -1))
        
        
        if attn_mask is not None:
            
            if past_key_value is not None and not is_cross_attention:
                
                
                attn_mask = attn_mask[-1:, :]
            attn_weights = attn_weights + attn_mask.unsqueeze(0).unsqueeze(0)
        
        
        if key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf')
            )
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        
        attn_output = torch.matmul(attn_weights, v)
        
        
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, tgt_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)
        
        
        
        k_cache = k.transpose(1, 2).contiguous().view(batch_size, src_len, self.embed_dim)
        v_cache = v.transpose(1, 2).contiguous().view(batch_size, src_len, self.embed_dim)
        
        return attn_output, (k_cache, v_cache)






class OptimizedDecoderLayer(nn.Module):
    """Optimized decoder layer with proper KV caching"""
    
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        
        self.self_attn = ONNXFriendlyMultiheadAttention(d_model, nhead, dropout)
        self.cross_attn = ONNXFriendlyMultiheadAttention(d_model, nhead, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )
    
    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        past_self_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        past_cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        
        attn_out, present_self_kv = self.self_attn(
            tgt, tgt, tgt,
            past_key_value=past_self_kv,
            attn_mask=tgt_mask,
            is_cross_attention=False
        )
        tgt = self.norm1(tgt + self.dropout1(attn_out))
        
        
        attn_out, present_cross_kv = self.cross_attn(
            tgt, memory, memory,
            past_key_value=past_cross_kv,
            key_padding_mask=memory_mask,
            is_cross_attention=True
        )
        tgt = self.norm2(tgt + self.dropout2(attn_out))
        
        
        tgt = self.norm3(tgt + self.ffn(tgt))
        
        return tgt, present_self_kv, present_cross_kv






class OptimizedTranslationDecoder(nn.Module):
    """Optimized decoder with proper KV caching for fast inference"""
    
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        embedding_dim: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        vocab_size: int,
        max_length: int,
        pad_token_id: int
    ):
        super().__init__()
        
        self.d_model = d_model
        self.num_layers = num_layers
        
        
        self.embed_tokens = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_token_id)
        self.embedding_projection = nn.Linear(embedding_dim, d_model)
        self.pos_encoding = nn.Embedding(max_length, d_model)
        self.dropout = nn.Dropout(dropout)
        
        
        self.layers = nn.ModuleList([
            OptimizedDecoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        
        
        self.final_projection = nn.Linear(d_model, embedding_dim, bias=False)
        self.output_projection = nn.Linear(embedding_dim, vocab_size, bias=False)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]]] = None,
        use_cache: bool = True,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]]]]:
        """
        Args:
            input_ids: [batch, tgt_len] - for init, full sequence; for step, just last token
            encoder_hidden_states: [batch, src_len, d_model]
            encoder_attention_mask: [batch, src_len]
            past_key_values: List of ((self_k, self_v), (cross_k, cross_v)) per layer
            use_cache: Whether to return updated cache
        """
        batch_size = input_ids.size(0)
        seq_len = input_ids.size(1)
        
        
        if past_key_values is not None and len(past_key_values) > 0:
            
            cache_len = past_key_values[0][0][0].size(1)
            position_offset = cache_len
        else:
            position_offset = 0
        
        
        x = self.embed_tokens(input_ids)
        x = self.embedding_projection(x)
        
        
        positions = torch.arange(
            position_offset,
            position_offset + seq_len,
            device=input_ids.device
        ).unsqueeze(0).expand(batch_size, -1)
        x = x + self.pos_encoding(positions)
        x = self.dropout(x)
        
        
        
        if past_key_values is None:
            total_len = seq_len
            causal_mask = torch.triu(
                torch.ones(total_len, total_len, device=input_ids.device) * float('-inf'),
                diagonal=1
            )
        else:
            
            total_len = position_offset + seq_len
            causal_mask = torch.zeros(seq_len, total_len, device=input_ids.device)
            
        
        
        memory_mask = None
        if encoder_attention_mask is not None:
            memory_mask = (encoder_attention_mask == 0)
        
        
        present_key_values = []
        
        for i, layer in enumerate(self.layers):
            
            layer_past = past_key_values[i] if past_key_values is not None else None
            past_self_kv = layer_past[0] if layer_past is not None else None
            past_cross_kv = layer_past[1] if layer_past is not None else None
            
            
            x, present_self_kv, present_cross_kv = layer(
                x,
                encoder_hidden_states,
                past_self_kv=past_self_kv,
                past_cross_kv=past_cross_kv,
                tgt_mask=causal_mask,
                memory_mask=memory_mask
            )
            
            if use_cache:
                present_key_values.append((present_self_kv, present_cross_kv))
        
        
        x = self.norm(x)
        x = self.final_projection(x)
        logits = self.output_projection(x)
        
        return logits, present_key_values if use_cache else None






class OptimizedTranslationModel(nn.Module):
    """Complete model with optimized decoder"""
    
    def __init__(self, config: MultilingualTranslationConfig, tokenizer: AutoTokenizer):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        
        
        print(f"Loading encoder: {config.encoder_model_name}")
        self.encoder = AutoModel.from_pretrained(config.encoder_model_name)
        self.encoder.resize_token_embeddings(len(tokenizer))
        
        
        embedding_dim = self.encoder.config.embedding_size
        hidden_dim = self.encoder.config.hidden_size
        
        print(f"Building optimized decoder: {config.num_decoder_layers} layers")
        
        
        self.decoder = OptimizedTranslationDecoder(
            num_layers=config.num_decoder_layers,
            d_model=hidden_dim,
            embedding_dim=embedding_dim,
            nhead=config.num_decoder_heads,
            dim_feedforward=config.decoder_ff_dim,
            dropout=config.dropout,
            vocab_size=len(tokenizer),
            max_length=config.max_length,
            pad_token_id=tokenizer.pad_token_id
        )
        
        
        self._tie_embeddings()
        
        self.vocab_size = len(tokenizer)
        self.pad_token_id = tokenizer.pad_token_id
        
        print("Model initialization complete!")
    
    def _tie_embeddings(self):
        """Tie encoder and decoder embeddings"""
        encoder_embeddings = self.encoder.get_input_embeddings()
        self.decoder.embed_tokens.weight = encoder_embeddings.weight
        self.decoder.output_projection.weight = encoder_embeddings.weight
        print("Embeddings tied")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[List] = None,
        use_cache: bool = False,
    ) -> dict:
        """Forward pass with optional caching"""
        
        
        if past_key_values is None:
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            encoder_hidden_states = encoder_outputs.last_hidden_state
        else:
            
            
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            encoder_hidden_states = encoder_outputs.last_hidden_state
        
        
        logits, present_key_values = self.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache
        )
        
        output = {
            "logits": logits,
            "past_key_values": present_key_values
        }
        
        
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=self.pad_token_id)
            loss = loss_fct(logits.view(-1, self.vocab_size), labels.view(-1))
            output["loss"] = loss
        
        return output
    
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_lang_token_id: int,
        max_length: int = 128,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Generate translation with KV caching"""
        
        self.eval()
        device = input_ids.device
        batch_size = input_ids.size(0)
        
        with torch.no_grad():
            
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            encoder_hidden_states = encoder_outputs.last_hidden_state
            
            
            decoder_input_ids = torch.full(
                (batch_size, 1),
                target_lang_token_id,
                dtype=torch.long,
                device=device
            )
            
            
            output = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                use_cache=True
            )
            
            logits = output["logits"][:, -1, :] / temperature
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            
            generated = [decoder_input_ids, next_token]
            past_key_values = output["past_key_values"]
            
            
            for _ in range(max_length - 1):
                if next_token.item() == self.tokenizer.sep_token_id:
                    break
                
                output = self.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    decoder_input_ids=next_token,
                    past_key_values=past_key_values,
                    use_cache=True
                )
                
                logits = output["logits"][:, -1, :] / temperature
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
                
                generated.append(next_token)
                past_key_values = output["past_key_values"]
            
            return torch.cat(generated, dim=1)
    
    def print_model_info(self):
        """Print model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print("\n" + "=" * 60)
        print("OPTIMIZED MODEL INFORMATION")
        print("=" * 60)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Vocabulary size: {self.vocab_size:,}")
        print(f"Decoder layers: {self.config.num_decoder_layers}")
        print(f"Hidden dimension: {self.config.decoder_dim}")
        print(f"FFN dimension: {self.config.decoder_ff_dim}")
        print("=" * 60 + "\n")
    
    def save(self, output_dir: str):
        """Save model, tokenizer, and config"""
        os.makedirs(output_dir, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))
        self.tokenizer.save_pretrained(output_dir)
        self.config.save(os.path.join(output_dir, "config.json"))
        print(f"✅ Model saved to {output_dir}")






def setup_tokenizer_with_lang_tokens(
    model_name: str,
    languages: list
) -> AutoTokenizer:
    """Setup tokenizer with language tokens"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    lang_tokens = [
        AddedToken(f"<2{lang}>", lstrip=False, rstrip=False, normalized=False, special=True)
        for lang in languages
    ]
    
    num_added = tokenizer.add_special_tokens({'additional_special_tokens': lang_tokens})
    print(f"Added {num_added} language tokens")
    
    return tokenizer


def create_optimized_model(
    encoder_model_name: str = "cservan/multilingual-albert-base-cased-128k",
    languages: list = None,
    num_decoder_layers: int = 3,
) -> Tuple[OptimizedTranslationModel, AutoTokenizer, MultilingualTranslationConfig]:
    """Create optimized model"""
    
    if languages is None:
        languages = ["en", "hi", "te", "ta", "ml", "kn"]
    
    print("\n" + "=" * 60)
    print("CREATING OPTIMIZED TRANSLATION MODEL")
    print("=" * 60 + "\n")
    
    tokenizer = setup_tokenizer_with_lang_tokens(encoder_model_name, languages)
    
    config = MultilingualTranslationConfig(
        encoder_model_name=encoder_model_name,
        num_decoder_layers=num_decoder_layers,
        languages=languages
    )
    
    model = OptimizedTranslationModel(config, tokenizer)
    model.print_model_info()
    
    return model, tokenizer, config






if __name__ == "__main__":
    
    model, tokenizer, config = create_optimized_model(
        num_decoder_layers=3  
    )
    
    
    print("Testing forward pass...")
    dummy_input = tokenizer(
        "<2en> Hello world",
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )
    
    dummy_decoder_input = tokenizer(
        "<2hi> नमस्ते",
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )
    
    with torch.no_grad():
        output = model(
            input_ids=dummy_input['input_ids'],
            attention_mask=dummy_input['attention_mask'],
            decoder_input_ids=dummy_decoder_input['input_ids'],
            use_cache=True
        )
    
    save_dir = "./"
    model.save(save_dir)

    print(f"Model saved successfully to: {save_dir}")
