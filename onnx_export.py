
import torch
import torch.nn as nn
import os
from transformers import AutoTokenizer
import sys





def export_models(model_dir: str, output_dir: str = "./onnx_optimized"):
    """Export encoder and decoder models with proper KV caching"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*70)
    print("EXPORTING MODELS TO ONNX WITH PROPER KV CACHING")
    print("="*70)
    
   
    print(f"\n📂 Loading model from {model_dir}...")
    from base import OptimizedTranslationModel, MultilingualTranslationConfig

    config = MultilingualTranslationConfig.load(os.path.join(model_dir, "config.json"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = OptimizedTranslationModel(config, tokenizer)

    state_dict = torch.load(
        os.path.join(model_dir, "pytorch_model.bin"),
        map_location="cpu"
    )
    model.load_state_dict(state_dict)
    model.eval()

    print(f"✓ Model loaded: {config.num_decoder_layers} layers, dim={config.decoder_dim}")

   
   
   

    print("\n🚀 Exporting encoder.onnx...")

    class EncoderWrapper(nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids, attention_mask):
            return self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            ).last_hidden_state

    encoder_wrapper = EncoderWrapper(model.encoder)

    dummy_input_ids = torch.randint(0, 1000, (1, 10), dtype=torch.long)
    dummy_mask = torch.ones((1, 10), dtype=torch.long)

    torch.onnx.export(
        encoder_wrapper,
        (dummy_input_ids, dummy_mask),
        os.path.join(output_dir, "encoder.onnx"),
        export_params=True,
        opset_version=17,
        do_constant_folding=False,
        input_names=["input_ids", "attention_mask"],
        output_names=["encoder_hidden_states"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "src_len"},
            "attention_mask": {0: "batch", 1: "src_len"},
            "encoder_hidden_states": {0: "batch", 1: "src_len"}
        }
    )

    print(f"✅ Saved encoder.onnx")

   

    print("\n🚀 Exporting decoder_init.onnx...")

    class DecoderInitWrapper(nn.Module):
        def __init__(self, decoder, num_layers):
            super().__init__()
            self.decoder = decoder
            self.num_layers = num_layers

        def forward(self, decoder_input_ids, encoder_hidden_states, encoder_attention_mask):
            
            logits, present_kv = self.decoder(
                input_ids=decoder_input_ids,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                past_key_values=None,
                use_cache=True
            )

           
            outputs = [logits]
            for layer_kv in present_kv:
                self_k, self_v = layer_kv[0]
                cross_k, cross_v = layer_kv[1]
                outputs.extend([self_k, self_v, cross_k, cross_v])

            return tuple(outputs)

    init_wrapper = DecoderInitWrapper(model.decoder, config.num_decoder_layers)

    batch = 1
    src_len = 10
    tgt_len = 1 
    hidden_dim = config.decoder_dim

    dummy_dec_ids = torch.randint(0, 1000, (batch, tgt_len), dtype=torch.long)
    dummy_enc_hidden = torch.randn((batch, src_len, hidden_dim))
    dummy_enc_mask = torch.ones((batch, src_len), dtype=torch.long)

   
    init_output_names = ["logits"]
    for i in range(config.num_decoder_layers):
        init_output_names.extend([
            f"present_self_k_{i}",
            f"present_self_v_{i}",
            f"present_cross_k_{i}",
            f"present_cross_v_{i}"
        ])

    torch.onnx.export(
        init_wrapper,
        (dummy_dec_ids, dummy_enc_hidden, dummy_enc_mask),
        os.path.join(output_dir, "decoder_init.onnx"),
        export_params=True,
        opset_version=17,
        do_constant_folding=False,
        input_names=["decoder_input_ids", "encoder_hidden_states", "encoder_attention_mask"],
        output_names=init_output_names,
        dynamic_axes={
            "decoder_input_ids": {0: "batch"},
            "encoder_hidden_states": {0: "batch", 1: "src_len"},
            "encoder_attention_mask": {0: "batch", 1: "src_len"},
            "logits": {0: "batch"},
            
            **{f"present_self_k_{i}": {0: "batch", 1: "cache_len"} for i in range(config.num_decoder_layers)},
            **{f"present_self_v_{i}": {0: "batch", 1: "cache_len"} for i in range(config.num_decoder_layers)},
            **{f"present_cross_k_{i}": {0: "batch", 1: "src_len"} for i in range(config.num_decoder_layers)},
            **{f"present_cross_v_{i}": {0: "batch", 1: "src_len"} for i in range(config.num_decoder_layers)},
        }
    )

    print(f"✅ Saved decoder_init.onnx")

    
    print("\n🚀 Exporting decoder_step.onnx...")

    class DecoderStepWrapper(nn.Module):
        def __init__(self, decoder, num_layers):
            super().__init__()
            self.decoder = decoder
            self.num_layers = num_layers

        def forward(
            self,
            decoder_input_ids,
            encoder_attention_mask,
            *past_kvs  
        ):
            """
            Runs decoder with cache, returns logits + updated cache
            past_kvs: [self_k_0, self_v_0, cross_k_0, cross_v_0, self_k_1, ...]
            Note: encoder_hidden_states NOT needed - it's in cross_k/cross_v cache!
            """
            
            past_key_values = []
            for i in range(self.num_layers):
                idx = i * 4
                self_kv = (past_kvs[idx], past_kvs[idx + 1])
                cross_kv = (past_kvs[idx + 2], past_kvs[idx + 3])
                past_key_values.append((self_kv, cross_kv))

           
           
           
            encoder_hidden_states = past_kvs[2] 

            logits, present_kv = self.decoder(
                input_ids=decoder_input_ids,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                past_key_values=past_key_values,
                use_cache=True
            )

           
            outputs = [logits]
            for layer_kv in present_kv:
                self_k, self_v = layer_kv[0]
                cross_k, cross_v = layer_kv[1]
                outputs.extend([self_k, self_v, cross_k, cross_v])

            return tuple(outputs)

    step_wrapper = DecoderStepWrapper(model.decoder, config.num_decoder_layers)

   
    cache_len = 2 
    dummy_step_ids = torch.randint(0, 1000, (batch, 1), dtype=torch.long) 

   
    dummy_past_kvs = []
    for i in range(config.num_decoder_layers):
       
        dummy_past_kvs.append(torch.randn((batch, cache_len, hidden_dim))) 
        dummy_past_kvs.append(torch.randn((batch, cache_len, hidden_dim))) 
       
        dummy_past_kvs.append(torch.randn((batch, src_len, hidden_dim))) 
        dummy_past_kvs.append(torch.randn((batch, src_len, hidden_dim))) 

   
    step_input_names = ["decoder_input_ids", "encoder_attention_mask"]
    for i in range(config.num_decoder_layers):
        step_input_names.extend([
            f"past_self_k_{i}",
            f"past_self_v_{i}",
            f"past_cross_k_{i}",
            f"past_cross_v_{i}"
        ])

   
    step_output_names = init_output_names

    torch.onnx.export(
        step_wrapper,
        (dummy_step_ids, dummy_enc_mask, *dummy_past_kvs),
        os.path.join(output_dir, "decoder_step.onnx"),
        export_params=True,
        opset_version=17,
        do_constant_folding=False,
        input_names=step_input_names,
        output_names=step_output_names,
        dynamic_axes={
            "decoder_input_ids": {0: "batch"},
            "encoder_attention_mask": {0: "batch", 1: "src_len"},
            "logits": {0: "batch"},
           
            **{f"past_self_k_{i}": {0: "batch", 1: "cache_len"} for i in range(config.num_decoder_layers)},
            **{f"past_self_v_{i}": {0: "batch", 1: "cache_len"} for i in range(config.num_decoder_layers)},
            **{f"past_cross_k_{i}": {0: "batch", 1: "src_len"} for i in range(config.num_decoder_layers)},
            **{f"past_cross_v_{i}": {0: "batch", 1: "src_len"} for i in range(config.num_decoder_layers)},
           
            **{f"present_self_k_{i}": {0: "batch", 1: "new_cache_len"} for i in range(config.num_decoder_layers)},
            **{f"present_self_v_{i}": {0: "batch", 1: "new_cache_len"} for i in range(config.num_decoder_layers)},
            **{f"present_cross_k_{i}": {0: "batch", 1: "src_len"} for i in range(config.num_decoder_layers)},
            **{f"present_cross_v_{i}": {0: "batch", 1: "src_len"} for i in range(config.num_decoder_layers)},
        }
    )

    print(f"✅ Saved decoder_step.onnx")

   
   
   

    print("\n🔍 Verifying exports...")

    import onnx
    import onnxruntime as ort

   
    for name in ["encoder", "decoder_init", "decoder_step"]:
        model_path = os.path.join(output_dir, f"{name}.onnx")
        onnx_model = onnx.load(model_path)

        print(f"\n{name}.onnx:")
        print(f"  Inputs: {len(onnx_model.graph.input)}")
        print(f"  Outputs: {len(onnx_model.graph.output)}")

       
        session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        print(f"  ✓ Loadable with ONNX Runtime")

   
    print("\n🧪 Running inference test...")

    encoder_session = ort.InferenceSession(
        os.path.join(output_dir, "encoder.onnx"),
        providers=['CPUExecutionProvider']
    )
    init_session = ort.InferenceSession(
        os.path.join(output_dir, "decoder_init.onnx"),
        providers=['CPUExecutionProvider']
    )
    step_session = ort.InferenceSession(
        os.path.join(output_dir, "decoder_step.onnx"),
        providers=['CPUExecutionProvider']
    )

   
    test_input = torch.randint(0, 1000, (1, 8), dtype=torch.long)
    test_mask = torch.ones((1, 8), dtype=torch.long)

   
    enc_out = encoder_session.run(
        None,
        {
            "input_ids": test_input.numpy(),
            "attention_mask": test_mask.numpy()
        }
    )[0]
    print(f"  ✓ Encoder output: {enc_out.shape}")

   
    first_token = torch.randint(0, 1000, (1, 1), dtype=torch.long)
    init_outputs = init_session.run(
        None,
        {
            "decoder_input_ids": first_token.numpy(),
            "encoder_hidden_states": enc_out,
            "encoder_attention_mask": test_mask.numpy()
        }
    )

    logits = init_outputs[0]
    caches = init_outputs[1:]
    print(f"  ✓ Init logits: {logits.shape}")
    print(f"  ✓ Generated {len(caches)} cache tensors")
    print(f"  ✓ Self-attention cache: {caches[0].shape}")
    print(f"  ✓ Cross-attention cache: {caches[2].shape}")

   
    next_token = torch.randint(0, 1000, (1, 1), dtype=torch.long)

   
    step_inputs = {
        "decoder_input_ids": next_token.numpy(),
        "encoder_attention_mask": test_mask.numpy()
    }

   
    cache_idx = 0
    for i in range(config.num_decoder_layers):
        step_inputs[f"past_self_k_{i}"] = caches[cache_idx]
        step_inputs[f"past_self_v_{i}"] = caches[cache_idx + 1]
        step_inputs[f"past_cross_k_{i}"] = caches[cache_idx + 2]
        step_inputs[f"past_cross_v_{i}"] = caches[cache_idx + 3]
        cache_idx += 4

    step_outputs = step_session.run(None, step_inputs)
    logits_step = step_outputs[0]
    caches_step = step_outputs[1:]

    print(f"  ✓ Step logits: {logits_step.shape}")
    print(f"  ✓ Updated cache (self-attn): {caches_step[0].shape}")

    print("\n" + "="*70)
    print("✅ EXPORT COMPLETE!")
    print("="*70)
    print(f"\nFiles saved to: {output_dir}/")
    


if __name__ == "__main__":
    MODEL_DIR =  ""
    OUTPUT_DIR = ""

    export_models(MODEL_DIR, OUTPUT_DIR)
