import torch
import os
import time
from transformers import AutoTokenizer
from base import OptimizedTranslationModel, MultilingualTranslationConfig


class Translator:
    def __init__(self, model_path, device="cuda"):
        self.device = device

        self.config = MultilingualTranslationConfig.load(
            os.path.join(model_path, "config.json")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        self.model = OptimizedTranslationModel(self.config, self.tokenizer)
        self.model.load_state_dict(
            torch.load(
                os.path.join(model_path, "pytorch_model.bin"),
                map_location=device
            )
        )
        self.model.to(device)
        self.model.eval()

        self.sep_id = self.tokenizer.sep_token_id

    @torch.no_grad()
    def translate(
        self,
        text: str,
        target_lang: str,
        max_len: int = 32,
        temperature: float = 1.0
    ):
        timings = {}

        
        t0 = time.perf_counter()

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        ).to(self.device)

        encoder_outputs = self.model.encoder(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )
        encoder_hidden_states = encoder_outputs.last_hidden_state

        timings["encode"] = (time.perf_counter() - t0) * 1000

        
        t1 = time.perf_counter()

        lang_token = self.tokenizer.encode(
            f"<2{target_lang}>",
            add_special_tokens=False
        )[0]

        decoder_input = torch.tensor(
            [[lang_token]],
            dtype=torch.long,
            device=self.device
        )

        
        logits, past_key_values = self.model.decoder(
            input_ids=decoder_input,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=inputs["attention_mask"],
            past_key_values=None,
            use_cache=True
        )

        logits = logits[:, -1, :] / temperature
        next_token = torch.argmax(logits, dim=-1, keepdim=True)

        generated = [decoder_input, next_token]

        timings["init"] = (time.perf_counter() - t1) * 1000

        
        t2 = time.perf_counter()
        step_count = 0

        for _ in range(max_len - 1):
            if next_token.item() == self.sep_id:
                break


            logits, past_key_values = self.model.decoder(
                input_ids=next_token,  
                encoder_hidden_states=encoder_hidden_states,  
                encoder_attention_mask=inputs["attention_mask"],
                past_key_values=past_key_values,  
                use_cache=True
            )

            logits = logits[:, -1, :] / temperature
            next_token = torch.argmax(logits, dim=-1, keepdim=True)

            generated.append(next_token)
            step_count += 1

        timings["steps"] = (time.perf_counter() - t2) * 1000
        timings["tokens"] = step_count

        
        tokens = torch.cat(generated, dim=1)
        text_out = self.tokenizer.decode(
            tokens[0],
            skip_special_tokens=True
        )

        timings["total"] = timings["encode"] + timings["init"] + timings["steps"]
        timings["avg_token"] = (
            timings["steps"] / max(1, step_count)
        )

        return text_out, timings


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    translator = Translator(
        model_path="./migration",   
        device=device
    )

    test_cases = [
    ("Hello,how are you?", "te"),  
    ("क्या आपने खाना खाया?", "en"),  
    ("சாப்பிட்டீர்களா? எனக்கு பசிக்கிறது.", "te"),  
    ("హైదరాబాద్‌: యూట్యూబర్‌ అన్వేష్‌పై కేసు నమోదైంది. ఇటీవల సోషల్‌ మీడియాలో ఆయన వివాదాస్పద వ్యాఖ్యలు చేశారంటూ సినీనటి కరాటే కల్యాణి పోలీసులకు ఫిర్యాదు చేశారు. అభ్యంతర కంటెంట్‌ ప్రచారం చేశారని అందులో పేర్కొన్నారు. దీంతో అన్వేష్‌పై పోలీసులు కేసు నమోదు చేశారు.", "en"), 
    ("ನನಗೆ ಸ್ವಲ್ಪ ಸಹಾಯ ಬೇಕು, ದಯವಿಟ್ಟು ಬನ್ನಿ.", "te"), 
    ("Where is my phone? I cannot find it.", "en"),  
    ("आज मौसम बहुत सुहावना है।", "en"),  
    ("வீட்டிற்கு சென்றதும் எனக்கு போன் செய்.", "te"),  
    ("రేపు మనం సినిమాకి వెళ్దామా?", "en"),  
    ("ನೀವು ಏನು ಮಾಡುತ್ತಿದ್ದೀರಿ?", "te"),  
    ("Indian scripts use complex characters (like matras/vowels attached to consonants). A single visible Indian often requires multiple bytes in UTF-8 encoding. Many tokenizers see these as several distinct tokens, whereas an English character is almost always just a small part of one token.", "te"),  
    ("मुझे बहुत नींद आ रही है, शुभ रात्रि।", "en"),  
    ("இந்த வேலை மிகவும் அவசரமானது.", "te"),
    ("బస్సు ఎప్పుడు వస్తుంది?", "en"),  
    ("ನಾನು ನಿನ್ನನ್ನು ಪ್ರೀತಿಸುತ್ತೇನೆ.", "te"),  
]

    print("\n" + "=" * 70)
    print("🚀 OPTIMIZED TRANSLATION SYSTEM (PROPER KV CACHING)")
    print("=" * 70)

    for text, lang in test_cases:
        output, t = translator.translate(
            text,
            target_lang=lang,
            max_len=32,
            temperature=0.8
        )

        print("\n" + "=" * 70)
        print(f"Source: {text}")
        print(f"Target: {lang}")

        print("\n⏱️  Timing Breakdown:")
        print(f"    Encode: {t['encode']:.3f} ms")
        print(f"    Init:   {t['init']:.3f} ms")
        print(f"    Steps:  {t['steps']:.3f} ms ({t['tokens']} tokens)")
        print(f"    Avg/token: {t['avg_token']:.3f} ms")
        print(f"    Total:  {t['total']:.3f} ms")

        print(f"\n✅ Translation: {output}")
