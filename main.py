import os
import torch
import gradio as gr
from slm.custom_tokenizer import SharedBPE
from slm.custom_transformer import Transformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAPPING_FILE = "mapping_20440.json"
CHECKPOINT_PATH = "checkpoints/checkpoint_step_76000.pt"

tokenizer = SharedBPE(MAPPING_FILE)
PAD_IDX = tokenizer.vocab_size + 1
vocab_size_param = PAD_IDX + 1

model = Transformer(
    vocab_size=vocab_size_param,
    d_model=64,
    num_heads=4,
    num_layers=2,
    d_ff=128,
    pad_idx=PAD_IDX
).to(DEVICE)

if os.path.exists(CHECKPOINT_PATH):
    try:
        print(f"Loading weights from {CHECKPOINT_PATH}...")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)

        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint,
                                                                  dict) and "model_state_dict" in checkpoint else checkpoint

        model.load_state_dict(state_dict, strict=False)
        model.eval()
        print("Weights loaded!")
    except Exception as e:
        print(f"Error loading weights: {e}")
        print("CONTINUING WITH RANDOM WEIGHTS (Translation will be nonsense, but the UI will work)")
else:
    print("No checkpoint found. Using random weights.")


def generate_translation(src_text, direction_str, max_len=60):
    if not src_text or not src_text.strip():
        return ""

    if direction_str == "Ukrainian → English":
        src_lang_id = 1
        tgt_lang_id = 0
    else:
        src_lang_id = 0
        tgt_lang_id = 1

    src_tokens = [tokenizer.TOK_START] + tokenizer.encode(src_text) + [tokenizer.TOK_END]
    src_tensor = torch.tensor(src_tokens).unsqueeze(0).to(DEVICE)

    src_lang_tensor = torch.tensor([src_lang_id]).to(DEVICE)
    tgt_lang_tensor = torch.tensor([tgt_lang_id]).to(DEVICE)

    with torch.no_grad():
        src_mask = model.make_src_mask(src_tensor)

        src_lang_emb = model.lang_embedding(src_lang_tensor).unsqueeze(1)
        enc_input = model.enc_embedding(src_tensor)
        enc_input = enc_input + src_lang_emb
        enc_input = model.enc_pos_encoder(enc_input)

        x_enc = enc_input
        for layer in model.encoder_layers:
            x_enc = layer(x_enc, src_mask)

        ys = torch.tensor([[tokenizer.TOK_START]]).to(DEVICE)

        for _ in range(max_len):
            tgt_mask = model.make_tgt_mask(ys)
            tgt_lang_emb = model.lang_embedding(tgt_lang_tensor).unsqueeze(1)
            dec_input = model.dec_embedding(ys)
            dec_input = dec_input + tgt_lang_emb
            dec_input = model.dec_pos_encoder(dec_input)

            x_dec = dec_input
            for layer in model.decoder_layers:
                x_dec = layer(x_dec, x_enc, src_mask, tgt_mask)

            logits = model.final_linear(x_dec)
            next_token_logits = logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).item()

            if next_token == tokenizer.TOK_END:
                break

            ys = torch.cat([ys, torch.tensor([[next_token]]).to(DEVICE)], dim=1)

    return tokenizer.decode(ys.squeeze().tolist()[1:])


def build_ui():
    custom_css = """
    .gradio-container { 
        max-width: 100% !important; 
        margin: 0 !important;
        min-height: 100vh !important;
        background-color: #0f172a !important;
    }
    .translator-container {
        border: 1px solid #1e293b !important;
        background: #1e293b !important;
        border-radius: 16px !important;
        padding: 2rem !important;
    }
    textarea {
        background-color: #0f172a !important;
        color: #f8fafc !important;
        border: 1px solid #334155 !important;
        font-size: 18px !important;
    }
    .header-box {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    label { color: #cbd5e1 !important; }
    """

    with gr.Blocks(css=custom_css) as demo:
        with gr.Column(elem_classes="header-box"):
            gr.Markdown("# Custom Transformer Translator")
            # gr.Markdown("Based on Encoder_final.ipynb • Ukrainian ↔ English")

        with gr.Column(elem_classes="translator-container"):
            with gr.Row():
                direction = gr.Dropdown(
                    choices=["Ukrainian → English", "English → Ukrainian"],
                    value="Ukrainian → English",
                    label="Translation Direction"
                )

            with gr.Row():
                input_text = gr.Textbox(
                    lines=8,
                    placeholder="Enter text to translate...",
                    label="Input Text"
                )
                output_text = gr.Textbox(
                    lines=8,
                    placeholder="Translation will appear here...",
                    label="Generated Translation",
                    interactive=False
                )

            with gr.Row():
                clear_btn = gr.Button("🧹 Clear", variant="secondary")
                translate_btn = gr.Button("✨ Translate", variant="primary")

        # Logic
        translate_btn.click(
            fn=generate_translation,
            inputs=[input_text, direction],
            outputs=output_text
        )

        def clear(): return "", ""

        clear_btn.click(fn=clear, inputs=None, outputs=[input_text, output_text])

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True
    )
