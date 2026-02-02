import os
import sys
import pickle
import argparse
import tempfile
import numpy as np
import tensorflow as tf
from PIL import Image

from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input

# Local imports
from model import CNN_Encoder, RNN_Decoder


# ------------------ Defaults (match YOUR saved weights) ------------------
EMBEDDING_DIM = 256
UNITS = 512

DEFAULT_TOKENIZER = "artifacts/tokenizer.pickle"
DEFAULT_ENC_WEIGHTS = "weights/encoder_weights.h5"
DEFAULT_DEC_WEIGHTS = "weights/decoder_weights.h5"
DEFAULT_TEST_DIR = "test_images"

DEFAULT_BEAM_SIZE = 5
DEFAULT_MAX_LENGTH = 30
DEFAULT_ALPHA = 0.7
DEFAULT_AVOID_UNK = True


# ------------------ Pickle compatibility (old keras.* -> tf.keras.*) ------------------
def patch_keras_for_pickle():
    sys.modules["keras"] = tf.keras
    sys.modules["keras.preprocessing"] = tf.keras.preprocessing
    sys.modules["keras.preprocessing.text"] = tf.keras.preprocessing.text


# ------------------ Image preprocessing (TF decode, notebook-like) ------------------
def load_image_for_inception_tfdecode(image_path: str) -> tf.Tensor:
    """Closest to your notebook: tf.io.read_file -> decode_jpeg -> resize -> preprocess_input"""
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (299, 299))
    img = preprocess_input(img)
    return img


# ------------------ Beam search with length norm ------------------
def _norm_score(logp: float, length: int, alpha: float) -> float:
    return logp / (float(max(1, length)) ** alpha)


def caption_image_beam(
    *,
    img_tensor: tf.Tensor,
    tokenizer,
    encoder,
    decoder,
    image_features_extract_model,
    start_id: int,
    end_id: int,
    beam_size: int = DEFAULT_BEAM_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
    alpha: float = DEFAULT_ALPHA,
    avoid_unk: bool = DEFAULT_AVOID_UNK,
) -> str:
    """
    Beam search decoding.
    Expects img_tensor to already be preprocessed for InceptionV3 (299x299, preprocess_input applied).
    """
    unk_id = tokenizer.word_index.get("<unk>", None)

    img = tf.expand_dims(img_tensor, 0)
    feats = image_features_extract_model(img)
    feats = tf.reshape(feats, (feats.shape[0], -1, feats.shape[3]))  # (1, 64, 2048)
    features = encoder(feats)

    beams = [([start_id], 0.0, decoder.reset_state(1))]  # (seq, logp, hidden)

    for _ in range(max_length):
        candidates = []
        for seq, logp, hidden in beams:
            last = seq[-1]
            if last == end_id:
                candidates.append((seq, logp, hidden))
                continue

            dec_input = tf.constant([[last]])
            logits, new_hidden, _ = decoder(dec_input, features, hidden)
            log_probs = tf.nn.log_softmax(logits[0]).numpy()

            if avoid_unk and unk_id is not None:
                log_probs[unk_id] = -1e9

            top_idx = np.argsort(log_probs)[-beam_size:]
            for tok in top_idx:
                tok = int(tok)
                candidates.append((seq + [tok], logp + float(log_probs[tok]), new_hidden))

        candidates = sorted(
            candidates,
            key=lambda x: _norm_score(x[1], len(x[0]) - 1, alpha),
            reverse=True,
        )
        beams = candidates[:beam_size]

        if all(seq[-1] == end_id for seq, _, _ in beams):
            break

    best_seq = beams[0][0]
    words = [tokenizer.index_word.get(i, "<unk>") for i in best_seq]
    words = [w for w in words if w not in ["<start>", "<end>", "<pad>"]]
    return " ".join(words).strip()


# ------------------ Load everything once ------------------
def load_captioner(tokenizer_path: str, enc_weights: str, dec_weights: str):
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

    if not os.path.exists(enc_weights) or not os.path.exists(dec_weights):
        raise FileNotFoundError(
            "Weights not found.\n"
            "Download `image-captioning-weights.zip` from the GitHub Release and unzip into repo root.\n"
            f"Expected:\n- {enc_weights}\n- {dec_weights}"
        )

    patch_keras_for_pickle()

    with open(tokenizer_path, "rb") as f:
        tokenizer = pickle.load(f)

    start_id = tokenizer.word_index.get("<start>")
    end_id = tokenizer.word_index.get("<end>")
    if start_id is None or end_id is None:
        raise ValueError("Tokenizer missing <start>/<end> tokens.")

    vocab_size = len(tokenizer.word_index) + 1

    # Inception backbone (feature extractor)
    image_model = InceptionV3(include_top=False, weights="imagenet")
    image_features_extract_model = tf.keras.Model(
        image_model.input, image_model.layers[-1].output
    )

    encoder = CNN_Encoder(EMBEDDING_DIM)
    decoder = RNN_Decoder(EMBEDDING_DIM, UNITS, vocab_size)

    # Build variables once, then load weights
    dummy_features = tf.zeros((1, 64, 2048))
    _ = encoder(dummy_features)
    _ = decoder(tf.constant([[start_id]]), encoder(dummy_features), decoder.reset_state(1))

    encoder.load_weights(enc_weights)
    decoder.load_weights(dec_weights)

    print("Tokenizer vocab:", len(tokenizer.word_index) + 1, "start:", start_id, "end:", end_id)
    print("Using weights:", os.path.abspath(enc_weights), os.path.abspath(dec_weights))

    return {
        "tokenizer": tokenizer,
        "start_id": start_id,
        "end_id": end_id,
        "encoder": encoder,
        "decoder": decoder,
        "image_features_extract_model": image_features_extract_model,
    }


# ------------------ Utilities ------------------
def list_images(folder: str):
    exts = (".jpg", ".jpeg", ".png", ".webp")
    if not os.path.isdir(folder):
        return []
    return [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if f.lower().endswith(exts)
    ]


# ------------------ Gradio App ------------------
def launch_gradio(captioner, server_port: int = 7860, share: bool = False):
    import gradio as gr

    def predict(image: Image.Image, beam_size: int, max_length: int, alpha: float, avoid_unk: bool):
        if image is None:
            return "Please upload an image."

        # Save upload and re-decode via TF (matches notebook behavior better)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
            image.convert("RGB").save(tmp_path, format="JPEG", quality=95)

        img_tensor = load_image_for_inception_tfdecode(tmp_path)
        try:
            os.remove(tmp_path)
        except OSError:
            pass

        return caption_image_beam(
            img_tensor=img_tensor,
            tokenizer=captioner["tokenizer"],
            encoder=captioner["encoder"],
            decoder=captioner["decoder"],
            image_features_extract_model=captioner["image_features_extract_model"],
            start_id=captioner["start_id"],
            end_id=captioner["end_id"],
            beam_size=beam_size,
            max_length=max_length,
            alpha=alpha,
            avoid_unk=avoid_unk,
        )

    with gr.Blocks(title="Image Captioning (InceptionV3 + Bahdanau Attention)") as demo:
        gr.Markdown(
            """
# Image Captioning (InceptionV3 + GRU + Bahdanau Attention)
Upload an image and generate a caption using **beam search + length normalization**.
            """.strip()
        )

        with gr.Row():
            inp = gr.Image(type="pil", label="Upload Image")
            out = gr.Textbox(label="Caption", lines=2)

        with gr.Row():
            beam = gr.Slider(1, 8, value=DEFAULT_BEAM_SIZE, step=1, label="Beam size")
            maxlen = gr.Slider(5, 60, value=DEFAULT_MAX_LENGTH, step=1, label="Max length")
            alpha = gr.Slider(0.0, 1.5, value=DEFAULT_ALPHA, step=0.05, label="Length norm (alpha)")
            avoid_unk = gr.Checkbox(value=DEFAULT_AVOID_UNK, label="Avoid <unk>")

        btn = gr.Button("Generate Caption")
        btn.click(fn=predict, inputs=[inp, beam, maxlen, alpha, avoid_unk], outputs=out)

        gr.Markdown("Tip: Beam=3 is fast. Beam=5 often improves quality.")

    demo.launch(server_port=server_port, share=share)


# ------------------ Main ------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["gradio", "batch"], default="gradio")
    parser.add_argument("--images_dir", default=DEFAULT_TEST_DIR)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--enc_weights", default=DEFAULT_ENC_WEIGHTS)
    parser.add_argument("--dec_weights", default=DEFAULT_DEC_WEIGHTS)
    parser.add_argument("--beam_size", type=int, default=DEFAULT_BEAM_SIZE)
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--avoid_unk", action="store_true", default=DEFAULT_AVOID_UNK)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    captioner = load_captioner(args.tokenizer, args.enc_weights, args.dec_weights)
    print("Loaded tokenizer + weights ✅")

    if args.mode == "gradio":
        launch_gradio(captioner, server_port=args.port, share=args.share)
        return

    # Batch mode: caption all images in folder (prints only)
    paths = list_images(args.images_dir)
    if not paths:
        raise FileNotFoundError(f"No images found in: {args.images_dir}")

    for p in paths:
        img_tensor = load_image_for_inception_tfdecode(p)
        cap = caption_image_beam(
            img_tensor=img_tensor,
            tokenizer=captioner["tokenizer"],
            encoder=captioner["encoder"],
            decoder=captioner["decoder"],
            image_features_extract_model=captioner["image_features_extract_model"],
            start_id=captioner["start_id"],
            end_id=captioner["end_id"],
            beam_size=args.beam_size,
            max_length=args.max_length,
            alpha=args.alpha,
            avoid_unk=args.avoid_unk,
        )
        print(f"\nIMAGE: {p}\nCAPTION: {cap}")


if __name__ == "__main__":
    main()
