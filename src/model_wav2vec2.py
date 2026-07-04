from transformers import Wav2Vec2ForSequenceClassification

def load_model(num_labels=2):
    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        "facebook/wav2vec2-base",
        num_labels=num_labels,
        use_safetensors=True
    )
    return model
