import tensorflow as tf
from load_data import *
import pickle
import numpy as np

model = tf.keras.models.load_model('model.keras')

def caption(image):
    """
    Load vocabulary and generate caption for the image provided.
    """
    with open('preprocessed_data/vocab.pkl', 'rb') as f:
        vocab = pickle.load(f)

    
    # Test with different temperatures
    # 
    # caption = generate_caption(
    #     model, sys.argv[1], 
    #     vocab['word2idx'], vocab['idx2word'], vocab['max_length'],
    #     temperature=0.5
    # )
    # print(f"Temperature {temp}: {caption}")

    caption = generate_caption(
        model, image, 
        vocab['word2idx'], vocab['idx2word'], vocab['max_length']
    )
    return f"Generate: {caption}."


def generate_caption(model, image_path, word2idx, idx2word, max_length, temperature=1.0):
    """
    Generate caption with temperature sampling
    """
    img = load_image(image_path)
    feature = load_pretrained_CNN(img).reshape(1, 2048)
    
    start_idx = word2idx["<start>"]
    input_text = [start_idx]
    caption = []
    
    for i in range(max_length):
        if len(input_text) >= max_length:
            sequence = input_text[-max_length:]
        else:
            sequence = input_text + [0] * (max_length - len(input_text))
        
        sequence = np.array(sequence).reshape(1, max_length)
        predictions = model.predict([feature, sequence], verbose=0)
        word_idx = np.argmax(predictions[0])
        
        # Predict
        # predictions = model.predict([feature, sequence], verbose=0)[0]
        
        # Apply temperature
        # if temperature != 1.0:
        #     predictions = np.log(predictions + 1e-10) / temperature
        #     predictions = np.exp(predictions)
        #     predictions = predictions / np.sum(predictions)
        
        # Sample instead of argmax!
        # word_idx = np.random.choice(len(predictions), p=predictions)
        
        word = idx2word.get(word_idx, "<unk>")
        
        if word == "<end>":
            break
        
        caption.append(word)
        input_text.append(word_idx)
    
    return " ".join(caption)

