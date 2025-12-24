import os
import re
import cv2
import tensorflow as tf
import numpy as np


def load_captions(filename):
    """
    Loading data and create a dictionary
    to save it in structure:\n
    {
        "image1.jpg": ["caption 1", "caption 2", ...],
        "image2.jpg": ["caption 1", "caption 2", ...]
    }
    """
    captions = {}
    with open(filename, 'r') as f:
        for line in f:
            tokens = line.strip().split('\t')
            image_id, caption = tokens[0].split('#')[0], tokens[1]
            if image_id not in captions:
                captions[image_id] = []
            captions[image_id].append(caption)
    return captions


def load_file(filename):
    """
    Loading data in file and return a list of data, example:\n
    train_list = ["img1.jpg", "img2.jpg", "img3.jpg"]
    """
    data = list()
    with open(filename, 'r') as f:
        for line in f:
            data.append(line)

    return data


def filter_caption(data_list, caption):
    """
    Create the caption for the training, testing and validation data.\n
    For example:\n
    captions = {"a.jpg": [...], "b.jpg": [...], "c.jpg": [...]}\n
    train_list = ["a.jpg", "c.jpg"]\n
    train_captions = {
        "a.jpg": [...],
        "c.jpg": [...]
    }
    """
    data_caption = dict()

    for file in data_list:
        exact_file = file.split('\n')[0]
        if exact_file in caption:
            data_caption[exact_file] = caption[exact_file]

    return data_caption 


def tokenize(document):
    """
    Given a document (represented as a string), return a list of all of the
    words in that document, in order.

    Process document by coverting all words to lowercase, and removing any
    punctuation.
    """
    # Convert to lowercase
    document = document.lower()

    # Keeps letters, numbers, and spaces
    document = re.sub(r"[^a-z0-9 ]+", "", document)

    # Tokenize
    words = document.split()

    # Add start and end tokens
    words = ["<start>"] + words + ["<end>"]

    return words


def build_vocabulary(captions_dict, min_freq=1):
    """
    Build vocabulary from captions dictionary.
    Only includes words that appear at least min_freq times.
    
    Args:
        captions_dict: {"img1.jpg": ["caption1", "caption2"], ...}
        min_freq: Minimum frequency for a word to be included
    
    Returns:
        word2idx: {word: index}
        idx2word: {index: word}
        max_length: Maximum caption length in the dataset
    """
    # Collect all words
    word_freq = {}
    max_length = 0
    
    for img_name, caption_list in captions_dict.items():
        for caption in caption_list:
            tokens = tokenize(caption)
            max_length = max(max_length, len(tokens))
            
            for word in tokens:
                word_freq[word] = word_freq.get(word, 0) + 1
    
    # Filter words by frequency
    vocab_words = [word for word, freq in word_freq.items() if freq >= min_freq]
    
    # Sort by frequency (most common first)
    vocab_words = sorted(vocab_words, key=lambda w: word_freq[w], reverse=True)
    
    # Create word2idx (reserve 0 for padding, 1 for unknown)
    word2idx = {
        "<pad>": 0,
        "<unk>": 1
    }
    
    for word in vocab_words:
        if word not in word2idx:  # Avoid duplicates
            word2idx[word] = len(word2idx)
    
    # Create idx2word
    idx2word = {idx: word for word, idx in word2idx.items()}
    print(f"Most common words: {vocab_words[:10]}")
    
    return word2idx, idx2word, max_length


def tokenize_captions(captions_dict, word2idx, max_length):
    """
    Convert each word to a number.\n
    Make them all the same length by adding padding zeros at the end (or start).
    """

    tokenized_data = {}
    
    for img_name, caption_list in captions_dict.items():
        tokenized_data[img_name] = []
        
        for caption in caption_list:
            tokens = tokenize(caption)
            
            # Convert words to indices (use <unk> for unknown words)
            token_ids = [word2idx.get(word, word2idx["<unk>"]) for word in tokens]
            
            # Pad to max_length
            padded_ids = token_ids + [word2idx["<pad>"]] * (max_length - len(token_ids))
            
            tokenized_data[img_name].append(padded_ids)
    
    return tokenized_data


def load_image(image):
    """
    Load and preprocess an image for CNN encoder.
    Steps:
    - read image
    - resize to 299x299
    - convert BGR → RGB
    - normalize to [0, 1]
    """

    img = cv2.imread(image)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image}")
    img = cv2.resize(img, (299, 299))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    return img


def load_pretrained_CNN(input_data, remove_last_layer = True):
    """
    Load a pretrained CNN encoder (InceptionV3).
    - Adds batch dimension
    - Removes last classification layer
    - Returns extracted feature vector
    """

    # Step 1: Add batch dimension
    input_img = input_data[None, ...] 

    # Step 2: Load pretrained CNN (without the final classification layer)
    base_model = tf.keras.applications.InceptionV3(
        include_top=False,            
        weights="imagenet"
    )

    # Step 3: Global average pooling → converts feature map to 2048-dim vector
    feature_extractor = tf.keras.Model(
        inputs=base_model.input,
        outputs=tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    )

    # Step 4: Extract features
    features = feature_extractor(input_img)

    return features.numpy()

def extract_all_features(caption_dict, image_dir, feature_save_dir):
    """
    Extract CNN features for all images and save them.
    """

    # Save directory
    os.makedirs(feature_save_dir,exist_ok=True)
    features_dict = dict()

    # Process
    total = len(caption_dict)
    for i, img_name in enumerate(caption_dict.keys(), 1):
        img_path = os.path.join(image_dir, img_name)
        feature_path = os.path.join(feature_save_dir, img_name.replace('.jpg', '.npy'))

        # Check if already extracted
        if os.path.exists(feature_path):
            try:
                # Try loading the existing feature
                feature = np.load(feature_path)
                
                # Verify it's valid (correct shape, no corruption)
                if feature.shape == (2048,) and not np.isnan(feature).any():
                    features_dict[img_name] = feature
                    continue  # Skip to next image
                else:
                    print(f"⚠️  Corrupted feature found for {img_name}, re-extracting...")
            except Exception as e:
                print(f"⚠️  Error loading {img_name}: {e}, re-extracting...")

        
        else:
            try:
                # Extract new feature
                img = load_image(img_path)
                feature = load_pretrained_CNN(img)

                # Flatten to 1D if needed
                feature = feature.flatten()

                # Save to disk
                np.save(feature_path, feature)
                features_dict[img_name] = feature

            except Exception as e:
                print(f"Error processing {img_name}: {e}")

        if i % 100 == 0:
            print(f"Processed {i}/{total} images")
    
    print(f"✓ Extracted features for {len(features_dict)} images")
    return features_dict


def create_training_sequences(captions_dict, features_dict, word2idx, max_length):
    """
    Create training data for the captioning model.
    
    For each image-caption pair, creates multiple training examples:
    - Input: (image_feature, partial_caption) → Output: next_word
    
    Example:
        Caption: "<start> a dog runs <end>"
        Token IDs: [2, 3, 4, 5, 6]
        
        Creates:
        - (img_feature, [2]) → 3
        - (img_feature, [2, 3]) → 4
        - (img_feature, [2, 3, 4]) → 5
        - (img_feature, [2, 3, 4, 5]) → 6
    
    Args:
        captions_dict: {"img1.jpg": ["caption1", "caption2"], ...}
        features_dict: {"img1.jpg": feature_vector, ...}
        word2idx: Vocabulary mapping
        max_length: Max sequence length
    
    Returns:
        X_img: Image features (N, 2048)
        X_seq: Input sequences (N, max_length) - padded
        y: Output tokens (N,)
    """

    X_img = []
    X_seq = []
    y = []
    
    for img_name, caption_list in captions_dict.items():
        # Skip if no feature extracted
        if img_name not in features_dict:
            continue
        
        feature = features_dict[img_name]
        
        for caption in caption_list:
            # Tokenize caption
            tokens = tokenize(caption)
            
            # Convert to indices
            token_ids = [word2idx.get(word, word2idx["<unk>"]) for word in tokens]
            
            # Create progressive sequences
            for i in range(1, len(token_ids)):
                # Input: all tokens up to position i
                input_seq = token_ids[:i]
                
                # Output: next token
                output_token = token_ids[i]
                
                # Pad input sequence
                padded_seq = input_seq + [word2idx["<pad>"]] * (max_length - len(input_seq))
                
                # Store
                X_img.append(feature)
                X_seq.append(padded_seq)
                y.append(output_token)
    
    # Convert to numpy arrays
    X_img = np.array(X_img)
    X_seq = np.array(X_seq)
    y = np.array(y)
    
    print(f"Created {len(X_img)} training sequences")
    print(f"  X_img shape: {X_img.shape}")
    print(f"  X_seq shape: {X_seq.shape}")
    print(f"  y shape: {y.shape}")
    
    return X_img, X_seq, y


