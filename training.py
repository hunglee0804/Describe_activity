import tensorflow as tf
import os
from load_data import *
import pickle


def main():
    # Loading data
    captions = load_captions('Flickr8k.token.txt')
    train_list = load_file('Flickr_8k.trainImages.txt')
    test_list = load_file('Flickr_8k.testImages.txt')
    val_list = load_file('Flickr_8k.devImages.txt')

    # Filter captions
    train_captions = filter_caption(train_list, captions)
    test_captions = filter_caption(test_list, captions)
    val_captions = filter_caption(val_list, captions)

    # Build Vocabulary
    word2idx, idx2word, max_length = build_vocabulary(train_captions, min_freq=3)

    print(f"\n✓ Vocabulary built successfully!")
    print(f"  Vocab size: {len(word2idx)}")
    print(f"  Max caption length: {max_length}")


    IMAGE_DIR = 'Flicker8k_Dataset'

    print("\nExtracting TRAIN features...")
    train_features = extract_all_features(
        train_captions, 
        IMAGE_DIR, 
        'features/train'
    )

    print("\nExtracting VAL features...")
    val_features = extract_all_features(
        val_captions, 
        IMAGE_DIR, 
        'features/val'
    )

    print("\nExtracting TEST features...")
    test_features = extract_all_features(
        test_captions, 
        IMAGE_DIR, 
        'features/test'
    )

    # Split it into training and testing data
    X_img_train, X_seq_train, y_train = create_training_sequences(
        train_captions, 
        train_features, 
        word2idx, 
        max_length
    )
    print("\n✓ Training sequences created!")
    X_img_val, X_seq_val, y_val = create_training_sequences(
        val_captions, 
        val_features, 
        word2idx, 
        max_length
    )
    print("\n✓ Validation sequences created!")

    # Create output directory
    os.makedirs('preprocessed_data', exist_ok=True)

    # Save vocabulary
    with open('preprocessed_data/vocab.pkl', 'wb') as f:
        pickle.dump({
            'word2idx': word2idx,
            'idx2word': idx2word,
            'max_length': max_length
        }, f)
    print("✓ Saved vocab.pkl")

    # Save training data
    np.save('preprocessed_data/X_img_train.npy', X_img_train)
    np.save('preprocessed_data/X_seq_train.npy', X_seq_train)
    np.save('preprocessed_data/y_train.npy', y_train)
    print("✓ Saved training data")

    # Save validation data
    np.save('preprocessed_data/X_img_val.npy', X_img_val)
    np.save('preprocessed_data/X_seq_val.npy', X_seq_val)
    np.save('preprocessed_data/y_val.npy', y_val)
    print("✓ Saved validation data")

    # Create CNN 
    model = build_caption_model(vocab_size = len(word2idx), max_length = max_length)


    model.summary()

    # Training
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath='model2.keras',  # Where to save
        monitor='val_accuracy',   # What metric to watch
        save_best_only=True,      # Only save if improved
        mode='max',               # 'min' for loss, 'max' for accuracy
        verbose=1     
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',    # What metric to watch
        patience=5,                # Wait 5 epochs before stopping
        restore_best_weights=True, # Restore best weights when stopping
        verbose=1
    )

    model.fit(
        x = [X_img_train, X_seq_train],
        y = y_train,
        validation_data = ([X_img_val, X_seq_val], y_val),
        batch_size = 2048,
        epochs = 50,
        callbacks=[checkpoint, early_stop],
        verbose=1
    )


# Model function
def build_caption_model(vocab_size, max_length, embedding_dim=2048):
    """
    Build the image captioning model
    
    INPUTS:
        vocab_size: size of vocabulary (e.g., 8000)
        max_length: maximum caption length (e.g., 34)
        embedding_dim: size of embeddings (e.g., 256)
    
    OUTPUT:
        model: compiled Keras model
    """

    # Input 1: Image Feature [2048 floats] 
    image_input = tf.keras.Input(shape = (2048,), name = 'image_input')
    image_featues = tf.keras.layers.Dense(units = embedding_dim, activation = 'relu')(image_input)
    image_featues = tf.keras.layers.Dropout(0.3)(image_featues)

    # Input 2: Caption Sequence [<start>, a, dog]
    caption_input = tf.keras.Input(shape = (max_length,), name = 'caption_input')
    caption_features = tf.keras.layers.Embedding(
        input_dim = vocab_size, 
        output_dim = embedding_dim,
        mask_zero = True
    )(caption_input)
    caption_features = tf.keras.layers.Dropout(0.3)(caption_features)
    caption_features = tf.keras.layers.LSTM(units = embedding_dim)(caption_features)

    # Add two layers
    merged = tf.keras.layers.Add()([image_featues, caption_features])
    
    # Ouput
    outputs = tf.keras.layers.Dense(units = embedding_dim, activation = 'relu')(merged)
    outputs = tf.keras.layers.Dropout(0.3)(outputs)
    outputs = tf.keras.layers.Dense(units = vocab_size, activation = 'softmax')(outputs)

    # Create model
    model = tf.keras.Model(
        inputs = [image_input, caption_input],
        outputs = outputs
    )

    # Compile model
    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        metrics=['accuracy']
    )

    return model


if __name__ == "__main__":
    main()