from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)

# Load the model and tokenizers once when the application starts
try:
    # Get the directory of the current script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Construct the file paths based on the names from your file explorer
    encoder_path = os.path.join(current_dir, 'encoder_model.h5')
    decoder_path = os.path.join(current_dir, 'decoder_model.h5')
    summary_tokenizer_path = os.path.join(current_dir, 'summary_tokenizer.pkl')
    text_tokenizer_path = os.path.join(current_dir, 'text_tokenizer.pkl')

    # Load the models and tokenizers
    encoder_model = load_model(encoder_path)
    decoder_model = load_model(decoder_path)
    
    with open(summary_tokenizer_path, 'rb') as f:
        summary_tokenizer = pickle.load(f)
    
    with open(text_tokenizer_path, 'rb') as f:
        text_tokenizer = pickle.load(f)

    # Combine the models for a single prediction function
    def summarize_text_with_model(long_text):
        # Actual sequence-to-sequence inference logic
        # 1. Tokenize input text
        input_seq = text_tokenizer.texts_to_sequences([long_text])
        input_seq = tf.keras.preprocessing.sequence.pad_sequences(input_seq, maxlen=500, padding='post')

        # 2. Encode input sequence
        # The encoder expects shape (batch_size, 500)
        encoder_outs = encoder_model.predict(input_seq)
        # If encoder returns only one output, treat as state_h/state_c
        if isinstance(encoder_outs, list) and len(encoder_outs) == 3:
            encoder_outputs, state_h, state_c = encoder_outs
        elif isinstance(encoder_outs, list) and len(encoder_outs) == 2:
            state_h, state_c = encoder_outs
            encoder_outputs = None
        else:
            state_h = encoder_outs
            state_c = encoder_outs
            encoder_outputs = None

        # 3. Prepare initial states and start token for decoder
        start_token = summary_tokenizer.word_index.get('startseq', 1)
        end_token = summary_tokenizer.word_index.get('endseq', 2)
        target_seq = tf.constant([[start_token]])
        stop_condition = False
        decoded_sentence = []
        max_summary_len = 50
        for _ in range(max_summary_len):
            # Decoder expects [target_seq, encoder_outputs, state_h, state_c]
            decoder_inputs = [target_seq]
            if encoder_outputs is not None:
                decoder_inputs.append(encoder_outputs)
            decoder_inputs.extend([state_h, state_c])
            output_tokens, h, c = decoder_model.predict(decoder_inputs)
            sampled_token_index = tf.argmax(output_tokens[0, -1, :]).numpy()
            if sampled_token_index == end_token:
                break
            sampled_word = None
            for word, index in summary_tokenizer.word_index.items():
                if index == sampled_token_index:
                    sampled_word = word
                    break
            if sampled_word is None:
                break
            decoded_sentence.append(sampled_word)
            target_seq = tf.constant([[sampled_token_index]])
            state_h, state_c = h, c

        return ' '.join(decoded_sentence) if decoded_sentence else 'Summary could not be generated.'

    ml_model = {
        'summarize': summarize_text_with_model,
        'encoder': encoder_model,
        'decoder': decoder_model,
        'summary_tokenizer': summary_tokenizer,
        'text_tokenizer': text_tokenizer
    }
    
    print("ML models and tokenizers loaded successfully.")

except Exception as e:
    print(f"Error loading models or tokenizers: {e}")
    ml_model = None

@app.route('/api/summarize', methods=['POST'])
def handle_summarization():
    if ml_model is None:
        return jsonify({'error': 'ML models are not loaded. Please check the backend logs.'}), 500

    data = request.get_json()
    long_text = data.get('text')

    if not long_text:
        return jsonify({'error': 'No text provided.'}), 400

    try:
        # Call the summarization function from the loaded model object
        summary = ml_model['summarize'](long_text)
        return jsonify({'summary': summary})

    except Exception as e:
        print(f"API Error during summarization: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
