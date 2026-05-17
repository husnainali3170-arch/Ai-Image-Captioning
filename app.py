import threading
from flask import Flask, render_template, request, jsonify
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

app = Flask(__name__)

# Load model globally (Lightweight version)
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

def generate_caption_thread(image, result_dict):
    """Function to run model inference in a separate thread."""
    inputs = processor(image, return_tensors="pt")
    out = model.generate(**inputs)
    result_dict['caption'] = processor.decode(out[0], skip_special_tokens=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    img = Image.open(file).convert('RGB')
    
    # Applying Threading
    result = {}
    thread = threading.Thread(target=generate_caption_thread, args=(img, result))
    thread.start()
    thread.join() # Wait for thread to finish
    
    return jsonify({'caption': result.get('caption')})

if __name__ == '__main__':
    app.run(debug=True)