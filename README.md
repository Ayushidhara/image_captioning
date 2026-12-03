# AI Image Caption Generator

**CodSoft Artificial Intelligence Internship — Task 3**

A local Streamlit app that accepts a JPG, JPEG, or PNG image and produces an English caption with the pretrained [Salesforce BLIP image-captioning base model](https://huggingface.co/Salesforce/blip-image-captioning-base). It uses PyTorch and Hugging Face Transformers for inference; it does **not** train a model or use hardcoded captions.

## Project structure

```text
CODSOFT_TASKSNO/
└── Task3_Image_Captioning/
    ├── app.py
    ├── caption_generator.py
    ├── image_processor.py
    ├── requirements.txt
    ├── README.md
    ├── .gitignore
    ├── tests/
    │   └── test_image_processor.py
    └── screenshots/
```

Save screenshots of your own working app in `screenshots/` before submitting if your evaluator expects visual evidence. No example photographs are bundled; use images you own or images whose license permits reuse.

## What the application does

- Accepts JPG, JPEG, and PNG uploads up to 10 MB.
- Checks the file extension and actual image format, rejects empty/corrupt files, and corrects EXIF orientation.
- Shows the uploaded image, then generates and displays its caption when **Generate Caption** is clicked.
- Provides a varied **Regenerate Caption** option, a caption download button, and a clear-caption control.
- Caches the loaded model in Streamlit's resource cache, so it is not downloaded/reloaded for every caption.
- Uses CUDA when PyTorch can access a CUDA GPU; otherwise runs on CPU.

The first caption request downloads the model from Hugging Face and therefore needs an internet connection. Later runs normally use the Hugging Face cache on your computer. The uploaded image is not sent to an application server by this code; inference runs on your machine.

## Windows installation and run instructions

### 1. Install prerequisites

Install Python 3.10 or 3.11 (64-bit) from [python.org](https://www.python.org/downloads/windows/) and select **Add python.exe to PATH** in the installer. Install [Visual Studio Code](https://code.visualstudio.com/) and its Microsoft **Python** extension.

Open PowerShell in the `Task3_Image_Captioning` folder. Confirm Python is available:

```powershell
py --version
```

### 2. Create and activate a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, allow scripts for just the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install PyTorch and the application packages

For a CPU-only computer, install the CPU PyTorch wheel, then the remaining requirements:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For an NVIDIA GPU, first install the PyTorch build compatible with your GPU driver and CUDA setup using the selector at [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). Then run:

```powershell
python -m pip install -r requirements.txt
```

The `torch` entry in `requirements.txt` describes the dependency but does not choose a CUDA-specific wheel index. If pip replaces your GPU build with a CPU build, reinstall the appropriate build using the official PyTorch selector.

### 4. Start the application

```powershell
python -m streamlit run app.py
```

Streamlit opens the local app in your browser (usually at `http://localhost:8501`). Upload a supported image and click **Generate Caption**. On the first request, allow time and disk space for the model download.

## Open and run in VS Code

1. In VS Code, choose **File → Open Folder...** and select `Task3_Image_Captioning`.
2. Open the integrated PowerShell terminal (**Terminal → New Terminal**).
3. Create and activate `.venv` and install the dependencies as described above.
4. Press `Ctrl+Shift+P`, run **Python: Select Interpreter**, and choose `.venv\Scripts\python.exe`.
5. In the terminal, run `python -m streamlit run app.py`.
6. To run the image-validation tests, use `python -m unittest discover -s tests -v`.

The Python files can also be opened and edited individually in VS Code. No special launch configuration is required.

## Model, encoder-decoder, and inference explained

### CNN and image features

A convolutional neural network (CNN), such as ResNet, applies learned filters across an image to detect patterns such as edges, textures, shapes, and object parts. Deeper layers combine these patterns into higher-level visual features. A CNN-based captioner can pass those features to a separate language decoder.

### BLIP and Transformers

This project uses BLIP (**Bootstrapping Language-Image Pre-training**), a pretrained vision-language model. This particular BLIP checkpoint uses a **Vision Transformer (ViT)** image encoder rather than a ResNet CNN. The image processor resizes and normalizes pixels and converts them into tensors. The vision transformer splits the image into patches and encodes them as contextual visual representations.

BLIP's text-generation decoder is transformer-based, not an LSTM. It generates text tokens one at a time while attending to image representations and previously generated words. The tokenizer maps tokens to text, and the processor decodes the resulting tokens into the final caption. This is an encoder-decoder captioning design: visual encoder → image features → language decoder → caption.

### Natural language processing (NLP)

NLP is the area of AI concerned with understanding and generating human language. Here, BLIP's pretrained text decoder and tokenizer produce a short, readable English sentence conditioned on visual features. The app can describe likely content, but captions are predictions and can be incomplete or mistaken.

### Pretraining, training, and inference

- **Pretraining/training** adjusts a model's weights using large collections of examples. BLIP was pretrained by its creators; this project does not train it from scratch or fine-tune it.
- **Inference** uses the already-trained weights to predict a caption for a new image. This app performs inference only.

The **Generate Caption** action uses beam search for a repeatable, strong caption. **Regenerate Caption** uses sampling to allow a different plausible wording; it does not guarantee a better or factually different caption.

### Why not Flickr8k/Flickr30k training?

The supplied app uses a ready-made pretrained image-captioning checkpoint, so it does not require a caption dataset or custom training. A custom CNN-encoder/LSTM-decoder alternative would need image-caption pairs such as Flickr8k or Flickr30k, image preprocessing, a vocabulary/tokenizer, padded caption sequences, train/validation/test splits, a teacher-forced sequence loss (commonly cross-entropy), and iterative weight optimization. Evaluation could include BLEU, METEOR, or CIDEr alongside human review. That is a separate, more resource-intensive project and is not performed here.

## Model setup, RAM, and troubleshooting

- **Checkpoint:** `Salesforce/blip-image-captioning-base`, loaded through Hugging Face `BlipProcessor` and `BlipForConditionalGeneration`.
- **Model setup:** no manual model file download is necessary. `from_pretrained` downloads model and processor files on the first caption request and reuses the local Hugging Face cache afterwards.
- **Internet:** required for the initial download. If a download is interrupted, check connectivity and run the app again.
- **CPU:** supported, but captioning and model loading will be slower. Close memory-heavy applications; BLIP base can require several gigabytes of available RAM during loading and inference. For a very memory-limited computer, use a smaller image, close other applications, or run the app on a machine with more memory.
- **GPU:** optional. `torch.cuda.is_available()` selects CUDA automatically when available; otherwise the app falls back to CPU.
- **Model errors:** the app shows the exception details. Confirm the virtual environment is selected, packages installed successfully, enough disk/RAM is available, and the first-run model download can reach Hugging Face.
- **Upload errors:** only actual JPG/JPEG/PNG files are accepted; images larger than 10 MB or with more than 40 million pixels are rejected.

Check the model card and its license before redistributing model files or publishing a hosted service.

## Example input and expected output

Try a photo you own or a properly licensed image of a dog playing with a ball, a person riding a bicycle, or a landscape with mountains. For example, a dog-and-ball photo might produce a caption such as **“A dog playing with a ball in the grass.”** This is an illustrative example, not a hardcoded output or a promise of the exact model response. The actual generated caption depends on the image and model decoding.

Possible sources for suitable test images include your own photos, Wikimedia Commons, or image collections whose terms explicitly allow the intended use. Check each image's license and attribution requirements before including it in a public GitHub repository.

## Testing cases

Run the automated upload-validation tests:

```powershell
python -m unittest discover -s tests -v
```

These tests do not download or load BLIP. Also test the complete app manually:

| Test | Expected result |
|---|---|
| Upload a valid JPG, JPEG, or PNG | Image preview appears; Generate Caption produces non-empty text |
| Click Regenerate Caption | A sampled caption is displayed; wording may vary |
| Upload a second image | Previous caption is cleared; new image can be captioned |
| Upload a renamed GIF or other unsupported extension | Streamlit rejects the type or validation reports unsupported format |
| Upload a corrupt image renamed `.jpg` | A readable validation error appears; app remains usable |
| Upload an empty file | A clear empty-file error appears |
| Upload an image larger than 10 MB | The app reports the size limit |
| Download caption | A text file containing the displayed caption is downloaded |
| Run without a CUDA GPU | The model uses CPU instead |
| First run without internet | Model loading fails with visible error details; reconnect and retry |

The unit tests cover supported content, unsupported extensions, corrupt data, mismatched extensions, and empty files. The size limit, model inference, download control, and device selection are end-to-end/manual checks.

## GitHub upload

From the project directory, initialize and push a repository (replace the URL with your own empty GitHub repository):

```powershell
git init
git add app.py caption_generator.py image_processor.py requirements.txt README.md .gitignore tests
git commit -m "Add BLIP image captioning app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Do not upload `.venv`, cached model weights, secrets, or images you do not have permission to publish. Add your own screenshots to `screenshots/` and include them in a follow-up commit if needed.

## Demonstration video script (about 2 minutes)

1. **Introduction (15 sec):** “This is my CodSoft Task 3 AI Image Caption Generator. It uses a pretrained BLIP model to describe an uploaded image.”
2. **Show the interface (15 sec):** Point out the upload section, supported image types, Generate Caption, and Regenerate Caption controls.
3. **Upload and caption (35 sec):** Choose a sample image, click Generate Caption, show the loading indicator, preview, and generated sentence. Explain that the first run downloads the pretrained checkpoint.
4. **Explain the AI (35 sec):** “BLIP uses a vision-transformer encoder to turn image patches into visual features. A transformer text decoder attends to those features and generates caption tokens. The model was pretrained elsewhere; my app performs inference, not training.”
5. **Show extra features (20 sec):** Regenerate, download the text caption, and upload another image to show that the old caption is replaced.
6. **Close (10 sec):** Mention image validation, CPU/CUDA device selection, and the README's installation and testing steps.

## Viva and interview questions

**1. What is image captioning?**  
It is the task of generating a natural-language description of an image by combining computer vision and language generation.

**2. What is an encoder-decoder architecture?**  
An encoder converts an input—in this case, image pixels—into features. A decoder uses those features to generate an output sequence, such as caption words.

**3. What is BLIP?**  
BLIP is a pretrained vision-language model for tasks including image captioning. The selected checkpoint combines a vision encoder with a text-generation decoder.

**4. Does this project use a CNN or an LSTM?**  
No. The selected BLIP checkpoint uses a Vision Transformer for image encoding and a transformer-based text decoder. A CNN-plus-LSTM system is another valid architecture, but it is not the implementation used here.

**5. What does the image processor do?**  
It validates image files, corrects EXIF orientation, converts images to RGB, and the BLIP processor then resizes, normalizes, and tensorizes the image for the model.

**6. What is the difference between training and inference?**  
Training updates model weights from examples. Inference uses existing weights to make a prediction. This app performs inference only.

**7. Why is the model cached?**  
Model weights are large and loading is slow. Streamlit's resource cache keeps one loaded model available across reruns instead of reloading it for each image.

**8. How is CPU/GPU selected?**  
The code checks `torch.cuda.is_available()`. It uses CUDA if available and otherwise uses CPU.

**9. What is beam search?**  
Beam search keeps several likely partial text sequences while generating and selects a high-scoring caption. The regenerate option samples tokens to allow more variation.

**10. How do you handle invalid uploads?**  
The app checks the extension, verifies the image contents with Pillow, limits file size and pixel count, and displays a validation message for invalid files.

**11. What are limitations of generated captions?**  
The model may overlook details, misidentify objects, or produce a plausible but incorrect description. Captions should not be treated as guaranteed facts.

**12. How could this project be extended?**  
Possible extensions include multiple captions, multilingual output, a history panel, model benchmarking, or fine-tuning on a properly licensed dataset with a separate training and evaluation pipeline.
