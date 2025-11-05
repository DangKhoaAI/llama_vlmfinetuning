# Fine-tuning Llama-3.2-11B-Vision for Cheque Information Extraction

This project demonstrates how to fine-tune the `unsloth/Llama-3.2-11B-Vision-Instruct` model for a specific Optical Character Recognition (OCR) task: extracting structured information from bank cheques. The fine-tuning process is optimized for memory and speed using the `unsloth` library.

## Features

*   **Efficient Fine-tuning**: Utilizes `unsloth` for fast, memory-efficient LoRA training with 4-bit quantization.
*   **Custom Dataset**: Fine-tunes the model on the `07kamal03/cheque_dataset_bank` dataset from Hugging Face.
*   **Complete Workflow**: Includes scripts for both training (`finetune.py`) and inference (`test.py`).
*   **Ready for Deployment**: The training script saves a fully merged model, making it easy to use for inference.

## Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/DangKhoaAI/llama_vlmfinetuning
    cd https://github.com/DangKhoaAI/llama_vlmfinetuning
    ```

2.  **Install dependencies:**
    Ensure you have Python 3.8+ and `pip` installed. Then, install the required packages from `requirements.txt`.
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Fine-tuning

The `finetune.py` script handles the entire fine-tuning process. It performs the following steps:
1.  Loads the base `unsloth/Llama-3.2-11B-Vision-Instruct` model with 4-bit quantization.
2.  Configures PEFT (LoRA) for efficient training.
3.  Loads and preprocesses the `cheque_dataset_bank` dataset.
4.  Trains the model using `trl.SFTTrainer`.
5.  Saves the final merged model to a local directory.

To start the training, simply run the script:
```bash
python finetune.py
```

By default, the script saves the merged model to `/root/khoa_model/Llama-3.2-11B-Vision-Cheque`. You can change this path in the `model_id` variable at the top of `finetune.py`.

### 2. Inference

The `test.py` script demonstrates how to load the fine-tuned model and run inference on a sample image.

1.  **Update Model Path**: Make sure the `model_id` variable in `test.py` points to the directory where your fine-tuned model was saved.

    ```python
    # In test.py
    model_id = "/root/khoa_model/Llama-3.2-11B-Vision-Cheque"
    ```

2.  **Run Inference**: Execute the script to see the model extract information from a cheque image hosted online.

    ```bash
    python test.py
    ```

The script will print the model's output, which should be the extracted text from the cheque. You can modify the `messages` variable in `test.py` to use a local image file or a different URL.