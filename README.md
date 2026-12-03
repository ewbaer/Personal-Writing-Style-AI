# Personal Writing Style AI · Writing Desk

Writing Desk is a web app I built for my independent study at Illinois State University. It rewrites drafts to sound more natural while trying to preserve their original meaning. Users can choose between Qwen2.5-3B-Instruct and Ministral 3 8B, edit the output, and download their results. The app is hosted on Hugging Face ZeroGPU.

I trained both models using supervised fine-tuning with QLoRA on paired drafts and target rewrites from the humanizer-data dataset. Qwen used 3,888 training examples and 569 validation examples and trained on my personal computer (specs listed below). Ministral used 3,886 training examples and 569 validation examples and was also trained on my personal computer.

- **First dataset used:** [AI vs. Human Text](https://www.kaggle.com/datasets/shanegerami/ai-vs-human-text/data)
- **Second dataset used:** [humanizer-data](https://huggingface.co/datasets/jialinyyzz/humanizer-data)

For evaluation, the project includes a trained TF-IDF and logistic regression classifier, a character-change count, and a MiniLM-based meaning-similarity estimate. These support manual checks for natural wording, preserved facts, missing details, and added claims. Any simulated display scores used for interface testing are separate from measured evaluation results.

**[Open Writing Desk](https://huggingface.co/spaces/ewbaer/personal-writing-style-ai)**

## Personal Computer Hardware Specifications

- **CPU:** AMD Ryzen 7 5800X, 8 cores and 16 threads
- **GPU:** MSI NVIDIA RTX 5070 Ti Ventus 3X OC, 16 GB dedicated VRAM and up to 16 GB shared system memory, totaling up to 32 GB available graphics memory
- **RAM:** 32 GB DDR4-3200

Shared GPU memory uses system RAM and does not provide the same performance as dedicated VRAM.

## What you can do

- Paste a draft and choose between Qwen and Ministral.
- Watch the revision appear as the model generates it.
- Edit the revision directly, copy it, or check the edited output.
- Switch between light and dark themes.
- Download the input, revision, edits, and run details as JSON.

The live app runs on Hugging Face ZeroGPU, so visitors do not need a local GPU or their own API key. Rewrites still need a read-through, especially for names, numbers, quotes, and details the model might change.

## Models and training

| Experiment | Base model | Training hardware |
| --- | --- | --- |
| ARM 1 | `Qwen/Qwen2.5-3B-Instruct` | NVIDIA RTX 5070 Ti |
| ARM 2 | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | NVIDIA RTX 5070 Ti |

Both models were trained using **supervised fine-tuning with QLoRA**. The training pairs were prepared from [humanizer-data](https://huggingface.co/datasets/jialinyyzz/humanizer-data). Each pair gives the model a draft and a target rewrite. QLoRA trains a small adapter while keeping the base model weights frozen.

The two runs started with the same prepared data splits. Their tokenizers handled text differently, so a few long examples were filtered differently. The Ministral run used 3,886 training examples and 569 validation examples. It completed one epoch in 486 steps, with a final logged validation loss of 0.6678.

The trained adapters are loaded separately from the base models. The hosted app has been checked with a real ARM 2 export showing `"adapter_loaded": true`. These completed training runs used SFT

## Using the app

1. Paste your text into **Original**.
2. Choose a model and writing style, then click **Rewrite**.
3. Read the result in **Revision** and make any edits you want.
4. Copy the revision or open **Score details** to download the experiment JSON.

Editing a revision does not retrain the model. Downloads let you keep results for comparison, since the app does not provide permanent session history.

## How it works

```mermaid
graph LR
    A["Draft and settings"] --> B["Validate and build prompt"]
    B --> C["Queue selected model"]
    C --> D["Stream revision"]
    D --> E["Review, edit, or export"]
    E -->|Rewrite again| B
```

The Gradio interface handles the editors and controls. The backend validates input, builds the prompt, and sends it to the selected model. Generation runs on the GPU, while supporting checks run on CPU. Each browser session keeps its own current result.

## Project structure

| Location | Purpose |
| --- | --- |
| `app.py` | Starts the Gradio application |
| `src/` | Model loading, prompts, workflow, input checks, and UI logic |
| `web/` | Theme styles and browser scripts |
| `models/` | Saved detector artifact |
| `data/` | Example data used by the app |
| `scripts/` | Detector data preparation, training, and GPU utilities |
| `notebooks/` | Earlier data exploration |
| `tests/` | Workflow and interface checks |
| `docs/` | Setup instructions, architecture notes, and source snapshot |

The current application lives at the repo root. The earlier Flask app and separate `hosted/` folder have been removed.

## Run it locally

Use Python 3.12, Git LFS, and a PyTorch installation that supports your hardware.

```powershell
git lfs install
git clone https://github.com/ewbaer/Personal-Writing-Style-AI.git
cd Personal-Writing-Style-AI
git lfs pull

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open the URL printed in the terminal. Local runs use your own hardware, and the first run may take longer while model files download. ZeroGPU access belongs to the hosted Space.

### Loading the trained adapters

The private rewrite adapters and Space secrets are not included in this repo. A separate deployment needs access to those adapters and the following settings:

| Setting | Purpose |
| --- | --- |
| `WRITING_MODEL_ID` | Qwen base model ID |
| `WRITING_ADAPTER` | Qwen adapter repo or local directory |
| `WRITING_MODEL_REVISION` | Qwen base model revision, when recorded |
| `WRITING_ARM2_ADAPTER` | Ministral adapter repo or local directory; enables ARM 2 |
| `WRITING_ARM2_MODEL_REVISION` | Ministral base model revision used during training |
| `HF_TOKEN` | Read access to private adapter repositories |

Keep tokens in environment variables or Hugging Face Secrets. Do not put them in source files. Without adapter configuration, the default Qwen option runs without the project's fine-tuned adapter.

See [setup instructions](docs/SETUP.md) for more details and [the source snapshot](docs/SOURCE_SNAPSHOT.json) for the Hugging Face version used. GitHub and Hugging Face do not sync automatically.

## Testing

Install the application dependencies and pytest, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest tests/test_hosted.py -q
```

The workflow tests use injected rewrite services so they do not need to download an LLM. Passing them checks application behavior, not the quality of the generated writing.

For model comparisons, use the same drafts and settings for both models. Keep evaluation drafts out of training and review whether the outputs sound natural, preserve facts, and avoid adding or dropping details.

## Limits and next steps

The app accepts drafts up to 1,000 words and 20,000 characters. Generation allows up to 1,200 new tokens by default, so longer revisions can be cut short. Empty input and prompts over the context limit are rejected.

Multiple people can open the Space, but GPU rewrites are queued one at a time. Cold startup, demand, and Hugging Face quotas affect response time. The project does not use a paid rewriting API.

The next steps are a broader comparison of the two models, a review of the training pairs, and a small classroom load test.
