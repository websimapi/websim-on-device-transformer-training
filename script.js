import {
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    env,
} from '@xenova/transformers';

// --- 1. CONFIGURATION ---
// To speed up the process, we use a small, distilled model.
// Using a quantized version is crucial for reducing memory and accelerating computation.
// Xenova/distilgpt2 is a great choice for in-browser tasks.
const MODEL_NAME = 'Xenova/distilgpt2';
const QUANTIZED = true; // Use quantized model for performance.

// Training configuration
const NUM_EPOCHS = 2; // Number of times to iterate over the dataset.
const BATCH_SIZE = 1; // Process one example at a time. Increase if VRAM allows.
const LEARNING_RATE = 1e-4; // Controls how much the model weights are updated.

// --- 2. DOM ELEMENT REFERENCES ---
const trainButton = document.getElementById('train-button');
const generateButton = document.getElementById('generate-button');
const statusLog = document.getElementById('status-log');
const promptInput = document.getElementById('prompt-input');
const outputArea = document.getElementById('output-area');
const inferenceCard = document.getElementById('inference-card');
const progressBar = document.getElementById('progress-bar-inner');


// --- 3. UTILITY FUNCTIONS ---
/**
 * Logs messages to the UI and console.
 * @param {string} message The message to log.
 */
function log(message) {
    console.log(message);
    // Append message to the log, ensuring it auto-scrolls
    statusLog.textContent += `\n${message}`;
    statusLog.scrollTop = statusLog.scrollHeight;
}

/**
 * Updates the training progress bar.
 * @param {number} percentage The progress percentage (0-100).
 */
function updateProgressBar(percentage) {
    progressBar.style.width = `${percentage}%`;
    progressBar.textContent = `${percentage.toFixed(1)}%`;
}


// --- 4. MAIN APPLICATION LOGIC ---

// Global variables to hold the model and tokenizer
let model, tokenizer;

/**
 * Main function to orchestrate the model loading, training, and inference.
 */
async function main() {
    try {
        log('Application started. Setting up environment...');

        // --- Environment Setup ---
        // Configure transformers.js to use WebGPU, with fallback to WebGL.
        // This is crucial for leveraging the device's GPU.
        env.allowLocalModels = false; // For security, disable local model loading in this demo.
        env.backends.onnx.logLevel = 'warning';

        log('Loading tokenizer and model...');
        log(`Model: ${MODEL_NAME} (Quantized: ${QUANTIZED})`);

        // --- Model and Tokenizer Loading ---
        // Load the tokenizer and model from Hugging Face.
        // `pretrained.from_pretrained` handles downloading and caching.
        tokenizer = await AutoTokenizer.from_pretrained(MODEL_NAME);
        model = await AutoModelForCausalLM.from_pretrained(MODEL_NAME, {
            quantized: QUANTIZED,
            progress_callback: (progress) => {
                const percentage = (progress.downloaded / progress.size) * 100;
                log(`Loading model... ${progress.file} (${percentage.toFixed(2)}%)`);
                updateProgressBar(percentage);
            },
        });
        
        log('Model and tokenizer loaded successfully.');
        updateProgressBar(100);

        // --- Data Preparation ---
        // A small, custom dataset for fine-tuning.
        // The goal is to teach the model a specific style or domain.
        // Here, we teach it about a fictional programming language "Codexia".
        log('Preparing custom dataset for fine-tuning...');
        const dataset = [
            'In the world of Codexia, functions are called "invocations".',
            'Codexia uses the `~>` operator for variable assignment.',
            'To print to the console in Codexia, you use the `emit()` invocation.',
            'A loop in Codexia starts with the keyword `repeat`.',
            'Codexia was designed for building intelligent, self-aware systems.',
        ];

        // Tokenize the dataset. This converts text into numerical IDs the model understands.
        const tokenizedDataset = tokenizer(dataset, {
            padding: true, // Pad shorter sequences to the same length.
            truncation: true, // Truncate longer sequences.
        });
        log('Dataset prepared and tokenized.');

        // --- On-Device Training ---
        log('Starting model fine-tuning...');
        log(`Epochs: ${NUM_EPOCHS}, Batch Size: ${BATCH_SIZE}, Learning Rate: ${LEARNING_RATE}`);

        // The `Trainer` class provides a high-level API for training.
        const trainer = new Trainer(
            model, // The model to train
            { // Training arguments
                learning_rate: LEARNING_RATE,
                num_train_epochs: NUM_EPOCHS,
                per_device_train_batch_size: BATCH_SIZE,
                logging_steps: 1, // Log progress every step
            },
            tokenizedDataset, // The prepared dataset
        );

        // Subscribe to the trainer's progress callback to update the UI
        trainer.add_callback('on_step_end', (args, state, control, logs) => {
            const progress = (state.epoch + state.global_step / state.max_steps) / NUM_EPOCHS * 100;
            const loss = logs.loss.toFixed(4);
            log(`Training... Epoch ${Math.ceil(state.epoch)}/${NUM_EPOCHS}, Step ${state.global_step}/${state.max_steps}, Loss: ${loss}`);
            updateProgressBar(progress);
        });

        // Start the training process
        await trainer.train();
        
        log('Fine-tuning complete!');
        updateProgressBar(100);

        // --- Enable Inference ---
        log('Model is ready for inference.');
        trainButton.disabled = true;
        trainButton.textContent = 'Training Complete';
        inferenceCard.style.display = 'block';

    } catch (error) {
        log(`An error occurred: ${error}`);
        console.error(error);
        trainButton.textContent = 'Training Failed';
        trainButton.style.backgroundColor = '#dc3545';
    }
}


/**
 * Generates text from the fine-tuned model based on user input.
 */
async function generateText() {
    if (!model || !tokenizer) {
        log('Model not ready. Please complete training first.');
        return;
    }
    
    const prompt = promptInput.value;
    if (!prompt) {
        alert('Please enter a prompt.');
        return;
    }

    generateButton.disabled = true;
    generateButton.textContent = 'Generating...';
    outputArea.textContent = '...';

    try {
        log(`Generating text for prompt: "${prompt}"`);
        
        // --- Inference ---
        // Use the `generate` method to produce text.
        // We can control the length, sampling strategy, etc.
        const outputs = await model.generate(
            tokenizer(prompt, { return_tensor: false }).input_ids,
            {
                max_new_tokens: 50, // Limit the length of the generated text.
                // For more creative outputs, you can add parameters like:
                // temperature: 0.7,
                // top_k: 50,
            }
        );
        
        // Decode the generated token IDs back to a string.
        const generatedText = tokenizer.decode(outputs[0], { skip_special_tokens: true });
        
        log('Generation complete.');
        outputArea.textContent = generatedText;

    } catch (error) {
        log(`Error during generation: ${error}`);
        outputArea.textContent = 'Error: Could not generate text.';
    } finally {
        generateButton.disabled = false;
        generateButton.textContent = 'Generate Text';
    }
}


// --- 5. EVENT LISTENERS ---
trainButton.addEventListener('click', () => {
    trainButton.disabled = true;
    trainButton.textContent = 'Working...';
    main(); // Start the main process.
});

generateButton.addEventListener('click', generateText);