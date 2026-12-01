import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
import logging
import multiprocessing
import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

# Set HF Mirror for faster downloads in CN - Must be set before importing transformers/diffusers

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


@dataclass
class ImageGenConfig:
    """Configuration for Image Generation."""
    
    # Paths
    prompt_json_path: str = "/xieguohuan/few_shot/Syn4Seg/HDIG/generated_prompts.json"
    output_root_dir: str = "/xieguohuan/data/generate_dataset"
    
    # Model
    model_id: str = "stabilityai/stable-diffusion-3.5-large"
    hf_token: str = os.environ.get("HF_TOKEN", "")
    
    # Generation Parameters
    height: int = 768
    width: int = 768
    num_inference_steps: int = 40
    guidance_scale: float = 5.0
    
    # Hardware / Parallelism
    # Use one GPU per process
    gpu_indices: List[int] = field(default_factory=lambda: [0])
    
    # Process settings
    start_method: str = "spawn"  # 'spawn' is generally safer for CUDA with multiprocessing


class ImageGeneratorWorker:
    """Worker class to handle image generation on a specific GPU."""

    @staticmethod
    def run(gpu_id: int, tasks: List[Tuple[str, str]], config: ImageGenConfig):
        """
        Static method to be run in a separate process.
        
        Args:
            gpu_id: The ID of the GPU to use (will be mapped to CUDA_VISIBLE_DEVICES).
            tasks: List of (prompt, output_filepath) tuples.
            config: Configuration object.
        """
        # 1. Set Environment Variables
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        
        # 2. Late imports to ensure they happen inside the process
        import torch
        from tqdm import tqdm
        from diffusers import StableDiffusion3Pipeline
        from huggingface_hub import login

        process_name = f"Worker-GPU{gpu_id}"
        print(f"[{process_name}] Initializing...")

        # 3. Login to Hugging Face
        login(token=config.hf_token, add_to_git_credential=False)

        # 4. Load Model
        try:
            pipe = StableDiffusion3Pipeline.from_pretrained(
                config.model_id,
                torch_dtype=torch.float16,
                # use_safetensors=True, # Usually default, but good to be explicit if needed
            )
            # Enable memory optimizations
            pipe.enable_model_cpu_offload() 
            # pipe.enable_vae_slicing() # Optional: helps with VRAM usage
            
            # Since we set CUDA_VISIBLE_DEVICES to a single ID, the device is effectively 'cuda:0' inside this process
            # But enable_model_cpu_offload handles device placement automatically.
        except Exception as e:
            print(f"[{process_name}] Error loading model: {e}")
            return

        print(f"[{process_name}] Model loaded. Starting generation of {len(tasks)} images...")

        # 5. Generation Loop
        success_count = 0
        for prompt, filepath in tqdm(tasks, desc=f"GPU {gpu_id}", position=gpu_id):
            try:
                # Check if file already exists (redundant check but safe)
                if os.path.exists(filepath):
                    continue
                    
                image = pipe(
                    prompt=prompt,
                    num_inference_steps=config.num_inference_steps,
                    guidance_scale=config.guidance_scale,
                    height=config.height,
                    width=config.width
                ).images[0]
                
                image.save(filepath)
                success_count += 1
                
            except Exception as e:
                print(f"[{process_name}] Error generating image for prompt '{prompt[:30]}...': {e}")
                # Optional: continue or break? continuing is usually better
                continue

        print(f"[{process_name}] Finished! Generated {success_count}/{len(tasks)} images.")


class HDIGImageGenerationPipeline:
    """Main pipeline to coordinate parallel image generation."""
    
    def __init__(self):
        self.config = ImageGenConfig()

    def _load_tasks(self) -> List[Tuple[str, str]]:
        """
        Parses the JSON prompt file and prepares a list of tasks.
        Returns: List of (prompt, full_output_path)
        """
        if not os.path.exists(self.config.prompt_json_path):
            raise FileNotFoundError(f"Prompt file not found: {self.config.prompt_json_path}")

        logger.info(f"Loading prompts from {self.config.prompt_json_path}...")
        with open(self.config.prompt_json_path, 'r', encoding='utf-8') as f:
            prompt_data = json.load(f)

        tasks = []
        
        # Structure: dataset_name -> category_name -> [prompt1, prompt2, ...]
        for dataset_name, categories in prompt_data.items():
            dataset_dir = os.path.join(self.config.output_root_dir, dataset_name)
            os.makedirs(dataset_dir, exist_ok=True)

            for category_name, prompt_list in categories.items():
                for i, prompt in enumerate(prompt_list, 1):
                    filename = f"{category_name}_{i}.png"
                    full_path = os.path.join(dataset_dir, filename)

                    if not os.path.exists(full_path):
                        tasks.append((prompt, full_path))
        
        # Ensure output root exists
        os.makedirs(self.config.output_root_dir, exist_ok=True)
        return tasks

    def _distribute_tasks(self, tasks: List, num_workers: int) -> List[List]:
        """Distributes tasks evenly among workers."""
        if num_workers <= 0:
            return []
        
        chunk_size = math.ceil(len(tasks) / num_workers)
        return [tasks[i * chunk_size : (i + 1) * chunk_size] for i in range(num_workers)]

    def run(self):
        """Main execution method."""
        tasks = self._load_tasks()
        total_tasks = len(tasks)
        
        if total_tasks == 0:
            logger.info("No new images to generate.")
            return

        available_gpus = self.config.gpu_indices
        num_workers = len(available_gpus)
        
        logger.info(f"Found {total_tasks} pending tasks. Distributing across {num_workers} GPUs: {available_gpus}")
        
        task_chunks = self._distribute_tasks(tasks, num_workers)
        processes = []

        # Set multiprocessing start method
        try:
            multiprocessing.set_start_method(self.config.start_method, force=True)
            logger.info(f"Multiprocessing start method set to: {self.config.start_method}")
        except RuntimeError:
            logger.warning("Context already set, skipping set_start_method.")

        # Start processes
        for i, gpu_id in enumerate(available_gpus):
            chunk = task_chunks[i]
            if not chunk:
                continue # Skip if no tasks for this worker
                
            p = multiprocessing.Process(
                target=ImageGeneratorWorker.run,
                args=(gpu_id, chunk, self.config)
            )
            p.start()
            processes.append(p)

        # Wait for completion
        for p in processes:
            p.join()

        logger.info("All image generation tasks completed.")


if __name__ == "__main__":
    try:
        pipeline = HDIGImageGenerationPipeline()
        pipeline.run()
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user.")
    except Exception as e:
        logger.exception("An unexpected error occurred in the pipeline:")
