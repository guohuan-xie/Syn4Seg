import os
# Set HF Mirror for faster downloads in CN - Must be set before importing transformers
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import json
import time
import re
import importlib.util
import logging
from typing import List, Dict, Set, Optional
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from tqdm import tqdm
from openai import OpenAI
from transformers import CLIPProcessor, CLIPTextModelWithProjection

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


@dataclass
class Config:
    """Configuration for Prompt Generation."""
    api_key: str = os.environ.get("DEEPSEEK_API_KEY", "")
    base_url: str = "https://api.deepseek.com"
    model_name: str = "deepseek-chat"
    
    # Dual Encoder Settings (SD3.5 Pipeline: CLIP-L + CLIP-G)
    clip_l_model_id: str = "openai/clip-vit-large-patch14"
    # Note: CLIP-G (bigG-14) is large. Ensure you have enough VRAM/RAM.
    clip_g_model_id: str = "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k"
    device: str = "cuda:5" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    
    # Filtering Thresholds
    similarity_threshold: float = 0.85  # Max cosine similarity to accept a new prompt
    
    # Generation Settings
    batch_size: int = 5
    max_retries: int = 5
    retry_delay: int = 2
    
    # Output
    output_dir: str = "/xieguohuan/few_shot/Syn4Seg/HDIG"
    output_filename: str = "generated_prompts.json"
    
    # Classes File
    classes_file_path: str = "/xieguohuan/few_shot/Syn4Seg/HDIG/classes.py"

    # Targets
    targets: Dict[str, int] = field(default_factory=lambda: {
        "coco": 1000,
        "pascal": 300
    })


class PromptGenerator:
    """Handles interaction with the LLM API to generate prompts."""
    
    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)
        self.pattern = re.compile(r'^\s*\d+[\.\)]\s*["“]?(.*?)[”"]?\s*$', re.UNICODE)

    def generate(self, class_name: str, n: int = 5) -> List[str]:
        """Generates raw prompts for a given class."""
        user_prompt = (
            f"Please generate {n} realistic and accurate image description prompts for the category '{class_name}' "
            f"to be used with image generation models. Each prompt should be simple, focused on the category entity as the main subject, "
            f"and include a numbered list format. Ensure the prompts are suitable for text-to-image tasks and grounded in reality."
        )

        for attempt in range(self.config.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model_name,
                    messages=[
                        {"role": "system", "content": "You are an expert at generating prompts for text-to-image models."},
                        {"role": "user", "content": user_prompt}
                    ],
                    stream=False,
                    timeout=30
                )
                content = response.choices[0].message.content
                return self._parse_response(content, n)
            except Exception as e:
                logger.warning(f"API Error (Attempt {attempt+1}/{self.config.max_retries}): {e}")
                time.sleep(self.config.retry_delay)
        
        logger.error(f"Failed to generate prompts for {class_name} after {self.config.max_retries} attempts.")
        return []

    def _parse_response(self, text: str, n: int) -> List[str]:
        """Parses the numbered list from the LLM response."""
        prompts = []
        for line in text.strip().splitlines():
            match = self.pattern.match(line.strip())
            if match:
                prompt = match.group(1).strip(' *"“”\'')
                if prompt:
                    prompts.append(prompt)
                if len(prompts) >= n:
                    break
        return prompts


class DiversityFilter:
    """Filters prompts based on semantic similarity using Dual-Encoder (CLIP-L + CLIP-G) embeddings."""
    
    def __init__(self, config: Config):
        self.config = config
        logger.info(f"Loading CLIP-L: {config.clip_l_model_id}...")
        try:
            self.model_l = CLIPTextModelWithProjection.from_pretrained(
                config.clip_l_model_id, 
                torch_dtype=config.dtype
            ).to(config.device)
            self.proc_l = CLIPProcessor.from_pretrained(config.clip_l_model_id)
            self.model_l.eval()
        except Exception as e:
            logger.error(f"Failed to load CLIP-L: {e}")
            raise

        logger.info(f"Loading CLIP-G: {config.clip_g_model_id}...")
        try:
            self.model_g = CLIPTextModelWithProjection.from_pretrained(
                config.clip_g_model_id,
                torch_dtype=config.dtype
            ).to(config.device)
            self.proc_g = CLIPProcessor.from_pretrained(config.clip_g_model_id)
            self.model_g.eval()
        except Exception as e:
            logger.error(f"Failed to load CLIP-G: {e}")
            raise
            
        logger.info("Dual-Encoder models loaded successfully.")

    @torch.no_grad()
    def compute_embeddings(self, texts: List[str]) -> torch.Tensor:
        """Computes concatenated normalized embeddings from CLIP-L and CLIP-G."""
        if not texts:
            # Dimension = CLIP-L (768) + CLIP-G (1280) = 2048
            return torch.empty(0, 2048, device=self.config.device, dtype=self.config.dtype)
            
        # 1. CLIP-L Encoding
        inputs_l = self.proc_l(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.config.device)
        outputs_l = self.model_l(**inputs_l).text_embeds  # shape: [B, 768]
        emb_l = F.normalize(outputs_l, p=2, dim=1)

        # 2. CLIP-G Encoding
        inputs_g = self.proc_g(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.config.device)
        outputs_g = self.model_g(**inputs_g).text_embeds  # shape: [B, 1280]
        emb_g = F.normalize(outputs_g, p=2, dim=1)
        
        # 3. Concatenate
        emb_concat = torch.cat([emb_l, emb_g], dim=1) # shape: [B, 2048]
        
        # 4. Normalize the result (optional but good for consistency in cosine sim)
        final_emb = F.normalize(emb_concat, p=2, dim=1)
        
        return final_emb

    def filter_prompts(self, new_prompts: List[str], existing_embeddings: Optional[torch.Tensor]) -> (List[str], torch.Tensor):
        """
        Filters new prompts that are too similar to existing ones.
        Returns accepted prompts and their embeddings.
        """
        if not new_prompts:
            return [], torch.empty(0, 2048, device=self.config.device, dtype=self.config.dtype)

        new_embeddings = self.compute_embeddings(new_prompts)
        
        if existing_embeddings is None or existing_embeddings.size(0) == 0:
            return new_prompts, new_embeddings

        # Calculate similarity matrix: (num_new, num_existing)
        # Ensure types match
        if existing_embeddings.dtype != new_embeddings.dtype:
             existing_embeddings = existing_embeddings.to(new_embeddings.dtype)

        similarity = torch.mm(new_embeddings, existing_embeddings.t())
        max_similarity, _ = similarity.max(dim=1)

        accepted_indices = []
        accepted_prompts = []
        
        for i, score in enumerate(max_similarity):
            if score < self.config.similarity_threshold:
                accepted_indices.append(i)
                accepted_prompts.append(new_prompts[i])
        
        if accepted_indices:
            accepted_embeddings = new_embeddings[accepted_indices]
            return accepted_prompts, accepted_embeddings
        else:
            return [], torch.empty(0, 2048, device=self.config.device, dtype=self.config.dtype)


class HDIGPipeline:
    """Main pipeline for High-quality Diverse Image Generation (Prompt stage)."""
    
    def __init__(self):
        self.config = Config()
        self.classes = self._load_classes()
        self.generator = PromptGenerator(self.config)
        self.filter = DiversityFilter(self.config)
        
        os.makedirs(self.config.output_dir, exist_ok=True)
        self.output_path = os.path.join(self.config.output_dir, self.config.output_filename)
        self.data = self._load_data()
        
        # Cache for embeddings (class_name -> tensor)
        self.embedding_cache: Dict[str, torch.Tensor] = {}

    def _load_classes(self) -> Dict[str, Dict[int, str]]:
        """Loads classes from the external python file."""
        if not os.path.exists(self.config.classes_file_path):
            raise FileNotFoundError(f"Classes file not found at {self.config.classes_file_path}")
            
        spec = importlib.util.spec_from_file_location("classes", self.config.classes_file_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.classId2className

    def _load_data(self) -> Dict:
        """Loads existing JSON data."""
        if os.path.exists(self.output_path):
            with open(self.output_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def _save_data(self):
        """Saves data to JSON."""
        # Convert set/tensor to list/serializable format if needed (but we store strings in data)
        with open(self.output_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def _initialize_embeddings(self, dataset: str, class_name: str):
        """Initializes embedding cache for existing prompts."""
        prompts = self.data.get(dataset, {}).get(class_name, [])
        if prompts and class_name not in self.embedding_cache:
            logger.info(f"Computing embeddings for {len(prompts)} existing prompts of '{class_name}'...")
            # Process in batches to avoid OOM
            batch_size = 32
            embeddings_list = []
            for i in range(0, len(prompts), batch_size):
                batch = prompts[i:i+batch_size]
                emb = self.filter.compute_embeddings(batch)
                embeddings_list.append(emb)
            
            if embeddings_list:
                self.embedding_cache[class_name] = torch.cat(embeddings_list, dim=0)
            else:
                self.embedding_cache[class_name] = torch.empty(0, 2048, device=self.config.device, dtype=self.config.dtype)

    def run(self):
        """Executes the generation loop."""
        for dataset_name, class_dict in self.classes.items():
            target_count = self.config.targets.get(dataset_name, 0)
            if target_count == 0:
                continue
                
            logger.info(f"Processing dataset: {dataset_name} (Target: {target_count})")
            self.data.setdefault(dataset_name, {})
            
            for class_id, class_name in tqdm(class_dict.items(), desc=f"{dataset_name} classes"):
                self.data[dataset_name].setdefault(class_name, [])
                current_prompts = self.data[dataset_name][class_name]
                
                # Initialize embeddings for this class
                self._initialize_embeddings(dataset_name, class_name)
                current_embeddings = self.embedding_cache.get(class_name)
                
                # Check if we need more
                if len(current_prompts) >= target_count:
                    continue
                
                pbar = tqdm(total=target_count, initial=len(current_prompts), desc=f"  Generating '{class_name}'", leave=False)
                
                consecutive_failures = 0
                while len(current_prompts) < target_count:
                    # Generate
                    raw_prompts = self.generator.generate(class_name, n=self.config.batch_size)
                    if not raw_prompts:
                        consecutive_failures += 1
                        if consecutive_failures > 3:
                            logger.warning(f"  Too many failures for '{class_name}', skipping...")
                            break
                        continue
                    
                    # Filter
                    accepted_prompts, accepted_emb = self.filter.filter_prompts(raw_prompts, current_embeddings)
                    
                    if accepted_prompts:
                        current_prompts.extend(accepted_prompts)
                        
                        # Update embeddings
                        if current_embeddings is None or current_embeddings.size(0) == 0:
                            current_embeddings = accepted_emb
                        else:
                            current_embeddings = torch.cat([current_embeddings, accepted_emb], dim=0)
                        
                        self.embedding_cache[class_name] = current_embeddings
                        
                        # Save
                        self._save_data()
                        pbar.update(len(accepted_prompts))
                        consecutive_failures = 0
                    else:
                        consecutive_failures += 0.5 # Soft failure (generated but rejected)
                        # Maybe adjust prompt strategy if rejection rate is high?
                        pass

                pbar.close()
                
                # Clear embedding cache for this class to save memory
                if class_name in self.embedding_cache:
                    del self.embedding_cache[class_name]
                    torch.cuda.empty_cache()

        logger.info(f"All prompts saved to: {self.output_path}")


if __name__ == "__main__":
    try:
        pipeline = HDIGPipeline()
        pipeline.run()
    except KeyboardInterrupt:
        logger.info("Process interrupted by user.")
    except Exception as e:
        logger.exception("An unexpected error occurred:")
