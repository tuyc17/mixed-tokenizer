from pathlib import Path
import hashlib, json, os, sys
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
ROOT = Path('/home/administrator/Constrained-Decoding2')
sys.path[:0] = [str(ROOT / 'mixed-tokenizer/src'), str(ROOT / 'vllm')]
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.vllm_media import load_smolvlm_processor
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, ensure_model_parallel_initialized, cleanup_dist_env_and_memory
from vllm.model_executor.model_loader import get_model
OUT = ROOT / 'verification/eight-features/s6-final-e2e-v3'
SOURCE = ROOT / 'mixed-tokenizer/artifacts/s6/SmolVLM2-256M-Instruct'
MODEL = Path('/mnt/d/models/SmolVLM2-256M-Instruct')

def sha(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()

def main():
    artifact = ROOT / 'verification/eight-features/s6-video-v1/mixed_tokenizer.json'
    runtime = MixedTokenizer.from_file(artifact)
    native_hf = AutoProcessor.from_pretrained(SOURCE, local_files_only=True)
    mixed_tok = MixedVllmTokenizer.__new__(MixedVllmTokenizer)
    mixed_tok.mixed = runtime
    mixed_tok.init_kwargs = {}
    mixed_tok.image_token = '<image>'
    mixed_tok.fake_image_token = '<fake_token_around_image>'
    mixed_tok.global_image_token = '<global-img>'
    mixed_tok.end_of_utterance_token = '<end_of_utterance>'
    mixed_tok.convert_tokens_to_ids = lambda token: {'<image>': 49190, '<fake_token_around_image>': 49189, '<global-img>': 49152, '<end_of_utterance>': 49279}[token]
    mixed_hf = load_smolvlm_processor(SOURCE, mixed_tok)
    image = Image.fromarray(np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3))
    frames = np.arange(2 * 64 * 64 * 3, dtype=np.uint8).reshape(2, 64, 64, 3)
    metadata = {'total_num_frames': 2, 'fps': 2.0, 'duration': 1.0, 'frames_indices': [0, 1], 'height': 64, 'width': 64}
    inputs = {}
    for modality in ('image', 'video'):
        inputs[modality] = {}
        for name, hf in (('native', native_hf), ('mixed', mixed_hf)):
            if modality == 'image':
                out = hf(images=image, return_tensors='pt')
                patches = 17
            else:
                out = hf(videos=[[frames]], video_metadata=[metadata], do_sample_frames=False, return_tensors='pt')
                patches = 2
            kwargs = {'pixel_values': out['pixel_values'].squeeze(0), 'pixel_attention_mask': out['pixel_attention_mask'].squeeze(0), 'num_patches': torch.tensor([patches])}
            inputs[modality][name] = kwargs
        for key in inputs[modality]['native']:
            assert torch.equal(inputs[modality]['native'][key], inputs[modality]['mixed'][key])
    config = ModelConfig(model=str(MODEL), tokenizer=str(MODEL), tokenizer_mode='hf', model_impl='vllm', dtype='float32', max_model_len=4096, enforce_eager=True, limit_mm_per_prompt={'image': 2, 'video': 1}, generation_config='vllm')
    vllm_config = VllmConfig(model_config=config)
    try:
        with set_current_vllm_config(vllm_config):
            init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method=f'file:///tmp/s6-vision-{os.getpid()}', backend='gloo')
            ensure_model_parallel_initialized(1, 1, 1)
            # BaseModelLoader otherwise calls an unavailable accelerator allocator on CPU.
            torch.accelerator.empty_cache = lambda: None
            model = get_model(vllm_config=vllm_config)
            model.eval()
            report = {'status': 'PASS', 'weights_sha256': hashlib.sha256((MODEL / 'model.safetensors').read_bytes()).hexdigest(), 'modalities': {}}
            with torch.inference_mode():
                for modality in ('image', 'video'):
                    embeddings = {name: model.embed_multimodal(**kwargs) for name, kwargs in inputs[modality].items()}
                    assert len(embeddings['native']) == len(embeddings['mixed']) == 1
                    n, m = (embeddings['native'][0], embeddings['mixed'][0])
                    assert torch.equal(n, m)
                    report['modalities'][modality] = {'shape': list(n.shape), 'native_sha256': sha(n), 'mixed_sha256': sha(m), 'torch_equal': True, 'num_embeddings': n.shape[0]}
    finally:
        cleanup_dist_env_and_memory()
    (OUT / 'vision-embeddings.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
if __name__ == '__main__':
    main()
