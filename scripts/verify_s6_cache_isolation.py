from pathlib import Path
import hashlib, json, sys
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer
ROOT = Path('/home/administrator/Constrained-Decoding2')
sys.path[:0] = [str(ROOT / 'mixed-tokenizer/src'), str(ROOT / 'vllm')]
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.vllm_media import load_smolvlm_processor
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from mixed_tokenizer.transport import encode_envelope
from mixed_tokenizer.media import video_target_envelope
from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache.lru import LruKeyReplicatedSenderCache, LruKeyReplicatedReceiverCache
OUT = ROOT / 'verification/eight-features/s6-final-e2e-v3'
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / 'mixed-tokenizer/artifacts/s6/SmolVLM2-256M-Instruct'

def digest(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()

def main():
    artifact = ROOT / 'verification/eight-features/s6-video-v1/mixed_tokenizer.json'
    runtime = MixedTokenizer.from_file(artifact)
    native_tok = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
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
    report = {'status': 'PASS', 'modalities': {}}
    for name, tokenizer, hf in (('native', native_tok, native_hf), ('mixed', mixed_tok, mixed_hf)):
        config = ModelConfig(model=str(SOURCE), tokenizer=str(SOURCE), tokenizer_mode='hf', model_impl='vllm', dtype='float32', max_model_len=4096, enforce_eager=True, limit_mm_per_prompt={'image': 2, 'video': 1}, generation_config='vllm')
        processor = MULTIMODAL_REGISTRY.create_processor(config, tokenizer=tokenizer)
        processor.info.get_hf_processor = lambda **kwargs: hf
        sender = LruKeyReplicatedSenderCache(config)
        receiver = LruKeyReplicatedReceiverCache(config)
        side = {}
        for modality in ('image', 'video'):
            prompt = native_tok.encode('<image>', add_special_tokens=False) if modality == 'image' and name == 'native' else [49190] if modality == 'image' else native_tok.encode('<video>', add_special_tokens=False) if name == 'native' else encode_envelope(video_target_envelope(runtime), runtime)
            saved = {}
            hashes = []
            records = []
            for label, value in (('a', 0), ('b', 255), ('a_repeat', 0)):
                if modality == 'image':
                    mm = {'image': Image.fromarray(np.full((64, 64, 3), value, dtype=np.uint8))}
                else:
                    frames = np.full((2, 64, 64, 3), value, dtype=np.uint8)
                    metadata = {'total_num_frames': 2, 'fps': 2.0, 'duration': 1.0, 'frames_indices': [0, 1], 'height': 64, 'width': 64}
                    mm = {'video': (frames, metadata)}
                items = processor.info.parse_mm_data(mm)
                result = processor(prompt, items, cache=sender)
                item = result['mm_kwargs'][modality][0]
                hash_value = result['mm_hashes'][modality][0]
                sent = item is not None
                if sent:
                    receiver.get_and_update_item(item, hash_value)
                cached = receiver.get_and_update_item(item, hash_value)
                pixel = cached.get_data()['pixel_values']
                d = digest(pixel)
                if label == 'a_repeat':
                    assert not sent and d == saved['a'] and (hash_value == hashes[0])
                else:
                    assert sent
                    saved[label] = d
                    hashes.append(hash_value)
                records.append({'label': label, 'hash': hash_value, 'p0_sent_data': sent, 'pixel_sha256': d, 'pixel_shape': list(pixel.shape)})
            assert hashes[0] != hashes[1] and saved['a'] != saved['b']
            side[modality] = {'records': records, 'distinct_hashes': True, 'distinct_pixels': True, 'repeat_uses_correct_cached_pixels': True}
        report['modalities'][name] = side
    for modality in ('image', 'video'):
        n = report['modalities']['native'][modality]['records']
        m = report['modalities']['mixed'][modality]['records']
        assert [r['hash'] for r in n] == [r['hash'] for r in m]
        assert [r['pixel_sha256'] for r in n] == [r['pixel_sha256'] for r in m]
    (OUT / 'cache-isolation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'status': 'PASS', 'native_mixed_cache_hashes_and_pixels_equal': True, 'image_hashes': [r['hash'] for r in report['modalities']['mixed']['image']['records']], 'video_hashes': [r['hash'] for r in report['modalities']['mixed']['video']['records']]}, indent=2))
if __name__ == '__main__':
    main()
