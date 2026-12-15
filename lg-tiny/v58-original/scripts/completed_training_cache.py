"""Adopt the completed v20 cache without rewriting its original state."""
import hashlib
import json
from pathlib import Path


CATALOG_SHA = '835f0e59ce268044e49e92d9c7e0d33c785d77668ea6b62a601c3dc7dd64d586'


def load_completed_training_cache(results, catalog_sha):
    cache = Path(results)/'official-tiny-extracted-training-v1'
    state_path = cache/'state.json'
    raw = state_path.read_bytes()
    state = json.loads(raw)
    data = cache/'native_data'
    if (catalog_sha != CATALOG_SHA
            or state.get('schema') != 'official-training-extracted-cache-v1'
            or state.get('run_id') != 'g2l-ray-cv-official-extraction-20261013-v20'
            or state.get('status') != 'completed_verified_training_cache'
            or state.get('catalog_sha256') != catalog_sha
            or state.get('cache_root') != str(data)
            or state.get('verified_files') != 155318
            or state.get('written_body_bytes') != 215876928638
            or not data.is_dir()):
        raise ValueError('Completed v20 training cache identity differs')
    return data, dict(state_path=str(state_path), state_sha256=hashlib.sha256(raw).hexdigest(),
                      data_root=str(data), catalog_sha256=catalog_sha,
                      schema=state['schema'], source_run_id=state['run_id'],
                      integrity_scope='v20 per-endpoint extraction SHA; each supplied endpoint rehashed',
                      compressed_fallback_allowed=False)
