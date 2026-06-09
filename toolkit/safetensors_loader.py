import json, struct, mmap, os, torch, hashlib

DTYPE_MAP = {
    'F32': torch.float32, 'F16': torch.float16, 'BF16': torch.bfloat16,
    'I8': torch.int8, 'I16': torch.int16, 'I32': torch.int32, 'I64': torch.int64,
    'F8_E4M3': torch.float8_e4m3fn, 'F8_E5M2': torch.float8_e5m2,
}

def _get_file_hash(filepath):
    stat = os.stat(filepath)
    h = hashlib.md5()
    h.update(filepath.encode('utf-8'))
    h.update(str(stat.st_size).encode())
    h.update(str(stat.st_mtime).encode())
    return h.hexdigest()

def load_and_dequantize_safetensors(filepath, use_cache=True):
    cache_pt = filepath + '.aitk_cache.pt'
    cache_hash = filepath + '.aitk_cache.hash'
    
    # Try cache first
    if use_cache and os.path.exists(cache_pt) and os.path.exists(cache_hash):
        try:
            with open(cache_hash, 'r') as f:
                saved_hash = f.read().strip()
            current_hash = _get_file_hash(filepath)
            if saved_hash == current_hash:
                print('[AITK] Loading from cache: %s' % cache_pt, flush=True)
                return torch.load(cache_pt, map_location='cpu', weights_only=True)
            else:
                print('[AITK] Cache stale, re-processing...', flush=True)
        except Exception as e:
            print('[AITK] Cache load failed: %s, re-processing...' % e, flush=True)
    
    # Load and process
    fd = os.open(filepath, os.O_RDONLY)
    header_len_bytes = os.read(fd, 8)
    header_len = struct.unpack('<Q', header_len_bytes)[0]
    header = json.loads(os.read(fd, header_len))
    os.close(fd)
    
    tensor_meta = {k: v for k, v in header.items() if k != '__metadata__'}
    scale_key_names = {k for k in tensor_meta if k.endswith(('.weight_scale', '.weight_scale_2', '.pre_quant_scale', '.input_scale'))}
    
    result = {}
    with open(filepath, 'rb') as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        data_start = 8 + header_len
        
        for key, meta in tensor_meta.items():
            off = meta['data_offsets']
            dtype = DTYPE_MAP[meta['dtype']]
            shape = meta['shape']
            buf = mm[data_start + off[0] : data_start + off[1]]
            t = torch.frombuffer(bytearray(buf), dtype=dtype).reshape(shape)
            
            if key in scale_key_names:
                continue
            if key.endswith('.weight'):
                wscale_k = key[:-6] + '.weight_scale'
                if wscale_k in scale_key_names:
                    sm = tensor_meta[wscale_k]
                    soff = sm['data_offsets']
                    sbuf = mm[data_start + soff[0] : data_start + soff[1]]
                    w_scale = torch.frombuffer(bytearray(sbuf), dtype=torch.float32).reshape(sm['shape'])
                    t = t.to(torch.bfloat16) * w_scale.to(torch.bfloat16)
            
            result[key] = t
        
        mm.close()
    
    # Save cache for next time
    if use_cache:
        try:
            print('[AITK] Saving cache: %s' % cache_pt, flush=True)
            torch.save(result, cache_pt)
            h = _get_file_hash(filepath)
            with open(cache_hash, 'w') as f:
                f.write(h)
            print('[AITK] Cache saved', flush=True)
        except Exception as e:
            print('[AITK] Cache save failed: %s' % e, flush=True)
    
    return result
