"""Optional feature rebuild. No profile, split or tag input. Keep weights out of the web root."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from PIL import Image
from experiments.encode import np, ort, torch, Tokenizer, encode, onnx_encoder, torch_encoder

HERE = Path(__file__).resolve().parent
CLIP = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx"
CHECKSUM = "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def pixels(path):
    with Image.open(path) as src:
        im = src.convert("RGB")
        w, h = im.size
        im = im.resize((w*224//min(w,h), h*224//min(w,h)), Image.Resampling.BICUBIC)
        x, y = (im.width-224)//2, (im.height-224)//2
        arr = np.asarray(im.crop((x,y,x+224,y+224)),dtype=np.float32)/255
    arr = (arr - [0.48145466,0.4578275,0.40821073]) / [0.26862954,0.26130258,0.27577711]
    return arr.transpose(2,0,1).astype('float32')


def build(weights, covers):
    rows = json.loads((HERE/'catalog.json').read_text(encoding="utf-8"))
    data = {"ids":np.array([r["id"] for r in rows]),
            "catalog":hashlib.sha256((HERE/'catalog.json').read_bytes()).hexdigest()}
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    times = {}
    manifest = json.loads((HERE.parent/'weights.sha256.json').read_text())
    for name in ('e5','bge','clip'):
        start = perf_counter()
        if name == 'clip':
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            model = ort.InferenceSession(str(checked(weights/'clip.onnx', CHECKSUM)), opts,
                                         providers=['CPUExecutionProvider'])
            chunks = []
            for offset in range(0,len(rows),8):
                inp = np.stack([pixels(checked(covers/f"{r['id']}.jpg",r['sha256']))
                                for r in rows[offset:offset+8]])
                chunks.append(model.run(["image_embeds"], {'pixel_values':inp})[0])
            z = np.vstack(chunks)
        else:
            for file,digest in manifest.items():
                if file.startswith(name+'/'):
                    checked(weights/file,digest)
            root = weights/name
            tok = Tokenizer.from_file(str(root/'tokenizer.json'))
            pad = '<pad>' if name=='e5' else '[PAD]'
            tok.enable_padding(pad_id=tok.token_to_id(pad), pad_token=pad)
            tok.enable_truncation(256)
            apply = onnx_encoder(root) if name=='e5' else torch_encoder(root,name)
            z = encode(name,tok,apply,[r['title'] for r in rows])
        z = z / np.linalg.norm(z,axis=1,keepdims=True)
        assert np.isfinite(z).all() and len(z)==len(rows)
        data[name] = z.astype('float32')
        times[name] = round(perf_counter()-start,3)
        print(name,z.shape,times[name],'s',flush=True)
    np.savez_compressed(HERE/'features.npz', **data)
    (HERE/'precompute.json').write_text(json.dumps(times, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('weights',type=Path)
    parser.add_argument('covers',type=Path)
    opts = parser.parse_args()
    build(opts.weights,opts.covers)
