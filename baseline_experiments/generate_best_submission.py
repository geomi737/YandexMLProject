import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from compact import compact_model
from flower_views import FlowerViews
from morphology import FlowerModel, acc, read_image, tensor
from next_methods import build_architecture

HERE = Path(__file__).parent
RUNS = HERE / 'morphology_runs'


def predict(images, data):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    legacy = [
        ('compact_rgb_112_fold0_300ep', lambda: compact_model(30)),
        ('bouquet_compact_rgb_112_fold0_300ep', lambda: compact_model(30)),
        ('color_bouquet_compact_rgb_112_fold0_300ep', lambda: compact_model(30)),
        ('color_intermediate_multiscale_bouquet_compact_rgb_112_fold0_300ep',
         lambda: FlowerViews(compact_model(30), True, True)),
        ('wide_64steps_batch12_bouquet_rgb_112_fold0_60ep', lambda: build_architecture('wide',30)),
    ]
    specs = []
    for name, factory in legacy:
        with np.load(HERE / (name + '.logits.npz')) as archive:
            specs.append((factory, data / (name + '.pt'), archive['adjustment'].copy(), 0.16, name.startswith('wide')))
    fit = pd.read_csv(data/'train.csv').query('fold != 0')
    prior = np.log(np.bincount(fit.Target,minlength=30)).astype(np.float32) * 0.25
    specs.extend([
        (lambda: FlowerModel('parts',6), RUNS/'parts_fold0_48.pt', prior, 0.1, False),
        (lambda: FlowerModel('ssl',6), RUNS/'ssl_fold0_48.final.pt', prior, 0.1, False),
    ])
    merged = np.zeros((len(images),30),dtype=np.float64)
    with torch.inference_mode():
        for factory,path,prior,weight,amp in specs:
            model = factory().to(device,memory_format=torch.channels_last)
            model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
            model.eval()
            adjust = torch.from_numpy(prior).to(device)
            for start in range(0,len(images),32):
                inputs = torch.stack([tensor(read_image(p)) for p in images[start:start+32]])
                inputs = inputs.to(device=device,dtype=torch.float32,memory_format=torch.channels_last).div_(127.5).sub_(1)
                with torch.autocast(device.type,enabled=amp and device.type=='cuda'):
                    a,b = model(inputs),model(inputs.flip(-1))
                    if isinstance(a,tuple):
                        a,b = a[0],b[0]
                    logits = (a+b)/2
                prob = (logits.float()-adjust).softmax(1).cpu().numpy()
                merged[start:start+len(prob)] += weight*prob
            print(f'Loaded and evaluated {path.name}',flush=True)
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--test-images',type=Path)
    parser.add_argument('--template',type=Path,default=HERE.parent/'baseline_resnet50'/'submission.csv')
    parser.add_argument('--output',type=Path,default=HERE/'submission_best.csv')
    parser.add_argument('--verify-fold0',action='store_true')
    args = parser.parse_args()
    if args.verify_fold0:
        ref = np.load(RUNS/'reference_plus_parts_ssl_fold0.npz')
        pred = predict([args.data/'train'/f'{i}.jpg' for i in ref['ids']],args.data)
        np.testing.assert_array_equal(pred.argmax(1),ref['prob'].argmax(1))
        print(f'Validation replay: {acc(ref["targets"],pred):.6%}')
        return
    if args.test_images is None or not args.test_images.is_dir():
        parser.error('Provide the directory with test images using --test-images')
    template = pd.read_csv(args.template,dtype={'Id':str})
    if template.columns.tolist() != ['Id','Target'] or template.Id.isna().any() or not template.Id.is_unique:
        raise ValueError('Expected unique Id values and columns Id,Target in that order')
    needed = set(template.Id)
    files = {}
    for path in args.test_images.rglob('*'):
        if path.is_file() and path.suffix.lower() in {'.jpg','.jpeg','.png','.webp'} and path.stem in needed:
            if path.stem in files:
                raise ValueError(f'Test image ID has multiple files: {path.stem}')
            files[path.stem] = path
    missing = needed-files.keys()
    if missing:
        raise ValueError(f'Missing {len(missing)} test images. First IDs: {sorted(missing)[:5]}')
    predictions = predict([files[i] for i in template.Id],args.data)
    template['Target'] = predictions.argmax(1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp = args.output.with_suffix('.tmp')
    template.to_csv(temp,index=False)
    temp.replace(args.output)
    print(f'Wrote {len(template)} predictions to {args.output}')


if __name__ == '__main__':
    main()
